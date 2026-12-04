//! Automatic fusion of retained scheme dispatches.
//!
//! A scheme's `GraphIR` is what the caller recorded. When automatic fusion is on
//! ([`crate::Scheme::set_automatic_fusion`], else `GOLDY_FUSION`, and off on a
//! CPU-emulated device unless `GOLDY_FUSION=1`; see
//! `docs/src/programming-model/rust-kernels.md`), the scheme
//! derives an execution plan from it: every maximal run of adjacent generated-kernel
//! dispatches that the explicit [`crate::kernel::FusedKernel`] admission accepts runs
//! as one fused dispatch, and every other node runs as recorded. The recorded IR is
//! never rewritten.
//!
//! Planning waits until the recorded structure has survived one submit, so one-shot
//! schemes compile nothing. Fused pipelines compile on worker threads while the scheme
//! keeps submitting the recorded IR; the plan is promoted in one step once every
//! compile it needs has finished, leaving regions whose compile failed unfused. Any
//! structural change drops the plan; compiled fused pipelines stay cached by
//! [`KernelId`], so the same regions re-promote without compiling again.
//!
//! A region whose fused dispatch forwards a scheme-local temporary ([`crate::Temporary`])
//! that no node outside the region binds elides it: the temporary lives only in
//! registers and the fused dispatch does not bind it.
//!
//! Under [`crate::ArithmeticPolicy::MatchRecorded`], a run whose fused kernel the
//! device's compiler may round differently than the recorded ones
//! ([`crate::RuntimeCapabilities::fp_contraction`]) ends before the stage it would
//! expose: one that reads a floating-point value an earlier stage writes, where the
//! compiler contracts unmarked operations across statements, and every stage, where
//! it may rewrite anything.
//!
//! Nodes that record what they compute in index notation (`semantic_fusion.rs`) are
//! matched first. A maximal run of adjacent ones whose regions compose and lower to one
//! kernel runs as that synthesized kernel ([`FusionTier::Semantic`]); this reaches
//! matrix products, reductions and relocations, whose grids differ from their
//! consumers'. The remaining nodes are matched by composing kernel bodies.

use crate::backend::{BufferHandle, ComputePipelineHandle};
use crate::fusion_cost::FusionCostModel;
use crate::kernel::{
    access_kind_to_node, admit, prepare_fused_for_policy, prepare_synthesized, ArgShape, PreparedKernel, StageView,
};
use crate::runtime::Runtime;
use crate::scheme::NodeId;
use crate::semantic_fusion::{
    description_contracts, lift_kernel, synthesize, target as semantic_target, Description, SemanticProgram,
    SemanticSite, SiteResource, SiteScalar,
};
use crate::shader::ShaderProvenance;
use crate::task_graph::{
    DispatchDim, GraphIR, GroupInfo, NodeAccess, NodeKind, ResourceBinding, ResourceId, TaskNode, TransientId,
};
use crate::temporary::{TemporaryUse, TEMPORARY_SLOT_PLACEHOLDER};
use crate::types::ResourceAccess;
use crate::SchemeLabel;
use goldy_shader_ir::algebra::{ContractionPrecision, FpContraction, Target};
use goldy_shader_ir::{FusedDefinition, FusionRejection, KernelDef, KernelId};
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};

/// Whether automatic fusion runs for a scheme that chose `chosen` (`None` when it
/// never called [`crate::Scheme::set_automatic_fusion`]).
///
/// `env_on` is `GOLDY_FUSION=1` (`true` / `yes` / `on`). `opt_in` is a test thread
/// that asked to exercise fusion on a CPU-emulated device; it follows the rule of
/// a device that is not CPU-emulated.
///
/// `set_automatic_fusion(false)` always wins. `GOLDY_FUSION=1` turns fusion on
/// everywhere else, including a CPU-emulated device. On any other device, an
/// explicit `set_automatic_fusion(true)` wins over an unset or off environment.
/// A CPU-emulated device ([`crate::RuntimeCapabilities::cpu_emulated`]) stays
/// unfused unless the environment forces fusion on or the thread opted in.
pub(crate) fn select_automatic_fusion(chosen: Option<bool>, cpu_emulated: bool, env_on: bool, opt_in: bool) -> bool {
    if opt_in {
        return chosen.unwrap_or(env_on);
    }
    if chosen == Some(false) {
        return false;
    }
    if env_on {
        return true;
    }
    chosen == Some(true) && !cpu_emulated
}

pub(crate) fn automatic_fusion_enabled(chosen: Option<bool>, cpu_emulated: bool) -> bool {
    select_automatic_fusion(
        chosen,
        cpu_emulated,
        crate::validation_env::fusion_enabled(),
        crate::validation_env::fusion_cpu_opt_in(),
    )
}

/// Whether records of `def` carry a kernel site: a retained definition, no tensor formals.
pub(crate) fn fusable_kernel(def: &KernelDef) -> bool {
    def.definition.is_some() && !def.params.iter().any(|p| p.is_tensor)
}

/// One actual argument of a recorded kernel dispatch, in declaration order.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SiteArg {
    /// Resource slot `slot` of the node, bound through a `descriptor` view.
    ///
    /// `resource` is `None` for parcels fusion does not track (present leases,
    /// deposits, samplers, acceleration structures).
    Resource {
        resource: Option<ResourceId>,
        slot: usize,
        descriptor: ResourceAccess,
    },
    /// User slot `slot` of the node.
    Scalar { slot: usize },
}

/// A kernel site being collected by a node builder.
pub(crate) struct SiteDraft {
    kernel: Arc<KernelDef>,
    pipelines: KernelPipelines,
    args: Vec<SiteArg>,
}

impl SiteDraft {
    pub(crate) fn new(kernel: Arc<KernelDef>, pipelines: KernelPipelines) -> Self {
        Self {
            args: Vec::with_capacity(kernel.params.len()),
            kernel,
            pipelines,
        }
    }

    pub(crate) fn resource(&mut self, resource: Option<ResourceId>, slot: usize, descriptor: ResourceAccess) {
        let resource = resource.filter(|r| {
            matches!(
                r,
                ResourceId::Buffer(_)
                    | ResourceId::BufferRange { .. }
                    | ResourceId::Texture(_)
                    | ResourceId::TransientBuffer(_)
            )
        });
        self.args.push(SiteArg::Resource {
            resource,
            slot,
            descriptor,
        });
    }

    pub(crate) fn scalar(&mut self, slot: usize) {
        self.args.push(SiteArg::Scalar { slot });
    }

    /// The site of a node with `bindings` bindings, if its arguments follow the signature
    /// and it declares no bindings besides its tracked resource arguments.
    pub(crate) fn finish(self, bindings: usize) -> Option<KernelSite> {
        let params = &self.kernel.params;
        let shaped = params.len() == self.args.len()
            && params
                .iter()
                .zip(&self.args)
                .all(|(p, a)| p.category.is_resource() == matches!(a, SiteArg::Resource { .. }));
        let tracked = self
            .args
            .iter()
            .filter(|a| matches!(a, SiteArg::Resource { resource: Some(_), .. }))
            .count();
        (shaped && tracked == bindings).then(|| KernelSite {
            kernel: self.kernel,
            pipelines: self.pipelines,
            args: self.args,
        })
    }
}

#[derive(Clone)]
pub(crate) struct KernelPipeline {
    pub(crate) universal: ComputePipelineHandle,
    pub(crate) provenance: Arc<ShaderProvenance>,
    pub(crate) pipeline: Arc<crate::compute::ComputePipeline>,
}

#[derive(Clone)]
pub(crate) struct KernelPipelines {
    variants: Arc<crate::kernel::KernelVariants>,
}

impl KernelPipelines {
    pub(crate) fn new(variants: Arc<crate::kernel::KernelVariants>) -> Self {
        Self { variants }
    }

    pub(crate) fn select(&self, policy: ArithmeticPolicy) -> Result<KernelPipeline, String> {
        self.variants.get(policy).map(|pipeline| KernelPipeline {
            universal: pipeline.handle,
            provenance: Arc::clone(&pipeline.provenance),
            pipeline,
        })
    }
}

#[derive(Clone)]
pub(crate) struct ArithmeticSite {
    pub(crate) pipelines: KernelPipelines,
    pub(crate) tensor_facts: crate::specialization::BakedSlots,
}

/// A recorded dispatch of a generated kernel: what admission and plan building need.
#[derive(Clone)]
pub(crate) struct KernelSite {
    pub(crate) kernel: Arc<KernelDef>,
    pub(crate) pipelines: KernelPipelines,
    pub(crate) args: Vec<SiteArg>,
}

impl KernelSite {
    fn shapes(&self) -> Vec<ArgShape> {
        self.args
            .iter()
            .map(|a| match *a {
                SiteArg::Resource { resource, .. } => ArgShape::Resource(resource),
                SiteArg::Scalar { .. } => ArgShape::Scalar,
            })
            .collect()
    }
}

/// Automatic fusion state of a scheme; see [`crate::Scheme::fusion_report`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FusionReport {
    /// Runs of recorded dispatches the planner fuses or tried to fuse.
    pub regions: Vec<FusionRegion>,
    /// Runs of adjacent generated-kernel dispatches that admission rejected.
    pub rejected: Vec<RejectedFusion>,
}

/// A run of recorded dispatches planned as one fused dispatch.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionRegion {
    /// Recorded constituents, in execution order.
    pub nodes: Vec<NodeId>,
    pub labels: Vec<SchemeLabel>,
    /// Identity of the fused program.
    pub kernel: KernelId,
    pub tier: FusionTier,
    /// Parcels whose values the fused dispatch forwards between constituents in registers.
    pub forwarded: usize,
    /// Forwarded scheme-local temporaries that exist only in registers: the fused
    /// dispatch never stores them and binds no storage for them.
    pub elided: usize,
    /// For a [`FusionTier::Semantic`] region, its contractions with the prologues
    /// defining their factors and the epilogues reading their results, and the factors
    /// they share, one per line. Operands are named `p{n}` by the fused parcel they bind.
    pub structure: Option<String>,
    /// For a [`FusionTier::Semantic`] region, how its kernel maps onto the device.
    pub schedule: Option<FusionSchedule>,
    /// For a [`FusionTier::Semantic`] region, what the scheme's
    /// [`crate::FusionCostModel`] estimates it and its constituents take.
    pub cost: Option<FusionCost>,
    pub status: FusionRegionStatus,
}

/// A promoted [`FusionTier::Semantic`] region as the operations it fuses, for checking
/// its kernel against [`goldy_shader_ir::algebra::Region::evaluate`].
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct SemanticRegionModel {
    pub labels: Vec<SchemeLabel>,
    /// The constituents' operations, composed.
    pub region: goldy_shader_ir::algebra::Region,
    /// What `ParcelId(i)` of `region` binds: the position of its buffer among those
    /// asked about, or `None` for a scheme temporary or any other buffer.
    pub parcels: Vec<Option<usize>>,
    /// The value of each scalar parameter of `region`, by parameter.
    pub scalars: Vec<f32>,
}

/// Estimated times of a fused kernel and of the dispatches it replaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionCost {
    pub fused_ns: u64,
    pub unfused_ns: u64,
}

/// How a [`FusionTier::Semantic`] region's kernel maps its outputs onto the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionSchedule {
    /// One thread per output element.
    Threads,
    /// A group of `lanes` threads per output element, which exchange partial sums
    /// through subgroup reads when `subgroup`, else through workgroup memory. Either
    /// way the sums associate as the recorded kernels do.
    Lanes { lanes: u32, subgroup: bool },
    /// One subgroup per output tile, with contractions on matrix units: their factors
    /// rounded to f16 and summed in f32. Only a scheme that admits
    /// [`crate::ContractionPrecision::F16Factors`] runs it.
    Matrix,
}

impl From<goldy_shader_ir::algebra::Schedule> for FusionSchedule {
    fn from(schedule: goldy_shader_ir::algebra::Schedule) -> Self {
        use goldy_shader_ir::algebra::{Exchange, Schedule};
        match schedule {
            Schedule::Threads { .. } => FusionSchedule::Threads,
            Schedule::Lanes { lanes, exchange, .. } => FusionSchedule::Lanes {
                lanes,
                subgroup: exchange == Exchange::Subgroup,
            },
            Schedule::Matrix { .. } => FusionSchedule::Matrix,
        }
    }
}

/// How a [`FusionRegion`]'s fused program is derived.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusionTier {
    /// The constituents' kernel bodies, composed on one grid by
    /// [`crate::kernel::FusedKernel`] admission.
    Composed,
    /// A kernel synthesized from what the constituents compute in index notation. It
    /// may run on a grid none of them uses. Under
    /// [`ArithmeticPolicy::MatchRecorded`] it stores what they store, bit for bit.
    Semantic,
}

/// Floating-point policy for generated kernels and their fused replacements.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ArithmeticPolicy {
    /// Preserve recorded intermediate rounding, selecting conservative generated
    /// variants on backends that need them.
    #[default]
    MatchRecorded,
    /// Permit reassociation, reciprocal transforms and contraction within generated
    /// kernels and across boundaries removed by fusion.
    Relaxed,
}

impl ArithmeticPolicy {
    pub(crate) fn kernel_id(self, id: KernelId) -> KernelId {
        id.variant(match self {
            Self::MatchRecorded => 1,
            Self::Relaxed => 2,
        })
    }
}

/// Deprecated name for [`ArithmeticPolicy`].
#[deprecated(since = "0.3.0", note = "use ArithmeticPolicy")]
pub type FusionArithmetic = ArithmeticPolicy;

/// Whether a [`FusionRegion`] runs fused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FusionRegionStatus {
    /// The fused pipeline is compiling; the constituents run as recorded meanwhile.
    Compiling,
    /// The scheme runs the region as one dispatch.
    Promoted,
    /// The fused pipeline could not be compiled or bound; the constituents run as recorded.
    Failed(String),
}

/// Adjacent generated-kernel dispatches that stay separate.
#[derive(Debug, Clone, PartialEq)]
pub struct RejectedFusion {
    /// The run admission was asked to fuse; the last node is the one that could not join.
    pub nodes: Vec<NodeId>,
    pub labels: Vec<SchemeLabel>,
    pub reason: FusionRejection,
}

/// Counters the planner bumps; the scheme folds them into [`crate::ReplayStats`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FusionEvents {
    pub(crate) promotions: u64,
    pub(crate) fallbacks: u64,
    pub(crate) compile_failures: u64,
}

/// The IR a scheme submits while a plan is promoted, and how it maps to the recorded IR.
pub(crate) struct Plan {
    pub(crate) ir: GraphIR,
    /// Executed node of every recorded node.
    exec_of: Vec<u32>,
    /// Recorded node of every executed node that is not fused.
    recorded_of: Vec<Option<u32>>,
    pub(crate) fused: Vec<FusedNode>,
    /// Every binding of a temporary in `ir`.
    pub(crate) temporary_uses: Vec<TemporaryUse>,
}

/// One executed dispatch standing for a run of recorded ones.
pub(crate) struct FusedNode {
    pub(crate) exec: u32,
    pub(crate) nodes: Range<usize>,
    /// Per constituent: the fused user slot each of its user slots binds, if any.
    scalar_slots: Vec<Vec<Option<usize>>>,
    pub(crate) kernel: Arc<PreparedKernel>,
}

impl Plan {
    pub(crate) fn exec_of(&self, recorded: usize) -> Option<u32> {
        self.exec_of.get(recorded).copied()
    }

    pub(crate) fn recorded_of(&self, exec: u32) -> Option<u32> {
        self.recorded_of.get(exec as usize).copied().flatten()
    }

    /// The fused node recorded `node` runs in, if any.
    pub(crate) fn fused_of(&self, node: usize) -> Option<&FusedNode> {
        self.fused.iter().find(|f| f.nodes.contains(&node))
    }

    /// Executed node and user slot that user slot `slot` of recorded `node` runs as.
    ///
    /// `None` when a fused dispatch does not read the slot.
    pub(crate) fn executed_param(&self, node: usize, slot: usize) -> Option<(usize, usize)> {
        match self.fused_of(node) {
            Some(f) => f.scalar_slots[node - f.nodes.start]
                .get(slot)
                .copied()
                .flatten()
                .map(|s| (f.exec as usize, s)),
            None => self.exec_of(node).map(|e| (e as usize, slot)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// The recorded structure changed since the last submit.
    Settling,
    /// The structure survived a submit; the next submit plans.
    Unplanned,
    /// Waiting for fused compiles.
    Compiling,
    /// Nothing more to do until the structure changes.
    Settled,
}

struct Region {
    nodes: Range<usize>,
    program: Program,
    id: KernelId,
    cost: Option<FusionCost>,
    status: FusionRegionStatus,
}

/// The fused program of a [`Region`].
#[derive(Clone)]
enum Program {
    Composed(FusedDefinition),
    Semantic(Arc<SemanticProgram>),
}

impl Program {
    fn name(&self) -> &str {
        match self {
            Program::Composed(definition) => &definition.name,
            Program::Semantic(program) => &program.lowered.kernel.name,
        }
    }

    fn tier(&self) -> FusionTier {
        match self {
            Program::Composed(_) => FusionTier::Composed,
            Program::Semantic(_) => FusionTier::Semantic,
        }
    }

    /// Forwarded values and elided temporaries.
    fn locality(&self) -> (usize, usize) {
        match self {
            Program::Composed(definition) => (definition.forwarded.len(), definition.elided.len()),
            Program::Semantic(program) => (program.forwarded(), program.elided()),
        }
    }

    fn structure(&self) -> Option<String> {
        match self {
            Program::Composed(_) => None,
            Program::Semantic(program) => Some(program.structure()),
        }
    }

    fn schedule(&self) -> Option<FusionSchedule> {
        match self {
            Program::Composed(_) => None,
            Program::Semantic(program) => Some(program.lowered.schedule.into()),
        }
    }

    fn compile(&self, device: &Runtime, id: KernelId, policy: ArithmeticPolicy) -> anyhow::Result<PreparedKernel> {
        match self {
            Program::Composed(definition) => prepare_fused_for_policy(device, definition, policy),
            Program::Semantic(program) => {
                prepare_synthesized(device, &program.def, program.scalar_origins(), id, policy)
            }
        }
    }
}

struct Rejection {
    nodes: Range<usize>,
    reason: FusionRejection,
}

type Compiled = Result<Arc<PreparedKernel>, String>;

/// Fused pipelines by program identity, shared with compile workers.
#[derive(Default)]
pub(crate) struct Compiles {
    done: HashMap<KernelId, Compiled>,
    running: HashSet<KernelId>,
    /// Compiles actually started. A second scheme with the same program reuses `done`.
    started: u64,
}

/// [`Compiles`] behind its lock.
#[derive(Default)]
pub(crate) struct CompileCache {
    compiles: Mutex<Compiles>,
}

impl CompileCache {
    pub(crate) fn lock(&self) -> std::sync::MutexGuard<'_, Compiles> {
        self.compiles.lock().unwrap()
    }

    /// Record `outcome` for `id`.
    fn land(&self, id: KernelId, outcome: Compiled) {
        let mut compiles = self.lock();
        compiles.running.remove(&id);
        compiles.done.insert(id, outcome);
    }
}

impl Compiles {
    pub(crate) fn started(&self) -> u64 {
        self.started
    }
}

/// The planner a [`crate::Scheme`] owns.
pub(crate) struct FusionPlanner {
    phase: Phase,
    regions: Vec<Region>,
    rejected: Vec<Rejection>,
    compiles: Arc<CompileCache>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// Injected compile failures. They stay on this planner so a test fault
    /// does not overwrite a program another scheme already compiled.
    faulted: HashMap<KernelId, Compiled>,
    /// Failed compiles already counted in `events`.
    failures_seen: HashSet<KernelId>,
    plan: Option<Plan>,
    events: FusionEvents,
    precision: ContractionPrecision,
    arithmetic: ArithmeticPolicy,
    cost: FusionCostModel,
    /// Resources one fused kernel may bind on this device.
    resource_limit: usize,
}

impl Drop for FusionPlanner {
    /// A compile outliving its scheme can still be inside Slang when the process exits,
    /// racing the library's static destructors.
    fn drop(&mut self) {
        self.join_workers();
    }
}

impl FusionPlanner {
    pub(crate) fn new(compiles: Arc<CompileCache>, resource_limit: usize) -> Self {
        Self {
            phase: Phase::Settling,
            regions: Vec::new(),
            rejected: Vec::new(),
            compiles,
            workers: Vec::new(),
            faulted: HashMap::new(),
            failures_seen: HashSet::new(),
            plan: None,
            events: FusionEvents::default(),
            precision: ContractionPrecision::Exact,
            arithmetic: ArithmeticPolicy::default(),
            cost: FusionCostModel::default(),
            resource_limit,
        }
    }

    pub(crate) fn resource_limit(&self) -> usize {
        self.resource_limit
    }

    fn limits(&self) -> goldy_shader_ir::FusionLimits {
        goldy_shader_ir::FusionLimits {
            resources: self.resource_limit,
            ..crate::kernel::LIMITS
        }
    }

    pub(crate) fn precision(&self) -> ContractionPrecision {
        self.precision
    }

    /// Admit `precision` from the next plan on; the caller replans.
    pub(crate) fn set_precision(&mut self, precision: ContractionPrecision) {
        self.precision = precision;
    }

    pub(crate) fn arithmetic(&self) -> ArithmeticPolicy {
        self.arithmetic
    }

    /// Admit `arithmetic` from the next plan on; the caller replans.
    pub(crate) fn set_arithmetic(&mut self, arithmetic: ArithmeticPolicy) {
        self.arithmetic = arithmetic;
    }

    pub(crate) fn cost_model(&self) -> FusionCostModel {
        self.cost
    }

    /// Price runs with `cost` from the next plan on; the caller replans.
    pub(crate) fn set_cost_model(&mut self, cost: FusionCostModel) {
        self.cost = cost;
    }

    pub(crate) fn events(&self) -> FusionEvents {
        self.events
    }

    pub(crate) fn plan(&self) -> Option<&Plan> {
        self.plan.as_ref()
    }

    pub(crate) fn plan_mut(&mut self) -> Option<&mut Plan> {
        self.plan.as_mut()
    }

    pub(crate) fn install(&mut self, plan: Plan) {
        self.plan = Some(plan);
    }

    /// Forget the planned regions because the recorded structure changed.
    ///
    /// Returns the promoted plan, which the scheme must revert.
    pub(crate) fn reset(&mut self) -> Option<Plan> {
        self.phase = Phase::Settling;
        self.regions.clear();
        self.rejected.clear();
        self.faulted.clear();
        let plan = self.plan.take();
        if plan.is_some() {
            self.events.fallbacks += 1;
        }
        plan
    }

    /// Whether recorded `node` belongs to a planned or promoted region.
    pub(crate) fn involves(&self, node: usize) -> bool {
        self.regions.iter().any(|r| r.nodes.contains(&node))
    }

    /// Whether a planned or promoted region depends on the value user slot `slot` of
    /// recorded `node` holds now, rather than binding the slot.
    pub(crate) fn bakes(&self, node: usize, slot: usize) -> bool {
        self.regions.iter().any(|r| {
            r.nodes.contains(&node)
                && match &r.program {
                    Program::Composed(_) => false,
                    Program::Semantic(p) => !p.scalars.contains(&(node - r.nodes.start, SiteScalar::Slot(slot))),
                }
        })
    }

    pub(crate) fn end_submit(&mut self) {
        if self.phase == Phase::Settling {
            self.phase = Phase::Unplanned;
        }
    }

    /// Whether a later submit may still plan or promote with no structural change in
    /// between: the plan is not made yet, or its compiles have not all landed.
    pub(crate) fn is_settling(&self) -> bool {
        self.phase != Phase::Settled
    }

    fn join_workers(&mut self) {
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }

    /// Advance planning at the top of a submit. Returns a plan for the scheme to promote.
    ///
    /// The submit that plans never promotes, even when every region is already in the
    /// runtime's cache: the plan promotes on the first later submit at which all its
    /// regions have compiled, whichever scheme compiled them. A warm cache saves the
    /// compile, not a frame, so when a scheme promotes does not depend on what its
    /// siblings compiled first.
    ///
    /// `temporaries` lists every recorded binding of a scheme-local temporary.
    pub(crate) fn step(
        &mut self,
        device: &Runtime,
        ir: &GraphIR,
        sites: &HashMap<u32, KernelSite>,
        semantic: &HashMap<u32, SemanticSite>,
        described: &HashMap<u32, Description>,
        temporaries: &[TemporaryUse],
    ) -> Option<Plan> {
        if self.phase == Phase::Unplanned {
            let target = semantic_target(device);
            self.match_regions(ir, sites, semantic, described, temporaries, &target);
            if self.regions.is_empty() {
                self.phase = Phase::Settled;
                return None;
            }
            self.phase = Phase::Compiling;
            self.request_compiles(device);
            return None;
        }
        if self.phase != Phase::Compiling {
            return None;
        }
        let outcomes: Vec<Compiled> = {
            let compiles = self.compiles.lock();
            let mut outcomes = Vec::with_capacity(self.regions.len());
            for region in &self.regions {
                let outcome = self
                    .faulted
                    .get(&region.id)
                    .cloned()
                    .or_else(|| compiles.done.get(&region.id).cloned());
                outcomes.push(outcome?);
            }
            outcomes
        };
        self.phase = Phase::Settled;
        self.workers.retain(|w| !w.is_finished());

        let mut fused = Vec::new();
        for (region, outcome) in self.regions.iter_mut().zip(outcomes) {
            let built = outcome.and_then(|kernel| {
                let node = match &region.program {
                    Program::Composed(definition) => {
                        fused_node(ir, sites, region.nodes.clone(), definition, &kernel, self.arithmetic)
                    }
                    Program::Semantic(program) => {
                        semantic_node(ir, described, region.nodes.clone(), program, &kernel, self.arithmetic)
                    }
                };
                node.map(|node| (node, kernel))
            });
            match built {
                Ok((node, kernel)) => {
                    region.status = FusionRegionStatus::Promoted;
                    fused.push(Built {
                        nodes: region.nodes.clone(),
                        node,
                        kernel,
                    });
                }
                Err(err) => {
                    if self.failures_seen.insert(region.id) {
                        self.events.compile_failures += 1;
                    }
                    tracing::warn!(
                        kernel = %region.program.name(),
                        id = %region.id,
                        %err,
                        "kernel fusion: region stays unfused"
                    );
                    region.status = FusionRegionStatus::Failed(err);
                }
            }
        }
        if fused.is_empty() {
            return None;
        }
        self.events.promotions += 1;
        tracing::debug!(regions = fused.len(), "kernel fusion: plan promoted");
        Some(assemble(ir, fused, temporaries))
    }

    /// Greedily grow maximal runs of adjacent sites in one group: semantic sites whose
    /// regions synthesize one kernel, then admissible kernel sites among the rest.
    fn match_regions(
        &mut self,
        ir: &GraphIR,
        sites: &HashMap<u32, KernelSite>,
        semantic: &HashMap<u32, SemanticSite>,
        described: &HashMap<u32, Description>,
        temporaries: &[TemporaryUse],
        target: &Target,
    ) {
        self.regions.clear();
        self.rejected.clear();
        self.faulted.clear();
        let taken = self.match_semantic(ir, sites, semantic, described, temporaries, target);
        let view = |i: usize| -> Option<StageView<'_>> {
            if taken[i] {
                return None;
            }
            let site = sites.get(&(i as u32))?;
            let NodeKind::Dispatch {
                dispatch: DispatchDim::Direct { x, y, z },
                ..
            } = &ir.nodes.get(i)?.kind
            else {
                return None;
            };
            Some(StageView {
                kernel: &site.kernel.entry,
                definition: site.kernel.definition.as_ref(),
                workgroup_size: site.kernel.workgroup_size,
                groups: [*x, *y, *z],
                args: site.shapes(),
            })
        };
        let n = ir.nodes.len();
        let mut start = 0;
        while start < n {
            let Some(first) = view(start) else {
                start += 1;
                continue;
            };
            let mut stages = vec![first];
            let mut best = None;
            let mut end = start + 1;
            while end < n && ir.nodes[end].group == ir.nodes[start].group {
                let Some(next) = view(end) else { break };
                stages.push(next);
                let admitted = admit(&stages, &self.limits()).and_then(|definition| {
                    let exposed = match (self.arithmetic, target.contraction) {
                        (ArithmeticPolicy::Relaxed, _) | (_, FpContraction::Never | FpContraction::Expression) => None,
                        (_, FpContraction::Unmarked) => definition.carried_float(),
                        _ => Some(stages.len() - 1),
                    };
                    match exposed {
                        Some(stage) => Err(FusionRejection::Contraction { stage }),
                        None => Ok(definition),
                    }
                });
                match admitted {
                    Ok(definition) => {
                        best = Some(definition);
                        end += 1;
                    }
                    Err(reason) => {
                        tracing::debug!(%reason, first = start, next = end, "kernel fusion: run ends");
                        self.rejected.push(Rejection {
                            nodes: start..end + 1,
                            reason,
                        });
                        break;
                    }
                }
            }
            match best {
                Some(definition) => {
                    let definition = elide_local_temporaries(definition, start..end, sites, temporaries);
                    self.regions.push(Region {
                        nodes: start..end,
                        id: self.arithmetic.kernel_id(definition.id()),
                        program: Program::Composed(definition),
                        cost: None,
                        status: FusionRegionStatus::Compiling,
                    });
                    start = end;
                }
                None => start += 1,
            }
        }
        self.regions.sort_by_key(|r| r.nodes.start);
        self.rejected.sort_by_key(|r| r.nodes.start);
    }

    /// Plan the semantic regions; returns which nodes they take.
    ///
    /// A generated kernel joins a run when [`lift_kernel`] describes it. A run needs a
    /// recorded site: a run of generated kernels alone is the composed tier's.
    fn match_semantic(
        &mut self,
        ir: &GraphIR,
        sites: &HashMap<u32, KernelSite>,
        semantic: &HashMap<u32, SemanticSite>,
        described: &HashMap<u32, Description>,
        temporaries: &[TemporaryUse],
        target: &Target,
    ) -> Vec<bool> {
        let n = ir.nodes.len();
        let mut temp_spans: HashMap<u32, (usize, usize)> = HashMap::new();
        for u in temporaries {
            let node = u.node as usize;
            temp_spans
                .entry(u.temporary)
                .and_modify(|span| *span = (span.0.min(node), span.1.max(node)))
                .or_insert((node, node));
        }
        for (&node, desc) in described {
            let node = node as usize;
            for b in &desc.bindings {
                if let ResourceId::TransientBuffer(TransientId(temp)) = b.resource {
                    temp_spans
                        .entry(temp)
                        .and_modify(|span| *span = (span.0.min(node), span.1.max(node)))
                        .or_insert((node, node));
                }
            }
        }
        let local_temps_in = |range: Range<usize>| -> HashSet<u32> {
            temp_spans
                .iter()
                .filter_map(|(&temp, &(lo, hi))| (range.contains(&lo) && range.contains(&hi)).then_some(temp))
                .collect()
        };
        let empty_locals = HashSet::new();
        let lifted: HashMap<usize, SemanticSite> = sites
            .iter()
            .filter(|(i, _)| !semantic.contains_key(i) && !described.contains_key(i))
            .filter_map(|(&i, site)| Some((i as usize, lift_kernel(site, ir.nodes.get(i as usize)?)?)))
            .collect();
        let reassociates = self.precision != ContractionPrecision::Exact;
        let admitted = |s: &SemanticSite| s.exact || reassociates;
        // An author states a description up to reassociation, which relaxed arithmetic
        // permits; its sites follow the rule they would recorded on their own.
        let relaxed = self.arithmetic == ArithmeticPolicy::Relaxed;
        let mut contracted = HashSet::new();
        if !relaxed {
            for (&i, description) in described {
                if description_contracts(description, target) {
                    contracted.insert(i as usize);
                    self.rejected.push(Rejection {
                        nodes: i as usize..i as usize + 1,
                        reason: FusionRejection::Contraction { stage: 0 },
                    });
                }
            }
        }
        let semantic = |i: usize| -> Option<Vec<&SemanticSite>> {
            if let Some(site) = semantic.get(&(i as u32)) {
                return admitted(site).then(|| vec![site]);
            }
            let description = described.get(&(i as u32))?;
            ((description.exact || relaxed || reassociates)
                && !contracted.contains(&i)
                && description.sites.iter().all(admitted))
            .then(|| description.sites.iter().collect())
        };
        let site = |i: usize| semantic(i).or_else(|| lifted.get(&i).map(|s| vec![s]));
        let recorded = |nodes: Range<usize>| nodes.into_iter().any(|i| semantic(i).is_some());
        // Each node as recorded, priced once. The estimate prices the recorded kernel,
        // so whether its compiler contracts does not bear on it.
        let mut alone: HashMap<usize, f64> = HashMap::new();
        let cost = self.cost;
        let resource_limit = self.resource_limit;
        let recorded_target = Target {
            contraction: FpContraction::Never,
            ..*target
        };
        let mut alone_ns = |i: usize, s: &[&SemanticSite]| {
            *alone.entry(i).or_insert_with(|| {
                let estimate = s
                    .iter()
                    .all(|s| s.exact)
                    .then(|| {
                        let run: Vec<(usize, &SemanticSite)> = s.iter().map(|&s| (0, s)).collect();
                        synthesize(
                            &run,
                            &empty_locals,
                            &recorded_target,
                            ContractionPrecision::Exact,
                            ArithmeticPolicy::MatchRecorded,
                            resource_limit,
                        )
                        .ok()
                    })
                    .flatten()
                    .map(|p| p.lowered.estimate);
                match s {
                    [s] => cost.site_ns(s, estimate.as_ref()),
                    // An authored kernel runs the whole description as one dispatch.
                    _ => estimate.map_or(cost.dispatch_ns, |e| cost.kernel_ns(&e)),
                }
            })
        };
        let mut taken = vec![false; n];
        let mut start = 0;
        while start < n {
            let Some(first) = site(start) else {
                start += 1;
                continue;
            };
            let mut unfused_ns = alone_ns(start, &first);
            let mut run: Vec<(usize, &SemanticSite)> = first.into_iter().map(|s| (0, s)).collect();
            // The prefix that saves the most, and the longest one, with their costs.
            let mut best: Option<(SemanticProgram, usize, FusionCost)> = None;
            let mut longest: Option<(usize, FusionCost)> = None;
            let mut end = start + 1;
            while end < n && ir.nodes[end].group == ir.nodes[start].group {
                let Some(next) = site(end) else { break };
                unfused_ns += alone_ns(end, &next);
                run.extend(next.into_iter().map(|s| (end - start, s)));
                let locals = local_temps_in(start..end + 1);
                match synthesize(
                    &run,
                    &locals,
                    target,
                    self.precision,
                    self.arithmetic,
                    self.resource_limit,
                ) {
                    Ok(program) => {
                        end += 1;
                        if !recorded(start..end) {
                            continue;
                        }
                        let fused_ns = cost.kernel_ns(&program.lowered.estimate);
                        let priced = FusionCost {
                            fused_ns: fused_ns as u64,
                            unfused_ns: unfused_ns as u64,
                        };
                        longest = Some((end, priced));
                        let saves = |c: &FusionCost| c.unfused_ns as f64 - c.fused_ns as f64;
                        if saves(&priced) > best.as_ref().map_or(0.0, |(_, _, c)| saves(c)) {
                            best = Some((program, end, priced));
                        }
                    }
                    Err(reason) => {
                        if recorded(start..end + 1) && !self.rejected.iter().any(|r| r.nodes.end == end + 1) {
                            tracing::debug!(%reason, first = start, next = end, "semantic fusion: run ends");
                            self.rejected.push(Rejection {
                                nodes: start..end + 1,
                                reason,
                            });
                        }
                        break;
                    }
                }
            }
            match best {
                Some((program, end, priced)) => {
                    taken[start..end].fill(true);
                    self.regions.push(Region {
                        nodes: start..end,
                        id: self.arithmetic.kernel_id(program.id()),
                        program: Program::Semantic(Arc::new(program)),
                        cost: Some(priced),
                        status: FusionRegionStatus::Compiling,
                    });
                    start = end;
                }
                None => {
                    if let Some((end, priced)) =
                        longest.filter(|(end, _)| !self.rejected.iter().any(|r| r.nodes.end == *end))
                    {
                        tracing::debug!(?priced, first = start, end, "semantic fusion: run costs more fused");
                        self.rejected.push(Rejection {
                            nodes: start..end,
                            reason: FusionRejection::Cost {
                                fused_ns: priced.fused_ns,
                                unfused_ns: priced.unfused_ns,
                            },
                        });
                    }
                    start += 1;
                }
            }
        }
        taken
    }

    /// Starts a compile for each region without a cached outcome; returns whether it
    /// started any. The submit that starts one runs unfused however fast it finishes.
    /// Start a compile for every region neither cached nor compiling on this runtime.
    fn request_compiles(&mut self, device: &Runtime) {
        let fault = crate::validation_env::fusion_compile_fault();
        for region in &self.regions {
            if fault {
                self.faulted
                    .insert(region.id, Err("injected fused compile failure".to_string()));
                continue;
            }
            {
                let mut compiles = self.compiles.lock();
                if compiles.done.contains_key(&region.id) || !compiles.running.insert(region.id) {
                    continue;
                }
                compiles.started += 1;
            }
            let (forwarded, elided) = region.program.locality();
            tracing::debug!(
                kernel = %region.program.name(),
                id = %region.id,
                tier = ?region.program.tier(),
                stages = region.nodes.len(),
                forwarded,
                elided,
                "kernel fusion: compiling"
            );
            let device = device.clone();
            let program = region.program.clone();
            let compiles = Arc::clone(&self.compiles);
            let id = region.id;
            let policy = self.arithmetic;
            #[cfg(test)]
            let inline = device.compiles_inline();
            let work = move || {
                #[cfg(test)]
                device.pass_compile_gate();
                // Every scheme planning this region polls until an outcome lands, so even a
                // panic must land one.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    program
                        .compile(&device, id, policy)
                        .map(Arc::new)
                        .map_err(|e| format!("{e:#}"))
                }))
                .unwrap_or_else(|_| Err("fused compile panicked".to_string()));
                compiles.land(id, outcome);
            };
            #[cfg(test)]
            if inline {
                work();
                continue;
            }
            let spawned = std::thread::Builder::new().name("goldy-fuse".into()).spawn(work);
            match spawned {
                Ok(worker) => self.workers.push(worker),
                Err(err) => self.compiles.land(id, Err(format!("spawn fusion worker: {err}"))),
            }
        }
    }

    /// The promoted semantic regions' models, with parcels located among `buffers`.
    pub(crate) fn semantic_models(&self, ir: &GraphIR, buffers: &[BufferHandle]) -> Vec<SemanticRegionModel> {
        let promoted = self.regions.iter().filter(|r| r.status == FusionRegionStatus::Promoted);
        promoted
            .filter_map(|r| {
                let Program::Semantic(program) = &r.program else {
                    return None;
                };
                let parcels = program
                    .parcels
                    .iter()
                    .map(|p| match p.resource {
                        SiteResource::Buffer(b) => buffers.iter().position(|&x| x == b),
                        SiteResource::Temporary(_) => None,
                    })
                    .collect();
                let scalars = program
                    .scalars
                    .iter()
                    .map(|&(k, scalar)| match scalar {
                        SiteScalar::Bits(bits) => Some(f32::from_bits(bits)),
                        SiteScalar::Slot(slot) => match &ir.nodes[r.nodes.start + k].kind {
                            NodeKind::Dispatch { user_slots, .. } => user_slots.get(slot).map(|&b| f32::from_bits(b)),
                            _ => None,
                        },
                    })
                    .collect::<Option<Vec<f32>>>()?;
                Some(SemanticRegionModel {
                    labels: r.nodes.clone().map(|i| ir.nodes[i].label.clone()).collect(),
                    region: program.graph.region().clone(),
                    parcels,
                    scalars,
                })
            })
            .collect()
    }

    pub(crate) fn report(&self, ir: &GraphIR, node_id: impl Fn(usize) -> NodeId) -> FusionReport {
        let nodes = |r: &Range<usize>| r.clone().map(&node_id).collect();
        let labels = |r: &Range<usize>| r.clone().map(|i| ir.nodes[i].label.clone()).collect();
        FusionReport {
            regions: self
                .regions
                .iter()
                .map(|r| {
                    let (forwarded, elided) = r.program.locality();
                    FusionRegion {
                        nodes: nodes(&r.nodes),
                        labels: labels(&r.nodes),
                        kernel: r.id,
                        tier: r.program.tier(),
                        forwarded,
                        elided,
                        structure: r.program.structure(),
                        schedule: r.program.schedule(),
                        cost: r.cost,
                        status: r.status.clone(),
                    }
                })
                .collect(),
            rejected: self
                .rejected
                .iter()
                .map(|r| RejectedFusion {
                    nodes: nodes(&r.nodes),
                    labels: labels(&r.nodes),
                    reason: r.reason.clone(),
                })
                .collect(),
        }
    }
}

/// The recorded parcel fused parameter `j` of the region starting at recorded node `start` binds.
fn param_resource(
    definition: &FusedDefinition,
    start: usize,
    sites: &HashMap<u32, KernelSite>,
    j: usize,
) -> Option<ResourceId> {
    definition.stages.iter().enumerate().find_map(|(k, s)| {
        let i = s.args.iter().position(|&a| a == j)?;
        match sites.get(&((start + k) as u32))?.args.get(i)? {
            SiteArg::Resource { resource, .. } => *resource,
            SiteArg::Scalar { .. } => None,
        }
    })
}

/// Elide every forwarded temporary that no recorded node outside `nodes` binds.
fn elide_local_temporaries(
    definition: FusedDefinition,
    nodes: Range<usize>,
    sites: &HashMap<u32, KernelSite>,
    temporaries: &[TemporaryUse],
) -> FusedDefinition {
    let local: Vec<usize> = definition
        .forwarded
        .iter()
        .copied()
        .filter(|&j| match param_resource(&definition, nodes.start, sites, j) {
            Some(ResourceId::TransientBuffer(TransientId(t))) => temporaries
                .iter()
                .filter(|u| u.temporary == t)
                .all(|u| nodes.contains(&(u.node as usize))),
            _ => false,
        })
        .collect();
    if local.is_empty() {
        definition
    } else {
        definition.elide(&local)
    }
}

/// An executed fused dispatch before it has a position in the plan.
struct DraftNode {
    node: TaskNode,
    /// Per constituent: the fused user slot each of its user slots binds, if any.
    scalar_slots: Vec<Vec<Option<usize>>>,
    /// Temporaries `node` binds; assembly fills in the node index.
    temporaries: Vec<TemporaryUse>,
}

/// The executed node of the composed region over `nodes`.
fn fused_node(
    ir: &GraphIR,
    sites: &HashMap<u32, KernelSite>,
    nodes: Range<usize>,
    definition: &FusedDefinition,
    kernel: &PreparedKernel,
    arithmetic: ArithmeticPolicy,
) -> Result<DraftNode, String> {
    let pipeline = kernel.pipeline_for(arithmetic)?;
    let mut constituents = Vec::with_capacity(nodes.len());
    for i in nodes.clone() {
        let site = sites.get(&(i as u32)).ok_or("constituent lost its kernel site")?;
        let NodeKind::Dispatch {
            resource_slots,
            user_slots,
            dispatch,
            ..
        } = &ir.nodes[i].kind
        else {
            return Err("constituent is not a dispatch".into());
        };
        constituents.push((site, resource_slots, user_slots, dispatch));
    }

    let mut bindings = Vec::new();
    let mut resource_slots = Vec::new();
    let mut user_slots = Vec::new();
    let mut temporaries = Vec::new();
    let mut scalar_slots: Vec<Vec<Option<usize>>> = constituents.iter().map(|c| vec![None; c.2.len()]).collect();
    for (j, param) in definition.params.iter().enumerate() {
        if definition.elided.contains(&j) {
            continue;
        }
        let mut uses = definition.stages.iter().enumerate().flat_map(|(k, s)| {
            s.args
                .iter()
                .enumerate()
                .filter(move |&(_, &a)| a == j)
                .map(move |(i, _)| (k, i))
        });
        if param.category.is_resource() {
            // A slot is an SRV or a UAV of its parcel; bind the view the fused signature asks for.
            let want = pipeline.slot_access.get(resource_slots.len()).copied().flatten();
            let chosen = uses.find_map(|(k, i)| match constituents[k].0.args[i] {
                SiteArg::Resource {
                    resource: Some(resource),
                    slot,
                    descriptor,
                } if want.is_none_or(|w| is_uav(w) == is_uav(descriptor)) => Some((k, resource, slot, descriptor)),
                _ => None,
            });
            let (k, resource, slot, descriptor) =
                chosen.ok_or_else(|| format!("no recorded view of `{}` matches the fused signature", param.name))?;
            if let ResourceId::TransientBuffer(TransientId(temporary)) = resource {
                temporaries.push(TemporaryUse {
                    node: u32::MAX,
                    binding: bindings.len() as u32,
                    slot: resource_slots.len() as u32,
                    descriptor: want.unwrap_or(descriptor),
                    temporary,
                    byte_range: None,
                });
                resource_slots.push(TEMPORARY_SLOT_PLACEHOLDER);
            } else {
                resource_slots.push(constituents[k].1[slot]);
            }
            let access = param
                .access
                .ok_or_else(|| format!("resource `{}` declares no access", param.name))?;
            bindings.push(ResourceBinding {
                resource,
                access: access_kind_to_node(access),
            });
        } else {
            let (k, i) = uses
                .next()
                .ok_or_else(|| format!("scalar `{}` is bound by no formal", param.name))?;
            let SiteArg::Scalar { slot } = constituents[k].0.args[i] else {
                return Err(format!("scalar `{}` binds a resource argument", param.name));
            };
            scalar_slots[k][slot] = Some(user_slots.len());
            user_slots.push(constituents[k].2[slot]);
        }
    }

    let first = &ir.nodes[nodes.start];
    let node = TaskNode {
        label: joined_label(ir, nodes).into(),
        group: first.group,
        bindings,
        kind: NodeKind::Dispatch {
            pipeline: pipeline.handle,
            resource_slots,
            user_slots,
            launch_words: Vec::new(),
            dispatch: constituents[0].3.clone(),
        },
    };
    Ok(DraftNode {
        node,
        scalar_slots,
        temporaries,
    })
}

fn joined_label(ir: &GraphIR, nodes: Range<usize>) -> String {
    nodes.map(|i| ir.nodes[i].label.as_str()).collect::<Vec<_>>().join("+")
}

/// The executed node of the semantic region over `nodes`.
///
/// It keeps every binding of the constituents on a parcel the program names, so
/// dependences and parcel stamps stay what the constituents declared; record-constant
/// operands the synthesized kernel does not read are dropped, as are buffers private
/// to a description that the kernel neither reads nor stores.
fn semantic_node(
    ir: &GraphIR,
    described: &HashMap<u32, Description>,
    nodes: Range<usize>,
    program: &SemanticProgram,
    kernel: &PreparedKernel,
    arithmetic: ArithmeticPolicy,
) -> Result<DraftNode, String> {
    let pipeline = kernel.pipeline_for(arithmetic)?;
    let untouched = |resource: SiteResource| {
        let demoted = nodes
            .clone()
            .filter_map(|i| described.get(&(i as u32)))
            .flat_map(|d| &d.sites)
            .any(|s| s.private.contains(&resource))
            || matches!(resource, SiteResource::Temporary(t) if program.elided_temporaries.contains(&t));
        demoted
            && !program
                .lowered
                .parcels
                .iter()
                .any(|&(p, _)| program.parcels[p.0 as usize].resource == resource)
    };
    let mut bindings: Vec<ResourceBinding> = Vec::new();
    for i in nodes.clone() {
        let describing = described.get(&(i as u32)).map_or(&[][..], |d| d.bindings.as_slice());
        for binding in ir.nodes[i].bindings.iter().chain(describing) {
            let parent = match binding.resource {
                ResourceId::Buffer(buffer) | ResourceId::BufferRange { parent: buffer, .. } => {
                    SiteResource::Buffer(buffer)
                }
                ResourceId::TransientBuffer(TransientId(temp)) => SiteResource::Temporary(temp),
                _ => continue,
            };
            if !program.parcels.iter().any(|p| p.resource == parent) || untouched(parent) {
                continue;
            }
            match bindings.iter_mut().find(|b| b.resource == binding.resource) {
                Some(b) if b.access != binding.access => b.access = NodeAccess::ReadWrite,
                Some(_) => {}
                None => bindings.push(binding.clone()),
            }
        }
    }

    let mut resource_slots = Vec::with_capacity(program.lowered.parcels.len());
    let mut temporaries = Vec::new();
    for (at, &(parcel, written)) in program.lowered.parcels.iter().enumerate() {
        let site = program.parcels[parcel.0 as usize];
        let uav = pipeline.slot_access.get(at).copied().flatten().map_or(written, is_uav);
        match site.resource {
            SiteResource::Buffer(_) => {
                let slot = if uav { site.uav } else { site.srv };
                resource_slots.push(slot.ok_or_else(|| {
                    let view = if uav { "writable" } else { "read-only" };
                    format!("a parcel of the synthesized kernel has no {view} view")
                })?);
            }
            SiteResource::Temporary(temporary) => {
                let target = ResourceId::TransientBuffer(TransientId(temporary));
                let access = if uav { NodeAccess::ReadWrite } else { NodeAccess::Read };
                let binding = match bindings.iter().position(|b| b.resource == target) {
                    Some(idx) => {
                        if uav && bindings[idx].access == NodeAccess::Read {
                            bindings[idx].access = NodeAccess::ReadWrite;
                        }
                        idx as u32
                    }
                    None => {
                        let idx = bindings.len() as u32;
                        bindings.push(ResourceBinding {
                            resource: target,
                            access,
                        });
                        idx
                    }
                };
                let descriptor = pipeline.slot_access.get(at).copied().flatten().unwrap_or(if uav {
                    ResourceAccess::ReadWrite
                } else {
                    ResourceAccess::Read
                });
                temporaries.push(TemporaryUse {
                    node: u32::MAX,
                    binding,
                    slot: resource_slots.len() as u32,
                    descriptor,
                    temporary,
                    byte_range: None,
                });
                resource_slots.push(TEMPORARY_SLOT_PLACEHOLDER);
            }
        }
    }

    let mut scalar_slots: Vec<Vec<Option<usize>>> = nodes
        .clone()
        .map(|i| match &ir.nodes[i].kind {
            NodeKind::Dispatch { user_slots, .. } => vec![None; user_slots.len()],
            _ => Vec::new(),
        })
        .collect();
    let mut user_slots = Vec::with_capacity(program.lowered.scalars.len());
    for s in &program.lowered.scalars {
        let (k, slot) = match program.scalars[s.index()] {
            (_, SiteScalar::Bits(bits)) => {
                user_slots.push(bits);
                continue;
            }
            (k, SiteScalar::Slot(slot)) => (k, slot),
        };
        let NodeKind::Dispatch {
            user_slots: recorded, ..
        } = &ir.nodes[nodes.start + k].kind
        else {
            return Err("a scalar of the synthesized kernel binds no dispatch".into());
        };
        let value = *recorded
            .get(slot)
            .ok_or("a scalar of the synthesized kernel binds a missing slot")?;
        scalar_slots[k][slot] = Some(user_slots.len());
        user_slots.push(value);
    }

    let [x, y, z] = program.lowered.groups;
    let node = TaskNode {
        label: joined_label(ir, nodes.clone()).into(),
        group: ir.nodes[nodes.start].group,
        bindings,
        kind: NodeKind::Dispatch {
            pipeline: pipeline.handle,
            resource_slots,
            user_slots,
            launch_words: Vec::new(),
            dispatch: DispatchDim::Direct { x, y, z },
        },
    };
    Ok(DraftNode {
        node,
        scalar_slots,
        temporaries,
    })
}

fn is_uav(access: ResourceAccess) -> bool {
    access != ResourceAccess::Read
}

/// A promoted region: its recorded run, executed node and pipeline.
struct Built {
    nodes: Range<usize>,
    node: DraftNode,
    kernel: Arc<PreparedKernel>,
}

/// The execution plan running each of `fused` in place of its recorded run.
///
/// `temporaries` lists the recorded IR's temporary bindings.
fn assemble(ir: &GraphIR, mut fused: Vec<Built>, temporaries: &[TemporaryUse]) -> Plan {
    fused.sort_by_key(|f| f.nodes.start);
    let n = ir.nodes.len();
    let mut plan = Plan {
        ir: GraphIR::default(),
        exec_of: vec![0; n],
        recorded_of: Vec::with_capacity(n),
        fused: Vec::with_capacity(fused.len()),
        temporary_uses: Vec::new(),
    };
    // Executed nodes created before each recorded node (and before the end).
    let mut before = vec![0usize; n + 1];
    let mut fused = fused.into_iter().peekable();
    let mut r = 0;
    while r < n {
        let exec = plan.ir.nodes.len();
        if fused.peek().is_some_and(|f| f.nodes.start == r) {
            let Built { nodes, node, kernel } = fused.next().expect("peeked");
            for c in nodes.clone() {
                plan.exec_of[c] = exec as u32;
                before[c] = if c == r { exec } else { exec + 1 };
            }
            plan.ir.nodes.push(node.node);
            plan.recorded_of.push(None);
            plan.temporary_uses.extend(
                node.temporaries
                    .into_iter()
                    .map(|u| TemporaryUse { node: exec as u32, ..u }),
            );
            r = nodes.end;
            plan.fused.push(FusedNode {
                exec: exec as u32,
                nodes,
                scalar_slots: node.scalar_slots,
                kernel,
            });
        } else {
            plan.exec_of[r] = exec as u32;
            before[r] = exec;
            plan.ir.nodes.push(ir.nodes[r].clone());
            plan.recorded_of.push(Some(r as u32));
            r += 1;
        }
    }
    let unfused = temporaries
        .iter()
        .filter(|u| plan.recorded_of[plan.exec_of[u.node as usize] as usize].is_some());
    plan.temporary_uses.extend(unfused.map(|u| TemporaryUse {
        node: plan.exec_of[u.node as usize],
        ..*u
    }));
    before[n] = plan.ir.nodes.len();
    plan.ir.groups = ir
        .groups
        .iter()
        .map(|g| GroupInfo {
            node_range: before[g.node_range.start]..before[g.node_range.end],
            ..g.clone()
        })
        .collect();
    plan.ir.extra_edges = ir
        .extra_edges
        .iter()
        .map(|&(i, j)| (plan.exec_of[i] as usize, plan.exec_of[j] as usize))
        .filter(|(i, j)| i != j)
        .collect();
    plan.ir.extra_group_edges = ir.extra_group_edges.clone();
    plan
}

#[cfg(test)]
mod policy_tests {
    use super::select_automatic_fusion;

    #[test]
    fn automatic_fusion_follows_the_device_and_the_environment() {
        // chosen, cpu-emulated, GOLDY_FUSION=1, test opt-in, expected.
        let cases = [
            (None, false, false, false, false),
            (None, true, false, false, false),
            (None, false, true, false, true),
            (None, true, true, false, true),
            (Some(true), false, false, false, true),
            (Some(true), false, true, false, true),
            (Some(true), true, false, false, false),
            (Some(true), true, true, false, true),
            (Some(true), true, false, true, true),
            (Some(false), false, true, false, false),
            (Some(false), true, true, true, false),
            (None, false, false, true, false),
            (None, true, false, true, false),
            (Some(true), false, false, true, true),
        ];
        for (chosen, cpu, env_on, opt_in, expect) in cases {
            assert_eq!(
                select_automatic_fusion(chosen, cpu, env_on, opt_in),
                expect,
                "chosen={chosen:?} cpu={cpu} env_on={env_on} opt_in={opt_in}"
            );
        }
    }
}
