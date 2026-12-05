//! Retained scheme — goldy's primary submission unit.
//!
//! A [`Scheme`] is a set of dispatches and precedences, first-class, retained across
//! submissions. Schemes persist across frames. Structural mutation (new nodes, bindings)
//! drops retained command lists. Params-only mutation (pipeline, user slots, dispatch
//! dims) keeps other partitions' retained lists and re-records only partitions whose
//! baked payload changed. A clean scheme resubmits with zero recording cost.
//!
//! **Construction**: `Scheme::new(&ctx)` — bound to one context for its lifetime.
//! **Submission**: `scheme.submit()` — submits, and submits again, using the retained path
//! when clean.

use crate::backend::BufferHandle;
#[cfg(feature = "graphics")]
use crate::backend::RenderCommand;
use crate::buffer::{Allocation, BufferSource};
use crate::context::Context;
use crate::cpu_dispatch::{CpuBindingExec, CpuDispatchExec, CpuMain};
use crate::error::GoldyError;
use crate::exchange::{DepositBinding, DepositClaim, DepositTarget, HostSink, HostSinkInner};
use crate::parcel::Parcel;
#[cfg(feature = "graphics")]
use crate::render_target::RenderTarget;
use crate::retained_pool::StampedParcel;
#[cfg(feature = "graphics")]
use crate::swapchain_pool::{AcquiredPresent, PresentLease, SwapchainPool};
use crate::task_graph::cross_submit::{NetAccess, ResourceKey, ResourceKeyMap};
#[cfg(feature = "graphics")]
use crate::task_graph::DeferredPresentAcquire;
use crate::task_graph::IrSubmitState;
#[cfg(feature = "graphics")]
use crate::task_graph::ResolvedPresentSlot;
use crate::task_graph::ResourceId;
#[cfg(feature = "graphics")]
use crate::task_graph::ShaderResourceSlot;
#[cfg(feature = "graphics")]
use crate::task_graph::PRESENT_LEASE_SLOT_PLACEHOLDER;
use crate::task_graph::{DispatchDim, GraphIR, GroupInfo, NodeAccess, NodeKind, ResourceBinding, TaskNode};
use crate::temporary::{Temporary, TemporaryDecl, TemporaryStorage, TemporaryUse, TEMPORARY_SLOT_PLACEHOLDER};
use crate::timeline::TimelineValue;
#[cfg(feature = "graphics")]
use crate::timeline::{PromiseResolver, TimelinePromise};
use crate::types::{
    BufferFlags, DispatchShape, ResourceAccess, ResourceHandle, TextureFlags, TextureFormat, TextureKind,
};
#[cfg(feature = "graphics")]
use crate::types::{DepthFormat, IndexFormat};
use std::collections::HashMap;
use std::collections::HashSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static NEXT_SCHEME_ID: AtomicU64 = AtomicU64::new(1);

/// Cloneable GPU submission identity and timeline (no exchange claims).
#[derive(Debug, Clone)]
pub(crate) struct SubmissionHandle {
    core: Arc<SubmissionCore>,
}

#[derive(Debug)]
struct SubmissionCore {
    scheme_id: u64,
    timeline: TimelineValue,
}

impl SubmissionHandle {
    /// Timeline value for this submission (crate-internal clearing clock).
    pub fn timeline_value(&self) -> TimelineValue {
        self.core.timeline
    }

    /// Block until this submission's GPU work has completed.
    pub fn wait(&self, ctx: &Context) -> Result<(), GoldyError> {
        ctx.wait_until(self.core.timeline)?;
        Ok(())
    }

    pub(crate) fn scheme_id(&self) -> u64 {
        self.core.scheme_id
    }
}

impl From<SubmissionHandle> for TimelineValue {
    fn from(handle: SubmissionHandle) -> Self {
        handle.timeline_value()
    }
}

/// Dense index of an exchange claim slot on a [`Submission`].
#[cfg(feature = "graphics")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ClaimKey {
    Present { present_idx: u32 },
}

pub use crate::task_graph::GroupId;

/// Stable erased present relationship recorded in one [`Scheme`].
///
/// Reusable across submissions. Extract each submission's product with [`Self::claim`].
#[cfg(feature = "graphics")]
#[derive(Clone)]
pub struct Transaction {
    pub(crate) scheme_id: u64,
    pub(crate) key: ClaimKey,
    /// Scheme-unique present binding ([`ResourceId::PresentLease`]).
    pub(crate) binding_id: u32,
    /// Live exchange backing generation (shared with the owning pool).
    pub(crate) generation: Arc<std::sync::atomic::AtomicU64>,
}

#[cfg(feature = "graphics")]
impl fmt::Debug for Transaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transaction")
            .field("scheme_id", &self.scheme_id)
            .field("key", &self.key)
            .field("binding_id", &self.binding_id)
            .field(
                "generation",
                &self.generation.load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish()
    }
}

/// Unique receipt returned by [`Scheme::submit`].
///
/// Owns untaken present claims. Dropping this receipt discards every present
/// claim that has not been taken.
///
/// Surface present sugar: `(&mut submission >> &transaction).take()?`.
/// Host reads: `(&mut submission >> &parcel).take::<T>()?`. The mutable
/// borrow is required by operator semantics.
///
/// GPU completion is observed via [`Self::is_settled`] / [`Self::wait_until_settled`]
/// — not via raw timeline values.
pub struct Submission {
    handle: SubmissionHandle,
    /// Context that submitted this work (for settlement waits).
    ctx: Context,
    /// Present claim slots (parallel to [`Self::claim_bindings`] / generations).
    #[cfg(feature = "graphics")]
    present_claims: Vec<Mutex<Option<Box<dyn crate::exchange::ClaimImpl>>>>,
    /// Scheme-unique present binding id for each present claim slot.
    #[cfg(feature = "graphics")]
    claim_bindings: Vec<u32>,
    /// Pool generation snapshotted when each present claim's drawable was acquired.
    #[cfg(feature = "graphics")]
    claim_generations: Vec<u64>,
}

impl Drop for Submission {
    fn drop(&mut self) {
        #[cfg(feature = "graphics")]
        {
            for claim_mutex in &self.present_claims {
                if let Ok(mut slot) = claim_mutex.lock() {
                    if let Some(claim) = slot.take() {
                        claim.discard_best_effort();
                    }
                }
            }
        }
    }
}

impl fmt::Debug for Submission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("Submission");
        debug
            .field("scheme_id", &self.handle.scheme_id())
            .field("settled", &self.is_settled());
        #[cfg(feature = "graphics")]
        debug.field("present_claims", &self.present_claims.len());
        debug.finish()
    }
}

impl Submission {
    /// Cloneable timeline / scheme identity (does not share claim ownership).
    #[cfg(test)]
    pub(crate) fn handle(&self) -> SubmissionHandle {
        self.handle.clone()
    }

    /// Crate-internal clearing epoch for this submission.
    pub(crate) fn timeline_value(&self) -> TimelineValue {
        self.handle.timeline_value()
    }

    pub(crate) fn scheme_id(&self) -> u64 {
        self.handle.scheme_id()
    }

    pub(crate) fn context(&self) -> &Context {
        &self.ctx
    }

    /// True when this submission's GPU work has retired.
    pub fn is_settled(&self) -> bool {
        self.ctx.gpu_progress() >= self.handle.timeline_value()
    }

    /// Block until this submission's GPU work has completed.
    pub fn wait_until_settled(&self) -> Result<(), GoldyError> {
        self.handle.wait(&self.ctx)
    }

    /// Like [`Self::wait_until_settled`] but returns `Ok(false)` on timeout.
    pub fn wait_until_settled_timeout(&self, timeout_ms: u32) -> Result<bool, GoldyError> {
        match self.ctx.wait_until_timeout(self.handle.timeline_value(), timeout_ms) {
            Ok(()) => Ok(true),
            Err(GoldyError::SubmitTimeout) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Block until this submission's GPU work has completed (caller-supplied context).
    #[cfg(test)]
    pub(crate) fn wait(&self, ctx: &Context) -> Result<(), GoldyError> {
        self.handle.wait(ctx)
    }

    #[cfg(feature = "graphics")]
    pub(crate) fn take_present_claim(
        &mut self,
        scheme_id: u64,
        key: ClaimKey,
        binding_id: u32,
        generation: u64,
    ) -> Result<crate::exchange::Claim, GoldyError> {
        if self.handle.scheme_id() != scheme_id {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "Transaction belongs to a different scheme than this submission"
            )));
        }
        let ClaimKey::Present { present_idx } = key;
        let idx = present_idx as usize;
        let expected_binding = self.claim_bindings.get(idx).copied().ok_or_else(|| {
            GoldyError::Backend(anyhow::anyhow!(
                "claim index {} out of range for submission ({} claims)",
                idx,
                self.present_claims.len()
            ))
        })?;
        if expected_binding != binding_id {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "transaction binding {} does not match claim slot binding {}",
                binding_id,
                expected_binding
            )));
        }
        let expected_generation = self.claim_generations.get(idx).copied().ok_or_else(|| {
            GoldyError::Backend(anyhow::anyhow!(
                "claim generation index {} out of range for submission",
                idx
            ))
        })?;
        if expected_generation != generation {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "transaction generation {generation} is stale for claim published at generation {expected_generation}"
            )));
        }
        let claim_mutex = self.present_claims.get(idx).ok_or_else(|| {
            GoldyError::Backend(anyhow::anyhow!(
                "claim index {} out of range for submission ({} claims)",
                idx,
                self.present_claims.len()
            ))
        })?;
        let mut slot = claim_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let implementation = slot
            .take()
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("claim already consumed for this submission")))?;
        Ok(crate::exchange::Claim::from_impl(implementation))
    }

    /// Submit timeline stamped on the acquired present frame, if still held.
    #[cfg(all(test, feature = "graphics"))]
    pub(crate) fn present_frame_submit_timeline(&self, idx: usize) -> Option<TimelineValue> {
        let claim_mutex = self.present_claims.get(idx)?;
        let slot = claim_mutex.lock().unwrap_or_else(|e| e.into_inner());
        slot.as_ref()?.debug_submit_timeline()
    }
}

impl From<&Submission> for TimelineValue {
    fn from(submission: &Submission) -> Self {
        submission.timeline_value()
    }
}

#[cfg(feature = "graphics")]
struct PresentBinding {
    pool: Arc<crate::swapchain_pool::SwapchainPoolInner>,
    pool_lease_id: u32,
}

#[cfg(feature = "graphics")]
struct PresentTransactionInfo {
    /// Scheme-unique binding id used in IR as [`ResourceId::PresentLease`].
    binding_id: u32,
    pool: Arc<crate::swapchain_pool::SwapchainPoolInner>,
    /// Pool-local lease id for eager-acquire provenance checks.
    pool_lease_id: u32,
}

/// Validate registered present exchanges against real drawable IR accesses.
#[cfg(feature = "graphics")]
fn validate_present_exchange_bindings(
    ir: &GraphIR,
    present_transactions: &[PresentTransactionInfo],
) -> Result<(), GoldyError> {
    use std::collections::{HashMap, HashSet};

    let registered: HashSet<u32> = present_transactions.iter().map(|t| t.binding_id).collect();

    let mut first_access: HashMap<u32, NodeAccess> = HashMap::new();
    let mut has_write: HashSet<u32> = HashSet::new();
    let mut accessed: HashSet<u32> = HashSet::new();

    for node in &ir.nodes {
        for b in &node.bindings {
            let ResourceId::PresentLease(id) = b.resource else {
                continue;
            };
            accessed.insert(id);
            if b.access.writes() {
                has_write.insert(id);
            }
            first_access.entry(id).or_insert(b.access);
        }
    }

    for tx in present_transactions {
        if !accessed.contains(&tx.binding_id) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "present exchange binding {} registered but scheme never accesses its PresentLease",
                tx.binding_id
            )));
        }
        if !has_write.contains(&tx.binding_id) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "present exchange binding {} has no Write/Overwrite/ReadWrite access to its PresentLease",
                tx.binding_id
            )));
        }
        match first_access.get(&tx.binding_id) {
            Some(NodeAccess::Write | NodeAccess::Overwrite) => {}
            Some(other) => {
                return Err(GoldyError::Backend(anyhow::anyhow!(
                    "present exchange binding {}: first PresentLease access must be Write or Overwrite, got {:?}",
                    tx.binding_id,
                    other
                )));
            }
            None => unreachable!("accessed set implies first_access entry"),
        }
    }

    for id in accessed {
        if !registered.contains(&id) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "PresentLease binding {} accessed in IR but no exchange transaction registered",
                id
            )));
        }
    }

    Ok(())
}

/// Parcel stamps read by a present easement for `binding_id` (copy-to-present sources).
#[cfg(feature = "graphics")]
fn present_easement_source_stamps(
    ir: &GraphIR,
    binding_id: u32,
    resource_stamps: &ResourceKeyMap<Arc<crate::parcel::ParcelStamp>>,
) -> Vec<Arc<crate::parcel::ParcelStamp>> {
    let dst = ResourceId::PresentLease(binding_id);
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for node in &ir.nodes {
        let key = match &node.kind {
            NodeKind::CopyTexture { src, dst: d, .. } if *d == dst => Some(ResourceKey::Texture(*src)),
            NodeKind::CopyRenderTarget { src, dst: d, .. } if *d == dst => Some(ResourceKey::RenderTarget(*src)),
            _ => None,
        };
        let Some(key) = key else {
            continue;
        };
        if let Some(stamp) = resource_stamps.get(&key) {
            let ptr = Arc::as_ptr(stamp);
            if seen.insert(ptr) {
                out.push(Arc::clone(stamp));
            }
        } else {
            tracing::warn!(
                target: "goldy::scheme",
                binding_id,
                ?key,
                "present easement: copy source has no registered stamp; WAR hazard not tracked"
            );
        }
    }
    out
}

#[cfg(feature = "graphics")]
fn claim_present_easement_promises(
    ir: &GraphIR,
    present_transactions: &[PresentTransactionInfo],
    resource_stamps: &ResourceKeyMap<Arc<crate::parcel::ParcelStamp>>,
) -> Vec<Mutex<Option<PromiseResolver>>> {
    let mut resolvers = Vec::with_capacity(present_transactions.len());
    for tx in present_transactions {
        let (promise, resolver) = TimelinePromise::new();
        for stamp in present_easement_source_stamps(ir, tx.binding_id, resource_stamps) {
            stamp.push_pending(promise.clone());
        }
        resolvers.push(Mutex::new(Some(resolver)));
    }
    resolvers
}

/// Stable identity of one recorded scheme node, returned when the node is finalized.
///
/// Nodes are only ever appended to a scheme, so an id stays valid — and keeps pointing at
/// the same dispatch site — for the life of the scheme it came from. That makes it usable
/// as a key for per-site history across frames (see
/// [Shader Specialization Prediction](https://koubaa.github.io/goldy/design/shader-specialization.html)),
/// not just as an argument to [`Scheme::set_node_pipeline`] and its siblings.
///
/// Ids carry the originating scheme's identity, so passing one to a different scheme is
/// rejected instead of silently addressing an unrelated node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId {
    scheme_id: u64,
    index: u32,
}

impl NodeId {
    /// Position of this node in its scheme's recording order.
    pub fn index(&self) -> usize {
        self.index as usize
    }
}

/// Marker type for texture leases acquired via [`Context::lease_texture`].
pub struct LeaseTexture;

/// Marker type for buffer leases acquired via [`Context::lease_buffer`].
pub struct LeaseBuffer;

/// Marker type for render-target leases acquired via [`Context::lease_render_target`].
#[cfg(feature = "graphics")]
pub struct LeaseRenderTarget;

/// Pool-owned backing for a [`Lease`]: a transient parcel or an offscreen render target.
enum LeaseBacking {
    Parcel(Parcel),
    #[cfg(feature = "graphics")]
    RenderTarget(RenderTarget),
}

/// Self-describing lease inner: owns the backing and a handle back to its context/pool.
///
/// Return-to-pool happens here when both the user's [`Lease`] and every interned scheme
/// clone are gone. Before the parcel is parked, drop waits until every last-referenced
/// epoch has retired so backing is not recycled (or destroyed at process exit) while
/// GPU/CPU work still holds it.
pub(crate) struct LeaseInner {
    ctx: Context,
    backing: Option<LeaseBacking>,
}

impl LeaseInner {
    fn parcel(&self) -> &Parcel {
        match self.backing.as_ref().expect("lease backing taken") {
            LeaseBacking::Parcel(parcel) => parcel,
            #[cfg(feature = "graphics")]
            LeaseBacking::RenderTarget(_) => panic!("render-target lease has no parcel"),
        }
    }

    #[cfg(feature = "graphics")]
    fn rt(&self) -> &RenderTarget {
        match self.backing.as_ref().expect("lease backing taken") {
            LeaseBacking::RenderTarget(rt) => rt,
            LeaseBacking::Parcel(_) => panic!("parcel lease is not a render target"),
        }
    }
}

impl Drop for LeaseInner {
    fn drop(&mut self) {
        let Some(backing) = self.backing.take() else {
            return;
        };
        match backing {
            LeaseBacking::Parcel(mut parcel) => {
                // `Scheme::drop` already waits the scheme high-water, but the last Arc is
                // often the caller's `Lease` after the scheme is gone. Skipping this wait
                // (the a90cff78 hole) returned backing to the transient pool while work
                // was still in flight. Use `Parcel::wait_until_settled` (Ready is a
                // no-op) rather than `Context::wait_until`, whose `finish_timeline_wait`
                // deadlocks multi-window teardown when the epoch is already retired.
                let _ = parcel.wait_until_settled();
                let ready_after = parcel.last_referenced();
                parcel.release_bookkeeping();
                if parcel.texture_descriptor().is_some() {
                    let home_device = parcel.home_device().clone();
                    let texture = crate::Texture::from_returned_parcel(parcel, home_device);
                    self.ctx.with_transient_pool(|pool| {
                        pool.adopt(StampedParcel {
                            hold: crate::retained_pool::RetainedHold::Texture(texture),
                            ready_after,
                        });
                    });
                } else {
                    self.ctx
                        .with_transient_pool(|pool| pool.return_buffer_parcel(parcel, ready_after));
                }
            }
            #[cfg(feature = "graphics")]
            LeaseBacking::RenderTarget(_) => {
                // Render targets are not pooled yet; dropping the backing frees the GPU object.
            }
        }
    }
}

/// One-submission tenancy of pool property, minted by the lessor ([`Context`]).
///
/// The lease is self-describing: it carries its backing (as [`PresentLease`] carries
/// its pool) and may be bound by any scheme on the same context. Schemes intern a
/// clone of the inner [`Arc`] on first use so the backing outlives every IR node
/// that references its handle. Pool return happens when the last clone is dropped:
/// drop waits for the parcel to settle, then parks the backing for epoch-gated reuse.
pub struct Lease<T> {
    pub(crate) inner: Arc<LeaseInner>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for Lease<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            _marker: PhantomData,
        }
    }
}

impl Lease<LeaseTexture> {
    pub(crate) fn mint_texture(
        ctx: &Context,
        width: u32,
        height: u32,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> Result<Self, GoldyError> {
        let texture = ctx
            .with_transient_pool(|pool| pool.acquire_texture(ctx, width, height, format, access, flags))
            .map_err(|e| ctx.classify(e))?;
        Ok(Self {
            inner: Arc::new(LeaseInner {
                ctx: ctx.clone(),
                backing: Some(LeaseBacking::Parcel(texture.into_lease_parcel())),
            }),
            _marker: PhantomData,
        })
    }

    /// Typed resource descriptor handle for this texture lease (advanced binding).
    pub fn handle(&self, access: ResourceAccess) -> Option<ResourceHandle> {
        self.inner.parcel().handle(access)
    }

    pub(crate) fn parcel(&self) -> &Parcel {
        self.inner.parcel()
    }
}

impl Lease<LeaseBuffer> {
    pub(crate) fn mint_buffer(
        ctx: &Context,
        size: u64,
        kind: crate::types::BufferKind,
        flags: crate::types::BufferFlags,
    ) -> Result<Self, GoldyError> {
        let backing = ctx
            .with_transient_pool(|pool| pool.acquire_buffer(ctx, size, kind, flags, None))
            .map_err(|e| ctx.classify(e))?;
        Ok(Self {
            inner: Arc::new(LeaseInner {
                ctx: ctx.clone(),
                backing: Some(LeaseBacking::Parcel(backing)),
            }),
            _marker: PhantomData,
        })
    }

    /// Typed resource descriptor handle for this buffer lease (advanced binding).
    pub fn handle(&self, access: ResourceAccess) -> Option<ResourceHandle> {
        self.inner.parcel().handle(access)
    }

    pub(crate) fn parcel(&self) -> &Parcel {
        self.inner.parcel()
    }
}

#[cfg(feature = "graphics")]
impl Lease<LeaseRenderTarget> {
    pub(crate) fn mint_render_target(
        ctx: &Context,
        width: u32,
        height: u32,
        format: TextureFormat,
        depth_format: Option<DepthFormat>,
    ) -> Result<Self, GoldyError> {
        let rt = RenderTarget::new_with_depth(ctx.runtime(), width, height, format, depth_format)
            .map_err(|e| ctx.classify(e))?;
        Ok(Self {
            inner: Arc::new(LeaseInner {
                ctx: ctx.clone(),
                backing: Some(LeaseBacking::RenderTarget(rt)),
            }),
            _marker: PhantomData,
        })
    }

    pub(crate) fn rt(&self) -> &RenderTarget {
        self.inner.rt()
    }
}

/// Outcome counters for [`Scheme::submit`] (retention-recovery assertions and telemetry).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayStats {
    /// Submissions that skipped IR re-recording because the backend reused a retained graph
    /// (native CB replay on Vulkan/DX12, soft re-record on WebGPU). Absent when the `metal`
    /// feature is enabled so macOS CI can compile this struct without the field.
    #[cfg(not(feature = "metal"))]
    pub resubmit_hits: u64,
    /// Submissions that recorded (first submit, post-mutation submits, retention misses).
    pub records: u64,
    /// Re-records caused by a foreign scheme changing shared-parcel topology.
    pub topology_records: u64,
    /// Submissions that found the scheme clean: no structural, params, or topology dirtiness.
    ///
    /// Unlike `resubmit_hits`, this counts the scheme's own state rather than backend
    /// command-list retention, so it means the same thing on Metal and WebGPU (which re-encode
    /// every frame) as it does on Vulkan and DX12. That makes it the portable signal for
    /// per-site history across frames.
    pub clean_submits: u64,
    /// Specialized-variant compiles the predictor started (one per warm; cache hits do not count).
    pub specialization_warms: u64,
    /// Dispatch sites switched from the caller's pipeline to a variant with stable scalar
    /// params baked in (each is a params-only re-record of that partition).
    pub specialization_promotions: u64,
    /// Promoted sites switched back to the caller's pipeline because a baked param changed
    /// (or specialization was turned off).
    pub specialization_demotions: u64,
    /// Automatic fusion plans promoted (each is one structural re-record).
    pub fusion_promotions: u64,
    /// Promoted fusion plans dropped because the recorded structure changed (or automatic
    /// fusion was turned off); the scheme ran the recorded IR on its next submit.
    pub fusion_fallbacks: u64,
    /// Fused programs that failed to compile or bind; their regions run unfused.
    pub fusion_compile_failures: u64,
    /// Retained command buffers this scheme dropped: it replaced a key, or its
    /// ledger was invalidated. Another scheme's eviction is not counted here.
    pub retained_evictions: u64,
}

/// How much of a retained scheme the next [`Scheme::submit`] must rebuild.
///
/// Ordered so [`SchemeDirty::Structure`] wins over [`SchemeDirty::Params`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SchemeDirty {
    /// Resubmit retained command lists; skip fingerprint hashing.
    Clean,
    /// Bindings unchanged. Recompute partition fingerprints and re-record only
    /// partitions whose baked payload (pipeline, user slots, dispatch dims) changed.
    Params,
    /// Nodes or bindings changed. Drop all retained CBs and rebuild the schedule.
    Structure,
}

/// Builder returned by [`Scheme::include`] for optional group-level precedence.
pub struct GroupBuilder<'a> {
    scheme: &'a mut Scheme,
    id: GroupId,
}

impl GroupBuilder<'_> {
    /// Require `prior` to complete before this included group.
    ///
    /// Record order is the total order: `prior` must have been recorded earlier.
    /// A backward precedence is a [`GoldyError::Validation`] on the next submit.
    pub fn after(self, prior: GroupId) -> Self {
        if let Err(e) = self.scheme.desc.ir.add_group_edge(prior, self.id) {
            self.scheme.record_errors.push(e.to_string());
        }
        self
    }

    /// Finish the include and return the group's identity.
    pub fn finish(self) -> GroupId {
        self.id
    }
}

/// Snapshot of dirty/replay state taken at the start of [`Scheme::submit`].
struct IrSubmitPrep {
    topo_dirty: bool,
    structurally_dirty: bool,
    params_dirty: bool,
    ir_clean: bool,
    had_replay: bool,
    deposit_resolutions: std::collections::HashMap<u32, crate::task_graph::ResolvedDeposit>,
    deposit_claims: std::collections::HashMap<u32, Option<DepositClaim>>,
}

/// Topology-derived submit inputs reused while the scheme remains structurally clean.
///
/// Dynamic ledger epochs and concrete deposit backings are intentionally absent: those
/// are resolved per submission. Keeping the static scans here makes the clean replay
/// path proportional to dynamic resources rather than the recorded node count.
#[derive(Default)]
struct IrSubmitStatic {
    net_access: ResourceKeyMap<NetAccess>,
    deposit_ids: Vec<u32>,
}

/// Recorded work: graph IR, keepalives, and topology side tables.
///
/// Distinct from [`Scheme`]'s per-Context instance state (retention, dirty flags,
/// specialization predictor). [`Scheme::include`] copies this description.
pub(crate) struct SchemeDesc {
    pub ir: GraphIR,
    interned_leases: Vec<Arc<LeaseInner>>,
    record_constants: Vec<Arc<crate::Buffer>>,
    interned_pipelines: Vec<Arc<crate::compute::ComputePipelineGpu>>,
    resource_stamps: ResourceKeyMap<Arc<crate::parcel::ParcelStamp>>,
    stamp_targets: Vec<Arc<crate::parcel::ParcelStamp>>,
    prior_built_accels: HashSet<u64>,
    cpu_dispatches: Vec<CpuDispatchExec>,
    deposits: Vec<Arc<DepositBinding>>,
    host_sinks: Vec<Arc<HostSinkInner>>,
    #[cfg(feature = "graphics")]
    present_bindings: Vec<PresentBinding>,
    #[cfg(feature = "graphics")]
    present_transactions: Vec<PresentTransactionInfo>,
    /// Generated-kernel dispatches automatic fusion may fuse, keyed by node index.
    kernel_sites: HashMap<u32, crate::fusion_plan::KernelSite>,
    /// Arithmetic pipeline variants of every generated-kernel dispatch.
    arithmetic_sites: HashMap<u32, crate::fusion_plan::ArithmeticSite>,
    /// What recorded nodes compute in index notation, keyed by node index.
    semantic_sites: HashMap<u32, crate::semantic_fusion::SemanticSite>,
    /// Authored dispatches stated as tensor operations, keyed by node index.
    descriptions: HashMap<u32, crate::semantic_fusion::Description>,
    /// Temporaries declared by [`Scheme::temporary_buffer`], indexed by id.
    temporaries: Vec<TemporaryDecl>,
    /// Every recorded binding of a temporary. Lowering patches these positions of the
    /// executed IR, so they stay valid after the logical ids are replaced.
    temporary_uses: Vec<TemporaryUse>,
}

impl SchemeDesc {
    fn new() -> Self {
        Self {
            kernel_sites: HashMap::new(),
            arithmetic_sites: HashMap::new(),
            semantic_sites: HashMap::new(),
            descriptions: HashMap::new(),
            temporaries: Vec::new(),
            temporary_uses: Vec::new(),
            ir: GraphIR::default(),
            interned_leases: Vec::new(),
            record_constants: Vec::new(),
            interned_pipelines: Vec::new(),
            resource_stamps: ResourceKeyMap::default(),
            stamp_targets: Vec::new(),
            prior_built_accels: HashSet::new(),
            cpu_dispatches: Vec::new(),
            deposits: Vec::new(),
            host_sinks: Vec::new(),
            #[cfg(feature = "graphics")]
            present_bindings: Vec::new(),
            #[cfg(feature = "graphics")]
            present_transactions: Vec::new(),
        }
    }

    fn register_parcel_stamp(&mut self, parcel: &Parcel) {
        self.register_stamp_parts(parcel.resource_id(), parcel.stamp_handle());
    }

    fn register_stamp_parts(&mut self, resource_id: ResourceId, stamp: Arc<crate::parcel::ParcelStamp>) {
        if let Some(key) = ResourceKey::from_resource_id(resource_id) {
            if let Some(old) = self.resource_stamps.insert(key, stamp) {
                self.stamp_targets
                    .retain(|s| !std::sync::Arc::ptr_eq(s, &old) && s.is_alive());
            }
        } else {
            self.stamp_targets.push(stamp);
        }
    }

    fn register_buffer_stamps(&mut self, buffer: &crate::Buffer) {
        for parcel in buffer.parcels() {
            self.register_parcel_stamp(parcel);
        }
    }

    fn register_stamp(&mut self, stamp: Arc<crate::parcel::ParcelStamp>) {
        self.stamp_targets.push(stamp);
    }

    /// Stop tracking `resource`, whose parcel the scheme no longer binds.
    fn forget_stamp(&mut self, resource: ResourceId) {
        if let Some(key) = ResourceKey::from_resource_id(resource) {
            if let Some(old) = self.resource_stamps.remove(&key) {
                self.stamp_targets.retain(|s| !Arc::ptr_eq(s, &old));
            }
        }
    }

    /// Whether a recorded node or a description binds `resource`.
    fn binds(&self, resource: ResourceId) -> bool {
        self.ir
            .nodes
            .iter()
            .flat_map(|n| &n.bindings)
            .chain(self.descriptions.values().flat_map(|d| &d.bindings))
            .any(|b| b.resource == resource)
    }

    fn all_stamps_alive(&self) -> bool {
        self.resource_stamps.values().all(|s| s.is_alive()) && self.stamp_targets.iter().all(|s| s.is_alive())
    }

    fn resource_stamps(&self) -> &ResourceKeyMap<Arc<crate::parcel::ParcelStamp>> {
        &self.resource_stamps
    }

    /// Conservative admission for [`Scheme::include`]: instance-state hybrids stay on the root.
    fn validate_for_include(&self, allow_parent_temporaries: bool) -> Result<(), GoldyError> {
        if !self.all_stamps_alive() {
            return Err(GoldyError::StaleResource);
        }
        if !self.interned_leases.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme binds a transient parcel. \
                 hint: lease-epoch semantics across two submitters are not admitted in v1"
                    .into(),
            ));
        }
        if !allow_parent_temporaries && !self.temporary_uses.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme binds a scheme-local temporary. \
                 hint: temporaries belong to the scheme that declared them; declare and bind them on the parent"
                    .into(),
            ));
        }
        if !self.deposits.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme binds a memory deposit. \
                 hint: deposits are single-use at the submitting root; record the deposit on the parent"
                    .into(),
            ));
        }
        if !self.host_sinks.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme binds a host sink. \
                 hint: host sinks publish submission-scoped occurrences and must be recorded on the submitting root"
                    .into(),
            ));
        }
        #[cfg(feature = "graphics")]
        if !self.present_transactions.is_empty() || !self.present_bindings.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme binds a present exchange. \
                 hint: present/swapchain exchanges belong to the submitting root"
                    .into(),
            ));
        }
        for node in &self.ir.nodes {
            if matches!(node.kind, NodeKind::CpuDispatch { .. }) {
                return Err(GoldyError::Validation(
                    "include: child scheme contains a CPU dispatch. \
                     hint: CPU nodes hold instance closures and cannot be snapshotted"
                        .into(),
                ));
            }
            for b in &node.bindings {
                match b.resource {
                    ResourceId::Deposit(_) => {
                        return Err(GoldyError::Validation(
                            "include: child scheme binds a memory deposit. \
                             hint: deposits are single-use at the submitting root"
                                .into(),
                        ));
                    }
                    #[cfg(feature = "graphics")]
                    ResourceId::PresentLease(_) | ResourceId::SwapchainOutput => {
                        return Err(GoldyError::Validation(
                            "include: child scheme binds a present lease or swapchain output. \
                             hint: exchanges belong to the submitting root"
                                .into(),
                        ));
                    }
                    ResourceId::TransientBuffer(_) if allow_parent_temporaries => {}
                    ResourceId::TransientBuffer(_) | ResourceId::TransientTexture(_) => {
                        return Err(GoldyError::Validation(
                            "include: child scheme binds a transient parcel. \
                             hint: lease-epoch semantics across two submitters are not admitted in v1"
                                .into(),
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }
}

/// A retained scheme: a set of dispatches held across submissions with COW dirty tracking.
///
/// Build the scheme's nodes once via [`Self::node`]; call [`Self::submit`] every frame.
/// While clean, `submit` pays neither recording nor fingerprint-hashing cost.
pub struct Scheme {
    desc: SchemeDesc,
    submit_state: IrSubmitState,
    /// Context this scheme submits on. Fixed at construction; many schemes per context,
    /// exactly one context per scheme.
    ctx: Context,
    /// COW dirty level: structural vs params-only vs clean. Cleared by a successful submit.
    dirty: SchemeDirty,
    /// Set by foreign schemes when shared-parcel interaction topology changes.
    topology_dirty: Arc<AtomicBool>,
    /// Parcels this scheme registered on at the last record (for silent edge teardown).
    prev_topology_parcels: Vec<(ResourceKey, Arc<crate::parcel::ParcelStamp>)>,
    stats: ReplayStats,
    /// Process-unique identity for cross-scheme [`Submission`] pairing.
    scheme_id: u64,
    /// Record-time diagnostics flushed on [`Self::submit`].
    record_errors: Vec<String>,
    /// Per-dispatch-site shader specialization predictor (see `specialization.rs`).
    ///
    /// Sites are keyed by node index in the executed IR ([`executed_ir`]).
    specialization: crate::specialization::SchemePredictor,
    /// Automatic fusion planner and its promoted execution plan (see `fusion_plan.rs`).
    fusion: crate::fusion_plan::FusionPlanner,
    /// [`Self::set_automatic_fusion`]; `None` follows `GOLDY_FUSION`.
    automatic_fusion: Option<bool>,
    /// Cached topology-only analysis for the submit hot path.
    submit_static: Option<IrSubmitStatic>,
    /// Counters of yielding nodes, keyed by node index.
    yield_stats: HashMap<u32, Arc<Mutex<crate::petition::YieldStats>>>,
    /// Pool buffers the executed IR's temporaries are lowered onto.
    temporary_storage: TemporaryStorage,
    /// Parameter buffers for gathered GEMVs. The node only stores the resource id.
    matmul_param_buffers: Vec<crate::Buffer>,
}

/// The IR a scheme submits: its promoted fusion plan, else what was recorded.
fn executed_ir<'a>(desc: &'a SchemeDesc, fusion: &'a crate::fusion_plan::FusionPlanner) -> &'a GraphIR {
    fusion.plan().map_or(&desc.ir, |plan| &plan.ir)
}

fn executed_ir_mut<'a>(desc: &'a mut SchemeDesc, fusion: &'a mut crate::fusion_plan::FusionPlanner) -> &'a mut GraphIR {
    match fusion.plan_mut() {
        Some(plan) => &mut plan.ir,
        None => &mut desc.ir,
    }
}

fn parcel_gpu_buffer(parcel: &Parcel) -> Result<(BufferHandle, u64), GoldyError> {
    match parcel.resource_id() {
        ResourceId::Buffer(h) => Ok((h, 0)),
        ResourceId::BufferRange { parent, offset, .. } => Ok((parent, offset)),
        _ => Err(GoldyError::Backend(anyhow::anyhow!(
            "acceleration-structure geometry requires a buffer parcel"
        ))),
    }
}

fn parcel_has_accel_input(parcel: &Parcel) -> bool {
    parcel
        .buffer_descriptor()
        .map(|(_, flags)| flags.contains(BufferFlags::ACCEL_INPUT))
        .unwrap_or(true)
}

impl Scheme {
    /// Create a scheme bound to `ctx`.
    pub(crate) fn fusion_resource_limit(&self) -> usize {
        self.fusion.resource_limit()
    }

    pub fn new(ctx: &Context) -> Self {
        Self {
            desc: SchemeDesc::new(),
            submit_state: IrSubmitState::new(),
            ctx: ctx.clone(),
            dirty: SchemeDirty::Structure,
            topology_dirty: Arc::new(AtomicBool::new(false)),
            prev_topology_parcels: Vec::new(),
            stats: ReplayStats::default(),
            specialization: crate::specialization::SchemePredictor::new(),
            fusion: crate::fusion_plan::FusionPlanner::new(
                Arc::clone(&ctx.shared_kernels().fusion_compiles),
                ctx.runtime().fusion_resource_limit(),
            ),
            automatic_fusion: None,
            submit_static: None,
            scheme_id: NEXT_SCHEME_ID.fetch_add(1, Ordering::Relaxed),
            record_errors: Vec::new(),
            yield_stats: HashMap::new(),
            temporary_storage: TemporaryStorage::default(),
            matmul_param_buffers: Vec::new(),
        }
    }

    /// Declare a scheme-local temporary buffer of `len` elements of `T`.
    ///
    /// A temporary carries dataflow between this scheme's nodes within one submission
    /// and is never observable outside it: its contents are undefined when a submission
    /// starts, temporaries whose lifetimes do not overlap may share storage, and a fused
    /// dispatch that is its only user may elide its storage entirely. Use a [`crate::Buffer`]
    /// for anything read back, shared with another scheme, or kept across submissions.
    ///
    /// Declaring a temporary does not allocate. Storage comes from the context's
    /// transient pool when a submission first needs it and returns there when the
    /// scheme's structure stops needing it or the scheme drops.
    pub fn temporary_buffer<T: bytemuck::Pod>(&mut self, len: usize) -> Result<Temporary, GoldyError> {
        let stride = std::mem::size_of::<T>();
        if len == 0 || stride == 0 {
            return Err(GoldyError::Validation(format!(
                "temporary_buffer: a temporary needs at least one element of non-zero size \
                 (got {len} elements of {stride} bytes)"
            )));
        }
        let stride = u32::try_from(stride)
            .map_err(|_| GoldyError::Validation(format!("temporary_buffer: element stride {stride} exceeds u32")))?;
        self.temporary_raw(len as u64, stride)
    }

    fn temporary_raw(&mut self, len: u64, stride: u32) -> Result<Temporary, GoldyError> {
        let id = u32::try_from(self.desc.temporaries.len())
            .map_err(|_| GoldyError::Validation("temporary_buffer: too many temporaries".into()))?;
        let temporary = Temporary::new(self.scheme_id, id, len, stride);
        self.desc.temporaries.push(temporary.decl());
        Ok(temporary)
    }

    pub(crate) fn scheme_id(&self) -> u64 {
        self.scheme_id
    }

    /// Declare a scheme-local temporary tensor of `shape` and `dtype`.
    ///
    /// Like [`Self::temporary_buffer`], declaring a temporary tensor does not allocate:
    /// fused regions whose constituents are its only users elide it into registers, and
    /// any surviving uses pack onto buffers from the context's transient pool across
    /// non-overlapping waves.
    #[cfg(feature = "tensor")]
    pub fn temporary_tensor(
        &mut self,
        shape: crate::tensor::TensorShape,
        dtype: crate::tensor::TensorDType,
    ) -> Result<crate::tensor::TensorView<'static>, GoldyError> {
        let layout = crate::tensor::TensorLayout::packed(dtype, shape, 0)?;
        let n = layout.numel()?;
        let elem = dtype.size_bytes() as u64;
        let mut bytes = n
            .checked_mul(elem)
            .ok_or_else(|| GoldyError::Validation("temporary_tensor: byte size overflow".into()))?;
        if elem < 4 {
            bytes = bytes.next_multiple_of(4);
        }
        let bytes = bytes.max(elem);
        let stride = dtype.size_bytes() as u32;
        let temporary = self.temporary_raw(bytes / u64::from(stride), stride)?;
        crate::tensor::TensorView::from_temporary(temporary, layout)
    }

    /// Number of pool buffers backing this scheme's temporaries after its last
    /// structural submission.
    #[doc(hidden)]
    pub fn temporary_storage_count(&self) -> usize {
        self.temporary_storage.backing_count()
    }

    /// Counters from the last submission of a yielding node (see [`crate::petition`]).
    ///
    /// `None` when `node` is not a yielding dispatch of this scheme. Zeroed until the
    /// scheme has been submitted.
    pub fn yield_stats(&self, node: NodeId) -> Option<crate::petition::YieldStats> {
        if node.scheme_id != self.scheme_id {
            return None;
        }
        self.yield_stats.get(&node.index).map(|s| *s.lock().unwrap())
    }

    /// Context this scheme submits on.
    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// Copy `child`'s description into this scheme as one group.
    ///
    /// Snapshot: later mutation of `child` does not affect `self`; `child` remains
    /// independently submittable. Interleaving parent and child submits on shared
    /// parcels will `topology_dirty` the parent and re-record barriers (correct, not free).
    pub fn include(
        &mut self,
        label: impl Into<crate::SchemeLabel>,
        child: &Scheme,
    ) -> Result<GroupBuilder<'_>, GoldyError> {
        if !Arc::ptr_eq(&self.ctx.inner, &child.ctx.inner) {
            return Err(GoldyError::Validation(
                "include: child scheme was recorded on a different Context. \
                 hint: parent and child must share a Context"
                    .into(),
            ));
        }
        if let Some(msg) = child.record_errors.first() {
            return Err(GoldyError::Validation(format!(
                "include: child scheme has a pending record error: {msg}"
            )));
        }
        if !child.yield_stats.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme contains a yielding dispatch. \
                 hint: yielding nodes are host-driven instance state and cannot be snapshotted"
                    .into(),
            ));
        }
        child.desc.validate_for_include(false)?;
        // Drops a promoted fusion plan first: copied sites are keyed by recorded index.
        self.mark_structure_dirty();
        let id = self.copy_child_desc(label.into(), child);
        Ok(GroupBuilder { scheme: self, id })
    }

    /// Record `f` onto a temporary child on this context and [`Self::include`] it.
    ///
    /// The child reports this scheme's [`Self::automatic_fusion`], so a recorder that
    /// picks a composable form when the scheme fuses sees the scheme it records for.
    pub fn group(
        &mut self,
        label: impl Into<crate::SchemeLabel>,
        f: impl FnOnce(&mut Scheme) -> Result<(), GoldyError>,
    ) -> Result<GroupId, GoldyError> {
        let mut child = Scheme::new(&self.ctx);
        child.scheme_id = self.scheme_id;
        child.automatic_fusion = self.automatic_fusion;
        child.fusion.set_arithmetic(self.fusion.arithmetic());
        child.desc.temporaries = std::mem::take(&mut self.desc.temporaries);
        let outcome = f(&mut child);
        self.desc.temporaries = std::mem::take(&mut child.desc.temporaries);
        outcome?;
        // Parameter buffers are owned by the scheme that recorded them. The child
        // is dropped at the end of this call, so the parent keeps them alive.
        let params = std::mem::take(&mut child.matmul_param_buffers);
        let child_uses = std::mem::take(&mut child.desc.temporary_uses);
        if let Some(msg) = child.record_errors.first() {
            return Err(GoldyError::Validation(format!(
                "include: child scheme has a pending record error: {msg}"
            )));
        }
        if !child.yield_stats.is_empty() {
            return Err(GoldyError::Validation(
                "include: child scheme contains a yielding dispatch. \
                 hint: yielding nodes are host-driven instance state and cannot be snapshotted"
                    .into(),
            ));
        }
        child.desc.validate_for_include(true)?;
        self.mark_structure_dirty();
        let node_offset = self.desc.ir.nodes.len() as u32;
        let id = self.copy_child_desc(label.into(), &child);
        self.desc
            .temporary_uses
            .extend(child_uses.into_iter().map(|u| TemporaryUse {
                node: u.node + node_offset,
                ..u
            }));
        self.matmul_param_buffers.extend(params);
        Ok(id)
    }

    fn copy_child_desc(&mut self, label: crate::SchemeLabel, child: &Scheme) -> GroupId {
        let node_offset = self.desc.ir.nodes.len();
        let group_offset = self.desc.ir.groups.len();
        let child_node_count = child.desc.ir.nodes.len();
        let wrapper = GroupId(group_offset as u32);
        self.desc.ir.groups.push(GroupInfo {
            label: label.clone(),
            parent: None,
            node_range: node_offset..(node_offset + child_node_count),
        });
        for g in &child.desc.ir.groups {
            let parent = Some(
                g.parent
                    .map(|p| GroupId(p.0 + group_offset as u32 + 1))
                    .unwrap_or(wrapper),
            );
            self.desc.ir.groups.push(GroupInfo {
                label: g.label.clone(),
                parent,
                node_range: (g.node_range.start + node_offset)..(g.node_range.end + node_offset),
            });
        }
        for node in &child.desc.ir.nodes {
            let mut copied = node.clone();
            copied.label = crate::SchemeLabel::join_path(&label, &node.label);
            copied.group = Some(match node.group {
                Some(g) => GroupId(g.0 + group_offset as u32 + 1),
                None => wrapper,
            });
            self.desc.ir.nodes.push(copied);
        }
        for &(i, j) in &child.desc.ir.extra_edges {
            self.desc.ir.extra_edges.push((i + node_offset, j + node_offset));
        }
        for &(from, to) in &child.desc.ir.extra_group_edges {
            self.desc.ir.extra_group_edges.push((
                GroupId(from.0 + group_offset as u32 + 1),
                GroupId(to.0 + group_offset as u32 + 1),
            ));
        }

        for (key, stamp) in child.desc.resource_stamps.iter() {
            if let Some(old) = self.desc.resource_stamps.insert(*key, Arc::clone(stamp)) {
                self.desc
                    .stamp_targets
                    .retain(|s| !Arc::ptr_eq(s, &old) && s.is_alive());
            }
        }
        for stamp in &child.desc.stamp_targets {
            if !self.desc.stamp_targets.iter().any(|s| Arc::ptr_eq(s, stamp)) {
                self.desc.stamp_targets.push(Arc::clone(stamp));
            }
        }
        for lease in &child.desc.interned_leases {
            if !self.desc.interned_leases.iter().any(|held| Arc::ptr_eq(held, lease)) {
                self.desc.interned_leases.push(Arc::clone(lease));
            }
        }
        self.desc
            .record_constants
            .extend(child.desc.record_constants.iter().cloned());
        for pipe in &child.desc.interned_pipelines {
            if !self.desc.interned_pipelines.iter().any(|held| Arc::ptr_eq(held, pipe)) {
                self.desc.interned_pipelines.push(Arc::clone(pipe));
            }
        }
        self.desc
            .prior_built_accels
            .extend(child.desc.prior_built_accels.iter().copied());
        for (&node, site) in &child.desc.kernel_sites {
            self.desc.kernel_sites.insert(node + node_offset as u32, site.clone());
        }
        for (&node, site) in &child.desc.arithmetic_sites {
            self.desc
                .arithmetic_sites
                .insert(node + node_offset as u32, site.clone());
        }
        for (&node, site) in &child.desc.semantic_sites {
            self.desc.semantic_sites.insert(node + node_offset as u32, site.clone());
        }
        for (&node, description) in &child.desc.descriptions {
            self.desc
                .descriptions
                .insert(node + node_offset as u32, description.clone());
        }
        let offset = node_offset as u32;
        match child.fusion.plan() {
            None => self
                .specialization
                .copy_sites_mapped(&child.specialization, |node| Some(node + offset)),
            Some(plan) => {
                // The child's sites follow its executed IR; its fused constituents start over.
                self.specialization
                    .copy_sites_mapped(&child.specialization, |exec| Some(plan.recorded_of(exec)? + offset));
                for c in plan.fused.iter().flat_map(|f| f.nodes.clone()) {
                    self.register_constituent_site(c + node_offset);
                }
            }
        }
        if child.fusion.arithmetic() != self.fusion.arithmetic() {
            let policy = self.fusion.arithmetic();
            for node in &mut self.desc.ir.nodes[node_offset..] {
                if let NodeKind::MatMul(matmul) = &mut node.kind {
                    matmul.fallback_pipeline = None;
                }
            }
            for &node in child.desc.arithmetic_sites.keys() {
                let node = node as usize + node_offset;
                let site = &self.desc.arithmetic_sites[&(node as u32)];
                let pipelines = site.pipelines.clone();
                let tensor_facts = site.tensor_facts.clone();
                let variant = match pipelines.select(policy) {
                    Ok(variant) => variant,
                    Err(error) => {
                        self.record_errors.push(error);
                        continue;
                    }
                };
                let recorded = &mut self.desc.ir.nodes[node];
                if let NodeKind::Dispatch {
                    pipeline, user_slots, ..
                } = &mut recorded.kind
                {
                    *pipeline = variant.universal;
                    self.specialization.register_site(
                        node as u32,
                        variant.universal,
                        &variant.provenance,
                        recorded.label.clone(),
                        user_slots,
                        &tensor_facts,
                    );
                }
            }
        }
        wrapper
    }

    /// Give recorded constituent `node` its own predictor site again.
    fn register_constituent_site(&mut self, node: usize) {
        let Some(site) = self.desc.kernel_sites.get(&(node as u32)) else {
            return;
        };
        let pipelines = site.pipelines.clone();
        let pipeline = match pipelines.select(self.fusion.arithmetic()) {
            Ok(pipeline) => pipeline,
            Err(error) => {
                self.record_errors.push(error);
                return;
            }
        };
        let facts = self
            .desc
            .arithmetic_sites
            .get(&(node as u32))
            .map_or(&[][..], |site| site.tensor_facts.as_slice());
        let recorded = &self.desc.ir.nodes[node];
        if let NodeKind::Dispatch { user_slots, .. } = &recorded.kind {
            self.specialization.register_site(
                node as u32,
                pipeline.universal,
                &pipeline.provenance,
                recorded.label.clone(),
                user_slots,
                facts,
            );
        }
    }

    /// Run the recorded IR again: move predictor sites back and forget the plan.
    ///
    /// Callers mark the scheme structurally dirty.
    fn revert_fusion_plan(&mut self, plan: crate::fusion_plan::Plan) {
        for f in &plan.fused {
            self.specialization.remove_site(f.exec);
        }
        for (exec, node) in plan.ir.nodes.iter().enumerate() {
            let Some(recorded) = plan.recorded_of(exec as u32) else {
                continue;
            };
            if let (NodeKind::Dispatch { pipeline: ran, .. }, NodeKind::Dispatch { pipeline, .. }) =
                (&node.kind, &mut self.desc.ir.nodes[recorded as usize].kind)
            {
                *pipeline = *ran;
            }
        }
        self.specialization.rekey(|exec| plan.recorded_of(exec));
        for c in plan.fused.iter().flat_map(|f| f.nodes.clone()) {
            self.register_constituent_site(c);
        }
        tracing::debug!(scheme_id = self.scheme_id, "kernel fusion: plan dropped");
    }

    /// Switch to `plan`: constituents leave the predictor, fused nodes join it.
    fn promote_fusion_plan(&mut self, plan: crate::fusion_plan::Plan) {
        for c in plan.fused.iter().flat_map(|f| f.nodes.clone()) {
            self.specialization.remove_site(c as u32);
            let variant = self
                .desc
                .kernel_sites
                .get(&(c as u32))
                .map(|site| site.pipelines.clone())
                .and_then(|pipelines| match pipelines.select(self.fusion.arithmetic()) {
                    Ok(variant) => Some(variant),
                    Err(error) => {
                        self.record_errors.push(error);
                        None
                    }
                });
            if let (Some(variant), NodeKind::Dispatch { pipeline, .. }) = (variant, &mut self.desc.ir.nodes[c].kind) {
                *pipeline = variant.universal;
            }
        }
        self.specialization.rekey(|node| plan.exec_of(node as usize));
        for f in &plan.fused {
            let node = &plan.ir.nodes[f.exec as usize];
            if let NodeKind::Dispatch { user_slots, .. } = &node.kind {
                let pipeline = match f.kernel.pipeline_for(self.fusion.arithmetic()) {
                    Ok(pipeline) => pipeline,
                    Err(error) => {
                        self.record_errors.push(error);
                        continue;
                    }
                };
                self.specialization.register_site(
                    f.exec,
                    pipeline.handle,
                    &pipeline.provenance,
                    node.label.clone(),
                    user_slots,
                    &[],
                );
            }
        }
        self.fusion.install(plan);
        self.dirty = SchemeDirty::Structure;
        self.submit_static = None;
    }

    /// Plan, compile or promote automatic fusion at the top of a submit.
    fn step_fusion(&mut self) {
        if !self.automatic_fusion() {
            self.replan_fusion();
            return;
        }
        if !self.record_errors.is_empty() {
            return;
        }
        let device = self.ctx.runtime().clone();
        if let Some(plan) = self.fusion.step(
            &device,
            &self.desc.ir,
            &self.desc.kernel_sites,
            &self.desc.semantic_sites,
            &self.desc.descriptions,
            &self.desc.temporary_uses,
        ) {
            self.promote_fusion_plan(plan);
        }
    }

    /// Drop a promoted plan and plan again once the structure settles.
    fn replan_fusion(&mut self) {
        if let Some(plan) = self.fusion.reset() {
            self.revert_fusion_plan(plan);
            self.dirty = SchemeDirty::Structure;
            self.submit_static = None;
        }
    }

    /// Select the recorded pipeline variant for every generated dispatch.
    fn apply_arithmetic_policy(&mut self) {
        let policy = self.fusion.arithmetic();
        let variants: Vec<_> = self
            .desc
            .arithmetic_sites
            .iter()
            .map(|(&node, site)| (node as usize, site.pipelines.select(policy), site.tensor_facts.clone()))
            .collect();
        let mut changed = false;
        for (node, variant, facts) in variants {
            let variant = match variant {
                Ok(variant) => variant,
                Err(error) => {
                    self.record_errors.push(error);
                    continue;
                }
            };
            let recorded = &mut self.desc.ir.nodes[node];
            let NodeKind::Dispatch {
                pipeline, user_slots, ..
            } = &mut recorded.kind
            else {
                continue;
            };
            changed |= *pipeline != variant.universal;
            *pipeline = variant.universal;
            self.specialization.register_site(
                node as u32,
                variant.universal,
                &variant.provenance,
                recorded.label.clone(),
                user_slots,
                &facts,
            );
        }
        for node in &mut self.desc.ir.nodes {
            if let NodeKind::MatMul(matmul) = &mut node.kind {
                changed |= matmul.fallback_pipeline.take().is_some();
            }
        }
        if changed {
            self.mark_params_dirty();
        }
    }

    /// True when the next [`Self::submit`] must re-record at least one partition.
    pub fn is_dirty(&self) -> bool {
        self.dirty != SchemeDirty::Clean
    }

    fn mark_structure_dirty(&mut self) {
        self.replan_fusion();
        self.dirty = SchemeDirty::Structure;
        self.submit_static = None;
    }

    fn mark_params_dirty(&mut self) {
        if self.dirty < SchemeDirty::Params {
            self.dirty = SchemeDirty::Params;
        }
    }

    /// True when a foreign scheme changed shared-parcel topology since the last record.
    #[doc(hidden)]
    pub fn is_topology_dirty(&self) -> bool {
        self.topology_dirty.load(Ordering::Acquire)
    }

    /// Submission outcome counters.
    pub fn replay_stats(&self) -> ReplayStats {
        let spec = self.specialization.events();
        let fusion = self.fusion.events();
        ReplayStats {
            specialization_warms: spec.warms,
            specialization_promotions: spec.promotions,
            specialization_demotions: spec.demotions,
            fusion_promotions: fusion.promotions,
            fusion_fallbacks: fusion.fallbacks,
            fusion_compile_failures: fusion.compile_failures,
            ..self.stats
        }
    }

    /// Per-partition timeline values from the most recent successful submit (diagnostics/tests).
    #[doc(hidden)]
    pub fn partition_last_tvs(&self) -> &[Option<TimelineValue>] {
        self.submit_state.partition_last_tvs()
    }

    /// Register stamp targets collected during compute-node recording.
    pub(crate) fn apply_compute_stamps(&mut self, stamps: &[std::sync::Arc<crate::parcel::ParcelStamp>]) {
        for stamp in stamps {
            self.desc.register_stamp(stamp.clone());
        }
    }

    /// Append a GPU buffer-to-buffer copy between two buffer parcels (identity only; no bytes in IR).
    ///
    /// Record once while parcel identities are stable; refresh source bytes via [`crate::Buffer::write`]
    /// on a [`crate::types::BufferFlags::CPU_WRITABLE`] staging parcel before each [`Self::submit`].
    pub fn copy_buffer_parcel(
        &mut self,
        src: &Parcel,
        src_offset: u64,
        dst: &Parcel,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), GoldyError> {
        self.mark_structure_dirty();
        let src_resource = src.resource_id();
        let dst_resource = dst.resource_id();
        if !matches!(src_resource, ResourceId::Buffer(_) | ResourceId::BufferRange { .. })
            || !matches!(dst_resource, ResourceId::Buffer(_) | ResourceId::BufferRange { .. })
        {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_buffer_parcel requires buffer parcels"
            )));
        }
        self.desc.register_parcel_stamp(src);
        self.desc.register_parcel_stamp(dst);
        let dst_access = if dst_offset == 0 && size == dst.byte_size() {
            NodeAccess::Overwrite
        } else {
            NodeAccess::Write
        };
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "copy_buffer_parcel".into(),
            bindings: vec![
                ResourceBinding {
                    resource: src_resource,
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: dst_resource,
                    access: dst_access,
                },
            ],
            kind: NodeKind::CopyBuffer {
                src: src_resource,
                src_offset,
                dst: dst_resource,
                dst_offset,
                size,
            },
        });
        Ok(())
    }

    /// GPU-build a triangle BLAS from a vertex (and optional index) parcel.
    ///
    /// Vertex data is tightly packed `float3` (or a larger stride). Index buffer is 32-bit.
    /// Geometry parcels should be created with [`crate::types::BufferFlags::ACCEL_INPUT`].
    pub fn build_blas(
        &mut self,
        dest: &crate::AccelerationStructure,
        vertices: &Parcel,
        vertex_count: u32,
        vertex_stride: u32,
        indices: Option<(&Parcel, u32)>,
    ) -> Result<(), GoldyError> {
        self.mark_structure_dirty();
        if dest.kind != crate::accel::AccelKind::Blas {
            return Err(GoldyError::Validation(
                "build_blas requires a triangle BLAS, but the destination is a TLAS. \
                 hint: create with AccelerationStructure::blas_triangles, or call build_tlas \
                 for instance structures."
                    .into(),
            ));
        }
        if !parcel_has_accel_input(vertices) {
            return Err(GoldyError::Validation(
                "build_blas vertex parcel is missing BufferFlags::ACCEL_INPUT. \
                 hint: acquire the geometry buffer with BufferFlags::ACCEL_INPUT \
                 (Vulkan/DX12/Metal require AS-build usage on BLAS inputs)."
                    .into(),
            ));
        }
        if vertex_count == 0 || vertex_stride < 12 {
            return Err(GoldyError::Validation(
                "build_blas requires vertex_count > 0 and vertex_stride >= 12 (float3). \
                 hint: pass the vertex count and stride used to create the BLAS."
                    .into(),
            ));
        }
        let vertex_bytes = vertex_count as u64 * vertex_stride as u64;
        if vertex_bytes > vertices.byte_size() {
            return Err(GoldyError::Validation(format!(
                "build_blas vertex range ({vertex_count} vertices × {vertex_stride} bytes = {vertex_bytes}) \
                 exceeds parcel size {} bytes. \
                 hint: shrink vertex_count/stride or acquire a larger ACCEL_INPUT buffer.",
                vertices.byte_size()
            )));
        }
        let (vertex_buffer, vertex_offset) = parcel_gpu_buffer(vertices)?;
        self.desc.register_parcel_stamp(vertices);
        let mut bindings = vec![
            ResourceBinding {
                resource: vertices.resource_id(),
                access: NodeAccess::Read,
            },
            ResourceBinding {
                resource: dest.resource_id(),
                access: NodeAccess::Overwrite,
            },
        ];
        let (index_buffer, index_offset, index_count) = if let Some((idx, count)) = indices {
            self.desc.register_parcel_stamp(idx);
            bindings.push(ResourceBinding {
                resource: idx.resource_id(),
                access: NodeAccess::Read,
            });
            let (h, off) = parcel_gpu_buffer(idx)?;
            if !parcel_has_accel_input(idx) {
                return Err(GoldyError::Validation(
                    "build_blas index parcel is missing BufferFlags::ACCEL_INPUT. \
                     hint: acquire index buffers used as BLAS geometry with BufferFlags::ACCEL_INPUT."
                        .into(),
                ));
            }
            if count == 0 || count % 3 != 0 {
                return Err(GoldyError::Validation(
                    "build_blas index_count must be a positive multiple of 3 (triangle list). \
                     hint: pass 3 × triangle_count 32-bit indices."
                        .into(),
                ));
            }
            let index_bytes = count as u64 * 4;
            if index_bytes > idx.byte_size() {
                return Err(GoldyError::Validation(format!(
                    "build_blas index range ({count} × 4 = {index_bytes} bytes) exceeds parcel size {} bytes. \
                     hint: shrink index_count or acquire a larger ACCEL_INPUT index buffer.",
                    idx.byte_size()
                )));
            }
            (Some(h), off, count)
        } else {
            if !vertex_count.is_multiple_of(3) {
                return Err(GoldyError::Validation(
                    "build_blas without indices requires vertex_count to be a multiple of 3. \
                     hint: pass an index parcel, or provide 3 vertices per triangle."
                        .into(),
                ));
            }
            (None, 0, 0)
        };
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "build_blas".into(),
            bindings,
            kind: NodeKind::BuildAccelerationStructure(crate::backend::AccelBuildCommand::BlasTriangles {
                dest: dest.handle,
                vertex_buffer,
                vertex_offset,
                vertex_count,
                vertex_stride,
                index_buffer,
                index_offset,
                index_count,
            }),
        });
        dest.mark_gpu_built();
        Ok(())
    }

    /// GPU-build a TLAS from BLAS instances.
    pub fn build_tlas(
        &mut self,
        dest: &crate::AccelerationStructure,
        instances: &[crate::AccelInstance<'_>],
    ) -> Result<(), GoldyError> {
        self.mark_structure_dirty();
        if dest.kind != crate::accel::AccelKind::Tlas {
            return Err(GoldyError::Validation(
                "build_tlas requires a TLAS, but the destination is a BLAS. \
                 hint: create with AccelerationStructure::tlas, or call build_blas for triangle geometry."
                    .into(),
            ));
        }
        if instances.is_empty() {
            return Err(GoldyError::Validation(
                "build_tlas requires at least one instance. \
                 hint: pass a non-empty &[AccelInstance] of BLASes."
                    .into(),
            ));
        }
        let mut bindings = vec![ResourceBinding {
            resource: dest.resource_id(),
            access: NodeAccess::Overwrite,
        }];
        let mut rec = Vec::with_capacity(instances.len());
        for inst in instances {
            if inst.blas.kind != crate::accel::AccelKind::Blas {
                return Err(GoldyError::Validation(
                    "build_tlas instance must reference a BLAS, not a TLAS. \
                     hint: AccelInstance.blas must be AccelerationStructure::blas_triangles."
                        .into(),
                ));
            }
            bindings.push(ResourceBinding {
                resource: inst.blas.resource_id(),
                access: NodeAccess::Read,
            });
            rec.push(crate::backend::AccelInstanceRecord {
                blas: inst.blas.handle,
                transform: inst.transform,
                mask: inst.mask,
                custom_index: inst.custom_index,
            });
        }
        dest.retain_blases(instances);
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "build_tlas".into(),
            bindings,
            kind: NodeKind::BuildAccelerationStructure(crate::backend::AccelBuildCommand::Tlas {
                dest: dest.handle,
                instances: rec.into(),
            }),
        });
        dest.mark_gpu_built();
        Ok(())
    }

    /// Record a deposit copy into `target` (called by [`crate::MemoryExchange::bind_deposit`]).
    pub(crate) fn register_deposit(
        &mut self,
        target: DepositTarget<'_>,
    ) -> Result<crate::exchange::DepositTransaction, GoldyError> {
        self.mark_structure_dirty();
        let deposit_id = u32::try_from(self.desc.deposits.len()).expect("deposit id overflow");
        let src_resource = ResourceId::Deposit(deposit_id);
        let capacity = match target {
            DepositTarget::Buffer {
                destination,
                dst_offset,
                capacity,
            } => {
                if capacity == 0 {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit requires non-zero capacity"
                    )));
                }
                let dst_resource = destination.resource_id();
                if !matches!(dst_resource, ResourceId::Buffer(_) | ResourceId::BufferRange { .. }) {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit buffer target requires a buffer parcel destination"
                    )));
                }
                let remaining = destination.byte_size().saturating_sub(dst_offset);
                if remaining == 0 {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit: dst_offset {dst_offset} exceeds destination size {}",
                        destination.byte_size()
                    )));
                }
                let copy_size = capacity.min(remaining);
                self.desc.register_parcel_stamp(destination);
                let abs_dst_offset = destination.source_offset() + dst_offset;
                let dst_access = if dst_offset == 0 && copy_size == destination.byte_size() {
                    NodeAccess::Overwrite
                } else {
                    NodeAccess::Write
                };
                self.desc.ir.nodes.push(TaskNode {
                    group: None,
                    label: "deposit_buffer".into(),
                    bindings: vec![
                        ResourceBinding {
                            resource: src_resource,
                            access: NodeAccess::Read,
                        },
                        ResourceBinding {
                            resource: dst_resource,
                            access: dst_access,
                        },
                    ],
                    kind: NodeKind::CopyBuffer {
                        src: src_resource,
                        src_offset: 0,
                        dst: dst_resource,
                        dst_offset: abs_dst_offset,
                        size: copy_size,
                    },
                });
                capacity
            }
            DepositTarget::Texture {
                destination,
                x,
                y,
                width,
                height,
                capacity,
                src_row_pitch,
            } => {
                if capacity == 0 {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit requires non-zero capacity"
                    )));
                }
                let x_end = x
                    .checked_add(width)
                    .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("bind_deposit: x+width overflow")))?;
                let y_end = y
                    .checked_add(height)
                    .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("bind_deposit: y+height overflow")))?;
                if x_end > destination.width() || y_end > destination.height() {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit: {}x{} at ({},{}) exceeds {}x{} texture",
                        width,
                        height,
                        x,
                        y,
                        destination.width(),
                        destination.height()
                    )));
                }
                let bpp = u64::from(destination.format().bytes_per_pixel());
                let min_bytes = if src_row_pitch == 0 {
                    (width as u64) * (height as u64) * bpp
                } else {
                    (src_row_pitch as u64) * (height as u64)
                };
                if min_bytes > capacity {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "bind_deposit: copy range exceeds deposit capacity"
                    )));
                }
                let th = destination.gpu_handle();
                let dst_access = if x == 0 && y == 0 && width == destination.width() && height == destination.height() {
                    NodeAccess::Overwrite
                } else {
                    NodeAccess::Write
                };
                self.desc.ir.nodes.push(TaskNode {
                    group: None,
                    label: "deposit_texture".into(),
                    bindings: vec![
                        ResourceBinding {
                            resource: src_resource,
                            access: NodeAccess::Read,
                        },
                        ResourceBinding {
                            resource: ResourceId::Texture(th),
                            access: dst_access,
                        },
                    ],
                    kind: NodeKind::CopyBufferToTexture {
                        src: src_resource,
                        src_offset: 0,
                        src_row_pitch,
                        dst: th,
                        x,
                        y,
                        width,
                        height,
                    },
                });
                capacity
            }
        };
        let binding = Arc::new(DepositBinding {
            scheme_id: self.scheme_id,
            deposit_id,
            capacity,
            affinity: crate::deposit_pool::next_deposit_affinity(),
            pending: Mutex::new(None),
            ctx: self.ctx.clone(),
            pool: Arc::clone(self.ctx.deposit_pool()),
            scheme_alive: Arc::new(AtomicBool::new(true)),
        });
        self.desc.deposits.push(Arc::clone(&binding));
        Ok(crate::exchange::DepositTransaction { inner: binding })
    }

    /// Record a device-to-host copy into a ledger-tracked sink parcel.
    pub(crate) fn register_host_sink(&mut self, source: &Parcel) -> Result<HostSink, GoldyError> {
        if !source.is_homed_on(&self.ctx) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "host sink source belongs to a different context"
            )));
        }
        let src_resource = source.resource_id();
        if !matches!(src_resource, ResourceId::Buffer(_) | ResourceId::BufferRange { .. }) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "host sink requires a buffer parcel source"
            )));
        }
        let byte_size = source.byte_size();
        if byte_size == 0 {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "host sink requires a non-zero source byte size"
            )));
        }

        let handle = {
            let runtime = self.ctx.runtime();
            let mut backend = runtime.inner.backend.lock().unwrap();
            backend
                .alloc_readback_buffer(runtime.inner.handle, byte_size)
                .map_err(|e| self.ctx.classify(e))?
        };
        let stamp = Arc::new(crate::parcel::ParcelStamp::new(Arc::downgrade(
            &self.ctx.runtime().inner,
        )));
        let inner = Arc::new(HostSinkInner {
            scheme_id: self.scheme_id,
            ctx: self.ctx.clone(),
            handle,
            byte_size,
            stamp: Arc::clone(&stamp),
        });
        let sink_resource = ResourceId::Buffer(handle);

        self.mark_structure_dirty();
        self.desc.register_parcel_stamp(source);
        self.desc.register_stamp_parts(sink_resource, stamp);
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "host_sink".into(),
            bindings: vec![
                ResourceBinding {
                    resource: src_resource,
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: sink_resource,
                    access: NodeAccess::Overwrite,
                },
            ],
            kind: NodeKind::CopyBuffer {
                src: src_resource,
                src_offset: 0,
                dst: sink_resource,
                dst_offset: 0,
                size: byte_size,
            },
        });
        self.desc.host_sinks.push(Arc::clone(&inner));
        Ok(HostSink { inner })
    }

    /// Append a CPU-writable buffer → texture copy node (identity only; no bytes in IR).
    ///
    /// Record once while parcel identities are stable; refresh source bytes via [`crate::Buffer::write`]
    /// on a [`crate::types::BufferFlags::CPU_WRITABLE`] staging parcel before each [`Self::submit`].
    ///
    /// `src_row_pitch`: pass `0` when the source is tightly packed (`width * height * bpp`);
    /// the backend will repack into an intermediate footprint-aligned buffer at submit time.
    /// Pass the actual footprint row pitch (from [`crate::Runtime::texture_copy_footprint`]) when
    /// the source was allocated and written with that pitch — the backend will then copy directly,
    /// skipping the intermediate buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_buffer_to_texture_parcel(
        &mut self,
        src: &Parcel,
        src_offset: u64,
        src_row_pitch: u32,
        dst: &crate::Texture,
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    ) -> Result<(), GoldyError> {
        self.mark_structure_dirty();
        let src_resource = src.resource_id();
        if !matches!(src_resource, ResourceId::Buffer(_) | ResourceId::BufferRange { .. }) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_buffer_to_texture_parcel requires a buffer parcel source"
            )));
        }
        let x_end = x
            .checked_add(width)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_buffer_to_texture_parcel: x+width overflow")))?;
        let y_end = y
            .checked_add(height)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_buffer_to_texture_parcel: y+height overflow")))?;
        if x_end > dst.width() || y_end > dst.height() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_buffer_to_texture_parcel: {}x{} at ({},{}) exceeds {}x{} texture",
                width,
                height,
                x,
                y,
                dst.width(),
                dst.height()
            )));
        }
        let th = dst.gpu_handle();
        self.desc.register_parcel_stamp(src);
        let dst_access = if x == 0 && y == 0 && width == dst.width() && height == dst.height() {
            NodeAccess::Overwrite
        } else {
            NodeAccess::Write
        };
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "copy_buffer_to_texture".into(),
            bindings: vec![
                ResourceBinding {
                    resource: src_resource,
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: ResourceId::Texture(th),
                    access: dst_access,
                },
            ],
            kind: NodeKind::CopyBufferToTexture {
                src: src_resource,
                src_offset,
                src_row_pitch,
                dst: th,
                x,
                y,
                width,
                height,
            },
        });
        Ok(())
    }

    /// Append a zero-fill node for `parcel[offset..offset+size]`.
    ///
    /// Zero-fill a buffer region via an upload micro-scheme.
    pub fn clear_parcel(&mut self, parcel: &Parcel, offset: u64, size: u64) -> Result<(), GoldyError> {
        self.mark_structure_dirty();
        let buffer = parcel
            .buffer_handle()
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("clear_parcel: requires a buffer parcel")))?;
        let abs_offset = match parcel.resource_id() {
            ResourceId::BufferRange { offset: base, .. } => base + offset,
            _ => offset,
        };
        let clear_size = if size == 0 {
            parcel.byte_size().saturating_sub(offset)
        } else {
            size
        };
        self.desc.register_parcel_stamp(parcel);
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "clear_parcel".into(),
            bindings: vec![ResourceBinding {
                resource: parcel.resource_id(),
                access: NodeAccess::Overwrite,
            }],
            kind: NodeKind::ClearBuffer {
                buffer,
                offset: abs_offset,
                size: clear_size,
            },
        });
        Ok(())
    }

    /// Append a compute dispatch node to the scheme IR.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_compute_dispatch(
        &mut self,
        label: impl Into<crate::SchemeLabel>,
        pipeline: crate::backend::ComputePipelineHandle,
        provenance: &Arc<crate::shader::ShaderProvenance>,
        bindings: Vec<ResourceBinding>,
        resource_slots: Vec<u32>,
        user_slots: Vec<u32>,
        dispatch: DispatchDim,
    ) {
        let label = label.into();
        self.mark_structure_dirty();
        self.specialization.register_site(
            self.desc.ir.nodes.len() as u32,
            pipeline,
            provenance,
            label.clone(),
            &user_slots,
            &[],
        );
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label,
            bindings,
            kind: NodeKind::Dispatch {
                pipeline,
                resource_slots,
                user_slots,
                launch_words: Vec::new(),
                dispatch,
            },
        });
    }

    /// Append a render pass node to the scheme IR.
    #[cfg(feature = "graphics")]
    pub(crate) fn commit_render_pass(
        &mut self,
        label: impl Into<crate::SchemeLabel>,
        target: crate::backend::RenderTargetHandle,
        color_load: crate::types::TargetLoad,
        bindings: Vec<ResourceBinding>,
        commands: Vec<RenderCommand>,
        stamp_targets: &[std::sync::Arc<crate::parcel::ParcelStamp>],
    ) {
        self.apply_compute_stamps(stamp_targets);
        self.mark_structure_dirty();
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: label.into(),
            bindings,
            kind: NodeKind::RenderPass {
                target,
                color_load,
                commands,
            },
        });
    }

    /// Intern `lease` on first use so its backing outlives IR nodes that reference it.
    ///
    /// Render-target stamps are registered here (moved from mint time) so submit still
    /// knows the stamp before the first present WAR.
    pub(crate) fn intern_lease(&mut self, inner: &Arc<LeaseInner>) {
        if self.desc.interned_leases.iter().any(|held| Arc::ptr_eq(held, inner)) {
            return;
        }
        #[cfg(feature = "graphics")]
        if let Some(LeaseBacking::RenderTarget(rt)) = inner.backing.as_ref() {
            self.desc
                .register_stamp_parts(ResourceId::RenderTarget(rt.backend_handle()), rt.stamp_handle());
        }
        self.desc.interned_leases.push(Arc::clone(inner));
    }

    /// Intern a record-time constant buffer so it outlives IR nodes that bind it.
    #[cfg(feature = "tensor")]
    pub(crate) fn intern_record_buffer_arc(&mut self, buf: crate::Buffer) -> Arc<crate::Buffer> {
        let arc = Arc::new(buf);
        self.desc.record_constants.push(Arc::clone(&arc));
        arc
    }

    /// Intern a record-time constant buffer so it outlives IR nodes that bind it.
    #[cfg(feature = "tensor")]
    pub(crate) fn intern_record_buffer(&mut self, buf: crate::Buffer) -> crate::parcel::Parcel {
        let arc = self.intern_record_buffer_arc(buf);
        arc.whole().clone()
    }

    /// Intern the compute PSO so GraphIR handles stay valid after the caller drops the pipeline.
    pub(crate) fn intern_compute_pipeline(&mut self, pipeline: &crate::compute::ComputePipeline) {
        let gpu = pipeline.intern_gpu();
        if !self.desc.interned_pipelines.iter().any(|held| Arc::ptr_eq(held, &gpu)) {
            self.desc.interned_pipelines.push(gpu);
        }
    }

    /// Intern `lease` and borrow its backing render target.
    #[cfg(feature = "graphics")]
    pub(crate) fn intern_rt<'a>(&mut self, lease: &'a Lease<LeaseRenderTarget>) -> &'a RenderTarget {
        self.intern_lease(&lease.inner);
        lease.rt()
    }

    /// Declare a compute dispatch node, returning a builder for access declarations.
    ///
    /// Calling this marks the scheme dirty (structural mutation).
    pub fn node<'a>(
        &'a mut self,
        label: impl Into<crate::SchemeLabel>,
        pipeline: &crate::compute::ComputePipeline,
    ) -> SchemeNodeBuilder<'a> {
        self.intern_compute_pipeline(pipeline);
        let mut builder = self.node_from_parts(label, &PipelineParts::of(pipeline));
        builder.yielding = pipeline.yielding.clone();
        builder
    }

    /// [`Self::node`] over a pipeline's copied parts (handle, slot access, provenance).
    ///
    /// Used by the yielding-script driver, which records sub-scheme nodes for pipelines
    /// it does not own. The resulting node is never itself a yielding dispatch.
    pub(crate) fn node_from_parts<'a>(
        &'a mut self,
        label: impl Into<crate::SchemeLabel>,
        parts: &PipelineParts,
    ) -> SchemeNodeBuilder<'a> {
        self.mark_structure_dirty();
        SchemeNodeBuilder {
            scheme: self,
            label: label.into(),
            pipeline: parts.handle,
            rt_pipeline: None,
            bindings: Vec::new(),
            resource_slots: Vec::new(),
            user_slots: Vec::new(),
            launch_words: Vec::new(),
            tensor_facts: Vec::new(),
            slot_access: parts.slot_access.clone(),
            provenance: Some(std::sync::Arc::clone(&parts.provenance)),
            yielding: None,
            yield_parcels: Vec::new(),
            yield_points: Vec::new(),
            arithmetic_site: None,
            kernel_site: None,
            temporary_uses: Vec::new(),
        }
    }

    /// Declare a ray-tracing dispatch (`TraceRays` / `DispatchRays`).
    ///
    /// Bind raygen resource parameters with [`SchemeNodeBuilder::with_parcel`], then
    /// [`SchemeNodeBuilder::dispatch`] with ray counts `(width, height, depth)` — not
    /// compute workgroups.
    pub fn trace_rays<'a>(
        &'a mut self,
        label: impl Into<crate::SchemeLabel>,
        pipeline: &crate::rt_pipeline::RayTracingPipeline,
    ) -> SchemeNodeBuilder<'a> {
        self.mark_structure_dirty();
        SchemeNodeBuilder {
            scheme: self,
            label: label.into(),
            pipeline: 0,
            rt_pipeline: Some(pipeline.handle),
            bindings: Vec::new(),
            resource_slots: Vec::new(),
            user_slots: Vec::new(),
            launch_words: Vec::new(),
            tensor_facts: Vec::new(),
            slot_access: pipeline.slot_access.clone(),
            provenance: None,
            yielding: None,
            yield_parcels: Vec::new(),
            yield_points: Vec::new(),
            arithmetic_site: None,
            kernel_site: None,
            temporary_uses: Vec::new(),
        }
    }

    /// Record a semantic matrix multiply. The backend chooses cuBLAS, MPS, or a
    /// Goldy stdlib kernel on first submit (see `docs/src/compute/matmul.md`).
    pub fn matmul<'a>(
        &'a mut self,
        label: impl Into<crate::SchemeLabel>,
        desc: crate::ops::MatMulDesc,
    ) -> crate::ops::MatMulBuilder<'a> {
        crate::ops::MatMulBuilder::new(self, label.into(), desc)
    }

    pub(crate) fn alloc_matmul_params(&self, words: &[u32]) -> Result<crate::Buffer, GoldyError> {
        self.ctx
            .runtime()
            .acquire_buffer_with_data(words, crate::types::BufferKind::Scattered)
            .map_err(GoldyError::Backend)
    }

    pub(crate) fn retain_matmul_params(&mut self, buf: crate::Buffer) {
        self.matmul_param_buffers.push(buf);
    }

    pub(crate) fn push_record_error(&mut self, msg: String) {
        self.record_errors.push(msg);
    }

    /// Record what `node` computes, for semantic fusion.
    #[cfg(feature = "tensor")]
    pub(crate) fn record_semantic_site(&mut self, node: NodeId, site: Option<crate::semantic_fusion::SemanticSite>) {
        if let Some(site) = site {
            if node.scheme_id == self.scheme_id {
                self.desc.semantic_sites.insert(node.index, site);
            }
        }
    }

    /// State dispatch `node` as the operations recorded on `sketch`; see
    /// [`crate::tensor::TensorRecorder::describe`].
    #[cfg(feature = "tensor")]
    pub(crate) fn describe_node(&mut self, node: NodeId, sketch: &Scheme, exact: bool) -> Result<(), GoldyError> {
        if node.scheme_id != self.scheme_id {
            return Err(GoldyError::Validation(
                "describe: node belongs to another scheme".into(),
            ));
        }
        if !matches!(
            self.desc.ir.nodes.get(node.index()).map(|n| &n.kind),
            Some(NodeKind::Dispatch { .. })
        ) {
            return Err(GoldyError::Validation("describe: node is not a dispatch".into()));
        }
        if let Some(msg) = sketch.record_errors.first() {
            return Err(GoldyError::Validation(format!("describe: {msg}")));
        }
        let description = crate::semantic_fusion::Description::of(
            &self.desc.ir.nodes[node.index()],
            &sketch.desc.ir,
            &sketch.desc.semantic_sites,
            exact,
        )
        .map_err(|label| {
            GoldyError::Validation(format!("describe: `{label}` has no form automatic fusion can compose"))
        })?;
        self.forget_description(node.index);
        // The scheme binds what the description binds, whether or not a region runs it:
        // dropping a buffer only the description uses makes the next submit stale.
        for binding in &description.bindings {
            let Some(key) = ResourceKey::from_resource_id(binding.resource) else {
                continue;
            };
            if self.desc.resource_stamps.contains_key(&key) {
                continue;
            }
            if let Some(stamp) = sketch.desc.resource_stamps.get(&key) {
                self.desc.register_stamp_parts(binding.resource, Arc::clone(stamp));
            }
        }
        self.desc.descriptions.insert(node.index, description);
        self.mark_structure_dirty();
        Ok(())
    }

    /// Drop the description of recorded node `node`, and the stamps of buffers only it
    /// bound.
    fn forget_description(&mut self, node: u32) {
        let Some(description) = self.desc.descriptions.remove(&node) else {
            return;
        };
        for binding in &description.bindings {
            if !self.desc.binds(binding.resource) {
                self.desc.forget_stamp(binding.resource);
            }
        }
    }

    /// A scheme on this scheme's context that records as this one does, for operations
    /// that describe a node rather than run.
    #[cfg(feature = "tensor")]
    pub(crate) fn describe_with_sketch(
        &mut self,
        node: NodeId,
        exact: bool,
        describe: impl FnOnce(&mut Scheme) -> Result<(), GoldyError>,
    ) -> Result<(), GoldyError> {
        let mut sketch = Scheme::new(&self.ctx);
        sketch.scheme_id = self.scheme_id;
        sketch.automatic_fusion = self.automatic_fusion;
        sketch.fusion.set_arithmetic(self.fusion.arithmetic());
        sketch.desc.temporaries = std::mem::take(&mut self.desc.temporaries);
        let outcome = describe(&mut sketch);
        self.desc.temporaries = std::mem::take(&mut sketch.desc.temporaries);
        outcome?;
        self.describe_node(node, &sketch, exact)
    }

    pub(crate) fn backend_type(&self) -> crate::types::BackendType {
        self.ctx.runtime().backend_type()
    }

    pub(crate) fn adapter_name(&self) -> String {
        self.ctx.runtime().adapter().get_info().name
    }

    pub(crate) fn register_stamp(&mut self, resource: ResourceId, stamp: std::sync::Arc<crate::parcel::ParcelStamp>) {
        self.desc.register_stamp_parts(resource, stamp);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn push_matmul_node(
        &mut self,
        label: crate::SchemeLabel,
        desc: crate::ops::MatMulDesc,
        a: crate::ops::matmul::BoundOperand,
        b: crate::ops::matmul::BoundOperand,
        c: crate::ops::matmul::BoundOperand,
        extras: Vec<crate::ops::matmul::BoundOperand>,
        c_access: NodeAccess,
        native: bool,
        fallback: crate::ops::matmul::MatMulFallback,
        site: Option<crate::semantic_fusion::SemanticSite>,
    ) {
        self.mark_structure_dirty();
        let node_idx = self.desc.ir.nodes.len() as u32;
        if let Some(site) = site {
            self.desc.semantic_sites.insert(node_idx, site);
        }
        let mut bindings = vec![
            ResourceBinding {
                resource: a.resource,
                access: NodeAccess::Read,
            },
            ResourceBinding {
                resource: b.resource,
                access: NodeAccess::Read,
            },
            ResourceBinding {
                resource: c.resource,
                access: c_access,
            },
        ];
        let mut resource_slots = vec![a.slot, b.slot, c.slot];
        for (idx, temp) in [a.temporary, b.temporary, c.temporary].into_iter().enumerate() {
            if let Some(temp) = temp {
                self.desc.temporary_uses.push(TemporaryUse {
                    node: node_idx,
                    binding: idx as u32,
                    slot: idx as u32,
                    descriptor: temp.descriptor,
                    temporary: temp.temporary,
                    byte_range: temp.byte_range,
                });
            }
        }
        for extra in extras {
            let idx = bindings.len() as u32;
            if let Some(temp) = extra.temporary {
                self.desc.temporary_uses.push(TemporaryUse {
                    node: node_idx,
                    binding: idx,
                    slot: resource_slots.len() as u32,
                    descriptor: temp.descriptor,
                    temporary: temp.temporary,
                    byte_range: temp.byte_range,
                });
            }
            bindings.push(ResourceBinding {
                resource: extra.resource,
                access: NodeAccess::Read,
            });
            resource_slots.push(extra.slot);
        }
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label,
            bindings,
            kind: NodeKind::MatMul(crate::ops::matmul::MatMulNode {
                desc,
                a: a.operand,
                b: b.operand,
                c: c.operand,
                resource_slots,
                native,
                fallback,
                fallback_pipeline: None,
            }),
        });
    }

    /// Identity of the node appended most recently. Call sites push first, then ask.
    fn last_node_id(&self) -> NodeId {
        debug_assert!(!self.desc.ir.nodes.is_empty(), "last_node_id after a push");
        NodeId {
            scheme_id: self.scheme_id,
            index: (self.desc.ir.nodes.len() - 1) as u32,
        }
    }

    /// Borrow a recorded compute dispatch node for in-place payload mutation.
    ///
    /// `api` names the caller for error text.
    fn dispatch_node_mut(&mut self, node: NodeId, api: &str) -> Result<&mut NodeKind, GoldyError> {
        if node.scheme_id != self.scheme_id {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "{api}: node id belongs to scheme {}, not scheme {}",
                node.scheme_id,
                self.scheme_id
            )));
        }
        let index = node.index();
        let kind = self
            .desc
            .ir
            .nodes
            .get_mut(index)
            .map(|n| &mut n.kind)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("{api}: node {index} out of range")))?;
        if !matches!(kind, NodeKind::Dispatch { .. }) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "{api}: node {index} is not a compute dispatch"
            )));
        }
        Ok(kind)
    }

    /// Replace the compute pipeline on an existing dispatch node.
    ///
    /// Bindings stay as recorded. Marks the scheme params-dirty: the next submit
    /// recomputes partition fingerprints and re-records only partitions whose baked
    /// pipeline (or other payload) changed. Other retained partitions resubmit.
    ///
    /// The new pipeline becomes the node's universal pipeline: any specialized variant the
    /// predictor had swapped in is dropped and the site's history starts over.
    pub fn set_node_pipeline(
        &mut self,
        node: NodeId,
        pipeline: &crate::compute::ComputePipeline,
    ) -> Result<(), GoldyError> {
        self.intern_compute_pipeline(pipeline);
        self.dispatch_node_mut(node, "set_node_pipeline")?;
        if self.fusion.involves(node.index()) {
            self.replan_fusion();
        }
        self.desc.kernel_sites.remove(&(node.index() as u32));
        self.desc.arithmetic_sites.remove(&(node.index() as u32));
        self.desc.semantic_sites.remove(&(node.index() as u32));
        self.forget_description(node.index);
        let (changed, slots) = match self.dispatch_node_mut(node, "set_node_pipeline")? {
            NodeKind::Dispatch {
                pipeline: slot,
                user_slots,
                ..
            } => {
                let changed = *slot != pipeline.handle;
                *slot = pipeline.handle;
                (changed, user_slots.clone())
            }
            _ => (false, Vec::new()),
        };
        let exec = self.executed_node(node.index());
        if let Some(plan) = self.fusion.plan_mut() {
            if let NodeKind::Dispatch { pipeline: slot, .. } = &mut plan.ir.nodes[exec].kind {
                *slot = pipeline.handle;
            }
        }
        let label = self.desc.ir.nodes[node.index()].label.clone();
        // The node's layouts outlive the swap, so its shape facts stay certain.
        let facts = self.specialization.tensor_facts(exec as u32);
        self.specialization.register_site(
            exec as u32,
            pipeline.handle,
            &pipeline.provenance,
            label,
            &slots,
            &facts,
        );
        if changed {
            self.mark_params_dirty();
        }
        Ok(())
    }

    /// Executed node recorded `node` runs as (itself unless a fusion plan is promoted).
    fn executed_node(&self, node: usize) -> usize {
        self.fusion
            .plan()
            .and_then(|plan| plan.exec_of(node))
            .map_or(node, |exec| exec as usize)
    }

    /// Whether the predictor currently runs `node` on a specialized variant rather than the
    /// pipeline the caller bound. Observable only through stats and this query; the dispatch
    /// computes the same thing either way.
    pub fn node_is_specialized(&self, node: NodeId) -> bool {
        node.scheme_id == self.scheme_id && self.specialization.is_promoted(self.executed_node(node.index()) as u32)
    }

    /// Whether a later submit may still change what this scheme runs with nothing else
    /// changing: a specialized variant or fused kernel is compiling or waiting to be
    /// swapped in, or this scheme has been submitted and its fusion plan is not made yet.
    ///
    /// A scheme that has never been submitted has no fusion work outstanding, and neither
    /// does one whose recorded structure changed and has not survived a submit since.
    /// Submits never wait for these compiles. Each submit runs what the scheme recorded
    /// until a compile lands, and the first submit after it lands swaps the result in. A
    /// caller that wants the steady state keeps submitting until this returns `false`;
    /// from then on submits swap nothing in until the caller records, includes or sets a
    /// param. How many submits that takes depends on how fast compiles run.
    pub fn compiles_pending(&self) -> bool {
        let fusion = self.automatic_fusion() && self.record_errors.is_empty() && self.fusion.is_settling();
        self.specialization.has_pending() || fusion
    }

    /// Turn automatic fusion on or off for this scheme, whatever `GOLDY_FUSION` says.
    ///
    /// When on, the scheme fuses each run of adjacent generated-kernel dispatches that
    /// [`crate::kernel::FusedKernel`] admission accepts, once its structure has survived a
    /// submit. Turning it off returns to the recorded dispatches on the next submit.
    pub fn set_automatic_fusion(&mut self, enabled: bool) {
        self.automatic_fusion = Some(enabled);
    }

    /// Whether this scheme fuses automatically: [`Self::set_automatic_fusion`] if it was
    /// called, else `GOLDY_FUSION` (off by default).
    pub fn automatic_fusion(&self) -> bool {
        self.automatic_fusion
            .unwrap_or_else(crate::validation_env::fusion_enabled)
    }

    /// The rounding automatic fusion may add to matrix products and other contractions.
    ///
    /// [`ContractionPrecision::Exact`] (the default) keeps fused results bit-identical to
    /// the recorded dispatches when [`Self::arithmetic_policy`] is
    /// [`crate::ArithmeticPolicy::MatchRecorded`]. [`ContractionPrecision::F16Factors`] lets a
    /// semantic region run its two-dimensional contractions on matrix units where the
    /// device has them ([`crate::RuntimeCapabilities::matrix_multiply`]): each factor
    /// rounded to f16, the products summed in f32 in the hardware's order. A change
    /// replans.
    ///
    /// [`ContractionPrecision::Exact`]: crate::ContractionPrecision::Exact
    /// [`ContractionPrecision::F16Factors`]: crate::ContractionPrecision::F16Factors
    pub fn set_contraction_precision(&mut self, precision: crate::ContractionPrecision) {
        if self.fusion.precision() != precision {
            self.fusion.set_precision(precision);
            self.replan_fusion();
        }
    }

    /// See [`Self::set_contraction_precision`].
    pub fn contraction_precision(&self) -> crate::ContractionPrecision {
        self.fusion.precision()
    }

    /// Floating-point policy for generated kernels and their fused replacements.
    ///
    /// [`ArithmeticPolicy::MatchRecorded`] (the default) compiles generated kernels
    /// conservatively and keeps operation boundaries removed by fusion as observable
    /// rounding points. [`ArithmeticPolicy::Relaxed`] lets the compiler reassociate,
    /// contract and replace division with reciprocal multiplication both within generated
    /// kernels and across removed dispatch boundaries.
    ///
    /// This is separate from deterministic algorithm selection: either policy can
    /// produce repeatable results, but `Relaxed` need not match the recorded dispatches.
    ///
    /// [`ArithmeticPolicy::MatchRecorded`]: crate::ArithmeticPolicy::MatchRecorded
    /// [`ArithmeticPolicy::Relaxed`]: crate::ArithmeticPolicy::Relaxed
    pub fn set_arithmetic_policy(&mut self, policy: crate::ArithmeticPolicy) {
        if self.fusion.arithmetic() == policy {
            return;
        }
        self.fusion.set_arithmetic(policy);
        self.replan_fusion();
        self.apply_arithmetic_policy();
    }

    /// See [`Self::set_arithmetic_policy`].
    pub fn arithmetic_policy(&self) -> crate::ArithmeticPolicy {
        self.fusion.arithmetic()
    }

    /// Deprecated name for [`Self::set_arithmetic_policy`].
    #[deprecated(since = "0.3.0", note = "use set_arithmetic_policy")]
    pub fn set_fusion_arithmetic(&mut self, arithmetic: crate::ArithmeticPolicy) {
        self.set_arithmetic_policy(arithmetic);
    }

    /// Deprecated name for [`Self::arithmetic_policy`].
    #[deprecated(since = "0.3.0", note = "use arithmetic_policy")]
    pub fn fusion_arithmetic(&self) -> crate::ArithmeticPolicy {
        self.arithmetic_policy()
    }

    /// How automatic fusion prices a semantic region against the dispatches it
    /// replaces. The planner fuses the prefix of a run that saves the most estimated
    /// time and leaves a run that saves none unfused
    /// ([`goldy_shader_ir::FusionRejection::Cost`]), such as a product the native
    /// library runs faster. The default models a discrete desktop GPU. A change replans.
    pub fn set_fusion_cost_model(&mut self, model: crate::FusionCostModel) {
        if self.fusion.cost_model() != model {
            self.fusion.set_cost_model(model);
            self.replan_fusion();
        }
    }

    /// See [`Self::set_fusion_cost_model`].
    pub fn fusion_cost_model(&self) -> crate::FusionCostModel {
        self.fusion.cost_model()
    }

    /// Which recorded dispatches automatic fusion runs, or tried to run, as one dispatch.
    ///
    /// Empty unless [`Self::automatic_fusion`] is on and the scheme's structure has
    /// survived a submit. A region stays unfused until its fused pipeline compiles;
    /// the report says why a region or neighbouring dispatches are not fused.
    pub fn fusion_report(&self) -> crate::fusion_plan::FusionReport {
        let scheme_id = self.scheme_id;
        self.fusion.report(&self.desc.ir, |index| NodeId {
            scheme_id,
            index: index as u32,
        })
    }

    /// [`crate::test_support::semantic_region_models`].
    pub(crate) fn semantic_region_models(
        &self,
        buffers: &[&crate::Parcel],
    ) -> Vec<crate::fusion_plan::SemanticRegionModel> {
        let handles: Vec<_> = buffers.iter().filter_map(|b| b.buffer_handle()).collect();
        assert_eq!(handles.len(), buffers.len(), "every parcel asked about is a buffer");
        self.fusion.semantic_models(&self.desc.ir, &handles)
    }

    /// Number of nodes the next submit executes: recorded nodes, less those fused away.
    #[doc(hidden)]
    pub fn executed_node_count(&self) -> usize {
        executed_ir(&self.desc, &self.fusion).nodes.len()
    }

    /// Whether an executed node binds `buffer`.
    pub(crate) fn executed_binds(&self, buffer: &crate::Buffer) -> bool {
        let handle = buffer.buffer_handle();
        executed_ir(&self.desc, &self.fusion)
            .nodes
            .iter()
            .flat_map(|n| &n.bindings)
            .any(|b| match b.resource {
                ResourceId::Buffer(h) | ResourceId::BufferRange { parent: h, .. } => Some(h) == handle,
                _ => false,
            })
    }

    #[cfg(test)]
    pub(crate) fn specialization(&self) -> &crate::specialization::SchemePredictor {
        &self.specialization
    }

    /// Replace the direct dispatch dimensions on an existing dispatch node.
    ///
    /// Marks the scheme params-dirty. Indirect dispatches become direct.
    pub fn set_node_dispatch(&mut self, node: NodeId, x: u32, y: u32, z: u32) -> Result<(), GoldyError> {
        let next = DispatchDim::Direct { x, y, z };
        let changed = match self.dispatch_node_mut(node, "set_node_dispatch")? {
            NodeKind::Dispatch { dispatch, .. } if *dispatch != next => {
                *dispatch = next.clone();
                true
            }
            _ => false,
        };
        if changed {
            if self.fusion.involves(node.index()) {
                self.replan_fusion();
            }
            // A site's region spans the grid it was recorded with.
            self.desc.semantic_sites.remove(&(node.index() as u32));
            self.forget_description(node.index);
            let exec = self.executed_node(node.index());
            if let Some(plan) = self.fusion.plan_mut() {
                if let NodeKind::Dispatch { dispatch, .. } = &mut plan.ir.nodes[exec].kind {
                    *dispatch = next;
                }
            }
            self.mark_params_dirty();
        }
        Ok(())
    }

    /// Replace one virtual-main scalar parameter (`with_param` slot) on a dispatch node.
    ///
    /// `param_index` is the nth recorded `with_param` value. Marks the scheme params-dirty.
    ///
    /// Scalar params are baked into the emitted command list, so a value that changes every
    /// frame re-records its partition every frame. Facts that flip often belong in a bound
    /// parcel instead.
    ///
    /// If the predictor had specialized this node on the old value of `param_index`, the
    /// node returns to the caller's pipeline in the same call, so the next submit runs the
    /// new value through the universal shader. That is what keeps specialization invisible.
    pub fn set_node_param(&mut self, node: NodeId, param_index: usize, value: u32) -> Result<(), GoldyError> {
        let changed = match self.dispatch_node_mut(node, "set_node_param")? {
            NodeKind::Dispatch { user_slots, .. } => {
                if param_index >= user_slots.len() {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "set_node_param: param_index {param_index} out of range (node has {} params)",
                        user_slots.len()
                    )));
                }
                let changed = user_slots[param_index] != value;
                user_slots[param_index] = value;
                changed
            }
            _ => false,
        };
        if changed {
            if self.fusion.bakes(node.index(), param_index) {
                self.replan_fusion();
            }
            // A fused dispatch may not bind the slot at all.
            let executed = match self.fusion.plan() {
                Some(plan) => plan.executed_param(node.index(), param_index),
                None => Some((node.index(), param_index)),
            };
            if let Some((exec, slot)) = executed {
                let ir = executed_ir_mut(&mut self.desc, &mut self.fusion);
                if let NodeKind::Dispatch { user_slots, .. } = &mut ir.nodes[exec].kind {
                    user_slots[slot] = value;
                }
                if let Some(universal) = self.specialization.on_param_changed(exec as u32, slot, value) {
                    let ir = executed_ir_mut(&mut self.desc, &mut self.fusion);
                    if let NodeKind::Dispatch { pipeline, .. } = &mut ir.nodes[exec].kind {
                        *pipeline = universal;
                    }
                }
            }
            self.mark_params_dirty();
        }
        Ok(())
    }

    /// Begin recording a CPU dispatch: a serial host function over whole buffer parcels.
    ///
    /// Bind parcels with [`SchemeCpuNodeBuilder::with_parcel`] (or
    /// [`SchemeCpuNodeBuilder::with_lease`]) and scalars with
    /// [`SchemeCpuNodeBuilder::with_param`], then finish with
    /// [`SchemeCpuNodeBuilder::dispatch`]. The function's parameters are the node's
    /// "virtual main": one `&[T]` / `&mut [T]` per bound parcel in binding order,
    /// followed by one scalar per `with_param`. See [`crate::cpu_dispatch`] for the
    /// execution model and its cost.
    pub fn cpu_node<'a>(&'a mut self, label: impl Into<crate::SchemeLabel>) -> SchemeCpuNodeBuilder<'a> {
        self.mark_structure_dirty();
        SchemeCpuNodeBuilder {
            scheme: self,
            label: label.into(),
            bindings: Vec::new(),
            params: Vec::new(),
        }
    }

    /// Number of CPU dispatch nodes recorded on this scheme.
    #[doc(hidden)]
    pub fn cpu_dispatch_count(&self) -> usize {
        self.desc.cpu_dispatches.len()
    }

    /// Mark every CPU dispatch's staging as referenced by the submission at `tv`.
    fn stamp_cpu_dispatches(&self, tv: TimelineValue) {
        if self.desc.cpu_dispatches.is_empty() {
            return;
        }
        let ctx_h = self.ctx.backend_handle();
        for exec in &self.desc.cpu_dispatches {
            exec.stamp(ctx_h, tv);
        }
    }

    /// Record GPU-orderable buffer reuse dependencies enforced at submit-worker execute time.
    pub fn record_reuse_parcel(&mut self, parcel: &crate::Parcel) {
        self.submit_state.record_reuse_epochs(&parcel.last_referenced());
    }

    /// Record GPU-orderable reuse for all parcels in a buffer.
    pub fn record_reuse_buffer(&mut self, buffer: &crate::Buffer) {
        self.submit_state.record_reuse_epochs(&buffer.last_referenced());
    }

    /// Defer a host-visible buffer write until the submission worker after prior uses of
    /// `ready_after` retire on the CPU.
    ///
    /// Applied by the DX12, Vulkan, and Metal submission workers when
    /// [`crate::RuntimeCapabilities::host_sidecar_on_submit_worker`] is true.
    pub fn defer_host_write(
        &mut self,
        ready_after: &crate::Buffer,
        buffer: &crate::Buffer,
        offset: u64,
        data: Box<[u8]>,
    ) {
        self.submit_state
            .defer_host_write(&ready_after.last_referenced(), buffer, offset, data);
    }

    fn ensure_submit_static(&mut self) -> &IrSubmitStatic {
        let ir = executed_ir(&self.desc, &self.fusion);
        self.submit_static.get_or_insert_with(|| {
            let mut deposit_ids: Vec<u32> = ir
                .nodes
                .iter()
                .flat_map(|node| node.bindings.iter())
                .filter_map(|binding| match binding.resource {
                    ResourceId::Deposit(id) => Some(id),
                    _ => None,
                })
                .collect();
            deposit_ids.sort_unstable();
            deposit_ids.dedup();
            IrSubmitStatic {
                net_access: crate::task_graph::cross_submit::net_access_per_resource(ir),
                deposit_ids,
            }
        })
    }

    fn prepare_ir_submit(&mut self) -> Result<IrSubmitPrep, GoldyError> {
        if !self.desc.all_stamps_alive() {
            // Dropping a retained-pool resource invalidates schemes that still bind it.
            self.submit_state.invalidate_retention(&self.ctx);
            return Err(GoldyError::StaleResource);
        }

        self.realize_matmul_nodes()?;
        self.step_fusion();
        if self.dirty == SchemeDirty::Structure {
            // The previous command buffer still names these temporaries until the
            // GPU retires it. Drop the buffer from the replay ledger first, and
            // park the buffers it read until that timeline value. A CPU wait here
            // would also stall fusion promotion and schemes that release nothing.
            let hold_until = self.submit_state.partition_last_tvs().iter().flatten().copied().max();
            self.submit_state.release_backend_retained_graphs(&self.ctx);
            self.lower_temporaries(hold_until)?;
        }

        let topo_dirty = self.topology_dirty.load(Ordering::Acquire);
        {
            // The predictor may rebind a node to a specialized variant; that rebind is a
            // params-only mutation this same submit records.
            let _tz = crate::tracy_zone!("scheme.submit.specialization");
            let device = self.ctx.runtime().clone();
            let ir = executed_ir_mut(&mut self.desc, &mut self.fusion);
            if self.specialization.begin_submit(&device, ir) {
                self.mark_params_dirty();
            }
        }
        let structurally_dirty = self.dirty == SchemeDirty::Structure;
        let params_dirty = self.dirty == SchemeDirty::Params;
        {
            let _tz = crate::tracy_zone!("scheme.submit.dirty_check");
            if structurally_dirty || topo_dirty {
                self.submit_state.invalidate_retention(&self.ctx);
            }
        }

        {
            let _tz = crate::tracy_zone!("scheme.submit.easement_gate");
            let ctx = self.ctx.backend_handle();
            let writes: Vec<ResourceKey> = self
                .ensure_submit_static()
                .net_access
                .iter()
                .filter_map(|(key, access)| access.writes.then_some(*key))
                .collect();
            for key in writes {
                if let Some(stamp) = self.desc.resource_stamps().get(&key) {
                    stamp.drain_pending_for_submit_gate(ctx);
                    if stamp.host_claim_count() > 0 {
                        return Err(GoldyError::Validation(
                            "cannot write a parcel while a host view is live; drop the HostView first".into(),
                        ));
                    }
                }
            }
        }

        Ok(IrSubmitPrep {
            topo_dirty,
            structurally_dirty,
            params_dirty,
            ir_clean: self.dirty == SchemeDirty::Clean && !topo_dirty,
            had_replay: self.submit_state.has_cb_replay(),
            deposit_resolutions: HashMap::new(),
            deposit_claims: HashMap::new(),
        })
    }

    /// Place the executed IR's temporaries on pool storage and track what it binds.
    fn lower_temporaries(&mut self, hold_until: Option<crate::timeline::TimelineValue>) -> Result<(), GoldyError> {
        let (ir, uses) = match self.fusion.plan_mut() {
            Some(plan) => (&mut plan.ir, &plan.temporary_uses),
            None => (&mut self.desc.ir, &self.desc.temporary_uses),
        };
        if uses.is_empty() && self.temporary_storage.backing_count() == 0 {
            return Ok(());
        }
        let lowered = self
            .temporary_storage
            .lower(&self.ctx, ir, uses, &self.desc.temporaries, hold_until)?;
        for resource in lowered.released {
            self.desc.forget_stamp(resource);
        }
        for (resource, stamp) in lowered.bound {
            self.desc.register_stamp_parts(resource, stamp);
        }
        Ok(())
    }

    fn realize_matmul_nodes(&mut self) -> Result<(), GoldyError> {
        use crate::ops::matmul::MatMulFallback;
        for kind in [
            MatMulFallback::Gemm,
            MatMulFallback::Gemv,
            MatMulFallback::GemvPanel,
            MatMulFallback::GemmRowPanel,
            MatMulFallback::GemvBf16,
            MatMulFallback::GemmBf16,
            MatMulFallback::GemvIndexed,
            MatMulFallback::GemvBlock,
        ] {
            let pending = |n: &TaskNode| {
                matches!(
                    &n.kind,
                    NodeKind::MatMul(node)
                        if !node.native && node.fallback == kind && node.fallback_pipeline.is_none()
                )
            };
            if !self.desc.ir.nodes.iter().any(pending) {
                continue;
            }
            let pipeline =
                self.ctx
                    .shared_kernels()
                    .stdlib_matmul_f32(self.ctx.runtime(), kind, self.arithmetic_policy())?;
            let handle = pipeline.handle;
            self.intern_compute_pipeline(&pipeline);
            for node in &mut self.desc.ir.nodes {
                if pending(node) {
                    if let NodeKind::MatMul(matmul) = &mut node.kind {
                        matmul.fallback_pipeline = Some(handle);
                    }
                }
            }
        }
        Ok(())
    }

    fn teardown_replay_if_disabled(&mut self, had_replay: bool) {
        if had_replay && !self.submit_state.has_cb_replay() {
            use crate::task_graph::cross_submit::clear_scheme_topology_registration;
            clear_scheme_topology_registration(self.scheme_id, &self.prev_topology_parcels);
            self.prev_topology_parcels.clear();
            self.topology_dirty.store(false, Ordering::Release);
        }
    }

    fn stamp_deposits_and_cpu(&mut self, tv: TimelineValue) {
        self.stamp_cpu_dispatches(tv);
    }

    fn claim_deposits_into(&mut self, prep: &mut IrSubmitPrep) -> Result<(), GoldyError> {
        let referenced = self.ensure_submit_static().deposit_ids.clone();
        for id in referenced {
            let binding =
                self.desc.deposits.get(id as usize).ok_or_else(|| {
                    GoldyError::Backend(anyhow::anyhow!("submit: IR references unknown Deposit({id})"))
                })?;
            let handle = binding
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
                .ok_or_else(|| {
                    GoldyError::Backend(anyhow::anyhow!("submit: Deposit({id}) was not written before submit"))
                })?;
            let claim = DepositClaim::new(handle, binding.capacity, Arc::clone(&binding.pool));
            prep.deposit_resolutions.insert(id, claim.resolved());
            prep.deposit_claims.insert(id, Some(claim));
        }
        Ok(())
    }

    fn finish_ir_submit_bookkeeping(
        &mut self,
        tv: TimelineValue,
        part_result: &crate::task_graph::PartitionSubmitResult,
        prep: &IrSubmitPrep,
    ) {
        self.ctx.advance_high_water_timeline(tv);
        self.dirty = SchemeDirty::Clean;

        let structurally_dirty = prep.structurally_dirty;
        let params_dirty = prep.params_dirty;
        let topo_dirty = prep.topo_dirty;
        if prep.ir_clean {
            self.stats.clean_submits += 1;
        }
        self.specialization.end_submit();
        self.fusion.end_submit();
        // Standalone upload partitions never increment `PartitionSubmitResult.records`,
        // but the first submit after IR mutation still counts as a scheme record.
        // Params-only mutation also counts: at least one partition typically re-records,
        // and Metal (no CB retention) still needs a visible records bump.
        let retention_recorded = part_result.records > 0;
        let recorded = retention_recorded || structurally_dirty || params_dirty;
        // Topology edges exist to invalidate baked barriers in retained CBs — only
        // (re)register when CB replay is enabled and we actually recorded.
        let on_record_path =
            self.submit_state.has_cb_replay() && (structurally_dirty || topo_dirty || retention_recorded);

        if on_record_path {
            use crate::task_graph::cross_submit::reregister_scheme_topology;
            let net = &self
                .submit_static
                .as_ref()
                .expect("submit static analysis prepared before submission")
                .net_access;
            self.prev_topology_parcels = reregister_scheme_topology(
                net,
                self.desc.resource_stamps(),
                &self.prev_topology_parcels,
                self.scheme_id,
                self.ctx.backend_handle(),
                &self.topology_dirty,
            );
        }

        if recorded {
            self.stats.records += 1;
            if topo_dirty && !structurally_dirty {
                self.stats.topology_records += 1;
            }
            if topo_dirty {
                self.topology_dirty.store(false, Ordering::Release);
            }
        }
        // Params-dirty submits often mix a re-record with retained-partition hits.
        // Count those hits even when `recorded` is true (`params_dirty` always is).
        // Require an actual partition-level cache hit. `all_from_cache()` is also
        // true when CB replay is disabled (fresh encodes leave `records == 0`),
        // and those must not count as retention hits.
        if part_result.resubmit_hits > 0 {
            #[cfg(not(feature = "metal"))]
            {
                self.stats.resubmit_hits += 1;
            }
        }
        self.stats.retained_evictions += self.submit_state.take_retained_evictions();

        if structurally_dirty || topo_dirty || params_dirty {
            tracing::debug!(
                target: "goldy::scheme",
                scheme_id = self.scheme_id,
                structurally_dirty,
                params_dirty,
                topo_dirty,
                partition_records = part_result.records,
                partition_resubmits = part_result.resubmit_hits,
                scheme_recorded = recorded,
                "submit dirty"
            );
        } else {
            tracing::debug!(
                target: "goldy::scheme",
                scheme_id = self.scheme_id,
                partition_records = part_result.records,
                partition_resubmits = part_result.resubmit_hits,
                scheme_recorded = recorded,
                all_partitions_from_cache = {
                    #[cfg(feature = "graphics")]
                    {
                        part_result.all_from_cache()
                    }
                    #[cfg(not(feature = "graphics"))]
                    {
                        part_result.records == 0
                    }
                },
                "submit clean (not dirty)"
            );
        }
    }

    /// Submit the scheme: resubmit the retained command list when clean, re-record when dirty.
    ///
    /// On a clean resubmit, bound parcels' reference tables are stamped with the new
    /// timeline value, keeping the context transient pool's reuse gates correct across
    /// retained submissions.
    ///
    /// When present exchange transactions are recorded and no early acquire was supplied,
    /// swapchain drawables are acquired lazily — after non-present partitions have been
    /// submitted — and stored on the returned [`Submission`] for [`Transaction::claim`].
    ///
    /// Per-partition command-buffer reuse legality (Vulkan `SIMULTANEOUS_USE`, DX12
    /// non-reset retained allocators) is enforced in the IR submit loop — no whole-scheme
    /// CPU wait here.
    #[cfg(feature = "graphics")]
    pub fn submit(&mut self) -> Result<Submission, GoldyError> {
        self.submit_with_acquired_presents(Vec::new())
    }

    #[cfg(not(feature = "graphics"))]
    pub fn submit(&mut self) -> Result<Submission, GoldyError> {
        self.submit_without_presents()
    }

    /// Like [`Self::submit`], but uses pre-acquired swapchain drawables.
    ///
    /// `acquired` must be empty (deferred acquire) or contain one entry per present
    /// grant, in grant order, with matching lease ids. Consumed claims are moved onto
    /// the [`Submission`]; leftovers are cancelled on drop.
    #[cfg(feature = "graphics")]
    pub fn submit_with_acquired_presents(
        &mut self,
        mut acquired: Vec<AcquiredPresent>,
    ) -> Result<Submission, GoldyError> {
        let mut prep = self.prepare_ir_submit()?;
        self.claim_deposits_into(&mut prep)?;
        let mut deposit_claims = std::mem::take(&mut prep.deposit_claims);

        validate_present_exchange_bindings(executed_ir(&self.desc, &self.fusion), &self.desc.present_transactions)?;
        if let Some(msg) = self.record_errors.first() {
            return Err(GoldyError::Validation(msg.clone()));
        }
        if prep.structurally_dirty {
            crate::task_graph::validate::validate_graph_with_prior_built_accels(
                executed_ir(&self.desc, &self.fusion),
                &self.desc.prior_built_accels,
                self.ctx.runtime().validation(),
            )?;
        }

        let submit_result = {
            let grant_count = self.desc.present_transactions.len();
            let mut present_slots = Vec::with_capacity(grant_count);
            // Fixed-size slots indexed by grant order so partial acquires leave holes
            // rather than shifting later bindings.
            let surface_frames: Vec<Mutex<Option<crate::surface::Frame>>> =
                (0..grant_count).map(|_| Mutex::new(None)).collect();
            // Parallel to surface_frames: generation snapshotted at acquire.
            let surface_generations: Vec<std::sync::Mutex<u64>> =
                (0..grant_count).map(|_| std::sync::Mutex::new(0)).collect();
            // Snapshot grant pools so the deferred-acquire closure does not borrow `self`
            // across the mutable `submit_state` call below.
            let present_grant_pools: Vec<(u32, Arc<crate::swapchain_pool::SwapchainPoolInner>, u32)> = self
                .desc
                .present_transactions
                .iter()
                .map(|g| (g.binding_id, Arc::clone(&g.pool), g.pool_lease_id))
                .collect();
            let binding_to_idx: std::collections::HashMap<u32, usize> = present_grant_pools
                .iter()
                .enumerate()
                .map(|(i, (id, _, _))| (*id, i))
                .collect();
            let acquire_ctx = self.ctx.clone();

            if !acquired.is_empty() {
                if acquired.len() != present_grant_pools.len() {
                    return Err(GoldyError::Backend(anyhow::anyhow!(
                        "submit_with_acquired_presents: got {} acquired presents, scheme has {} present grants",
                        acquired.len(),
                        present_grant_pools.len()
                    )));
                }
                // Validate every claim before converting any to Frame. A mid-loop
                // Err after into_parts() would drop Frame and implicitly present.
                for ((binding_id, pool, pool_lease_id), claim) in present_grant_pools.iter().zip(acquired.iter()) {
                    if !std::sync::Arc::ptr_eq(claim.pool(), pool) || claim.lease_id() != *pool_lease_id {
                        return Err(GoldyError::Backend(anyhow::anyhow!(
                            "submit_with_acquired_presents: lease provenance mismatch \
                             (binding {}, expected pool-local {}, claim pool-local {})",
                            binding_id,
                            pool_lease_id,
                            claim.lease_id()
                        )));
                    }
                }
                for ((binding_id, _, _), claim) in present_grant_pools.iter().zip(acquired.drain(..)) {
                    let idx = binding_to_idx[binding_id];
                    let (_lease_id, _pool, slot_id, generation, handle, uav_index, surface_frame) = claim.into_parts();
                    present_slots.push(ResolvedPresentSlot {
                        binding_id: *binding_id,
                        generation,
                        slot_id,
                        handle,
                        uav_index,
                    });
                    *surface_frames[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(surface_frame);
                    *surface_generations[idx].lock().unwrap_or_else(|e| e.into_inner()) = generation;
                }
            }

            let _tz = crate::tracy_zone!("scheme.submit.pipelined");
            let mut partial = crate::task_graph::PartitionSubmitResult::default();
            let mut partial_tv = self.ctx.gpu_progress();
            let result = {
                // Deferred acquire: run Surface::begin (DXGI wait) only for bindings
                // needed by the upcoming present partition that are not yet resolved.
                let mut deferred_acquire = |needed: &[u32],
                                            slots: &mut Vec<ResolvedPresentSlot>|
                 -> anyhow::Result<()> {
                    for &binding_id in needed {
                        let idx = *binding_to_idx.get(&binding_id).ok_or_else(|| {
                            anyhow::anyhow!("deferred present acquire: unknown binding id {binding_id}")
                        })?;
                        let (_, pool, _) = &present_grant_pools[idx];
                        let (slot_id, generation, surface_frame, uav_index, handle) = SwapchainPool::acquire_slot(pool)
                            .map_err(|e| anyhow::anyhow!("{}", acquire_ctx.classify(e)))?;
                        slots.push(ResolvedPresentSlot {
                            binding_id,
                            generation,
                            slot_id,
                            handle,
                            uav_index,
                        });
                        *surface_frames[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(surface_frame);
                        *surface_generations[idx].lock().unwrap_or_else(|e| e.into_inner()) = generation;
                    }
                    Ok(())
                };
                let deferred: Option<&mut DeferredPresentAcquire<'_>> =
                    if present_grant_pools.is_empty() || !present_slots.is_empty() {
                        None
                    } else {
                        Some(&mut deferred_acquire)
                    };
                self.submit_state.submit_pipelined_and_retain_with_presents(
                    &self.ctx,
                    executed_ir(&self.desc, &self.fusion),
                    &mut present_slots,
                    deferred,
                    &prep.deposit_resolutions,
                    &mut deposit_claims,
                    self.desc.resource_stamps(),
                    &self.desc.stamp_targets,
                    prep.ir_clean,
                    &mut partial,
                    &mut partial_tv,
                    &self.desc.cpu_dispatches,
                )
            };
            self.teardown_replay_if_disabled(prep.had_replay);
            match result {
                Ok(ok) => Ok((ok, surface_frames, surface_generations, partial)),
                Err(e) => {
                    crate::exchange::park_unconsumed_deposit_claims(&mut deposit_claims, partial_tv);
                    Err((e, surface_frames, partial, partial_tv))
                }
            }
        };

        let ((tv, part_result), surface_frames, surface_generations, _partial) = match submit_result {
            Ok(ok) => ok,
            Err((e, surface_frames, partial, partial_tv)) => {
                self.stamp_cpu_dispatches(partial_tv);
                return Err(self.cleanup_failed_present_submit(e, surface_frames, &partial, partial_tv));
            }
        };

        self.stamp_deposits_and_cpu(tv);

        // Stamp each acquired frame with the timeline of the partition that wrote it.
        for (binding_id, binding_tv) in &part_result.present_binding_tvs {
            if let Some(idx) = self
                .desc
                .present_transactions
                .iter()
                .position(|g| g.binding_id == *binding_id)
            {
                if let Ok(mut slot) = surface_frames[idx].lock() {
                    if let Some(frame) = slot.as_mut() {
                        frame.note_submit_timeline(*binding_tv);
                    }
                }
            }
        }

        self.finish_ir_submit_bookkeeping(tv, &part_result, &prep);

        let present_resolvers = claim_present_easement_promises(
            executed_ir(&self.desc, &self.fusion),
            &self.desc.present_transactions,
            self.desc.resource_stamps(),
        );
        let claim_generations: Vec<u64> = surface_generations
            .into_iter()
            .map(|m| *m.lock().unwrap_or_else(|e| e.into_inner()))
            .collect();
        let submission = self.finish_submit_frame(tv, surface_frames, claim_generations, present_resolvers)?;
        Ok(submission)
    }

    #[cfg(not(feature = "graphics"))]
    fn submit_without_presents(&mut self) -> Result<Submission, GoldyError> {
        let mut prep = self.prepare_ir_submit()?;
        self.claim_deposits_into(&mut prep)?;
        let mut deposit_claims = std::mem::take(&mut prep.deposit_claims);
        if let Some(msg) = self.record_errors.first() {
            return Err(GoldyError::Validation(msg.clone()));
        }
        if prep.structurally_dirty {
            crate::task_graph::validate::validate_graph_with_prior_built_accels(
                executed_ir(&self.desc, &self.fusion),
                &self.desc.prior_built_accels,
                self.ctx.runtime().validation(),
            )?;
        }
        let mut present_slots = Vec::new();
        let mut partial = crate::task_graph::PartitionSubmitResult::default();
        let mut partial_tv = self.ctx.gpu_progress();
        let (tv, part_result) = self
            .submit_state
            .submit_pipelined_and_retain_with_presents(
                &self.ctx,
                executed_ir(&self.desc, &self.fusion),
                &mut present_slots,
                None,
                &prep.deposit_resolutions,
                &mut deposit_claims,
                self.desc.resource_stamps(),
                &self.desc.stamp_targets,
                prep.ir_clean,
                &mut partial,
                &mut partial_tv,
                &self.desc.cpu_dispatches,
            )
            .map_err(|e| {
                crate::exchange::park_unconsumed_deposit_claims(&mut deposit_claims, partial_tv);
                self.stamp_cpu_dispatches(partial_tv);
                self.ctx.advance_high_water_timeline(partial_tv);
                self.ctx.classify(e)
            })?;

        self.teardown_replay_if_disabled(prep.had_replay);
        self.stamp_deposits_and_cpu(tv);
        self.finish_ir_submit_bookkeeping(tv, &part_result, &prep);
        self.finish_submit(tv)
    }

    /// Settle high-water, source WAR, and present frames after a mid-submit failure.
    ///
    /// Bindings whose present partition already ran get an unpublished claim discarded
    /// at their copy timeline. Acquired but unsubmitted frames are cancelled. Never-
    /// acquired slots are left alone.
    #[cfg(feature = "graphics")]
    fn cleanup_failed_present_submit(
        &self,
        e: anyhow::Error,
        surface_frames: Vec<Mutex<Option<crate::surface::Frame>>>,
        partial: &crate::task_graph::PartitionSubmitResult,
        partial_tv: TimelineValue,
    ) -> GoldyError {
        self.ctx.advance_high_water_timeline(partial_tv);

        for (grant, frame_mutex) in self.desc.present_transactions.iter().zip(surface_frames) {
            let submitted_tv = partial
                .present_binding_tvs
                .iter()
                .find(|(id, _)| *id == grant.binding_id)
                .map(|(_, tv)| *tv);
            let mut slot = frame_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
            let Some(mut frame) = slot.take() else {
                continue;
            };
            if let Some(tv) = submitted_tv {
                frame.note_submit_timeline(tv);
                let (promise, resolver) = TimelinePromise::new();
                for stamp in present_easement_source_stamps(
                    executed_ir(&self.desc, &self.fusion),
                    grant.binding_id,
                    self.desc.resource_stamps(),
                ) {
                    stamp.push_pending(promise.clone());
                }
                resolver.resolve(tv);
                // Referenced drawable: discard without present (same as claim.discard).
                let claim = crate::exchange::SurfaceClaimImpl::new(frame);
                let _ = crate::exchange::ClaimImpl::discard(Box::new(claim));
            } else {
                // Acquired for a partition that never submitted — unsubmitted cancel.
                frame.cancel();
            }
        }

        self.ctx.classify(e)
    }

    #[cfg(feature = "graphics")]
    fn finish_submit_frame(
        &mut self,
        tv_dispatch: TimelineValue,
        present_frames: Vec<Mutex<Option<crate::surface::Frame>>>,
        claim_generations: Vec<u64>,
        present_resolvers: Vec<Mutex<Option<PromiseResolver>>>,
    ) -> Result<Submission, GoldyError> {
        // Resolve source WAR from the known copy/present-partition timeline immediately.
        // Claim consumption waits for presentation independently; it must not gate source reuse.
        let mut present_claims = Vec::with_capacity(present_frames.len());
        let claim_bindings: Vec<u32> = self.desc.present_transactions.iter().map(|g| g.binding_id).collect();
        debug_assert_eq!(
            claim_bindings.len(),
            present_frames.len(),
            "present transaction count must match acquired frames"
        );
        debug_assert_eq!(
            claim_bindings.len(),
            claim_generations.len(),
            "present transaction count must match claim generations"
        );
        for (frame_mutex, resolver_mutex) in present_frames.into_iter().zip(present_resolvers) {
            let frame = frame_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
            let resolver = resolver_mutex.into_inner().unwrap_or_else(|e| e.into_inner());
            if let Some(resolver) = resolver {
                match frame.as_ref().and_then(|f| f.submit_timeline()).filter(|&tv| tv != 0) {
                    Some(tv) => resolver.resolve(tv),
                    // No usable copy timeline: abandon so the next writer is not blocked forever.
                    None => drop(resolver),
                }
            }
            let claim = frame
                .map(|f| Box::new(crate::exchange::SurfaceClaimImpl::new(f)) as Box<dyn crate::exchange::ClaimImpl>);
            present_claims.push(Mutex::new(claim));
        }

        self.finish_submit(tv_dispatch, present_claims, claim_bindings, claim_generations)
    }

    fn finish_submit(
        &mut self,
        tv_dispatch: TimelineValue,
        #[cfg(feature = "graphics")] present_claims: Vec<Mutex<Option<Box<dyn crate::exchange::ClaimImpl>>>>,
        #[cfg(feature = "graphics")] claim_bindings: Vec<u32>,
        #[cfg(feature = "graphics")] claim_generations: Vec<u64>,
    ) -> Result<Submission, GoldyError> {
        Ok(Submission {
            handle: SubmissionHandle {
                core: Arc::new(SubmissionCore {
                    scheme_id: self.scheme_id,
                    timeline: tv_dispatch,
                }),
            },
            ctx: self.ctx.clone(),
            #[cfg(feature = "graphics")]
            present_claims,
            #[cfg(feature = "graphics")]
            claim_bindings,
            #[cfg(feature = "graphics")]
            claim_generations,
        })
    }

    /// Map a pool-local [`PresentLease`] to a scheme-unique present binding id.
    ///
    /// Two leases from different pools that both use local id `0` receive distinct
    /// binding ids. Reusing the same lease returns the same binding.
    #[cfg(feature = "graphics")]
    fn intern_present_binding(&mut self, lease: &PresentLease) -> u32 {
        for (i, binding) in self.desc.present_bindings.iter().enumerate() {
            if Arc::ptr_eq(&binding.pool, &lease.pool) && binding.pool_lease_id == lease.id {
                return i as u32;
            }
        }
        let id = self.desc.present_bindings.len() as u32;
        self.desc.present_bindings.push(PresentBinding {
            pool: Arc::clone(&lease.pool),
            pool_lease_id: lease.id,
        });
        id
    }

    /// True when this scheme already has a present exchange transaction for `lease`.
    #[cfg(feature = "graphics")]
    pub(crate) fn has_present_transaction_for(&self, lease: &PresentLease) -> bool {
        self.desc.present_bindings.iter().enumerate().any(|(i, binding)| {
            Arc::ptr_eq(&binding.pool, &lease.pool)
                && binding.pool_lease_id == lease.id
                && self.desc.present_transactions.iter().any(|t| t.binding_id == i as u32)
        })
    }

    /// Record a present exchange over a swapchain lease and return its transaction.
    ///
    /// Metadata-only: does not append IR nodes or touch the drawable. Real
    /// [`PresentLease`] bindings in dispatch/copy nodes determine deferred acquire,
    /// ordering, and settlement. Called by [`crate::SurfaceExchange`] bind helpers.
    /// Calling twice for the same lease reuses the existing transaction rather than
    /// creating a second claim slot.
    #[cfg(feature = "graphics")]
    pub(crate) fn register_present_exchange(&mut self, lease: &PresentLease) -> Transaction {
        let binding_id = self.intern_present_binding(lease);
        let generation = lease.generation_handle();
        let present_idx = if let Some((idx, _)) = self
            .desc
            .present_transactions
            .iter()
            .enumerate()
            .find(|(_, t)| t.binding_id == binding_id)
        {
            idx as u32
        } else {
            self.mark_structure_dirty();
            let present_idx = self.desc.present_transactions.len() as u32;
            self.desc.present_transactions.push(PresentTransactionInfo {
                binding_id,
                pool: Arc::clone(&lease.pool),
                pool_lease_id: lease.id,
            });
            present_idx
        };
        Transaction {
            scheme_id: self.scheme_id,
            key: ClaimKey::Present { present_idx },
            binding_id,
            generation,
        }
    }

    /// Copy an offscreen render target into a present lease drawable.
    #[cfg(feature = "graphics")]
    pub fn copy_to_present(&mut self, src: &Lease<LeaseRenderTarget>, dst: &PresentLease) {
        self.mark_structure_dirty();
        let binding_id = self.intern_present_binding(dst);
        let handle = self.intern_rt(src).backend_handle();
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "copy_to_present".into(),
            bindings: vec![
                ResourceBinding {
                    resource: ResourceId::RenderTarget(handle),
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: ResourceId::PresentLease(binding_id),
                    access: NodeAccess::Overwrite,
                },
            ],
            kind: NodeKind::CopyRenderTarget {
                src: handle,
                dst: ResourceId::PresentLease(binding_id),
            },
        });
    }

    /// Copy a texture (UAV-writable parcel) into a present lease drawable.
    ///
    /// Copy a texture into a present lease (swapchain drawable).
    /// but targets a scheme [`PresentLease`] instead of the task-graph swapchain output.
    ///
    /// Record this after all compute nodes that write `src`. The present slot is
    /// resolved by [`Self::submit`] at acquire time — the same partition-slot-key
    /// mechanism used by [`Self::copy_to_present`].
    #[cfg(feature = "graphics")]
    pub fn copy_texture_to_present(&mut self, src: &crate::Texture, dst: &PresentLease) {
        self.mark_structure_dirty();
        let binding_id = self.intern_present_binding(dst);
        let src_h = src.gpu_handle();
        let stamp = src.whole().stamp_handle();
        self.desc.register_stamp_parts(ResourceId::Texture(src_h), stamp);
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "copy_texture_to_present".into(),
            bindings: vec![
                ResourceBinding {
                    resource: ResourceId::Texture(src_h),
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: ResourceId::PresentLease(binding_id),
                    access: NodeAccess::Overwrite,
                },
            ],
            kind: NodeKind::CopyTexture {
                src: src_h,
                dst: ResourceId::PresentLease(binding_id),
                dst_buffer_layout: None,
            },
        });
    }

    /// Full-texture GPU copy between two textures (same size and format).
    ///
    /// `src` needs [`TextureFlags::COPY_SRC`]; `dst` needs [`TextureFlags::COPY_DST`].
    /// Convenience wrapper around [`Self::copy_texture_region`].
    pub fn copy_texture(&mut self, src: &crate::Texture, dst: &crate::Texture) -> Result<(), GoldyError> {
        if src.width() != dst.width() || src.height() != dst.height() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture: size mismatch {}x{} → {}x{}",
                src.width(),
                src.height(),
                dst.width(),
                dst.height()
            )));
        }
        self.copy_texture_region(src, 0, 0, dst, 0, 0, src.width(), src.height())
    }

    /// Copy a rectangular texel region from `src` into `dst`.
    ///
    /// Formats must match. The region must be non-empty and in-bounds on both textures.
    /// Same-texture overlapping copies are rejected. `src` needs [`TextureFlags::COPY_SRC`];
    /// `dst` needs [`TextureFlags::COPY_DST`].
    #[allow(clippy::too_many_arguments)]
    pub fn copy_texture_region(
        &mut self,
        src: &crate::Texture,
        src_x: u32,
        src_y: u32,
        dst: &crate::Texture,
        dst_x: u32,
        dst_y: u32,
        width: u32,
        height: u32,
    ) -> Result<(), GoldyError> {
        if width == 0 || height == 0 {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture_region: extent must be non-zero (got {width}x{height})"
            )));
        }
        if src.format() != dst.format() {
            return Err(GoldyError::Validation(format!(
                "copy_texture_region: format mismatch {:?} → {:?}. \
                 hint: copies require identical TextureFormat on src and dst; \
                 convert in a compute/render pass if you need a format change.",
                src.format(),
                dst.format()
            )));
        }
        if !src.flags().contains(TextureFlags::COPY_SRC) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture_region: source requires TextureFlags::COPY_SRC"
            )));
        }
        if !dst.flags().contains(TextureFlags::COPY_DST) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture_region: destination requires TextureFlags::COPY_DST"
            )));
        }
        let src_x_end = src_x
            .checked_add(width)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_texture_region: src x+width overflow")))?;
        let src_y_end = src_y
            .checked_add(height)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_texture_region: src y+height overflow")))?;
        let dst_x_end = dst_x
            .checked_add(width)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_texture_region: dst x+width overflow")))?;
        let dst_y_end = dst_y
            .checked_add(height)
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_texture_region: dst y+height overflow")))?;
        if src_x_end > src.width() || src_y_end > src.height() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture_region: src region {}x{} at ({},{}) exceeds {}x{}",
                width,
                height,
                src_x,
                src_y,
                src.width(),
                src.height()
            )));
        }
        if dst_x_end > dst.width() || dst_y_end > dst.height() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_texture_region: dst region {}x{} at ({},{}) exceeds {}x{}",
                width,
                height,
                dst_x,
                dst_y,
                dst.width(),
                dst.height()
            )));
        }
        let src_h = src.gpu_handle();
        let dst_h = dst.gpu_handle();
        if src_h == dst_h {
            let src_rect = (src_x, src_y, src_x_end, src_y_end);
            let dst_rect = (dst_x, dst_y, dst_x_end, dst_y_end);
            let overlap = src_rect.0 < dst_rect.2
                && dst_rect.0 < src_rect.2
                && src_rect.1 < dst_rect.3
                && dst_rect.1 < src_rect.3;
            if overlap {
                return Err(GoldyError::Backend(anyhow::anyhow!(
                    "copy_texture_region: overlapping same-texture copies are not supported"
                )));
            }
        }

        self.mark_structure_dirty();
        self.desc
            .register_stamp_parts(ResourceId::Texture(src_h), src.whole().stamp_handle());
        self.desc
            .register_stamp_parts(ResourceId::Texture(dst_h), dst.whole().stamp_handle());
        let full_dst = dst_x == 0 && dst_y == 0 && width == dst.width() && height == dst.height();
        let dst_access = if full_dst {
            NodeAccess::Overwrite
        } else {
            NodeAccess::Write
        };
        // Full-texture copies keep the compact `CopyTexture` node (and its present/readback
        // variants). Partial copies use `CopyTextureRegion`.
        if full_dst && src_x == 0 && src_y == 0 && width == src.width() && height == src.height() {
            self.desc.ir.nodes.push(TaskNode {
                group: None,
                label: "copy_texture".into(),
                bindings: vec![
                    ResourceBinding {
                        resource: ResourceId::Texture(src_h),
                        access: NodeAccess::Read,
                    },
                    ResourceBinding {
                        resource: ResourceId::Texture(dst_h),
                        access: NodeAccess::Overwrite,
                    },
                ],
                kind: NodeKind::CopyTexture {
                    src: src_h,
                    dst: ResourceId::Texture(dst_h),
                    dst_buffer_layout: None,
                },
            });
        } else {
            self.desc.ir.nodes.push(TaskNode {
                group: None,
                label: "copy_texture_region".into(),
                bindings: vec![
                    ResourceBinding {
                        resource: ResourceId::Texture(src_h),
                        access: NodeAccess::Read,
                    },
                    ResourceBinding {
                        resource: ResourceId::Texture(dst_h),
                        access: dst_access,
                    },
                ],
                kind: NodeKind::CopyTextureRegion {
                    src: src_h,
                    dst: dst_h,
                    src_x,
                    src_y,
                    dst_x,
                    dst_y,
                    width,
                    height,
                },
            });
        }
        Ok(())
    }

    /// Copy an offscreen render target into a texture deed parcel (for CPU readback via
    /// `(&mut submission >> &texture).take()`).
    ///
    /// The destination must be a texture parcel with [`TextureFlags::COPY_DST`], homed on
    /// this scheme's context, and matching the render target's width, height, and format.
    #[cfg(feature = "graphics")]
    pub fn copy_to_texture(&mut self, src: &Lease<LeaseRenderTarget>, dst: &Parcel) -> Result<(), GoldyError> {
        self.intern_lease(&src.inner);
        let src_rt = src.rt();
        if !dst.is_homed_on(&self.ctx) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "parcel home device does not match scheme context"
            )));
        }
        dst.texture_handle()
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_to_texture requires texture parcel")))?;
        let (width, height, format, _, flags) = dst
            .texture_descriptor()
            .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("copy_to_texture requires texture parcel")))?;
        if !flags.contains(TextureFlags::COPY_DST) {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_to_texture requires TextureFlags::COPY_DST"
            )));
        }
        if width == 0 || height == 0 {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_to_texture requires non-zero texture dimensions"
            )));
        }
        if width != src_rt.width() || height != src_rt.height() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_to_texture: texture {width}x{height} does not match render target {}x{}",
                src_rt.width(),
                src_rt.height()
            )));
        }
        if format != src_rt.format() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "copy_to_texture: texture format {format:?} does not match render target {:?}",
                src_rt.format()
            )));
        }

        let src_handle = src_rt.backend_handle();
        self.mark_structure_dirty();
        self.desc.register_parcel_stamp(dst);
        let dst_resource = dst.resource_id();
        self.desc.ir.nodes.push(TaskNode {
            group: None,
            label: "copy_to_texture".into(),
            bindings: vec![
                ResourceBinding {
                    resource: ResourceId::RenderTarget(src_handle),
                    access: NodeAccess::Read,
                },
                ResourceBinding {
                    resource: dst_resource,
                    access: NodeAccess::Overwrite,
                },
            ],
            kind: NodeKind::CopyRenderTarget {
                src: src_handle,
                dst: dst_resource,
            },
        });
        Ok(())
    }

    /// Begin recording an offscreen render pass on this scheme.
    #[cfg(feature = "graphics")]
    pub fn render_pass<'a>(
        &'a mut self,
        label: impl Into<crate::SchemeLabel>,
        rt: &Lease<LeaseRenderTarget>,
        color_load: crate::types::TargetLoad,
    ) -> SchemeRenderPassBuilder<'a> {
        self.mark_structure_dirty();
        let handle = self.intern_rt(rt).backend_handle();
        let access = if color_load.overwrites() {
            NodeAccess::Overwrite
        } else {
            NodeAccess::Write
        };
        SchemeRenderPassBuilder {
            scheme: self,
            label: label.into(),
            target: handle,
            color_load,
            bindings: vec![ResourceBinding {
                resource: ResourceId::RenderTarget(handle),
                access,
            }],
            commands: Vec::new(),
            pending_push_constants: Vec::new(),
            pending_named: HashMap::new(),
        }
    }
}

impl Scheme {
    /// Number of IR nodes recorded in the scheme.
    ///
    /// Intended for tests and debug tooling only. Do **not** use for synchronisation.
    #[doc(hidden)]
    pub fn ir_node_count(&self) -> usize {
        self.desc.ir.nodes.len()
    }

    /// Recorded task-graph nodes (tests / diagnostics only).
    #[doc(hidden)]
    pub fn ir_nodes(&self) -> &[crate::task_graph::TaskNode] {
        &self.desc.ir.nodes
    }

    /// True when the IR contains a copy-to-present blit node.
    #[cfg(feature = "graphics")]
    #[doc(hidden)]
    pub fn test_has_copy_render_target_to_present(&self) -> bool {
        use crate::task_graph::{NodeKind, ResourceId};
        self.desc.ir.nodes.iter().any(|node| {
            matches!(
                &node.kind,
                NodeKind::CopyRenderTarget { dst, .. }
                    if matches!(dst, ResourceId::PresentLease(_))
            )
        })
    }

    /// True when any dispatch node binds a present lease.
    #[cfg(feature = "graphics")]
    #[doc(hidden)]
    pub fn test_has_present_lease_dispatch_binding(&self) -> bool {
        use crate::task_graph::ResourceId;
        self.desc.ir.nodes.iter().any(|node| {
            node.bindings
                .iter()
                .any(|b| matches!(b.resource, ResourceId::PresentLease(_)))
        })
    }

    /// Test/telemetry: number of physical staging backings last used by this deposit.
    #[doc(hidden)]
    pub fn deposit_parcel_count(&self, deposit: &crate::exchange::DepositTransaction) -> usize {
        self.ctx.deposit_pool().count_for_affinity(deposit.inner.affinity)
    }

    /// Test helper: mark this deposit's last parked backing as still in flight at `tv`.
    #[doc(hidden)]
    pub fn test_mark_deposit_inflight(&mut self, deposit: &crate::exchange::DepositTransaction, tv: TimelineValue) {
        self.ctx
            .deposit_pool()
            .mark_affinity_inflight(deposit.inner.affinity, tv);
    }

    /// Test helper: physical handles last used by this deposit.
    #[doc(hidden)]
    pub fn test_deposit_handles(&self, deposit: &crate::exchange::DepositTransaction) -> Vec<BufferHandle> {
        self.ctx.deposit_pool().handles_for_affinity(deposit.inner.affinity)
    }

    /// Test helper: number of retained CB slot variants across all partitions.
    #[doc(hidden)]
    pub fn test_retained_slot_variant_count(&self) -> usize {
        self.submit_state.retained_slot_variant_count()
    }

    /// Test helper: whether a CB replay ledger is attached.
    #[doc(hidden)]
    pub fn test_has_cb_replay(&self) -> bool {
        self.submit_state.has_cb_replay()
    }
}

impl Drop for Scheme {
    fn drop(&mut self) {
        use crate::task_graph::cross_submit::clear_scheme_topology_registration;
        clear_scheme_topology_registration(self.scheme_id, &self.prev_topology_parcels);

        let hw = self.ctx.high_water_timeline();
        let progress = self.ctx.gpu_progress();
        // Skip when already retired: wait_until → finish_timeline_wait used to flush the
        // submission worker even when progress >= hw, deadlocking multi-window teardown.
        if hw > 0 && progress < hw {
            let _ = self.ctx.wait_until(hw);
        }
        self.submit_state.release_backend_retained_graphs(&self.ctx);

        let ctx = self.ctx.clone();
        for binding in std::mem::take(&mut self.desc.deposits) {
            binding.discard_pending();
        }
        for exec in std::mem::take(&mut self.desc.cpu_dispatches) {
            exec.release(&ctx);
        }
        self.temporary_storage.release_all(&ctx);
        // Interned lease Arcs drop here (after wait_until). Pool return is in
        // `LeaseInner::drop` when the last clone — including the caller's `Lease` — is gone.
        let _interned = std::mem::take(&mut self.desc.interned_leases);
        let _constants = std::mem::take(&mut self.desc.record_constants);
        let _pipelines = std::mem::take(&mut self.desc.interned_pipelines);
    }
}

pub(crate) fn node_access_to_resource_access(access: NodeAccess) -> ResourceAccess {
    match access {
        NodeAccess::Read => ResourceAccess::Read,
        NodeAccess::Write | NodeAccess::Overwrite => ResourceAccess::Write,
        NodeAccess::ReadWrite => ResourceAccess::ReadWrite,
    }
}

const DISPATCH_SHAPE_BYTE_SIZE: u64 = std::mem::size_of::<DispatchShape>() as u64;
const DISPATCH_SHAPE_STRIDE: u32 = DISPATCH_SHAPE_BYTE_SIZE as u32;

fn validate_dispatch_shape_parcel(parcel: &Parcel) -> Result<u64, GoldyError> {
    if parcel.buffer_handle().is_none() {
        return Err(GoldyError::Backend(anyhow::anyhow!(
            "dispatch(shape parcel): requires a buffer parcel holding a DispatchShape"
        )));
    }
    if parcel.byte_size() < DISPATCH_SHAPE_BYTE_SIZE {
        return Err(GoldyError::Backend(anyhow::anyhow!(
            "dispatch(shape parcel): parcel byte size {} is smaller than DispatchShape ({} bytes)",
            parcel.byte_size(),
            DISPATCH_SHAPE_BYTE_SIZE
        )));
    }
    match parcel.buffer_element_stride() {
        Some(stride) if stride == DISPATCH_SHAPE_STRIDE => {}
        Some(stride) => {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "dispatch(shape parcel): expected element stride {DISPATCH_SHAPE_STRIDE}, got {stride}"
            )));
        }
        None if parcel.byte_size() == DISPATCH_SHAPE_BYTE_SIZE => {}
        None => {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "dispatch(shape parcel): expected element stride {DISPATCH_SHAPE_STRIDE}"
            )));
        }
    }
    Ok(parcel.source_offset())
}

/// Binding surface for [`SchemeNodeBuilder::with_parcel`]: deeds, acquired buffers, scheme-held
/// leases, samplers, and textures.
///
/// Returns a `(resource_identity, bindless_slot_index)` pair where:
/// - `resource_identity` is `Some((ResourceId, Option<ParcelStamp>))` for resources that
///   participate in barrier generation. The stamp is `Some` for parcel-backed resources
///   (buffers, textures) that also participate in cross-scheme hazard tracking.
///   `resource_identity` is `None` for barrier-free resources such as samplers, which only need
///   a bindless slot.
/// - `bindless_slot_index` is the raw heap index to write into the push-constant layout.
pub(crate) type SchemeBindIdentity = Option<(ResourceId, Option<Arc<crate::parcel::ParcelStamp>>)>;
pub(crate) type SchemeBindResult = (SchemeBindIdentity, Option<u32>);

pub(crate) trait SchemeBindable {
    fn resolve(&self, scheme: &mut Scheme, access: ResourceAccess) -> SchemeBindResult;
    fn accel_kind(&self) -> Option<crate::accel::AccelKind> {
        None
    }

    fn prior_built_accel_handle(&self) -> Option<u64> {
        None
    }

    /// The buffer parcel behind this bindable, when a yielding driver can re-bind it.
    fn buffer_parcel(&self) -> Option<Parcel> {
        None
    }

    /// The [`ResourceId`] [`Self::resolve`] reports, known without a scheme.
    ///
    /// `None` when identity is only minted at record time or the bindable holds no data.
    fn resource_identity(&self) -> Option<ResourceId> {
        None
    }

    /// Scheme-local [`Temporary`] this bindable refers to, if any.
    fn temporary(&self) -> Option<Temporary> {
        None
    }

    /// Optional `(offset, len)` byte sub-range when binding a narrowed view over a temporary.
    fn temporary_byte_range(&self) -> Option<(u64, u64)> {
        None
    }
}

impl SchemeBindable for Temporary {
    fn resolve(&self, _: &mut Scheme, _: ResourceAccess) -> SchemeBindResult {
        (Some((self.resource_id(), None)), Some(TEMPORARY_SLOT_PLACEHOLDER))
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.resource_id())
    }

    fn temporary(&self) -> Option<Temporary> {
        Some(*self)
    }
}

impl SchemeBindable for Parcel {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        (
            Some((self.resource_id(), Some(self.stamp_handle()))),
            self.resource_index(access),
        )
    }

    fn buffer_parcel(&self) -> Option<Parcel> {
        self.buffer_handle().is_some().then(|| self.clone())
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.resource_id())
    }
}

impl SchemeBindable for crate::Buffer {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        let parcel = self.whole();
        (
            Some((parcel.resource_id(), Some(parcel.stamp_handle()))),
            parcel.resource_index(access),
        )
    }

    fn buffer_parcel(&self) -> Option<Parcel> {
        Some(self.whole().clone())
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.whole().resource_id())
    }
}

impl SchemeBindable for crate::buffer::Allocation {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        (
            Some((ResourceId::Buffer(self.handle), None)),
            self.resource_index(access),
        )
    }
}

impl SchemeBindable for Lease<LeaseTexture> {
    fn resolve(&self, scheme: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        scheme.intern_lease(&self.inner);
        let parcel = self.parcel();
        (
            Some((parcel.resource_id(), Some(parcel.stamp_handle()))),
            parcel.resource_index(access),
        )
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.parcel().resource_id())
    }
}

impl SchemeBindable for Lease<LeaseBuffer> {
    fn resolve(&self, scheme: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        scheme.intern_lease(&self.inner);
        let parcel = self.inner.parcel();
        // TODO(inaugural-check): enforce that the first access to a buffer lease is Write,
        // Overwrite, or ReadWrite — never pure Read. The pool may recycle a buffer whose bytes
        // come from a previous submission; a Read-only first access would observe stale data.
        // This requires a per-scheme "has-been-written" bit per lease; deferred until
        // the unique-minimal-write shape-check lands (design §8).
        (
            Some((parcel.resource_id(), Some(parcel.stamp_handle()))),
            parcel.resource_index(access),
        )
    }

    fn buffer_parcel(&self) -> Option<Parcel> {
        Some(self.inner.parcel().clone())
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.inner.parcel().resource_id())
    }
}

impl SchemeBindable for crate::Sampler {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        // Samplers carry no GPU-written data: no RAW/WAW hazard, no barrier, no stamp.
        // Only the bindless heap index is needed.
        (None, self.resource_index(access))
    }
}

impl SchemeBindable for crate::AccelerationStructure {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        let _ = access;
        (
            Some((self.resource_id(), None)),
            self.resource_index(crate::types::ResourceAccess::Read),
        )
    }

    fn accel_kind(&self) -> Option<crate::accel::AccelKind> {
        Some(self.kind)
    }

    fn prior_built_accel_handle(&self) -> Option<u64> {
        self.is_gpu_built().then_some(self.handle)
    }
}

impl SchemeBindable for crate::Texture {
    fn resolve(&self, _: &mut Scheme, access: ResourceAccess) -> SchemeBindResult {
        // `TextureKind::Direct` storage images have no SRV; when a shader slot is reflected
        // as read-only (ResourceAccess::Read) but the texture only has a UAV descriptor,
        // fall back to the UAV bindless index — matching historical submit behaviour in
        // `collect_bindless_indices_into`.
        let slot = self.resource_index(access).or_else(|| {
            if access == ResourceAccess::Read {
                self.resource_index(ResourceAccess::Write)
                    .or_else(|| self.resource_index(ResourceAccess::ReadWrite))
            } else {
                None
            }
        });
        let parcel = self.whole();
        (Some((parcel.resource_id(), Some(parcel.stamp_handle()))), slot)
    }

    fn resource_identity(&self) -> Option<ResourceId> {
        Some(self.whole().resource_id())
    }
}

/// Builder for a single compute dispatch node within a [`Scheme`].
pub struct SchemeNodeBuilder<'a> {
    scheme: &'a mut Scheme,
    label: crate::SchemeLabel,
    pipeline: crate::backend::ComputePipelineHandle,
    rt_pipeline: Option<crate::backend::RayTracingPipelineHandle>,
    bindings: Vec<ResourceBinding>,
    resource_slots: Vec<u32>,
    user_slots: Vec<u32>,
    /// See [`NodeKind::Dispatch`]'s `launch_words`.
    launch_words: Vec<u32>,
    /// The node's tensor layout facts for the specializer, as `(fact slot, word)`.
    tensor_facts: crate::specialization::BakedSlots,
    /// Per-slot descriptor access required by the shader signature (from pipeline
    /// reflection), in shader-signature order. Lets [`Self::with_parcel`] pick the
    /// correct SRV/UAV descriptor independent of the graph [`NodeAccess`].
    slot_access: Vec<Option<ResourceAccess>>,
    /// Shader provenance of `pipeline`, so the pushed node can register with the
    /// specialization predictor. `None` for ray-tracing dispatches.
    provenance: Option<std::sync::Arc<crate::shader::ShaderProvenance>>,
    /// Present when `pipeline` is a yielding script; [`Self::dispatch`] then records a
    /// host-driven node instead of a plain dispatch.
    yielding: Option<Arc<crate::petition::YieldPipelines>>,
    /// Buffer parcels behind each `with_parcel` call (yielding scripts only).
    yield_parcels: Vec<Option<(Parcel, NodeAccess)>>,
    yield_points: Vec<(String, crate::petition::YieldPoint)>,
    /// Arithmetic variants of a generated kernel, including kernels fusion cannot admit.
    arithmetic_site: Option<crate::fusion_plan::KernelPipelines>,
    /// Kernel and arguments of a generated-kernel record, for automatic fusion.
    kernel_site: Option<crate::fusion_plan::SiteDraft>,
    /// Temporaries bound so far; their `node` is filled in when the node is pushed.
    temporary_uses: Vec<TemporaryUse>,
}

/// The parts of a [`crate::ComputePipeline`] a scheme node copies at record time.
#[derive(Clone)]
pub(crate) struct PipelineParts {
    pub(crate) handle: crate::backend::ComputePipelineHandle,
    pub(crate) slot_access: Vec<Option<ResourceAccess>>,
    pub(crate) provenance: Arc<crate::shader::ShaderProvenance>,
}

impl PipelineParts {
    pub(crate) fn of(pipeline: &crate::compute::ComputePipeline) -> Self {
        Self {
            handle: pipeline.handle,
            slot_access: pipeline.slot_access.clone(),
            provenance: Arc::clone(&pipeline.provenance),
        }
    }
}

impl<'a> SchemeNodeBuilder<'a> {
    /// Declare that this node accesses a bindable resource (retained deed or scheme-held lease).
    ///
    /// The resource's bindless index is appended to `resource_slots` in call order.
    /// The nth call corresponds to the nth resource-kind parameter in the shader signature.
    #[allow(private_bounds)]
    pub fn with_parcel(mut self, bindable: &impl SchemeBindable, access: NodeAccess) -> Self {
        if let Some(temp) = bindable.temporary() {
            return self.with_temporary_range(&temp, bindable.temporary_byte_range(), access);
        }
        // The graph `access` drives barriers; the *descriptor* (SRV vs UAV) is chosen
        // from the shader signature's reflected requirement for this slot, so a
        // `Scattered<T>` read still binds its UAV without the caller passing raw handles.
        // Slots with no reflected preference fall back to the graph access.
        let slot_idx = self.resource_slots.len();
        let descriptor_access = self
            .slot_access
            .get(slot_idx)
            .copied()
            .flatten()
            .unwrap_or_else(|| node_access_to_resource_access(access));
        let (resource_identity, slot) = bindable.resolve(self.scheme, descriptor_access);
        if bindable.accel_kind() == Some(crate::accel::AccelKind::Blas) {
            self.scheme.record_errors.push(
                "with_parcel bound a BLAS as a shader Accel parameter. \
                 hint: RayQuery / TraceRay take a TLAS. Build the BLAS, then Scheme::build_tlas, \
                 and bind the TLAS."
                    .into(),
            );
        }
        if let Some(h) = bindable.prior_built_accel_handle() {
            self.scheme.desc.prior_built_accels.insert(h);
        }
        let slot = slot.unwrap_or_else(|| {
            panic!(
                "with_parcel: resource has no descriptor for {access:?} access; \
                 check BufferKind/TextureKind is compatible with NodeAccess"
            );
        });
        if let Some(site) = self.kernel_site.as_mut() {
            site.resource(resource_identity.as_ref().map(|(r, _)| *r), slot_idx, descriptor_access);
        }
        if let Some((resource, maybe_stamp)) = resource_identity {
            if let Some(stamp) = maybe_stamp {
                self.scheme.desc.register_stamp_parts(resource, stamp);
            }
            self.bindings.push(ResourceBinding { resource, access });
        }
        self.resource_slots.push(slot);
        if self.yielding.is_some() {
            self.yield_parcels.push(bindable.buffer_parcel().map(|p| (p, access)));
        }
        self
    }

    /// Declare that this node accesses a temporary of this scheme, as the next shader
    /// resource slot (see [`Scheme::temporary_buffer`]).
    pub fn with_temporary(self, temporary: &Temporary, access: NodeAccess) -> Self {
        self.with_temporary_range(temporary, None, access)
    }

    pub(crate) fn with_temporary_range(
        mut self,
        temporary: &Temporary,
        byte_range: Option<(u64, u64)>,
        access: NodeAccess,
    ) -> Self {
        let slot_idx = self.resource_slots.len();
        if temporary.scheme_id != self.scheme.scheme_id {
            self.scheme.record_errors.push(format!(
                "with_temporary on `{}`: the temporary belongs to another scheme. \
                 hint: temporaries are scheme-local; declare one on this scheme or bind a Buffer",
                self.label
            ));
            self.kernel_site = None;
            self.resource_slots.push(TEMPORARY_SLOT_PLACEHOLDER);
            return self;
        }
        let descriptor = self
            .slot_access
            .get(slot_idx)
            .copied()
            .flatten()
            .unwrap_or_else(|| node_access_to_resource_access(access));
        let resource = temporary.resource_id();
        if let Some(site) = self.kernel_site.as_mut() {
            site.resource(Some(resource), slot_idx, descriptor);
        }
        self.temporary_uses.push(TemporaryUse {
            node: u32::MAX,
            binding: self.bindings.len() as u32,
            slot: slot_idx as u32,
            descriptor,
            temporary: temporary.id,
            byte_range,
        });
        self.bindings.push(ResourceBinding { resource, access });
        self.resource_slots.push(TEMPORARY_SLOT_PLACEHOLDER);
        if self.yielding.is_some() {
            self.yield_parcels.push(None);
        }
        self
    }

    /// Bind a scheme-owned constant buffer as the next shader resource slot.
    #[cfg(feature = "tensor")]
    pub(crate) fn bind_record_constant(self, buf: crate::Buffer, access: NodeAccess) -> Self {
        let parcel = self.scheme.intern_record_buffer(buf);
        self.with_parcel(&parcel, access)
    }

    #[cfg(feature = "tensor")]
    pub(crate) fn scheme_runtime(&self) -> crate::runtime::Runtime {
        self.scheme.context().runtime().clone()
    }

    /// Send tensor element offsets as launch words.
    #[cfg(feature = "tensor")]
    pub(crate) fn with_launch_words(mut self, offsets: Vec<u32>) -> Self {
        debug_assert!(offsets.len() <= crate::backend::shared::MAX_LAUNCH_WORDS);
        self.launch_words = offsets;
        self
    }

    /// Hand the specialization predictor the node's tensor shape facts, in ascending slot order.
    pub(crate) fn with_tensor_facts(mut self, facts: crate::specialization::BakedSlots) -> Self {
        self.tensor_facts = facts;
        self
    }

    /// Bind the handler for continuation `name` of a yielding script.
    ///
    /// Every `[goldy_resume]` function of the pipeline's script needs exactly one yield
    /// point before [`Self::dispatch`]; see [`crate::petition`]. Diagnostics surface on
    /// [`Scheme::submit`] as [`GoldyError::Validation`].
    pub fn yield_point(mut self, name: &str, point: crate::petition::YieldPoint) -> Self {
        if self.yielding.is_none() {
            self.scheme.record_errors.push(format!(
                "yield_point(\"{name}\") on `{}`: the pipeline is not a yielding script (no `$yield` / [goldy_resume])",
                self.label
            ));
        }
        self.yield_points.push((name.to_string(), point));
        self
    }

    /// Register dependency on all parcels of a buffer without emitting shader slots.
    pub fn with_buffer_dependency(mut self, buffer: &crate::Buffer, access: NodeAccess) -> Self {
        self.kernel_site = None;
        self.scheme.desc.register_buffer_stamps(buffer);
        for parcel in buffer.parcels() {
            self.bindings.push(ResourceBinding {
                resource: parcel.resource_id(),
                access,
            });
        }
        self
    }

    /// Append one scalar virtual-main user parameter.
    ///
    /// The nth call corresponds to the nth scalar-kind parameter in the shader signature.
    /// Values are u32 wire words (`f32` via `f32::to_bits()`, etc.).
    pub fn with_param(mut self, value: u32) -> Self {
        use crate::backend::shared::MAX_USER_SLOTS;
        assert!(
            self.user_slots.len() < MAX_USER_SLOTS,
            "with_param: at most {MAX_USER_SLOTS} scalar params per dispatch"
        );
        if let Some(site) = self.kernel_site.as_mut() {
            site.scalar(self.user_slots.len());
        }
        self.user_slots.push(value);
        self
    }

    /// Start collecting the kernel site of a generated-kernel record.
    pub(crate) fn begin_arithmetic_site(&mut self, pipelines: crate::fusion_plan::KernelPipelines) {
        self.arithmetic_site = Some(pipelines);
    }

    /// Start collecting the fusion site of a generated-kernel record.
    pub(crate) fn begin_kernel_site(
        &mut self,
        kernel: Arc<goldy_shader_ir::KernelDef>,
        pipelines: crate::fusion_plan::KernelPipelines,
    ) {
        self.kernel_site = Some(crate::fusion_plan::SiteDraft::new(kernel, pipelines));
    }

    /// Declare explicit resource view handles (internal: present-lease slot bookkeeping).
    ///
    /// Replaces resource slot indices while preserving trailing
    /// [`PRESENT_LEASE_SLOT_PLACEHOLDER`] entries appended by [`Self::with_present`].
    #[cfg(test)]
    pub(crate) fn with_views(mut self, handles: &[crate::types::ResourceHandle]) -> Self {
        let trailing_placeholders: Vec<u32> = self
            .resource_slots
            .iter()
            .rev()
            .take_while(|&&s| s == PRESENT_LEASE_SLOT_PLACEHOLDER)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();

        self.resource_slots = handles.iter().map(|h| h.index()).collect();
        self.resource_slots.extend_from_slice(&trailing_placeholders);
        self
    }

    /// Declare access to a present lease (swapchain drawable) at the current shader
    /// resource slot index.
    ///
    /// Inserts [`PRESENT_LEASE_SLOT_PLACEHOLDER`] at the current position in
    /// `resource_slots` so the resolver can patch it to the correct bindless index
    /// at submit time. Call order must match the shader's resource parameter order.
    #[cfg(feature = "graphics")]
    pub fn with_present_access(mut self, lease: &PresentLease, access: NodeAccess) -> Self {
        if let Some(site) = self.kernel_site.as_mut() {
            site.resource(None, self.resource_slots.len(), node_access_to_resource_access(access));
        }
        let binding_id = self.scheme.intern_present_binding(lease);
        self.bindings.push(ResourceBinding {
            resource: ResourceId::PresentLease(binding_id),
            access,
        });
        self.resource_slots.push(PRESENT_LEASE_SLOT_PLACEHOLDER);
        self
    }

    /// Declare a UAV write to a present lease (swapchain drawable).
    #[cfg(feature = "graphics")]
    pub fn with_present(self, lease: &PresentLease) -> Self {
        self.with_present_access(lease, NodeAccess::Write)
    }

    /// Finalize the node with fixed workgroup dimensions.
    ///
    /// The returned [`NodeId`] addresses this node in [`Scheme::set_node_pipeline`],
    /// [`Scheme::set_node_dispatch`], and [`Scheme::set_node_param`].
    pub fn dispatch(self, x: u32, y: u32, z: u32) -> NodeId {
        if self.yielding.is_some() {
            return self.push_yield_driver((x, y, z));
        }
        self.push_dispatch_node(DispatchDim::Direct { x, y, z })
    }

    /// Record a yielding script as a host-driven node (see [`crate::petition`]).
    ///
    /// The node keeps the user's bindings for graph ordering but stages nothing: the
    /// driver re-binds the same parcels in the sub-schemes it submits.
    fn push_yield_driver(self, dispatch: (u32, u32, u32)) -> NodeId {
        if !self.temporary_uses.is_empty() {
            self.scheme.record_errors.push(format!(
                "`{}`: yielding scripts cannot bind scheme-local temporaries. hint: bind a Buffer",
                self.label
            ));
        }
        let pipelines = self.yielding.expect("push_yield_driver on a yielding builder");
        let label = self.label;
        let record = crate::petition::YieldRecord {
            label: label.clone(),
            pipelines,
            prologue: PipelineParts {
                handle: self.pipeline,
                slot_access: self.slot_access,
                provenance: self.provenance.expect("compute pipelines carry provenance"),
            },
            parcels: self.yield_parcels,
            scalars: self.user_slots,
            points: self.yield_points,
            dispatch,
        };
        let scheme = self.scheme;
        let node_index = scheme.desc.ir.nodes.len() as u32;
        match crate::petition::YieldDriver::build(&scheme.ctx, record) {
            Ok((driver, stats)) => {
                let cpu_id = scheme.desc.cpu_dispatches.len() as u32;
                scheme.desc.cpu_dispatches.push(CpuDispatchExec::new_host_driver(
                    label.clone(),
                    crate::petition::driver_main(Arc::new(driver)),
                ));
                scheme.yield_stats.insert(node_index, stats);
                scheme.desc.ir.nodes.push(TaskNode {
                    group: None,
                    label: label.clone(),
                    bindings: self.bindings,
                    kind: NodeKind::CpuDispatch { cpu_id },
                });
            }
            Err(msg) => {
                scheme.record_errors.push(msg);
                // Keep node numbering stable for the caller: an inert node stands in.
                scheme.desc.ir.nodes.push(TaskNode {
                    group: None,
                    label,
                    bindings: Vec::new(),
                    kind: NodeKind::Dispatch {
                        pipeline: self.pipeline,
                        resource_slots: Vec::new(),
                        user_slots: Vec::new(),
                        launch_words: Vec::new(),
                        dispatch: DispatchDim::Direct { x: 0, y: 0, z: 0 },
                    },
                });
            }
        }
        scheme.last_node_id()
    }

    /// Finalize the node with a device-resident [`DispatchShape`] parcel (indirect dispatch).
    ///
    /// The shape parcel's ordering dependency is registered automatically and is not a shader
    /// resource slot. Fixed workgroup counts use [`Self::dispatch`] instead.
    pub fn dispatch_shape_parcel(mut self, parcel: &Parcel) -> Result<NodeId, GoldyError> {
        if self.rt_pipeline.is_some() {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "trace_rays does not support indirect DispatchShape parcels; use dispatch(width, height, depth)"
            )));
        }
        if self.yielding.is_some() {
            return Err(GoldyError::Validation(format!(
                "`{}`: yielding scripts do not support indirect DispatchShape parcels in v0; use dispatch(x, y, z)",
                self.label
            )));
        }
        let offset = validate_dispatch_shape_parcel(parcel)?;
        let resource = parcel.resource_id();
        self.scheme.desc.register_stamp_parts(resource, parcel.stamp_handle());
        self.register_specialization_site();
        self.commit_temporary_uses();
        let mut bindings = self.bindings;
        bindings.push(ResourceBinding {
            resource,
            access: NodeAccess::Read,
        });
        let buffer = parcel
            .buffer_handle()
            .expect("validate_dispatch_shape_parcel ensures buffer parcel");
        self.scheme.desc.ir.nodes.push(TaskNode {
            group: None,
            label: self.label,
            bindings,
            kind: NodeKind::Dispatch {
                pipeline: self.pipeline,
                resource_slots: self.resource_slots,
                user_slots: self.user_slots,
                launch_words: self.launch_words,
                dispatch: DispatchDim::Indirect { buffer, offset },
            },
        });
        Ok(self.scheme.last_node_id())
    }

    /// Hand the node about to be pushed to the specialization predictor.
    fn register_specialization_site(&mut self) {
        if let Some(provenance) = self.provenance.as_ref() {
            let node = self.scheme.desc.ir.nodes.len() as u32;
            self.scheme.specialization.register_site(
                node,
                self.pipeline,
                provenance,
                self.label.clone(),
                &self.user_slots,
                &self.tensor_facts,
            );
        }
    }

    /// Hand the temporaries this node binds to the scheme, as uses of the node about to be pushed.
    fn commit_temporary_uses(&mut self) {
        let node = self.scheme.desc.ir.nodes.len() as u32;
        self.scheme
            .desc
            .temporary_uses
            .extend(self.temporary_uses.drain(..).map(|u| TemporaryUse { node, ..u }));
    }

    fn push_dispatch_node(mut self, dispatch: DispatchDim) -> NodeId {
        #[cfg(feature = "graphics")]
        {
            let present_bindings = self
                .bindings
                .iter()
                .filter(|b| matches!(b.resource, ResourceId::PresentLease(_)))
                .count();
            let present_slots = self
                .resource_slots
                .iter()
                .filter(|&&s| s == PRESENT_LEASE_SLOT_PLACEHOLDER)
                .count();
            debug_assert_eq!(
                present_bindings, present_slots,
                "present lease bindings must align with PRESENT_LEASE_SLOT_PLACEHOLDER entries (label={})",
                self.label
            );
        }
        // Do not assert resource_slots.len() >= bindings.len(): samplers add slots
        // without bindings, and with_buffer_dependency adds bindings without slots.
        // Present placeholders are resolved by declaration order, not binding index.
        if self.rt_pipeline.is_none() {
            self.register_specialization_site();
            if matches!(dispatch, DispatchDim::Direct { .. }) {
                if let Some(site) = self.arithmetic_site.take() {
                    let node = self.scheme.desc.ir.nodes.len() as u32;
                    self.scheme.desc.arithmetic_sites.insert(
                        node,
                        crate::fusion_plan::ArithmeticSite {
                            pipelines: site,
                            tensor_facts: self.tensor_facts.clone(),
                        },
                    );
                }
            }
            if let (Some(site), DispatchDim::Direct { .. }) = (self.kernel_site.take(), &dispatch) {
                if let Some(site) = site.finish(self.bindings.len()) {
                    let node = self.scheme.desc.ir.nodes.len() as u32;
                    self.scheme.desc.kernel_sites.insert(node, site);
                }
            }
        }
        self.commit_temporary_uses();
        self.scheme.desc.ir.nodes.push(TaskNode {
            group: None,
            label: self.label,
            bindings: self.bindings,
            kind: if let Some(rt) = self.rt_pipeline {
                let (width, height, depth) = match dispatch {
                    DispatchDim::Direct { x, y, z } => (x, y, z),
                    DispatchDim::Indirect { .. } => {
                        panic!("trace_rays does not support indirect dispatch")
                    }
                };
                NodeKind::TraceRays {
                    pipeline: rt,
                    resource_slots: self.resource_slots,
                    user_slots: self.user_slots,
                    width,
                    height,
                    depth,
                }
            } else {
                NodeKind::Dispatch {
                    pipeline: self.pipeline,
                    resource_slots: self.resource_slots,
                    user_slots: self.user_slots,
                    launch_words: self.launch_words,
                    dispatch,
                }
            },
        });
        self.scheme.last_node_id()
    }
}

/// Named or positional shader resource for a graphics draw.
///
/// Named bindings (`ShaderBinding::read("scene", &scene)`) are resolved against the
/// pipeline's merged virtual-main contract at [`SchemeRenderPassBuilder::set_pipeline`].
/// Extra names are allowed so one pass-level set can serve multiple pipeline switches.
#[cfg(feature = "graphics")]
pub struct ShaderBinding<'a> {
    name: &'a str,
    slot: ShaderResourceSlot<'a>,
}

#[cfg(feature = "graphics")]
impl<'a> ShaderBinding<'a> {
    /// Bind a read-only parcel to the pipeline resource named `name`.
    pub fn read(name: &'a str, parcel: &'a Parcel) -> Self {
        Self {
            name,
            slot: ShaderResourceSlot::Parcel {
                parcel,
                access: NodeAccess::Read,
            },
        }
    }

    /// Bind a writable parcel to the pipeline resource named `name`.
    pub fn write(name: &'a str, parcel: &'a Parcel) -> Self {
        Self {
            name,
            slot: ShaderResourceSlot::Parcel {
                parcel,
                access: NodeAccess::Write,
            },
        }
    }

    /// Bind a sampler to the pipeline resource named `name`.
    pub fn sampler(name: &'a str, sampler: &'a crate::Sampler) -> Self {
        Self {
            name,
            slot: ShaderResourceSlot::Sampler(sampler),
        }
    }
}

/// One parcel bound to a CPU dispatch before [`SchemeCpuNodeBuilder::dispatch`] runs.
struct PendingCpuBinding {
    resource: ResourceId,
    stamp: Arc<crate::parcel::ParcelStamp>,
    buffer: BufferHandle,
    offset: u64,
    byte_size: u64,
    keepalive: Arc<Allocation>,
    access: NodeAccess,
}

impl PendingCpuBinding {
    fn from_parcel(label: &str, parcel: &Parcel, access: NodeAccess) -> Result<Self, GoldyError> {
        let Some(buffer) = parcel.buffer_handle() else {
            return Err(GoldyError::Backend(anyhow::anyhow!(
                "cpu_node({label}): with_parcel requires a buffer parcel (textures are not supported)"
            )));
        };
        let keepalive = parcel.grant_buffer_keepalive().map_err(GoldyError::Backend)?;
        Ok(Self {
            resource: parcel.resource_id(),
            stamp: parcel.stamp_handle(),
            buffer,
            offset: parcel.source_offset(),
            byte_size: parcel.byte_size(),
            keepalive,
            access,
        })
    }
}

/// Builder for a CPU dispatch node within a [`Scheme`]; see [`Scheme::cpu_node`].
pub struct SchemeCpuNodeBuilder<'a> {
    scheme: &'a mut Scheme,
    label: crate::SchemeLabel,
    bindings: Vec<Result<PendingCpuBinding, GoldyError>>,
    params: Vec<u32>,
}

impl SchemeCpuNodeBuilder<'_> {
    /// Bind a whole buffer parcel as the next slice parameter of the virtual main.
    ///
    /// `access` drives both graph ordering and staging: `Read` downloads only,
    /// `Write` / `ReadWrite` download then upload, `Overwrite` uploads only (the slice
    /// arrives zeroed). The matching parameter must be `&[T]` for `Read` and `&mut [T]`
    /// otherwise, with the parcel byte size a multiple of `size_of::<T>()`.
    ///
    /// Errors are reported by [`Self::dispatch`].
    pub fn with_parcel(mut self, parcel: &Parcel, access: NodeAccess) -> Self {
        self.bindings
            .push(PendingCpuBinding::from_parcel(self.label.as_str(), parcel, access));
        self
    }

    /// Bind a scheme-held buffer lease as the next slice parameter of the virtual main.
    pub fn with_lease(mut self, lease: &Lease<LeaseBuffer>, access: NodeAccess) -> Self {
        self.scheme.intern_lease(&lease.inner);
        let parcel = lease.parcel();
        self.bindings
            .push(PendingCpuBinding::from_parcel(self.label.as_str(), parcel, access));
        self
    }

    /// Append one scalar virtual-main parameter (`u32` wire word; `f32` via `to_bits()`).
    pub fn with_param(mut self, value: u32) -> Self {
        self.params.push(value);
        self
    }

    /// Finalize the node with its virtual main.
    ///
    /// Validates the function signature against the bindings (arity, mutability vs
    /// access, element size) and allocates the node's staging buffers. Fails without
    /// recording anything when validation or allocation fails.
    pub fn dispatch<M, F: CpuMain<M>>(self, main: F) -> Result<(), GoldyError> {
        let Self {
            scheme,
            label,
            bindings,
            params,
        } = self;
        let bindings = bindings.into_iter().collect::<Result<Vec<_>, _>>()?;
        let shapes: Vec<(NodeAccess, u64)> = bindings.iter().map(|b| (b.access, b.byte_size)).collect();
        crate::cpu_dispatch::validate_signature(label.as_str(), &F::signature(), &shapes, params.len())?;

        let ctx = &scheme.ctx;
        let device = ctx.runtime();

        // Allocate all staging first so a failure part-way leaves nothing recorded.
        type Staging = (Option<BufferHandle>, Option<Parcel>);
        let release_staging = |staged: Vec<Staging>| {
            let mut backend = device.inner.backend.lock().unwrap();
            for (readback, _) in &staged {
                if let Some(h) = readback {
                    backend.free_readback_buffer(*h);
                }
            }
            drop(backend);
            for (_, upload) in staged {
                if let Some(mut p) = upload {
                    let ready_after = p.last_referenced();
                    p.release_bookkeeping();
                    ctx.with_transient_pool(|pool| pool.return_buffer_parcel(p, ready_after));
                }
            }
        };

        let mut staged: Vec<Staging> = Vec::with_capacity(bindings.len());
        for b in &bindings {
            // Every access except Overwrite lets the function observe the parcel's
            // current bytes, so it needs a device→host copy first.
            let readback = if b.access != NodeAccess::Overwrite && b.byte_size > 0 {
                let handle = {
                    let mut backend = device.inner.backend.lock().unwrap();
                    backend.alloc_readback_buffer(device.inner.handle, b.byte_size)
                };
                match handle {
                    Ok(h) => Some(h),
                    Err(e) => {
                        release_staging(staged);
                        return Err(ctx.classify(e));
                    }
                }
            } else {
                None
            };
            let upload = if b.access.writes() && b.byte_size > 0 {
                let acquired = ctx.with_transient_pool(|pool| {
                    pool.acquire_buffer(
                        ctx,
                        b.byte_size,
                        crate::types::BufferKind::Scattered,
                        BufferFlags::CPU_WRITABLE,
                        None,
                    )
                });
                match acquired {
                    Ok(p) => Some(p),
                    Err(e) => {
                        staged.push((readback, None));
                        release_staging(staged);
                        return Err(ctx.classify(e));
                    }
                }
            } else {
                None
            };
            staged.push((readback, upload));
        }

        let cpu_id = scheme.desc.cpu_dispatches.len() as u32;
        let mut ir_bindings: Vec<ResourceBinding> = Vec::with_capacity(bindings.len());
        let mut execs: Vec<CpuBindingExec> = Vec::with_capacity(bindings.len());
        for (b, (readback, upload)) in bindings.into_iter().zip(staged) {
            scheme.desc.register_stamp_parts(b.resource, b.stamp);
            ir_bindings.push(ResourceBinding {
                resource: b.resource,
                access: b.access,
            });
            execs.push(CpuBindingExec {
                resource: b.resource,
                buffer: b.buffer,
                offset: b.offset,
                byte_size: b.byte_size,
                access: b.access,
                readback,
                upload,
                _keepalive: b.keepalive,
            });
        }
        scheme
            .desc
            .cpu_dispatches
            .push(CpuDispatchExec::new(label.clone(), main, execs, params));
        scheme.mark_structure_dirty();
        scheme.desc.ir.nodes.push(TaskNode {
            group: None,
            label,
            bindings: ir_bindings,
            kind: NodeKind::CpuDispatch { cpu_id },
        });
        Ok(())
    }
}

/// Deferred push-constant slot recorded before [`SchemeRenderPassBuilder::set_pipeline`].
///
/// Read and read-write handles are captured at record time; the descriptor actually
/// bound is chosen from pipeline reflection when the pipeline is set.
#[cfg(feature = "graphics")]
struct PendingPushConstant {
    graph_access: NodeAccess,
    read_handle: Option<ResourceHandle>,
    read_write_handle: Option<ResourceHandle>,
}

#[cfg(feature = "graphics")]
impl PendingPushConstant {
    fn from_parcel(parcel: &Parcel, access: NodeAccess) -> Self {
        Self {
            graph_access: access,
            read_handle: parcel.handle(ResourceAccess::Read),
            read_write_handle: parcel
                .handle(ResourceAccess::ReadWrite)
                .or_else(|| parcel.handle(ResourceAccess::Write)),
        }
    }

    fn from_sampler(sampler: &crate::Sampler) -> Self {
        Self {
            graph_access: NodeAccess::Read,
            read_handle: sampler.handle(ResourceAccess::Read),
            read_write_handle: None,
        }
    }

    fn resolve(&self, slot_access: &[Option<ResourceAccess>], slot_idx: usize) -> ResourceHandle {
        let descriptor_access = slot_access
            .get(slot_idx)
            .copied()
            .flatten()
            .unwrap_or_else(|| node_access_to_resource_access(self.graph_access));
        match descriptor_access {
            ResourceAccess::Read => self.read_handle.or(self.read_write_handle),
            ResourceAccess::Write | ResourceAccess::ReadWrite => self.read_write_handle.or(self.read_handle),
        }
        .unwrap_or_else(|| {
            panic!(
                "render pass resource slot {slot_idx}: no descriptor for {descriptor_access:?}; \
                 check BufferKind/TextureKind is compatible with the shader parameter"
            )
        })
    }
}

/// Builder for a render pass recorded on a [`Scheme`].
#[cfg(feature = "graphics")]
pub struct SchemeRenderPassBuilder<'a> {
    scheme: &'a mut Scheme,
    label: crate::SchemeLabel,
    target: crate::backend::RenderTargetHandle,
    color_load: crate::types::TargetLoad,
    bindings: Vec<ResourceBinding>,
    commands: Vec<RenderCommand>,
    pending_push_constants: Vec<PendingPushConstant>,
    pending_named: HashMap<String, PendingPushConstant>,
}

#[cfg(feature = "graphics")]
impl<'a> SchemeRenderPassBuilder<'a> {
    /// Declare a read or write dependency on a parcel deed.
    ///
    /// When [`Self::set_pipeline`] is called, parcels declared here are also registered
    /// for push-constant resource binding in call order.
    pub fn with_parcel(&mut self, parcel: &Parcel, access: NodeAccess) -> &mut Self {
        self.scheme.desc.register_parcel_stamp(parcel);
        self.bindings.push(ResourceBinding {
            resource: parcel.resource_id(),
            access,
        });
        self.pending_push_constants
            .push(PendingPushConstant::from_parcel(parcel, access));
        self
    }

    /// Register dependency on all parcels of a buffer without push-constant binding.
    pub fn with_buffer_dependency(&mut self, buffer: &crate::Buffer, access: NodeAccess) -> &mut Self {
        self.scheme.desc.register_buffer_stamps(buffer);
        for parcel in buffer.parcels() {
            self.bindings.push(ResourceBinding {
                resource: parcel.resource_id(),
                access,
            });
        }
        self
    }

    /// Declare push-constant slots in shader parameter order and register graph bindings.
    ///
    /// [`Self::set_pipeline`] emits typed bindless resource binds from these
    /// handles before each pipeline bind.
    pub fn with_shader_resources(&mut self, slots: &[ShaderResourceSlot<'_>]) -> &mut Self {
        for slot in slots {
            match slot {
                ShaderResourceSlot::Parcel { parcel, access } => {
                    self.scheme.desc.register_parcel_stamp(parcel);
                    self.bindings.push(ResourceBinding {
                        resource: parcel.resource_id(),
                        access: *access,
                    });
                    let pending = PendingPushConstant::from_parcel(parcel, *access);
                    if pending.read_handle.is_none() && pending.read_write_handle.is_none() {
                        panic!(
                            "ShaderResourceSlot::Parcel: mosaic parcels cannot be push-constant slots; \
                             use with_parcel for geometry bindings"
                        );
                    }
                    self.pending_push_constants.push(pending);
                }
                ShaderResourceSlot::Sampler(sampler) => {
                    self.pending_push_constants
                        .push(PendingPushConstant::from_sampler(sampler));
                }
            }
        }
        self
    }

    /// Bind resources by pipeline parameter name.
    ///
    /// Extra names are kept so the same set can serve several pipeline switches.
    /// Missing required names and wrong resource categories are rejected when
    /// [`Self::set_pipeline`] / [`Self::set_mesh_pipeline`] runs.
    pub fn with_shader_bindings(&mut self, bindings: &[ShaderBinding<'_>]) -> &mut Self {
        for binding in bindings {
            match binding.slot {
                ShaderResourceSlot::Parcel { parcel, access } => {
                    self.scheme.desc.register_parcel_stamp(parcel);
                    self.bindings.push(ResourceBinding {
                        resource: parcel.resource_id(),
                        access,
                    });
                    let pending = PendingPushConstant::from_parcel(parcel, access);
                    if pending.read_handle.is_none() && pending.read_write_handle.is_none() {
                        panic!(
                            "ShaderBinding `{}`: mosaic parcels cannot be push-constant slots",
                            binding.name
                        );
                    }
                    self.pending_named.insert(binding.name.to_string(), pending);
                }
                ShaderResourceSlot::Sampler(sampler) => {
                    self.pending_named
                        .insert(binding.name.to_string(), PendingPushConstant::from_sampler(sampler));
                }
            }
        }
        self
    }

    pub fn clear_depth(&mut self, depth: f32) -> &mut Self {
        self.commands.push(RenderCommand::ClearDepth(depth));
        self
    }

    pub fn set_pipeline(&mut self, pipeline: &crate::RenderPipeline) -> &mut Self {
        self.commands.push(RenderCommand::SetPipeline(pipeline.handle));
        if let Some(handles) =
            self.resolve_graphics_bindings(pipeline.resource_contract(), &pipeline.slot_access, "render pipeline")
        {
            self.commands.push(RenderCommand::BindResourcesTyped { handles });
        }
        self
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &impl BufferSource) -> &mut Self {
        self.commands.push(RenderCommand::SetVertexBuffer {
            slot,
            buffer: buffer.source_handle(),
            offset: buffer.source_offset(),
        });
        self
    }

    pub fn set_index_buffer(&mut self, buffer: &impl BufferSource, format: IndexFormat) -> &mut Self {
        self.commands.push(RenderCommand::SetIndexBuffer {
            buffer: buffer.source_handle(),
            offset: buffer.source_offset(),
            format,
        });
        self
    }

    pub fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>) -> &mut Self {
        self.commands.push(RenderCommand::Draw {
            vertex_count: vertices.end - vertices.start,
            instance_count: instances.end - instances.start,
            first_vertex: vertices.start,
            first_instance: instances.start,
        });
        self
    }

    pub fn draw_indexed(
        &mut self,
        indices: std::ops::Range<u32>,
        base_vertex: i32,
        instances: std::ops::Range<u32>,
    ) -> &mut Self {
        self.commands.push(RenderCommand::DrawIndexed {
            index_count: indices.end - indices.start,
            instance_count: instances.end - instances.start,
            first_index: indices.start,
            base_vertex,
            first_instance: instances.start,
        });
        self
    }

    pub fn draw_fullscreen(&mut self) -> &mut Self {
        self.draw(0..3, 0..1)
    }

    /// Bind a [`crate::MeshPipeline`] and typed push-constant resources, like [`Self::set_pipeline`].
    pub fn set_mesh_pipeline(&mut self, pipeline: &crate::MeshPipeline) -> &mut Self {
        self.commands.push(RenderCommand::SetMeshPipeline(pipeline.handle));
        if let Some(handles) =
            self.resolve_graphics_bindings(pipeline.resource_contract(), &pipeline.slot_access, "mesh pipeline")
        {
            self.commands.push(RenderCommand::BindResourcesTyped { handles });
        }
        self
    }

    /// Dispatch mesh workgroups (`vkCmdDrawMeshTasksEXT` / `DispatchMesh`).
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) -> &mut Self {
        self.commands.push(RenderCommand::DispatchMesh { x, y, z });
        self
    }

    fn resolve_graphics_bindings(
        &self,
        contract: &crate::slang::graphics_link::PipelineResourceContract,
        slot_access: &[Option<ResourceAccess>],
        kind: &str,
    ) -> Option<Vec<ResourceHandle>> {
        if !self.pending_named.is_empty() {
            if contract.is_empty() {
                panic!(
                    "{kind}: named shader bindings were recorded but the pipeline has no virtual-main \
                     resource contract (non-[goldy_*] shaders still use positional with_shader_resources)"
                );
            }
            let provided: std::collections::HashSet<&str> = self.pending_named.keys().map(String::as_str).collect();
            let missing = crate::slang::graphics_link::missing_required_bindings(contract, &provided);
            if !missing.is_empty() {
                panic!(
                    "{kind}: missing required shader bindings [{}]. Bound names: [{}]",
                    missing.join(", "),
                    provided.into_iter().collect::<Vec<_>>().join(", ")
                );
            }
            let mut handles = Vec::with_capacity(contract.resources.len());
            for (i, res) in contract.resources.iter().enumerate() {
                let pending = self
                    .pending_named
                    .get(&res.name)
                    .unwrap_or_else(|| panic!("{kind}: missing binding `{}`", res.name));
                if let Some(handle) = pending.read_handle.or(pending.read_write_handle) {
                    if !handle.category().is_compatible_with(res.category) {
                        panic!(
                            "{kind}: binding `{}` expected {} but the resource is {}. \
                             Check BufferKind / texture / sampler against the shader parameter.",
                            res.name,
                            res.category.name(),
                            handle.category().name()
                        );
                    }
                }
                handles.push(pending.resolve(slot_access, i));
            }
            return Some(handles);
        }
        if self.pending_push_constants.is_empty() {
            return None;
        }
        if !contract.is_empty() && self.pending_push_constants.len() < contract.resources.len() {
            panic!(
                "{kind}: positional with_shader_resources has {} slots but the pipeline contract has {} \
                 ({}). Provide the merged order (fragment-first for raster, mesh-first for mesh), \
                 or use ShaderBinding names.",
                self.pending_push_constants.len(),
                contract.resources.len(),
                contract
                    .resources
                    .iter()
                    .map(|r| r.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        Some(
            self.pending_push_constants
                .iter()
                .enumerate()
                .map(|(i, pending)| pending.resolve(slot_access, i))
                .collect(),
        )
    }

    pub fn finish(self) {
        let SchemeRenderPassBuilder {
            scheme,
            label,
            target,
            color_load,
            bindings,
            commands,
            pending_push_constants: _,
            pending_named: _,
        } = self;
        scheme.desc.ir.nodes.push(TaskNode {
            group: None,
            label,
            bindings,
            kind: NodeKind::RenderPass {
                target,
                color_load,
                commands,
            },
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;
    use crate::compute::ComputePipeline;
    use crate::runtime::Runtime;
    use crate::shader::ShaderModule;
    use crate::task_graph::NodeAccess;
    use crate::task_graph::NodeKind;
    use crate::types::BufferFlags;
    use crate::types::ResourceAccess;
    use crate::BufferKind;
    use crate::{DepositTarget, MemoryExchange};
    use std::sync::Arc;

    fn mock_runtime() -> Arc<Runtime> {
        Arc::new(Runtime::from_backend(Box::new(MockBackend::new())).expect("mock device"))
    }

    fn mock_readback_counts(device: &Runtime) -> (usize, usize) {
        let backend = device.inner.backend.lock().unwrap();
        (backend.test_readback_alloc_count(), backend.test_readback_free_count())
    }

    fn mock_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(
            device,
            r#"
import goldy_exp;
[goldy_compute]
[numthreads(1,1,1)]
void cs_main(Scattered<uint> buf, ThreadId id) { buf[0] = 1; }
"#,
        )
        .expect("compile shader")
    }

    fn mock_texture_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(
            device,
            r#"
import goldy_exp;
[goldy_compute]
[numthreads(1, 1, 1)]
void cs_main(DirectSpatial<float4> dst, ThreadId id) {
    if (id.x == 0 && id.y == 0) {
        dst[uint2(0, 0)] = float4(1.0, 0.0, 0.0, 1.0);
    }
}
"#,
        )
        .expect("compile texture shader")
    }

    fn mock_pipeline(device: &Runtime, shader: &ShaderModule) -> ComputePipeline {
        ComputePipeline::new(device, shader).expect("create pipeline")
    }

    #[cfg(feature = "graphics")]
    fn mock_render_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(device, "void main() {}").expect("compile render shader")
    }

    #[cfg(feature = "graphics")]
    fn mock_render_pipeline(device: &Runtime, shader: &ShaderModule) -> crate::RenderPipeline {
        crate::RenderPipeline::new(
            device,
            shader,
            shader,
            &crate::RenderPipelineDesc {
                target_format: crate::types::TextureFormat::Rgba8Unorm,
                ..Default::default()
            },
        )
        .expect("create render pipeline")
    }

    fn retained_buffer(pool: &Runtime) -> crate::Buffer {
        pool.acquire_buffer(
            32,
            crate::types::BufferKind::Scattered,
            None,
            crate::types::BufferFlags::empty(),
            None,
        )
        .expect("alloc buffer")
    }

    fn recording_scheme_with_parcel(device: &Arc<Runtime>, pool: &Runtime, ctx: &Context) -> (Scheme, crate::Buffer) {
        let shader = mock_shader(device);
        let pipeline = mock_pipeline(device, &shader);
        let buffer = retained_buffer(pool);

        let mut scheme = Scheme::new(ctx);
        scheme
            .node("a", &pipeline)
            .with_parcel(&*buffer, NodeAccess::Write)
            .dispatch(1, 1, 1);
        (scheme, buffer)
    }

    fn recording_scheme(device: &Arc<Runtime>, pool: &Runtime, ctx: &Context) -> (Scheme, crate::Buffer) {
        recording_scheme_with_parcel(device, pool, ctx)
    }

    fn clean_scheme(
        device: &Arc<Runtime>,
        pool: &Runtime,
    ) -> (Scheme, NodeId, crate::Buffer, crate::test_support::CbReuseOverride) {
        let cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(device);
        let pipeline = mock_pipeline(device, &shader);
        let parcel = retained_buffer(pool);

        let mut scheme = Scheme::new(&ctx);
        assert!(scheme.is_dirty(), "new scheme starts dirty");
        let node = scheme
            .node("a", &pipeline)
            .with_parcel(&parcel, NodeAccess::Write)
            .dispatch(1, 1, 1);

        scheme.submit().unwrap();
        assert!(!scheme.is_dirty(), "successful submit clears the dirty bit");
        assert_eq!(scheme.replay_stats().records, 1);
        #[cfg(not(feature = "metal"))]
        assert_eq!(scheme.replay_stats().resubmit_hits, 0);
        // Keep `parcel` alive: dropping a retained buffer bound to the scheme marks its
        // stamp dead and subsequent submits return `StaleResource`.
        (scheme, node, parcel, cb)
    }

    fn leased_texture_scheme(
        device: &Arc<Runtime>,
    ) -> (Scheme, Lease<LeaseTexture>, crate::test_support::CbReuseOverride) {
        let cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_texture_shader(device);
        let pipeline = mock_pipeline(device, &shader);

        let mut scheme = Scheme::new(&ctx);
        let lease = ctx
            .lease_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .expect("lease texture");
        let _handle = lease.handle(ResourceAccess::Write).expect("lease handle");
        scheme
            .node("write_tex", &pipeline)
            .with_parcel(&lease, NodeAccess::Write)
            .dispatch(1, 1, 1);

        (scheme, lease, cb)
    }

    #[test]
    fn clear_and_full_deposit_buffer_bind_as_overwrite() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let buffer = retained_buffer(&pool);
        let parcel = &*buffer;
        let memory = MemoryExchange::new(&ctx);

        let mut clear_scheme = Scheme::new(&ctx);
        clear_scheme.clear_parcel(parcel, 0, parcel.byte_size()).expect("clear");
        assert_eq!(clear_scheme.desc.ir.nodes[0].bindings[0].access, NodeAccess::Overwrite);

        let mut write_scheme = Scheme::new(&ctx);
        let deposit = memory
            .bind_deposit(&mut write_scheme, DepositTarget::buffer(parcel, parcel.byte_size()))
            .expect("bind full deposit");
        deposit
            .write(0, &vec![0u8; parcel.byte_size() as usize])
            .expect("full deposit write");
        assert_eq!(write_scheme.desc.ir.nodes[0].bindings[1].access, NodeAccess::Overwrite);

        let mut partial_scheme = Scheme::new(&ctx);
        let partial_deposit = memory
            .bind_deposit(&mut partial_scheme, DepositTarget::buffer_at(parcel, 4, 4))
            .expect("bind partial deposit");
        partial_deposit.write(0, &[1, 2, 3, 4]).expect("partial deposit write");
        assert_eq!(partial_scheme.desc.ir.nodes[0].bindings[1].access, NodeAccess::Write);
    }

    #[test]
    fn clean_submits_resubmit_without_rerecord() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme, _node0, _buf, _cb) = clean_scheme(&device, &pool);

        scheme.submit().unwrap();
        scheme.submit().unwrap();

        assert_eq!(scheme.replay_stats().records, 1, "only the first submit records");
        // Counted on every backend, including those without command-list retention.
        assert_eq!(
            scheme.replay_stats().clean_submits,
            2,
            "both post-record submits found the scheme clean"
        );
        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats().resubmit_hits,
            2,
            "subsequent clean submits resubmit"
        );
    }

    #[test]
    fn params_dirty_submit_is_not_a_clean_submit() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme, node0, _buf, _cb) = clean_scheme(&device, &pool);
        scheme.submit().unwrap();
        assert_eq!(scheme.replay_stats().clean_submits, 1);

        let shader = mock_shader(&device);
        let swapped = mock_pipeline(&device, &shader);
        scheme.set_node_pipeline(node0, &swapped).unwrap();
        scheme.submit().unwrap();
        assert_eq!(
            scheme.replay_stats().clean_submits,
            1,
            "a params-dirty submit breaks the clean streak"
        );

        scheme.submit().unwrap();
        assert_eq!(
            scheme.replay_stats().clean_submits,
            2,
            "the streak resumes once the swap is recorded"
        );
    }

    #[test]
    #[cfg(not(feature = "metal"))]
    fn clean_resubmit_performs_no_cpu_wait() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme, _node0, _buf, _cb) = clean_scheme(&device, &pool);

        scheme.submit().unwrap();
        scheme.submit().unwrap();

        device.with_mock_backend(|mock| {
            assert_eq!(
                mock.wait_until_count, 0,
                "clean scheme resubmits must not call wait_until on the submit path"
            );
        });
        assert!(
            !scheme.partition_last_tvs().is_empty(),
            "per-partition timelines are tracked after submit"
        );
    }

    #[test]
    fn mutation_marks_dirty_and_rerecords_once() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme, _node0, _buf, _cb) = clean_scheme(&device, &pool);
        scheme.submit().unwrap();

        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats(),
            ReplayStats {
                records: 1,
                resubmit_hits: 1,
                topology_records: 0,
                clean_submits: 1,
                specialization_warms: 0,
                specialization_promotions: 0,
                specialization_demotions: 0,
                ..Default::default()
            }
        );
        #[cfg(feature = "metal")]
        assert_eq!(scheme.replay_stats().records, 1);

        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let parcel2 = retained_buffer(&pool);
        scheme
            .node("b", &pipeline)
            .with_parcel(&parcel2, NodeAccess::Write)
            .dispatch(1, 1, 1);

        assert!(scheme.is_dirty());
        scheme.submit().unwrap();
        scheme.submit().unwrap();

        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats(),
            ReplayStats {
                records: 2,
                resubmit_hits: 2,
                topology_records: 0,
                clean_submits: 2,
                specialization_warms: 0,
                specialization_promotions: 0,
                specialization_demotions: 0,
                // Adding a node replaces the retained command buffer.
                retained_evictions: 1,
                ..Default::default()
            }
        );
        #[cfg(feature = "metal")]
        assert_eq!(scheme.replay_stats().records, 2);
    }

    #[test]
    fn set_node_pipeline_rerecords_once_then_resubmits() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme, node0, _buf, _cb) = clean_scheme(&device, &pool);
        scheme.submit().unwrap();

        let shader = mock_shader(&device);
        let pipeline2 = mock_pipeline(&device, &shader);
        scheme.set_node_pipeline(node0, &pipeline2).unwrap();
        assert!(scheme.is_dirty());
        scheme.submit().unwrap();
        assert!(!scheme.is_dirty());
        scheme.submit().unwrap();

        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats(),
            ReplayStats {
                records: 2,
                resubmit_hits: 2,
                topology_records: 0,
                // Submits 2 and 4: the swap makes 3 params-dirty.
                clean_submits: 2,
                specialization_warms: 0,
                specialization_promotions: 0,
                specialization_demotions: 0,
                // Swapping the pipeline replaces the retained command buffer.
                retained_evictions: 1,
                ..Default::default()
            }
        );
        #[cfg(feature = "metal")]
        assert_eq!(scheme.replay_stats().records, 2);
    }

    #[test]
    fn node_id_from_another_scheme_is_rejected() {
        let device = mock_runtime();
        let pool = &device;
        let (mut scheme_a, node_a, _buf_a, _cb) = clean_scheme(&device, &pool);
        let (scheme_b, _node_b, _buf_b, _cb_b) = clean_scheme(&device, &pool);

        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let err = scheme_a
            .set_node_pipeline(
                NodeId {
                    scheme_id: scheme_b.scheme_id,
                    index: node_a.index as u32,
                },
                &pipeline,
            )
            .expect_err("foreign node id must be rejected");
        assert!(err.to_string().contains("belongs to scheme"), "unexpected error: {err}");
        assert!(!scheme_a.is_dirty(), "a rejected id must not dirty the scheme");
    }

    #[test]
    fn set_node_pipeline_keeps_other_partition_retained() {
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let p_a = mock_pipeline(&device, &shader);
        let p_a2 = mock_pipeline(&device, &shader);
        let p_b = mock_pipeline(&device, &shader);
        let p_c = mock_pipeline(&device, &shader);
        let buf0 = retained_buffer(&pool);
        let buf1 = retained_buffer(&pool);

        let mut scheme = Scheme::new(&ctx);
        let node_a = scheme
            .node("a", &p_a)
            .with_parcel(&buf0, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("b", &p_b)
            .with_parcel(&buf0, NodeAccess::Read)
            .with_parcel(&buf1, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("c", &p_c)
            .with_parcel(&buf1, NodeAccess::Read)
            .dispatch(1, 1, 1);

        scheme.submit().unwrap();
        scheme.submit().unwrap();
        let records_after_warmup = scheme.replay_stats().records;
        #[cfg(not(feature = "metal"))]
        let resubmits_after_warmup = scheme.replay_stats().resubmit_hits;

        scheme.set_node_pipeline(node_a, &p_a2).unwrap();
        scheme.submit().unwrap();

        assert_eq!(
            scheme.replay_stats().records,
            records_after_warmup + 1,
            "params-only pipeline swap must record once"
        );
        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats().resubmit_hits,
            resubmits_after_warmup + 1,
            "unchanged partition must resubmit instead of a full scheme re-record"
        );

        device.with_mock(|m| {
            let saw_new = m.retained_graphs.values().any(|cmds| {
                cmds.iter().any(|c| {
                    matches!(
                        c,
                        crate::backend::GraphCommand::Compute(crate::backend::GpuCommand::SetPipeline(p))
                            if *p == p_a2.handle
                    )
                })
            });
            assert!(saw_new, "re-recorded partition must bake the swapped pipeline");
        });
    }

    #[test]
    fn is_settled_true_before_first_reference() {
        let device = mock_runtime();
        let pool = &device;
        let parcel = retained_buffer(&pool);
        assert!(parcel.is_settled(), "never-referenced parcel is settled");
    }

    #[test]
    fn frame_timeline_value_round_trip() {
        use crate::timeline::TimelineValue;

        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let (mut scheme, _buf) = recording_scheme(&device, &pool, &ctx);
        let frame = scheme.submit().unwrap();
        let tv = frame.timeline_value();
        assert!(tv > 0);
        assert_eq!(TimelineValue::from(frame.handle()), tv);
        assert_eq!(frame.timeline_value(), tv);
    }

    #[test]
    fn frame_wait_completes_submission() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let (mut scheme, _buf) = recording_scheme(&device, &pool, &ctx);
        let frame = scheme.submit().unwrap();
        frame.wait(&ctx).unwrap();
        assert!(ctx.gpu_progress() >= frame.timeline_value());
    }

    #[test]
    fn submit_returns_frame_without_calling_wait() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let (mut scheme, _buf) = recording_scheme(&device, &pool, &ctx);
        let frame = scheme.submit().unwrap();
        assert!(frame.timeline_value() > 0, "submit must return a frame token");
        // Non-blocking: a second submit must succeed without waiting on the first frame.
        let frame2 = scheme.submit().unwrap();
        assert!(frame2.timeline_value() >= frame.timeline_value());
        frame2.wait(&ctx).unwrap();
    }

    #[test]
    fn submit_stamps_parcel_references() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let parcel = retained_buffer(&pool);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("a", &pipeline)
            .with_parcel(&parcel, NodeAccess::Write)
            .dispatch(1, 1, 1);

        let frame1 = scheme.submit().unwrap();
        assert_eq!(
            parcel.last_referenced_on(ctx.backend_handle()),
            Some(frame1.timeline_value())
        );

        let frame2 = scheme.submit().unwrap();
        assert!(
            frame2.timeline_value() >= frame1.timeline_value(),
            "timeline must be monotonic"
        );
        assert_eq!(
            parcel.last_referenced_on(ctx.backend_handle()),
            Some(frame2.timeline_value()),
            "resubmit path must also stamp parcel references"
        );
    }

    #[test]
    fn lease_texture_records_once_resubmits_clean() {
        let device = mock_runtime();
        let (mut scheme, _lease, _cb) = leased_texture_scheme(&device);

        scheme.submit().expect("first submit records");
        scheme.submit().expect("second submit resubmits");
        scheme.submit().expect("third submit resubmits");

        assert_eq!(scheme.replay_stats().records, 1, "exactly one record");
        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats().resubmit_hits,
            2,
            "remaining submits are retention hits"
        );
    }

    #[test]
    fn lease_backing_stamped_per_submit() {
        let device = mock_runtime();
        let (mut scheme, lease, _cb) = leased_texture_scheme(&device);
        let ctx = scheme.ctx.clone();

        let frame1 = scheme.submit().unwrap();
        assert_eq!(
            lease.parcel().last_referenced_on(ctx.backend_handle()),
            Some(frame1.timeline_value())
        );

        let frame2 = scheme.submit().unwrap();
        assert!(frame2.timeline_value() >= frame1.timeline_value());
        assert_eq!(
            lease.parcel().last_referenced_on(ctx.backend_handle()),
            Some(frame2.timeline_value()),
            "lease backing must be stamped on resubmit"
        );
    }

    #[test]
    fn lease_backing_recycled_on_scheme_drop() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let outstanding_before = ctx.with_transient_pool(|pool| pool.outstanding_bytes().texture);

        {
            let _scheme = Scheme::new(&ctx);
            let lease = ctx
                .lease_texture(
                    4,
                    4,
                    TextureFormat::Rgba8Unorm,
                    TextureKind::Interpolated,
                    TextureFlags::COPY_DST | TextureFlags::COPY_SRC,
                )
                .expect("lease");
            assert!(
                ctx.with_transient_pool(|pool| pool.outstanding_bytes().texture > outstanding_before),
                "leased backing counts as pool outstanding"
            );
            drop(lease);
            drop(_scheme);
        }

        assert_eq!(
            ctx.with_transient_pool(|pool| pool.outstanding_bytes().texture),
            outstanding_before,
            "outstanding drops when the last lease clone is dropped"
        );
        assert_eq!(
            ctx.with_transient_pool(|pool| pool.pending_count()),
            1,
            "dropped lease backing is parked in the pool"
        );
    }

    #[test]
    fn lease_reusable_across_schemes() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let lease = ctx.lease_buffer(64).expect("lease");

        let mut scheme_a = Scheme::new(&ctx);
        scheme_a
            .node("a", &pipeline)
            .with_parcel(&lease, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme_a.submit().expect("scheme a");

        let mut scheme_b = Scheme::new(&ctx);
        scheme_b
            .node("b", &pipeline)
            .with_parcel(&lease, NodeAccess::ReadWrite)
            .dispatch(1, 1, 1);
        scheme_b.submit().expect("scheme b");
    }

    #[test]
    fn interned_lease_survives_handle_drop() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let outstanding_before = ctx.transient_outstanding_bytes().texture;

        let mut scheme = Scheme::new(&ctx);
        let lease = ctx
            .lease_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .expect("lease");
        scheme
            .node("write_tex", &pipeline)
            .with_parcel(&lease, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let outstanding_held = ctx.transient_outstanding_bytes().texture;
        assert!(outstanding_held > outstanding_before);

        drop(lease);
        assert_eq!(
            ctx.transient_outstanding_bytes().texture,
            outstanding_held,
            "scheme intern keeps the backing alive after the user handle is dropped"
        );

        scheme.submit().expect("submit after lease handle drop");

        drop(scheme);
        assert_eq!(
            ctx.transient_outstanding_bytes().texture,
            outstanding_before,
            "pool return happens when the interned clone is dropped"
        );
    }

    #[test]
    fn interned_compute_pipeline_survives_handle_drop() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buffer = retained_buffer(&device);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write", &pipeline)
            .with_parcel(&buffer, NodeAccess::Write)
            .dispatch(1, 1, 1);
        drop(pipeline);
        scheme
            .submit()
            .expect("scheme intern keeps the compute pipeline alive after the user handle is dropped");
    }

    #[test]
    fn pool_return_waits_for_last_lease_clone() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let outstanding_before = ctx.transient_outstanding_bytes().buffer;

        let lease = ctx.lease_buffer(64).expect("lease");
        {
            let mut scheme = Scheme::new(&ctx);
            scheme
                .node("write", &pipeline)
                .with_parcel(&lease, NodeAccess::Write)
                .dispatch(1, 1, 1);
            scheme.submit().expect("submit");
            drop(scheme);
            assert!(
                ctx.transient_outstanding_bytes().buffer > outstanding_before,
                "user lease keeps the backing after the scheme is dropped"
            );
        }

        drop(lease);
        assert_eq!(
            ctx.transient_outstanding_bytes().buffer,
            outstanding_before,
            "pool return happens on the last lease clone after settle"
        );
        assert_eq!(
            ctx.with_transient_pool(|pool| pool.pending_count()),
            1,
            "dropped lease backing is parked in the pool"
        );
    }

    // ---- CPU dispatch nodes -------------------------------------------------

    fn u32_buffer(pool: &Runtime, data: &[u32]) -> crate::Buffer {
        pool.acquire_buffer_with_data(data, BufferKind::Scattered)
            .expect("alloc buffer")
    }

    fn read_u32(frame: &mut Submission, parcel: &crate::Parcel) -> Vec<u32> {
        (frame >> parcel).take::<u32>().expect("host take").to_vec()
    }

    #[test]
    fn host_sink_copies_in_submission_and_gates_replay_while_view_lives() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let source = u32_buffer(&device, &[11, 22, 33, 44]);
        let (allocs_before, frees_before) = mock_readback_counts(&device);

        let mut scheme = Scheme::new(&ctx);
        let sink = MemoryExchange::new(&ctx)
            .bind_host_sink(&mut scheme, source.whole())
            .expect("bind host sink");
        assert_eq!(sink.byte_size(), 16);
        assert!(matches!(
            scheme.desc.ir.nodes.last().map(|node| &node.kind),
            Some(NodeKind::CopyBuffer { .. })
        ));
        let (allocs_after, _) = mock_readback_counts(&device);
        assert_eq!(allocs_after - allocs_before, 1);

        let mut submission = scheme.submit().expect("submit sink copy");
        let view = (&mut submission >> &sink).take::<u32>().expect("take host sink");
        assert_eq!(&*view, &[11, 22, 33, 44]);

        let err = scheme.submit().expect_err("live sink view must gate overwrite");
        assert!(err.to_string().contains("host view is live"), "{err}");
        drop(view);

        let mut replay = scheme.submit().expect("replay after sink view drop");
        assert_eq!(
            &*(&mut replay >> &sink).take::<u32>().expect("take replayed sink"),
            &[11, 22, 33, 44]
        );

        drop(sink);
        let (_, frees_while_scheme_lives) = mock_readback_counts(&device);
        assert_eq!(frees_while_scheme_lives, frees_before);
        drop(scheme);
        let (_, frees_after) = mock_readback_counts(&device);
        assert_eq!(frees_after - frees_before, 1);
    }

    #[test]
    fn cpu_node_appends_ir_node_and_allocates_staging() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let buf = u32_buffer(&pool, &[1, 2, 3, 4]);
        let (allocs_before, _) = mock_readback_counts(&device);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .cpu_node("double")
            .with_parcel(&buf, NodeAccess::ReadWrite)
            .dispatch(|data: &mut [u32]| {
                for d in data {
                    *d *= 2;
                }
            })
            .expect("record cpu node");

        assert_eq!(scheme.ir_node_count(), 1);
        assert_eq!(scheme.cpu_dispatch_count(), 1);
        assert!(scheme.is_dirty());
        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::CpuDispatch { cpu_id: 0 } => {}
            other => panic!("expected CpuDispatch node, got {other:?}"),
        }
        assert_eq!(scheme.desc.ir.nodes[0].bindings.len(), 1);
        assert_eq!(scheme.desc.ir.nodes[0].bindings[0].access, NodeAccess::ReadWrite);
        let (allocs_after, _) = mock_readback_counts(&device);
        assert_eq!(
            allocs_after - allocs_before,
            1,
            "ReadWrite binding allocates one readback staging"
        );
        let exec = &scheme.desc.cpu_dispatches[0];
        assert!(exec.bindings[0].readback.is_some());
        assert!(exec.bindings[0].upload.is_some());

        let (_, frees_before) = mock_readback_counts(&device);
        drop(scheme);
        let (_, frees_after) = mock_readback_counts(&device);
        assert_eq!(frees_after - frees_before, 1, "scheme drop frees readback staging");
    }

    #[test]
    fn cpu_node_staging_follows_access() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let a = u32_buffer(&pool, &[1, 2]);
        let b = u32_buffer(&pool, &[3, 4]);
        let c = u32_buffer(&pool, &[5, 6]);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .cpu_node("mixed")
            .with_parcel(&a, NodeAccess::Read)
            .with_parcel(&b, NodeAccess::Overwrite)
            .with_parcel(&c, NodeAccess::Write)
            .dispatch(|_a: &[u32], _b: &mut [u32], _c: &mut [u32]| {})
            .expect("record");
        let b = &scheme.desc.cpu_dispatches[0].bindings;
        assert!(b[0].readback.is_some() && b[0].upload.is_none(), "Read: download only");
        assert!(
            b[1].readback.is_none() && b[1].upload.is_some(),
            "Overwrite: upload only"
        );
        assert!(
            b[2].readback.is_some() && b[2].upload.is_some(),
            "Write: download then upload"
        );
    }

    #[test]
    fn cpu_node_rejects_mismatched_virtual_main() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let buf = u32_buffer(&pool, &[1, 2, 3, 4]);
        let (allocs_before, frees_before) = mock_readback_counts(&device);

        let mut scheme = Scheme::new(&ctx);
        // Two slice parameters, one binding.
        let err = scheme
            .cpu_node("bad_arity")
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(|_a: &[u32], _b: &[u32]| {})
            .unwrap_err();
        assert!(format!("{err}").contains("slice parameter"), "{err}");
        // Read access but `&mut [T]` parameter.
        let err = scheme
            .cpu_node("bad_mut")
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(|_a: &mut [u32]| {})
            .unwrap_err();
        assert!(format!("{err}").contains("Read"), "{err}");
        // Element size does not divide the parcel (16 bytes / 3).
        let err = scheme
            .cpu_node("bad_stride")
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(|_a: &[[u8; 3]]| {})
            .unwrap_err();
        assert!(format!("{err}").contains("multiple"), "{err}");
        // Scalar count mismatch.
        let err = scheme
            .cpu_node("bad_scalars")
            .with_parcel(&buf, NodeAccess::Read)
            .with_param(1)
            .dispatch(|_a: &[u32]| {})
            .unwrap_err();
        assert!(format!("{err}").contains("scalar"), "{err}");

        assert_eq!(scheme.ir_node_count(), 0, "failed records leave no node");
        assert_eq!(scheme.cpu_dispatch_count(), 0);
        let (allocs_after, frees_after) = mock_readback_counts(&device);
        assert_eq!(
            allocs_after - allocs_before,
            frees_after - frees_before,
            "no staging leaked"
        );
    }

    #[test]
    fn cpu_node_rejects_texture_parcel() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let tex = pool
            .acquire_texture(
                2,
                2,
                crate::types::TextureFormat::Rgba8Unorm,
                crate::types::TextureKind::Direct,
                crate::types::TextureFlags::empty(),
                None,
            )
            .expect("texture");
        let mut scheme = Scheme::new(&ctx);
        let err = scheme
            .cpu_node("tex")
            .with_parcel(&tex, NodeAccess::Read)
            .dispatch(|_a: &[u8]| {})
            .unwrap_err();
        assert!(format!("{err}").contains("buffer parcel"), "{err}");
    }

    #[test]
    fn cpu_node_is_isolated_in_its_own_wave_and_partition() {
        use crate::task_graph::analysis;

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let a = u32_buffer(&pool, &[0; 8]);
        let b = u32_buffer(&pool, &[0; 8]);
        let c = u32_buffer(&pool, &[0; 8]);

        let mut scheme = Scheme::new(&ctx);
        // wave 0: gpu writes A         | independent gpu writes C
        // wave 0': cpu reads A, writes B (same depth as C, but must be alone)
        // wave 1: gpu reads B
        scheme
            .node("produce_a", &pipeline)
            .with_parcel(&a, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .cpu_node("host")
            .with_parcel(&a, NodeAccess::Read)
            .with_parcel(&b, NodeAccess::Overwrite)
            .dispatch(|_a: &[u32], _b: &mut [u32]| {})
            .expect("record");
        scheme
            .node("independent_c", &pipeline)
            .with_parcel(&c, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("consume_b", &pipeline)
            .with_parcel(&b, NodeAccess::Read)
            .dispatch(1, 1, 1);

        let edges = analysis::build_edges(&scheme.desc.ir);
        let schedule = analysis::schedule_waves(&scheme.desc.ir, &edges);
        let waves: Vec<Vec<usize>> = schedule.waves.iter().map(|w| w.node_indices.clone()).collect();
        assert_eq!(
            waves,
            vec![vec![0, 2], vec![1], vec![3]],
            "cpu node (1) is peeled from its depth group into its own wave"
        );
        assert_eq!(
            analysis::wave_cpu_dispatch(&scheme.desc.ir, &schedule.waves[1]),
            Some(0)
        );
        assert!(
            !schedule.waves[1].barriers_before.is_empty(),
            "producer→cpu edge yields a barrier on A"
        );
        assert!(
            !schedule.waves[2].barriers_before.is_empty(),
            "cpu→consumer edge yields a barrier on B"
        );

        let parts = analysis::partition_wave_ranges(
            &scheme.desc.ir,
            &schedule,
            crate::runtime::ComputePartitionSplit::BarrierCost,
        );
        assert_eq!(parts, vec![0..1, 1..2, 2..3], "cpu wave is its own partition");
    }

    #[test]
    fn cpu_node_runs_on_mock_and_resubmits() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let data = u32_buffer(&pool, &[1, 2, 3, 4]);
        let out = u32_buffer(&pool, &[0; 4]);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .cpu_node("scale_into")
            .with_parcel(&data, NodeAccess::ReadWrite)
            .with_parcel(&out, NodeAccess::Overwrite)
            .with_param(10)
            .with_param(0.5f32.to_bits())
            .dispatch(|data: &mut [u32], out: &mut [u32], add: u32, half: f32| {
                assert_eq!(half, 0.5);
                for (o, d) in out.iter_mut().zip(data.iter_mut()) {
                    *d += 1;
                    *o = *d + add;
                }
            })
            .expect("record");

        let mut frame = scheme.submit().expect("first submit");
        assert_eq!(read_u32(&mut frame, &*data), vec![2, 3, 4, 5]);
        assert_eq!(read_u32(&mut frame, &*out), vec![12, 13, 14, 15]);

        // Second submission observes the uploaded result of the first.
        let mut frame = scheme.submit().expect("second submit");
        assert_eq!(read_u32(&mut frame, &*data), vec![3, 4, 5, 6]);
        assert_eq!(read_u32(&mut frame, &*out), vec![13, 14, 15, 16]);
        assert!(!scheme.is_dirty());
    }

    #[test]
    fn cpu_node_download_and_upload_are_separate_transfer_submits() {
        use crate::backend::GpuCommand;

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let data = u32_buffer(&pool, &[1, 2, 3, 4]);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("gpu_write", &pipeline)
            .with_parcel(&data, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .cpu_node("host_rw")
            .with_parcel(&data, NodeAccess::ReadWrite)
            .dispatch(|_d: &mut [u32]| {})
            .expect("record");
        scheme
            .node("gpu_read", &pipeline)
            .with_parcel(&data, NodeAccess::Read)
            .dispatch(1, 1, 1);

        crate::test_support::mock_reset_tracking(&device);
        scheme.submit().expect("submit");

        let handle = data.buffer_handle().unwrap();
        let (downloads, uploads, barriers) = crate::test_support::with_mock(&device, |m| {
            let mut downloads = 0;
            let mut uploads = 0;
            let mut barriers = Vec::new();
            for batch in &m.recorded_compute_commands {
                for cmd in batch {
                    match cmd {
                        GpuCommand::CopyBuffer { src, dst, .. } => {
                            if *src == handle {
                                downloads += 1;
                            }
                            if *dst == handle {
                                uploads += 1;
                            }
                        }
                        GpuCommand::ResourceBarrier { buffers, .. } => {
                            barriers.extend(buffers.iter().filter(|(h, _)| *h == handle).map(|(_, u)| *u));
                        }
                        _ => {}
                    }
                }
            }
            (downloads, uploads, barriers)
        });
        assert_eq!(downloads, 1, "one device→staging copy");
        assert_eq!(uploads, 1, "one staging→device copy");
        assert!(
            barriers
                .iter()
                .any(|u| u.dst.kinds == crate::task_graph::UsageKindFlags::TRANSFER
                    && u.dst.access == crate::task_graph::NodeAccessUnion::ReadOnly
                    && u.src.kinds.contains(crate::task_graph::UsageKindFlags::COMPUTE)),
            "download barrier: compute write → transfer read; got {barriers:?}"
        );
        assert!(
            barriers
                .iter()
                .any(|u| u.dst.kinds == crate::task_graph::UsageKindFlags::TRANSFER
                    && u.dst.access == crate::task_graph::NodeAccessUnion::Write),
            "upload barrier: → transfer write; got {barriers:?}"
        );
    }

    #[test]
    fn host_claim_survives_parcel_drop_after_take() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let (mut scheme, parcel) = recording_scheme_with_parcel(&device, &pool, &ctx);
        let mut frame = scheme.submit().expect("submit");
        let view = (&mut frame >> &*parcel).take::<u8>().expect("take");
        drop(parcel);
        assert_eq!(view.len(), 32, "reads full logical buffer size");
    }

    #[test]
    fn host_claim_then_parcel_drop_stales_next_submit() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let (mut scheme, parcel) = recording_scheme_with_parcel(&device, &pool, &ctx);
        let mut frame1 = scheme.submit().expect("submit 1");
        let loan1 = (&mut frame1 >> &*parcel).take::<u8>().expect("take frame1");
        drop(parcel);
        assert!(
            matches!(scheme.submit(), Err(GoldyError::StaleResource)),
            "resubmit after dropping a bound retained buffer must fail"
        );
        assert_eq!(loan1.len(), 32);
    }

    /// Returning a bound transient to the pool must invalidate the scheme — same as drop.
    ///
    /// Runs on the mock backend (all host platforms). GPU coverage for Metal/Vulkan/DX12
    /// is `scheme_return_transient_texture_invalidates_retained_scheme` in
    /// `tests/scheme_compute_integration.rs` (Vulkan/DX12 need a machine with those backends).
    #[test]
    fn return_transient_texture_invalidates_bound_scheme() {
        let device = mock_runtime();
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let tex = ctx
            .acquire_transient_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .expect("transient texture");

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write_tex", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.submit().expect("first submit");

        ctx.return_transient_texture(tex);

        assert!(
            matches!(scheme.submit(), Err(GoldyError::StaleResource)),
            "resubmit after return_transient_texture must fail (stamp retired on pool return)"
        );
    }

    /// After stamp retirement, a re-acquired transient is a new deed and can bind a new scheme.
    #[test]
    fn return_transient_texture_reacquire_binds_fresh_scheme() {
        let device = mock_runtime();
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let tex = ctx
            .acquire_transient_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .expect("transient texture");
        let handle = tex.texture_handle();

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write_tex", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.submit().expect("first submit");
        ctx.return_transient_texture(tex);
        assert!(matches!(scheme.submit(), Err(GoldyError::StaleResource)));

        // Epoch-gate: mock may need progress for ready_after; wait on high water.
        let hw = ctx.high_water_timeline();
        if hw > 0 {
            let _ = ctx.wait_until(hw);
        }

        let tex2 = ctx
            .acquire_transient_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::DirectInterpolated,
                TextureFlags::empty(),
            )
            .expect("reacquire");
        assert_eq!(tex2.texture_handle(), handle, "pool should reuse GPU texture");

        let mut scheme2 = Scheme::new(&ctx);
        scheme2
            .node("write_tex", &pipeline)
            .with_parcel(&tex2, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme2
            .submit()
            .expect("fresh scheme with re-acquired texture must submit");
    }

    #[test]
    fn return_transient_buffer_invalidates_bound_scheme() {
        let device = mock_runtime();
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let buf = ctx
            .acquire_transient_buffer(64, BufferKind::Scattered, BufferFlags::empty(), None)
            .expect("transient buffer");

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("a", &pipeline)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.submit().expect("first submit");

        ctx.return_transient_buffer(buf);

        assert!(
            matches!(scheme.submit(), Err(GoldyError::StaleResource)),
            "resubmit after return_transient_buffer must fail"
        );
    }

    #[test]
    fn host_claim_concurrent_submits_succeed() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let parcel = pool
            .acquire_buffer_with_data(&[7u32; 8], BufferKind::Scattered)
            .expect("parcel");
        let mut scheme = Scheme::new(&ctx);
        let mut frame1 = scheme.submit().expect("first submit");
        let mut frame2 = scheme.submit().expect("second submit without waiting on frame1");

        let loan1 = (&mut frame1 >> &*parcel).take::<u8>().expect("read frame1");
        let loan2 = (&mut frame2 >> &*parcel).take::<u8>().expect("read frame2");
        assert_eq!(loan1.len(), 32);
        assert_eq!(loan2.len(), 32);
        for chunk in loan1.chunks_exact(4) {
            assert_eq!(u32::from_le_bytes(chunk.try_into().unwrap()), 7);
        }
    }

    #[test]
    fn host_read_pool_recycles_after_view_drop() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let parcel = pool
            .acquire_buffer_with_data(&[3u32; 8], BufferKind::Scattered)
            .expect("parcel");
        let mut scheme = Scheme::new(&ctx);

        let mut frame1 = scheme.submit().expect("submit 1");
        {
            let loan = (&mut frame1 >> &*parcel).take::<u8>().expect("read frame1");
            assert_eq!(loan.len(), 32);
        }
        let allocs_after_first = ctx.host_read_staging_alloc_count();
        assert!(allocs_after_first >= 1);
        let mut frame2 = scheme.submit().expect("submit 2 after view drop");
        let loan2 = (&mut frame2 >> &*parcel)
            .take::<u8>()
            .expect("read frame2 after pool recycle");
        assert_eq!(loan2.len(), 32);
        assert_eq!(
            ctx.host_read_staging_alloc_count(),
            allocs_after_first,
            "pool recycles staging buffer after take returns"
        );
    }

    #[test]
    fn host_claim_rejects_foreign_device_parcel() {
        let device_a = mock_runtime();
        let device_b = mock_runtime();
        let pool = &device_a;
        let ctx_a = device_a.create_context().unwrap();
        let ctx_b = device_b.create_context().unwrap();
        let parcel = retained_buffer(&pool);
        let mut scheme = Scheme::new(&ctx_b);
        let mut frame = scheme.submit().expect("submit");
        let err = (&mut frame >> &*parcel)
            .take::<u8>()
            .expect_err("cross-device take must fail");
        assert!(err.to_string().contains("home device"), "unexpected error: {err}");
        drop(ctx_a);
    }

    #[test]
    fn host_claim_rejects_zero_byte_buffer() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let parcel = pool.acquire_buffer(0, BufferKind::Scattered, None, crate::types::BufferFlags::empty(), None);
        if parcel.is_err() {
            return;
        }
        let parcel = parcel.unwrap();
        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let err = (&mut frame >> &*parcel)
            .take::<u8>()
            .expect_err("zero-byte take must fail");
        assert!(err.to_string().contains("non-zero"), "unexpected error: {err}");
    }

    // ------------------------------------------------------------------
    // Texture grant tests
    // ------------------------------------------------------------------

    fn texture_parcel(pool: &Runtime) -> crate::Texture {
        pool.acquire_texture(
            4,
            4,
            TextureFormat::Rgba8Unorm,
            TextureKind::Direct,
            TextureFlags::COPY_SRC,
            None,
        )
        .expect("texture parcel")
    }

    #[test]
    fn host_claim_texture_basic_succeeds() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let texture = texture_parcel(&pool);

        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let loan = (&mut frame >> &*texture).take::<u8>().expect("read texture");
        assert_eq!(loan.len(), 4 * 4 * 4, "Rgba8Unorm 4×4 = 64 bytes");
    }

    #[test]
    fn host_claim_texture_pool_recycles() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let texture = texture_parcel(&pool);

        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let loan = (&mut frame >> &*texture).take::<u8>().expect("read");
        drop(loan);
        let allocs_after_first = ctx.host_read_staging_alloc_count();
        assert!(allocs_after_first >= 1);

        let mut frame2 = scheme.submit().expect("resubmit");
        let _loan2 = (&mut frame2 >> &*texture).take::<u8>().expect("read frame2");
        assert_eq!(
            ctx.host_read_staging_alloc_count(),
            allocs_after_first,
            "recycled: no new alloc"
        );
    }

    #[test]
    fn host_claim_texture_concurrent_submits() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let texture = texture_parcel(&pool);

        let mut scheme = Scheme::new(&ctx);
        let mut frame1 = scheme.submit().expect("first submit");
        let mut frame2 = scheme.submit().expect("second submit without waiting on frame1");

        let loan1 = (&mut frame1 >> &*texture).take::<u8>().expect("read frame1");
        let loan2 = (&mut frame2 >> &*texture).take::<u8>().expect("read frame2");
        assert_eq!(loan1.len(), loan2.len());
    }

    #[test]
    fn host_claim_texture_rejects_sampled_only_texture() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();

        let texture = pool
            .acquire_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::Interpolated,
                TextureFlags::COPY_SRC,
                None,
            )
            .expect("texture");
        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let err = (&mut frame >> &*texture)
            .take::<u8>()
            .expect_err("must reject Interpolated texture");
        assert!(
            err.to_string().contains("Direct") || err.to_string().contains("Interpolated"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn host_claim_texture_rejects_missing_copy_src_flag() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();

        let texture = pool
            .acquire_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::empty(),
                None,
            )
            .expect("texture");
        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let err = (&mut frame >> &*texture)
            .take::<u8>()
            .expect_err("must reject missing COPY_SRC flag");
        assert!(err.to_string().contains("COPY_SRC"), "unexpected error: {err}");
    }

    #[test]
    fn host_claim_texture_after_take_parcel_drop() {
        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let texture = texture_parcel(&pool);

        let mut scheme = Scheme::new(&ctx);
        let mut frame = scheme.submit().expect("submit");
        let loan = (&mut frame >> &*texture).take::<u8>().expect("take");
        drop(texture);
        assert_eq!(loan.len(), 4 * 4 * 4);
    }

    // ------------------------------------------------------------------
    // Present-on-scheme tests
    // ------------------------------------------------------------------

    #[cfg(feature = "graphics")]
    struct MockWindow;

    #[cfg(feature = "graphics")]
    impl raw_window_handle::HasWindowHandle for MockWindow {
        fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::WindowHandle::borrow_raw(raw_window_handle::RawWindowHandle::Web(
                    raw_window_handle::WebWindowHandle::new(0),
                ))
            })
        }
    }

    #[cfg(feature = "graphics")]
    impl raw_window_handle::HasDisplayHandle for MockWindow {
        fn display_handle(&self) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
            Ok(unsafe {
                raw_window_handle::DisplayHandle::borrow_raw(raw_window_handle::RawDisplayHandle::Web(
                    raw_window_handle::WebDisplayHandle::new(),
                ))
            })
        }
    }

    #[cfg(feature = "graphics")]
    fn mock_swapchain_pool(device: &Arc<Runtime>) -> (Context, crate::swapchain_pool::SwapchainPool) {
        let ctx = device.create_context().unwrap();
        let pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("swapchain pool");
        (ctx, pool)
    }

    #[cfg(feature = "graphics")]
    fn mock_present_count(device: &Arc<Runtime>) -> usize {
        let backend = device.inner.backend.lock().unwrap();
        backend.test_surface_present_count()
    }

    #[cfg(feature = "graphics")]
    fn consume_present(tx: &Transaction, submission: &mut Submission) {
        tx.claim(submission).expect("claim").consume().expect("present");
    }

    #[cfg(feature = "graphics")]
    fn register_exchange_with_copy(scheme: &mut Scheme, lease: &crate::swapchain_pool::PresentLease) -> Transaction {
        let rt = scheme
            .context()
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        scheme.copy_to_present(&rt, lease);
        scheme.register_present_exchange(lease)
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_rejects_dispatch_mesh_without_pipeline() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        {
            let mut pass = scheme.render_pass("mesh", &rt, crate::types::TargetLoad::Discard);
            pass.dispatch_mesh(1, 1, 1);
            pass.finish();
        }
        let err = scheme.submit().expect_err("dispatch_mesh without pipeline");
        let s = err.to_string();
        assert!(s.contains("set_mesh_pipeline"), "unexpected error: {s}");
    }

    #[test]
    fn submit_rejects_blas_as_shader_accel() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let blas = crate::AccelerationStructure::blas_triangles(&device, 1, 3, 12).expect("BLAS");
        let pipeline = mock_pipeline(&device, &mock_shader(&device));
        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("trace", &pipeline)
            .with_parcel(&blas, NodeAccess::Read)
            .dispatch(1, 1, 1);
        let err = scheme.submit().expect_err("BLAS as Accel");
        let s = err.to_string();
        assert!(s.contains("BLAS"), "unexpected error: {s}");
    }

    #[test]
    fn build_blas_rejects_vertex_range_past_parcel() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let verts = pool
            .acquire_buffer(12, BufferKind::Scattered, None, BufferFlags::ACCEL_INPUT, None)
            .expect("verts");
        let blas = crate::AccelerationStructure::blas_triangles(&device, 2, 6, 12).expect("BLAS");
        let mut scheme = Scheme::new(&ctx);
        let err = scheme
            .build_blas(&blas, verts.whole(), 6, 12, None)
            .expect_err("vertex range");
        let s = err.to_string();
        assert!(s.contains("exceeds parcel size"), "unexpected error: {s}");
    }

    #[test]
    fn build_blas_rejects_index_count_not_multiple_of_three() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let verts = pool
            .acquire_buffer(36, BufferKind::Scattered, None, BufferFlags::ACCEL_INPUT, None)
            .expect("verts");
        let idx = pool
            .acquire_buffer(16, BufferKind::Scattered, None, BufferFlags::ACCEL_INPUT, None)
            .expect("idx");
        let blas = crate::AccelerationStructure::blas_triangles(&device, 2, 3, 12).expect("BLAS");
        let mut scheme = Scheme::new(&ctx);
        let err = scheme
            .build_blas(&blas, verts.whole(), 3, 12, Some((idx.whole(), 4)))
            .expect_err("index_count");
        let s = err.to_string();
        assert!(s.contains("multiple of 3"), "unexpected error: {s}");
    }

    #[test]
    fn tlas_retains_blas_after_caller_drop() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let blas = crate::AccelerationStructure::blas_triangles(&device, 1, 3, 12).expect("BLAS");
        let tlas = crate::AccelerationStructure::tlas(&device, 1).expect("TLAS");
        let blas_handle = blas.handle;
        let mut scheme = Scheme::new(&ctx);
        let identity = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        scheme
            .build_tlas(
                &tlas,
                &[crate::AccelInstance {
                    blas: &blas,
                    transform: identity,
                    mask: 0xFF,
                    custom_index: 0,
                }],
            )
            .expect("build_tlas");
        drop(blas);
        device.with_mock(|m| {
            assert!(m.has_accel(blas_handle), "TLAS must keep the BLAS GPU object alive");
        });
        drop(tlas);
        device.with_mock(|m| {
            assert!(!m.has_accel(blas_handle), "BLAS should destroy after last TLAS drop");
        });
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn register_present_exchange_is_metadata_only() {
        let device = mock_runtime();
        let (ctx, pool) = mock_swapchain_pool(&device);
        let lease = pool.lease();

        let mut scheme = Scheme::new(&ctx);
        assert_eq!(scheme.ir_node_count(), 0);

        let tx = scheme.register_present_exchange(&lease);
        assert_eq!(scheme.ir_node_count(), 0, "registration must not append IR nodes");
        let ClaimKey::Present { present_idx } = tx.key;
        assert_eq!(present_idx, 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn register_present_exchange_marks_dirty() {
        let device = mock_runtime();
        let (ctx, pool) = mock_swapchain_pool(&device);
        let lease = pool.lease();

        let mut scheme = Scheme::new(&ctx);
        assert!(scheme.is_dirty(), "new scheme starts dirty");

        scheme.register_present_exchange(&lease);
        assert!(
            scheme.is_dirty(),
            "register_present_exchange must mark the scheme dirty"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn bind_before_write_leaves_coarse_in_non_present_partition() {
        use crate::task_graph::analysis;

        let device = mock_runtime();
        let pool = &device;
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let parcel = retained_buffer(&pool);

        let mut scheme = Scheme::new(&ctx);
        scheme.register_present_exchange(&lease);
        scheme
            .node("coarse", &pipeline)
            .with_parcel(&parcel, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("fine", &pipeline)
            .with_parcel(&parcel, NodeAccess::Read)
            .with_present(&lease)
            .dispatch(1, 1, 1);

        let partitions = analysis::describe_logical_partitions(
            &scheme.desc.ir,
            &analysis::schedule_waves(&scheme.desc.ir, &analysis::build_edges(&scheme.desc.ir)),
        );
        assert!(
            partitions.iter().any(|p| p.is_pure_compute() && !p.has_present),
            "coarse compute must remain outside the present partition; got {partitions:?}"
        );
        assert!(
            partitions.last().is_some_and(|p| p.has_present),
            "present partition must be last; got {partitions:?}"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_rejects_unused_present_transaction() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        scheme.register_present_exchange(&lease);

        let err = scheme.submit().expect_err("submit without drawable access");
        assert!(err.to_string().contains("never accesses"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_rejects_unregistered_present_lease_access() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let pool = &device;
        let parcel = retained_buffer(&pool);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write", &pipeline)
            .with_parcel(&parcel, NodeAccess::Write)
            .with_present(&lease)
            .dispatch(1, 1, 1);

        let err = scheme.submit().expect_err("submit without registered transaction");
        assert!(
            err.to_string().contains("no exchange transaction"),
            "unexpected error: {err}"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_rejects_first_present_access_that_reads() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let mut scheme = Scheme::new(&ctx);
        scheme.register_present_exchange(&lease);
        scheme
            .node("filter", &pipeline)
            .with_present_access(&lease, NodeAccess::ReadWrite)
            .dispatch(1, 1, 1);

        let err = scheme.submit().expect_err("first present touch must be Write");
        assert!(
            err.to_string()
                .contains("first PresentLease access must be Write or Overwrite"),
            "unexpected error: {err}"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_present_appends_ir_node() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        assert_eq!(scheme.ir_node_count(), 0);

        scheme.copy_to_present(&rt, &lease);
        assert_eq!(scheme.ir_node_count(), 1);

        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::CopyRenderTarget {
                dst: ResourceId::PresentLease(0),
                ..
            } => {}
            other => panic!("expected CopyRenderTarget{{dst:PresentLease(0)}}, got {other:?}"),
        }
        assert!(scheme.is_dirty(), "copy_to_present must mark the scheme dirty");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_texture_appends_ir_node() {
        use crate::types::{TextureFlags, TextureFormat, TextureKind};

        let device = mock_runtime();
        let ctx = device.create_context().expect("context");
        let pool = &device;
        let tex = pool
            .acquire_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::COPY_SRC | TextureFlags::COPY_DST,
                None,
            )
            .expect("texture");
        let tex_handle = tex.texture_handle().expect("texture handle");

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        assert_eq!(scheme.ir_node_count(), 0);

        scheme.copy_to_texture(&rt, &tex).expect("copy_to_texture");
        assert_eq!(scheme.ir_node_count(), 1);

        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::CopyRenderTarget {
                dst: ResourceId::Texture(h),
                ..
            } => assert_eq!(*h, tex_handle),
            other => panic!("expected CopyRenderTarget{{dst:Texture}}, got {other:?}"),
        }
        assert!(scheme.is_dirty(), "copy_to_texture must mark the scheme dirty");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_texture_rejects_buffer_parcel() {
        use crate::types::{BufferKind, TextureFormat};

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().expect("context");
        let buffer = pool
            .acquire_buffer_sized::<u32>(4, BufferKind::Scattered, crate::types::BufferFlags::empty())
            .expect("buffer");

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        let err = scheme
            .copy_to_texture(&rt, &buffer)
            .expect_err("buffer parcel must fail");
        assert!(err.to_string().contains("texture parcel"), "unexpected error: {err}");
        assert_eq!(scheme.ir_node_count(), 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_texture_rejects_missing_copy_dst_flag() {
        use crate::types::{TextureFlags, TextureFormat, TextureKind};

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().expect("context");
        let texture = pool
            .acquire_texture(
                4,
                4,
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::COPY_SRC,
                None,
            )
            .expect("texture");

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        let err = scheme
            .copy_to_texture(&rt, &texture)
            .expect_err("missing COPY_DST must fail");
        assert!(err.to_string().contains("COPY_DST"), "unexpected error: {err}");
        assert_eq!(scheme.ir_node_count(), 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_texture_rejects_dimension_mismatch() {
        use crate::types::{TextureFlags, TextureFormat, TextureKind};

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().expect("context");
        let texture = pool
            .acquire_texture(
                8,
                8,
                TextureFormat::Rgba8Unorm,
                TextureKind::Direct,
                TextureFlags::COPY_DST,
                None,
            )
            .expect("texture");

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        let err = scheme
            .copy_to_texture(&rt, &texture)
            .expect_err("dimension mismatch must fail");
        assert!(
            err.to_string().contains("does not match render target"),
            "unexpected error: {err}"
        );
        assert_eq!(scheme.ir_node_count(), 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_texture_rejects_format_mismatch() {
        use crate::types::{TextureFlags, TextureFormat, TextureKind};

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().expect("context");
        let texture = pool
            .acquire_texture(
                4,
                4,
                TextureFormat::Bgra8Unorm,
                TextureKind::Direct,
                TextureFlags::COPY_DST,
                None,
            )
            .expect("texture");

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, TextureFormat::Rgba8Unorm, None)
            .expect("render target");
        let err = scheme
            .copy_to_texture(&rt, &texture)
            .expect_err("format mismatch must fail");
        assert!(
            err.to_string().contains("does not match render target"),
            "unexpected error: {err}"
        );
        assert_eq!(scheme.ir_node_count(), 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_placeholder_in_resource_slots_when_last() {
        // Correct ordering: with_views first, then with_present.
        // The placeholder must end up appended to the existing resource_slots.
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let mut scheme = Scheme::new(&ctx);

        // We can't directly inspect the builder — dispatch() consumes it and pushes into IR.
        // Instead, verify via the IR node's resource_slots.
        scheme
            .node("n", &pipeline)
            // Bind a fake slot (index 42) via raw slot push, simulated here by using
            // with_views with a ResourceHandle. We use a parcel handle for this.
            .with_present(&lease)
            .dispatch(1, 1, 1);

        // Node 0 must be a Dispatch whose resource_slots end with PRESENT_LEASE_SLOT_PLACEHOLDER.
        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::Dispatch { resource_slots, .. } => {
                assert!(
                    resource_slots.last() == Some(&crate::task_graph::PRESENT_LEASE_SLOT_PLACEHOLDER),
                    "last resource_slot must be PRESENT_LEASE_SLOT_PLACEHOLDER; got {resource_slots:?}"
                );
            }
            other => panic!("expected Dispatch node, got {other:?}"),
        }

        // Bindings must include PresentLease(0) as the last entry.
        assert!(
            scheme.desc.ir.nodes[0]
                .bindings
                .iter()
                .any(|b| b.resource == ResourceId::PresentLease(0)),
            "bindings must contain PresentLease(0)"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_placeholder_preserved_when_with_views_follows() {
        // Regression test: with_views called AFTER with_present must preserve
        // the PRESENT_LEASE_SLOT_PLACEHOLDER that with_present appended.
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let lease_tex = scheme_lease_texture_for_test(&device, &ctx);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("n", &pipeline)
            .with_present(&lease) // pushes PLACEHOLDER
            .with_views(&[lease_tex]) // must preserve PLACEHOLDER
            .dispatch(1, 1, 1);

        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::Dispatch { resource_slots, .. } => {
                let has_placeholder = resource_slots
                    .iter()
                    .any(|s| *s == crate::task_graph::PRESENT_LEASE_SLOT_PLACEHOLDER);
                assert!(
                    has_placeholder,
                    "with_views must preserve PRESENT_LEASE_SLOT_PLACEHOLDER; \
                     resource_slots: {resource_slots:?}"
                );
                // The user handle must still be present at slot 0.
                assert_eq!(
                    resource_slots.len(),
                    2,
                    "expected [user_slot, PLACEHOLDER], got {resource_slots:?}"
                );
                assert_ne!(
                    resource_slots[0],
                    crate::task_graph::PRESENT_LEASE_SLOT_PLACEHOLDER,
                    "first slot must be the user handle, not a placeholder"
                );
            }
            other => panic!("expected Dispatch node, got {other:?}"),
        }
    }

    #[cfg(feature = "graphics")]
    fn mock_buf_then_present_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(
            device,
            r#"
import goldy_exp;
[goldy_compute]
[numthreads(1, 1, 1)]
void cs_main(Scattered<uint> buf, DirectSpatial<float4> dst, ThreadId id) {
    buf[0] = 1u;
    if (id.x == 0 && id.y == 0) {
        dst[uint2(0, 0)] = float4(1.0, 0.0, 0.0, 1.0);
    }
}
"#,
        )
        .expect("compile buf+present shader")
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_placeholder_at_middle_shader_slot() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_buf_then_present_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let pool = &device;
        let buf = pool
            .acquire_buffer(4, BufferKind::Scattered, None, BufferFlags::empty(), None)
            .expect("buffer");

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("n", &pipeline)
            .with_parcel(&buf, NodeAccess::Read)
            .with_present(&lease)
            .dispatch(1, 1, 1);

        match &scheme.desc.ir.nodes[0].kind {
            NodeKind::Dispatch { resource_slots, .. } => {
                assert_eq!(resource_slots.len(), 2);
                assert_ne!(resource_slots[0], PRESENT_LEASE_SLOT_PLACEHOLDER);
                assert_eq!(resource_slots[1], PRESENT_LEASE_SLOT_PLACEHOLDER);
            }
            other => panic!("expected Dispatch node, got {other:?}"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_access_records_readwrite_binding() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("n", &pipeline)
            .with_present_access(&lease, NodeAccess::ReadWrite)
            .dispatch(1, 1, 1);

        let binding = scheme.desc.ir.nodes[0]
            .bindings
            .iter()
            .find(|b| b.resource == ResourceId::PresentLease(0))
            .expect("present binding");
        assert_eq!(binding.access, NodeAccess::ReadWrite);
    }

    #[cfg(feature = "graphics")]
    fn mock_sampler_then_present_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(
            device,
            r#"
import goldy_exp;
[goldy_compute]
[numthreads(1, 1, 1)]
void cs_main(Filter samp, DirectSpatial<float4> dst, ThreadId id) {
    if (id.x == 0 && id.y == 0) {
        dst[uint2(0, 0)] = float4(1.0, 0.0, 0.0, 1.0);
    }
}
"#,
        )
        .expect("compile sampler+present shader")
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_after_sampler_submits_and_presents() {
        // Sampler contributes a resource slot without a hazard binding, so the
        // PresentLease binding index is 0 while the placeholder is at slot 1.
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_sampler_then_present_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let sampler = crate::Sampler::linear(&device).expect("sampler");

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("n", &pipeline)
            .with_parcel(&sampler, NodeAccess::Read)
            .with_present(&lease)
            .dispatch(1, 1, 1);
        let transaction = scheme.register_present_exchange(&lease);

        let dispatch = scheme
            .desc
            .ir
            .nodes
            .iter()
            .find(|n| matches!(n.kind, NodeKind::Dispatch { .. }))
            .expect("dispatch node");
        match &dispatch.kind {
            NodeKind::Dispatch { resource_slots, .. } => {
                assert_eq!(resource_slots.len(), 2);
                assert_ne!(resource_slots[0], PRESENT_LEASE_SLOT_PLACEHOLDER);
                assert_eq!(resource_slots[1], PRESENT_LEASE_SLOT_PLACEHOLDER);
            }
            other => panic!("expected Dispatch node, got {other:?}"),
        }
        assert_eq!(
            dispatch.bindings.len(),
            1,
            "sampler must not emit a hazard binding; only PresentLease remains"
        );

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit with sampler-before-present");
        let claim = transaction.claim(&mut submission).expect("claim");
        claim.consume().expect("consume");
        assert_eq!(
            mock_present_count(&device),
            before + 1,
            "present placeholder after sampler must resolve through submit"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn with_present_after_buffer_dependency_submits_and_presents() {
        // Dependency-only bindings omit shader slots, so PresentLease is binding
        // index 1 while the placeholder is the only (index 0) resource slot.
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_texture_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let pool = &device;
        let buf = pool
            .acquire_buffer(4, BufferKind::Scattered, None, BufferFlags::empty(), None)
            .expect("buffer");

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("n", &pipeline)
            .with_buffer_dependency(&buf, NodeAccess::Read)
            .with_present(&lease)
            .dispatch(1, 1, 1);
        let transaction = scheme.register_present_exchange(&lease);

        let dispatch = scheme
            .desc
            .ir
            .nodes
            .iter()
            .find(|n| matches!(n.kind, NodeKind::Dispatch { .. }))
            .expect("dispatch node");
        match &dispatch.kind {
            NodeKind::Dispatch { resource_slots, .. } => {
                assert_eq!(resource_slots, &[PRESENT_LEASE_SLOT_PLACEHOLDER]);
            }
            other => panic!("expected Dispatch node, got {other:?}"),
        }
        assert!(
            dispatch.bindings.len() >= 2,
            "dependency binding plus PresentLease expected; got {:?}",
            dispatch.bindings
        );

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit with dependency-before-present");
        let claim = transaction.claim(&mut submission).expect("claim");
        claim.consume().expect("consume");
        assert_eq!(
            mock_present_count(&device),
            before + 1,
            "present placeholder after dependency binding must resolve through submit"
        );
    }

    #[cfg(feature = "graphics")]
    fn scheme_lease_texture_for_test(device: &Arc<Runtime>, _ctx: &Context) -> crate::types::ResourceHandle {
        // Minimal helper: creates a retained texture parcel and returns a write handle.
        let pool = &device;
        let parcel = pool
            .acquire_texture(
                4,
                4,
                crate::types::TextureFormat::Rgba8Unorm,
                crate::types::TextureKind::Direct,
                crate::types::TextureFlags::empty(),
                None,
            )
            .expect("texture parcel");
        parcel
            .handle(crate::types::ResourceAccess::Write)
            .expect("write handle")
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_exchange_submit_increments_present_count() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("first submit");
        consume_present(&present, &mut submission);
        let after = mock_present_count(&device);
        assert_eq!(after, before + 1, "present must fire one swapchain present");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn transaction_claim_consume_presents_once() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let transaction = register_exchange_with_copy(&mut scheme, &lease);

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        let handle = submission.handle();
        let claim = transaction.claim(&mut submission).expect("claim");
        claim.consume().expect("consume");
        assert_eq!(mock_present_count(&device), before + 1);
        // Timeline handle remains usable after the claim is consumed.
        let _ = handle.timeline_value();
        let err = transaction.claim(&mut submission).expect_err("second claim must fail");
        assert!(err.to_string().contains("already consumed"), "unexpected: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn dropping_submission_discards_untaken_claim() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let _present = register_exchange_with_copy(&mut scheme, &lease);
        let before = mock_present_count(&device);
        let submission = scheme.submit().expect("submit");
        drop(submission);
        assert_eq!(mock_present_count(&device), before, "discarded claim must not present");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn two_pools_receive_distinct_present_bindings() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("left pool");
        let right_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("right pool");
        let left = left_pool.lease();
        let right = right_pool.lease();
        assert_eq!(left.id, 0);
        assert_eq!(right.id, 0);

        let mut scheme = Scheme::new(&ctx);
        let rt_a = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let rt_b = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        scheme.copy_to_present(&rt_a, &left);
        let left_grant = scheme.register_present_exchange(&left);
        scheme.copy_to_present(&rt_b, &right);
        let right_grant = scheme.register_present_exchange(&right);

        assert_ne!(
            left_grant.binding_id, right_grant.binding_id,
            "distinct pools must intern distinct scheme bindings"
        );
        let ClaimKey::Present { present_idx: left_idx } = left_grant.key;
        let ClaimKey::Present { present_idx: right_idx } = right_grant.key;
        assert_eq!(left_idx, 0);
        assert_eq!(right_idx, 1);

        let left_res = scheme.desc.ir.nodes[0].bindings[1].resource;
        let right_res = scheme.desc.ir.nodes[1].bindings[1].resource;
        assert_eq!(left_res, ResourceId::PresentLease(left_grant.binding_id));
        assert_eq!(right_res, ResourceId::PresentLease(right_grant.binding_id));
        assert_ne!(left_res, right_res);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn same_lease_reuses_present_binding_and_grant() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let first = scheme.register_present_exchange(&lease);
        let second = scheme.register_present_exchange(&lease);
        let ClaimKey::Present { present_idx: first_idx } = first.key;
        let ClaimKey::Present {
            present_idx: second_idx,
        } = second.key;
        assert_eq!(first_idx, second_idx);
        assert_eq!(first.binding_id, second.binding_id);
        assert_eq!(scheme.ir_node_count(), 0, "reuse must not append IR nodes");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn two_present_claims_consume_independently() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("left pool");
        let right_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("right pool");

        let mut scheme = Scheme::new(&ctx);
        let left_lease = left_pool.lease();
        let right_lease = right_pool.lease();
        let rt_a = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let rt_b = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        scheme.copy_to_present(&rt_a, &left_lease);
        let left_tx = scheme.register_present_exchange(&left_lease);
        scheme.copy_to_present(&rt_b, &right_lease);
        let right_tx = scheme.register_present_exchange(&right_lease);

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        let left_claim = left_tx.claim(&mut submission).expect("left claim");
        let right_claim = right_tx.claim(&mut submission).expect("right claim");

        left_claim.consume().expect("left present");
        assert_eq!(mock_present_count(&device), before + 1);
        drop(right_claim); // discard must not present
        assert_eq!(mock_present_count(&device), before + 1);
    }

    #[cfg(feature = "graphics")]
    fn two_present_transactions(device: &crate::Runtime) -> (Scheme, Transaction, Transaction) {
        let ctx = device.create_context().unwrap();
        let left_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("left pool");
        let right_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("right pool");
        let mut scheme = Scheme::new(&ctx);
        let left_lease = left_pool.lease();
        let right_lease = right_pool.lease();
        let rt_a = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let rt_b = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        scheme.copy_to_present(&rt_a, &left_lease);
        let left_tx = scheme.register_present_exchange(&left_lease);
        scheme.copy_to_present(&rt_b, &right_lease);
        let right_tx = scheme.register_present_exchange(&right_lease);
        (scheme, left_tx, right_tx)
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_take_presents() {
        let device = mock_runtime();
        let (mut scheme, present, _) = {
            let (ctx, spool) = mock_swapchain_pool(&device);
            let lease = spool.lease();
            let mut scheme = Scheme::new(&ctx);
            let present = register_exchange_with_copy(&mut scheme, &lease);
            (scheme, present, ())
        };
        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        (&mut submission >> &present).take().expect("take presents");
        assert_eq!(mock_present_count(&device), before + 1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_take_isolates_other_claims() {
        let device = mock_runtime();
        let (mut scheme, left_tx, right_tx) = two_present_transactions(&device);
        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        (&mut submission >> &left_tx).take().expect("left take");
        assert_eq!(mock_present_count(&device), before + 1);
        right_tx
            .claim(&mut submission)
            .expect("right claim still available")
            .consume()
            .expect("right present");
        assert_eq!(mock_present_count(&device), before + 2);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_drop_discards_only_selected_claim() {
        let device = mock_runtime();
        let (mut scheme, left_tx, right_tx) = two_present_transactions(&device);
        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        drop(&mut submission >> &left_tx);
        assert_eq!(
            mock_present_count(&device),
            before,
            "dropping the selected claim must discard, not present"
        );
        (&mut submission >> &right_tx).take().expect("right still presentable");
        assert_eq!(mock_present_count(&device), before + 1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_already_taken_errors_from_take() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);
        let mut submission = scheme.submit().expect("submit");
        (&mut submission >> &present).take().expect("first take");
        let err = (&mut submission >> &present).take().expect_err("second take must fail");
        assert!(err.to_string().contains("already consumed"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_wrong_scheme_errors_from_take() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let mut scheme_a = Scheme::new(&ctx);
        let present_a = scheme_a.register_present_exchange(&lease);
        let mut scheme_b = Scheme::new(&ctx);
        register_exchange_with_copy(&mut scheme_b, &lease);
        let mut submission_b = scheme_b.submit().expect("submit b");
        let err = (&mut submission_b >> &present_a)
            .take()
            .expect_err("cross-scheme take must fail");
        assert!(err.to_string().contains("different scheme"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_pipe_stale_generation_errors_from_take() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let surface = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("surface");
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));
        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let tx = surface.bind(&mut scheme, &tex).expect("bind");
        let mut submission = scheme.submit().expect("submit");
        surface.resize(64, 64).expect("resize");
        let err = (&mut submission >> &tx)
            .take()
            .expect_err("take must be stale after resize");
        assert!(err.to_string().contains("stale"), "unexpected: {err}");
        let before = mock_present_count(&device);
        drop(submission);
        assert_eq!(
            mock_present_count(&device),
            before,
            "dropping stale submission must discard, not present"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn eager_acquire_rejects_wrong_pool_with_matching_local_id() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("left pool");
        let right_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("right pool");
        let left = left_pool.lease();
        let right = right_pool.lease();
        assert_eq!(left.id, right.id);

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        scheme.copy_to_present(&rt, &left);
        let _grant = scheme.register_present_exchange(&left);

        let wrong = right_pool.acquire_present(&right).expect("acquire right");
        let err = scheme
            .submit_with_acquired_presents(vec![wrong])
            .expect_err("wrong pool must be rejected");
        assert!(err.to_string().contains("provenance"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn eager_acquire_mixed_provenance_cancels_without_presenting() {
        // First claim is valid; second is from the wrong pool. Validation must reject
        // before converting either AcquiredPresent into Frame, otherwise Drop would
        // implicitly present the already-converted frame.
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("left pool");
        let right_pool = crate::swapchain_pool::SwapchainPool::new(&ctx, &MockWindow, 2).expect("right pool");

        let mut scheme = Scheme::new(&ctx);
        let left = left_pool.lease();
        let right = right_pool.lease();
        let rt_a = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let rt_b = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        scheme.copy_to_present(&rt_a, &left);
        let _left = scheme.register_present_exchange(&left);
        scheme.copy_to_present(&rt_b, &right);
        let _right = scheme.register_present_exchange(&right);

        let good = left_pool.acquire_present(&left_pool.lease()).expect("acquire left");
        let wrong = left_pool
            .acquire_present(&left_pool.lease())
            .expect("acquire left again for wrong slot");
        // Swap: grant order is left then right, but second claim is from left pool.
        let before = mock_present_count(&device);
        let err = scheme
            .submit_with_acquired_presents(vec![good, wrong])
            .expect_err("second claim must fail provenance for right grant");
        assert!(err.to_string().contains("provenance"), "unexpected: {err}");
        assert_eq!(
            mock_present_count(&device),
            before,
            "rejected eager submit must not present any converted frame"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn surface_exchange_bind_rejects_duplicate_for_same_lease() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let surface = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("surface exchange");
        let tex_a = mock_direct_texture(&device);
        let tex_b = mock_direct_texture(&device);

        let mut scheme = Scheme::new(&ctx);
        let first = surface.bind(&mut scheme, &tex_a).expect("first bind");
        let err = surface
            .bind(&mut scheme, &tex_b)
            .expect_err("second bind for same lease must fail");
        assert!(err.to_string().contains("already bound"), "unexpected: {err}");
        // First transaction still works; only one copy+grant recorded beyond the bind path.
        let copy_count = scheme
            .desc
            .ir
            .nodes
            .iter()
            .filter(|n| n.label == "copy_texture_to_present")
            .count();
        assert_eq!(copy_count, 1, "rejected bind must not append a second copy");
        let mut submission = scheme.submit().expect("submit");
        first.claim(&mut submission).expect("claim").consume().expect("present");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn two_surfaces_bind_copy_resolve_and_claim_independently() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("left surface");
        let right = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("right surface");
        let left_tex = mock_direct_texture(&device);
        let right_tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write_left", &pipeline)
            .with_parcel(&left_tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("write_right", &pipeline)
            .with_parcel(&right_tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let left_tx = left.bind(&mut scheme, &left_tex).expect("bind left");
        let right_tx = right.bind(&mut scheme, &right_tex).expect("bind right");

        assert_ne!(left_tx.binding_id(), right_tx.binding_id());
        let copy_bindings: Vec<_> = scheme
            .desc
            .ir
            .nodes
            .iter()
            .filter(|n| n.label == "copy_texture_to_present")
            .map(|n| match &n.kind {
                NodeKind::CopyTexture { dst, .. } => *dst,
                other => panic!("expected CopyTexture, got {other:?}"),
            })
            .collect();
        assert_eq!(copy_bindings.len(), 2);
        assert_eq!(copy_bindings[0], ResourceId::PresentLease(left_tx.binding_id()));
        assert_eq!(copy_bindings[1], ResourceId::PresentLease(right_tx.binding_id()));

        let before = mock_present_count(&device);
        let mut submission = scheme.submit().expect("submit");
        let left_stamp = submission
            .present_frame_submit_timeline(0)
            .expect("left claim must hold a stamped frame");
        let right_stamp = submission
            .present_frame_submit_timeline(1)
            .expect("right claim must hold a stamped frame");
        assert_eq!(left_stamp, submission.timeline_value());
        assert_eq!(right_stamp, submission.timeline_value());

        let left_claim = left_tx.claim(&mut submission).expect("left claim");
        let right_claim = right_tx.claim(&mut submission).expect("right claim");
        left_claim.consume().expect("left present");
        assert_eq!(mock_present_count(&device), before + 1);
        right_claim.discard().expect("right discard");
        assert_eq!(
            mock_present_count(&device),
            before + 1,
            "discard must not present the other surface"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn surface_claim_impl_drop_cancels_without_presenting() {
        // Raw SurfaceClaimImpl may be dropped on finish_submit_frame failure before
        // wrapping in Claim/Submission. Drop must cancel, not present via Frame::drop.
        let device = mock_runtime();
        let (_ctx, spool) = mock_swapchain_pool(&device);
        let acquired = spool.acquire_present(&spool.lease()).expect("acquire");
        let (_lease, _pool, _slot, _gen, _handle, _uav, frame) = acquired.into_parts();
        let before = mock_present_count(&device);
        drop(crate::exchange::SurfaceClaimImpl::new(frame));
        assert_eq!(
            mock_present_count(&device),
            before,
            "SurfaceClaimImpl Drop must cancel, not present"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn partial_acquire_failure_discards_submitted_binding_without_present() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let pool = &device;
        let ctx = device.create_context().unwrap();
        let left = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("left");
        let right = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("right");
        let left_tex = mock_direct_texture(&device);
        let right_tex = mock_direct_texture(&device);
        let buf = retained_buffer(&pool);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        // Force distinct present partitions: left copy must precede a buf write that
        // the right path reads, so binding 1 is introduced in a later wave.
        scheme
            .node("write_left", &pipeline)
            .with_parcel(&left_tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let _left_tx = left.bind(&mut scheme, &left_tex).expect("bind left");
        scheme
            .node("bridge", &pipeline)
            .with_parcel(&left_tex, NodeAccess::Read)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("write_right", &pipeline)
            .with_parcel(&right_tex, NodeAccess::Write)
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(1, 1, 1);
        let _right_tx = right.bind(&mut scheme, &right_tex).expect("bind right");

        right.fail_next_acquire();
        let before = mock_present_count(&device);
        let err = scheme
            .submit()
            .expect_err("right acquire must fail after left submitted");
        assert!(
            err.to_string().contains("test-injected acquire failure") || err.to_string().contains("acquire"),
            "unexpected: {err}"
        );
        assert_eq!(
            mock_present_count(&device),
            before,
            "partial failure must not present the submitted left frame"
        );

        let key = ResourceKey::Texture(left_tex.gpu_handle());
        let war = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("left tex stamp");
            let pending = stamp.pending.lock().unwrap();
            assert!(
                !pending.is_empty(),
                "left present partition must have submitted and registered WAR before right acquire failed"
            );
            pending[0].poll()
        };
        match war {
            PromiseState::Resolved(_) => {}
            other => panic!("left source WAR must settle on partial failure cleanup, got {other:?}"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn resize_advances_generation_and_stales_prior_claim() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let surface = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("surface");
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let tx = surface.bind(&mut scheme, &tex).expect("bind");
        assert_eq!(tx.generation(), 0);
        let mut submission = scheme.submit().expect("submit");

        surface.resize(64, 64).expect("resize");
        assert_eq!(tx.generation(), 1);
        let err = tx.claim(&mut submission).expect_err("claim must be stale after resize");
        assert!(err.to_string().contains("stale"), "unexpected: {err}");

        let before = mock_present_count(&device);
        drop(submission);
        assert_eq!(
            mock_present_count(&device),
            before,
            "dropping stale submission must discard, not present"
        );

        // Next submit under the new generation still works.
        let mut submission2 = scheme.submit().expect("submit after resize");
        tx.claim(&mut submission2)
            .expect("fresh claim at new generation")
            .consume()
            .expect("present");
        assert_eq!(mock_present_count(&device), before + 1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn resize_one_surface_does_not_stale_other_transaction() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let left = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("left");
        let right = crate::exchange::SurfaceExchange::new(&ctx, &MockWindow, crate::types::SurfaceConfig::default())
            .expect("right");
        let left_tex = mock_direct_texture(&device);
        let right_tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("write_left", &pipeline)
            .with_parcel(&left_tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme
            .node("write_right", &pipeline)
            .with_parcel(&right_tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let left_tx = left.bind(&mut scheme, &left_tex).expect("bind left");
        let right_tx = right.bind(&mut scheme, &right_tex).expect("bind right");
        let mut submission = scheme.submit().expect("submit");

        left.resize(80, 80).expect("resize left only");
        assert_eq!(left_tx.generation(), 1);
        assert_eq!(right_tx.generation(), 0);

        let err = left_tx.claim(&mut submission).expect_err("left claim stale");
        assert!(err.to_string().contains("stale"), "unexpected: {err}");
        right_tx
            .claim(&mut submission)
            .expect("right claim still current")
            .consume()
            .expect("right present");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_exchange_stamps_frame_with_present_partition_timeline() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);

        let submission = scheme.submit().expect("submit");
        // No read grants → finish_submit_frame keeps the present-partition tv as
        // the submission timeline; the acquired frame must carry the same stamp
        // so Present waits on that epoch rather than timeline_next-1.
        let ClaimKey::Present { present_idx } = present.key;
        let stamped = submission
            .present_frame_submit_timeline(present_idx as usize)
            .expect("present frame must be stamped before consume");
        assert_eq!(
            stamped,
            submission.timeline_value(),
            "frame submit_tv must equal present-partition timeline"
        );
        let mut submission = submission;
        consume_present(&present, &mut submission);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_exchange_second_present_errors() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);

        let mut submission = scheme.submit().expect("submit");
        consume_present(&present, &mut submission);
        let err = present.claim(&mut submission).expect_err("second present must fail");
        assert!(err.to_string().contains("already consumed"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_grant_rejects_cross_scheme_submission() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme_a = Scheme::new(&ctx);
        let present_a = scheme_a.register_present_exchange(&lease);

        let mut scheme_b = Scheme::new(&ctx);
        register_exchange_with_copy(&mut scheme_b, &lease);
        let mut submission_b = scheme_b.submit().expect("submit b");

        let err = present_a
            .claim(&mut submission_b)
            .expect_err("cross-scheme present must fail");
        assert!(err.to_string().contains("different scheme"), "unexpected error: {err}");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_exchange_submit_twice_presents_independently() {
        // Each submit acquires a fresh swapchain frame; both must be presentable.
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);

        let mut submission1 = scheme.submit().expect("submit 1");
        let mut submission2 = scheme.submit().expect("submit 2");

        // Present in order; both must succeed.
        consume_present(&present, &mut submission1);
        consume_present(&present, &mut submission2);

        assert_eq!(mock_present_count(&device), 2, "two submits → two presents");
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_exchange_scheme_records_once_per_slot() {
        // The present-aware retention path must record the first time a given
        // swapchain slot is seen and resubmit from cache on subsequent encounters.
        // Because the mock backend cycles through slots, the N-th submit may
        // record a new slot; we only assert that at least one resubmit occurs.
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        let present = register_exchange_with_copy(&mut scheme, &lease);

        // Submit many frames; the mock backend has a fixed pool of slot ids
        // so after depth frames we must see at least one cache hit.
        let depth = 6;
        for i in 0..depth {
            let mut submission = scheme.submit().expect(&format!("submit {i}"));
            consume_present(&present, &mut submission);
        }

        // At minimum, the scheme must have recorded (not resubmitted) at most
        // `depth` times — but with a 2-deep swapchain mock the 3rd submit
        // should have been a slot-keyed hit.
        #[cfg(not(feature = "metal"))]
        assert!(
            scheme.replay_stats().resubmit_hits > 0,
            "with {} submits over a 2-deep pool, expected retention hits; stats: {:?}",
            depth,
            scheme.replay_stats()
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn dropped_frame_without_present_cancels_swapchain() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();

        let mut scheme = Scheme::new(&ctx);
        register_exchange_with_copy(&mut scheme, &lease);

        let before = mock_present_count(&device);
        {
            let _frame = scheme.submit().expect("submit");
            // Drop without calling present — must cancel, not implicitly present.
        }
        assert_eq!(
            mock_present_count(&device),
            before,
            "dropped Submission must not trigger swapchain present"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn copy_to_present_and_render_pass_partition_on_present_boundary() {
        use crate::task_graph::analysis;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_render_shader(&device);
        let pipeline = mock_render_pipeline(&device, &shader);

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let mut pass = scheme.render_pass("render", &rt, crate::types::TargetLoad::Discard);
        pass.set_pipeline(&pipeline);
        pass.draw_fullscreen();
        pass.finish();
        scheme.copy_to_present(&rt, &lease);
        scheme.register_present_exchange(&lease);

        let partitions = analysis::describe_logical_partitions(
            &scheme.desc.ir,
            &analysis::schedule_waves(&scheme.desc.ir, &analysis::build_edges(&scheme.desc.ir)),
        );
        assert!(
            partitions.len() >= 2,
            "render pass and present copy must land in separate logical partitions; got {partitions:?}"
        );
        assert!(
            !partitions[0].has_present,
            "first partition must not touch present lease"
        );
        assert!(
            partitions.iter().any(|p| p.has_present),
            "some partition must touch present lease"
        );
    }

    #[test]
    #[should_panic(expected = "with_parcel: resource has no descriptor")]
    fn with_parcel_panics_on_incompatible_access() {
        let device = mock_runtime();
        let ctx = device.create_context().expect("context");
        let pool = &device;
        let texture = pool
            .acquire_texture(
                4,
                4,
                crate::types::TextureFormat::Rgba8Unorm,
                crate::types::TextureKind::Interpolated,
                crate::types::TextureFlags::empty(),
                None,
            )
            .expect("texture");
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("bad_bind", &pipeline)
            .with_parcel(&texture, NodeAccess::Write)
            .dispatch(1, 1, 1);
    }

    fn mock_direct_texture(device: &Arc<Runtime>) -> crate::Texture {
        let pool = &device;
        pool.acquire_texture(
            4,
            4,
            crate::types::TextureFormat::Rgba8Unorm,
            crate::types::TextureKind::Direct,
            crate::types::TextureFlags::empty(),
            None,
        )
        .expect("direct texture")
    }

    #[cfg(feature = "graphics")]
    fn present_scheme_with_texture_copy(
        scheme: &mut Scheme,
        tex: &crate::Texture,
        lease: &PresentLease,
        pipeline: &ComputePipeline,
    ) -> Transaction {
        scheme
            .node("write_tex", pipeline)
            .with_parcel(tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.copy_texture_to_present(tex, lease);
        scheme.register_present_exchange(lease)
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_easement_promise_resolved_at_submit_before_claim_consume() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        present_scheme_with_texture_copy(&mut scheme, &tex, &lease, &pipeline);

        let key = ResourceKey::Texture(tex.gpu_handle());
        let submission = scheme.submit().expect("submit");
        let resolved_tv = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
            assert_eq!(stamp.pending.lock().unwrap().len(), 1);
            // Source WAR resolves at submit from the known copy timeline. Dropping the
            // submission discards the drawable claim without abandoning the WAR promise.
            match stamp.pending.lock().unwrap()[0].poll() {
                PromiseState::Resolved(tv) => tv,
                other => panic!("expected Resolved after submit, got {other:?}"),
            }
        };
        assert_eq!(resolved_tv, submission.timeline_value());
        drop(submission);
        let after_drop = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
            stamp.pending.lock().unwrap()[0].poll()
        };
        match after_drop {
            PromiseState::Resolved(_) => {}
            other => panic!("WAR must remain Resolved after claim discard, got {other:?}"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_easement_tracks_render_target_copy_source_stamp() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let shader = mock_render_shader(&device);
        let pipeline = mock_render_pipeline(&device, &shader);

        let mut scheme = Scheme::new(&ctx);
        let rt = ctx
            .lease_render_target(4, 4, crate::types::TextureFormat::Rgba8Unorm, None)
            .expect("rt");
        let rt_handle = rt.rt().backend_handle();
        let mut pass = scheme.render_pass("render", &rt, crate::types::TargetLoad::Discard);
        pass.set_pipeline(&pipeline);
        pass.draw_fullscreen();
        pass.finish();
        scheme.copy_to_present(&rt, &lease);
        let _present = scheme.register_present_exchange(&lease);

        let key = ResourceKey::RenderTarget(rt_handle);
        assert!(
            scheme.desc.resource_stamps().contains_key(&key),
            "lease_render_target must register an RT stamp for present WAR"
        );

        let submission = scheme.submit().expect("submit");
        let resolved_tv = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("rt stamp");
            assert_eq!(
                stamp.pending.lock().unwrap().len(),
                1,
                "copy_to_present must attach a present-easement promise to the RT stamp"
            );
            match stamp.pending.lock().unwrap()[0].poll() {
                PromiseState::Resolved(tv) => tv,
                other => panic!("expected Resolved after submit, got {other:?}"),
            }
        };
        assert_eq!(resolved_tv, submission.timeline_value());
        drop(submission);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn present_consume_resolves_with_copy_timeline_not_display_present() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        let present = present_scheme_with_texture_copy(&mut scheme, &tex, &lease, &pipeline);
        let mut submission = scheme.submit().expect("submit");
        let compute_tv = submission.timeline_value();
        let frame_submit_tv = submission
            .present_frame_submit_timeline(0)
            .expect("present frame must carry submit timeline");
        assert_eq!(
            frame_submit_tv, compute_tv,
            "mock present partition TV should match submission high-water when no grant staging follows"
        );

        consume_present(&present, &mut submission);

        let key = ResourceKey::Texture(tex.gpu_handle());
        let poll_state = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
            stamp.pending.lock().unwrap()[0].poll()
        };
        match poll_state {
            PromiseState::Resolved(easement_tv) => {
                assert_eq!(
                    easement_tv, frame_submit_tv,
                    "present easement must resolve to the copy/present-partition timeline (easement={easement_tv}, copy={frame_submit_tv})"
                );
            }
            other => panic!("expected Resolved copy timeline, got {other:?}"),
        }
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_gate_folds_resolved_present_promise_into_foreign_reads() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));
        let ctx_handle = ctx.backend_handle();

        let mut scheme = Scheme::new(&ctx);
        let present = present_scheme_with_texture_copy(&mut scheme, &tex, &lease, &pipeline);
        let key = ResourceKey::Texture(tex.gpu_handle());

        let mut sub1 = scheme.submit().expect("submit 1");
        consume_present(&present, &mut sub1);

        let _sub2 = scheme.submit().expect("submit 2");
        let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
        let sync = stamp.sync.lock().unwrap();
        assert!(
            sync.foreign_reads.get(ctx_handle).is_some(),
            "submit gate must fold resolved present promise into foreign_reads"
        );
        drop(sync);
        assert_eq!(
            stamp.pending.lock().unwrap().len(),
            1,
            "submit 2 claims a fresh present promise; frame 1's resolved promise must be pruned"
        );
        // Frame 2's promise is resolved at submit from the known copy timeline.
        assert!(
            matches!(stamp.pending.lock().unwrap()[0].poll(), PromiseState::Resolved(_)),
            "frame 2 present promise must be Resolved after submit"
        );
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn submit_gate_does_not_block_on_unconsumed_claim() {
        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        let present = present_scheme_with_texture_copy(&mut scheme, &tex, &lease, &pipeline);
        let mut sub1 = scheme.submit().expect("submit 1");
        // Source WAR already resolved at submit; the next submit must not wait for consume.
        let _sub2 = scheme.submit().expect("submit 2 without consuming claim 1");
        consume_present(&present, &mut sub1);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn texture_stamp_war_resolved_at_submit_survives_claim_discard() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::PromiseState;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_shader(&device));

        let mut scheme = Scheme::new(&ctx);
        present_scheme_with_texture_copy(&mut scheme, &tex, &lease, &pipeline);
        let key = ResourceKey::Texture(tex.gpu_handle());

        let submission = scheme.submit().expect("submit");
        let poll = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
            stamp.pending.lock().unwrap()[0].poll()
        };
        assert!(
            matches!(poll, PromiseState::Resolved(_)),
            "WAR must resolve at submit, got {poll:?}"
        );
        drop(submission);
        let after = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("texture stamp");
            stamp.pending.lock().unwrap()[0].poll()
        };
        assert!(
            matches!(after, PromiseState::Resolved(_)),
            "discarding the claim must not abandon the resolved WAR, got {after:?}"
        );
    }

    /// shader and `copy_texture_to_present` on the same persistent `out_image` must resolve
    /// to one ledger cell (`ResourceSync`), and a present-path submit must record the copy
    /// read on that cell so cross-frame WAR enforcement can key off `foreign_reads`
    /// (present easement is an exercised-claim / foreign read, not a scheduled `last_reads`).
    #[cfg(feature = "graphics")]
    #[test]
    fn out_image_fine_write_and_present_copy_share_ledger_identity() {
        use crate::task_graph::cross_submit::{
            compute_cross_submit_sync, net_access_per_resource, ResourceKey, ResourceKeyMap,
        };
        use crate::task_graph::ResourceId;

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_texture_shader(&device));
        let ctx_handle = ctx.backend_handle();
        let tex_handle = tex.gpu_handle();
        let key = ResourceKey::Texture(tex_handle);
        let expected_stamp = tex.whole().stamp_handle();

        let mut scheme = Scheme::new(&ctx);
        // Fine write then present copy on one Texture instance.
        scheme
            .node("fine_write", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.copy_texture_to_present(&tex, &lease);
        let present = scheme.register_present_exchange(&lease);

        let fine_bindings: Vec<_> = scheme
            .desc
            .ir
            .nodes
            .iter()
            .filter(|n| n.label == "fine_write")
            .flat_map(|n| &n.bindings)
            .filter(|b| matches!(b.resource, ResourceId::Texture(h) if h == tex_handle))
            .collect();
        scheme
            .desc
            .ir
            .nodes
            .iter()
            .find(|n| n.label == "copy_texture_to_present")
            .and_then(|n| {
                n.bindings.iter().find(|b| {
                    matches!(b.resource, ResourceId::Texture(h) if h == tex_handle) && b.access == NodeAccess::Read
                })
            })
            .expect("present copy must read out_image");
        assert_eq!(fine_bindings.len(), 1);
        assert_eq!(fine_bindings[0].access, NodeAccess::Write);

        let registered = scheme
            .desc
            .resource_stamps()
            .get(&key)
            .expect("out_image stamp registered before submit")
            .clone();
        // stamp_handle() returns a fresh Arc wrapper each call; the ledger cell is `sync`.
        assert!(
            Arc::ptr_eq(&registered.sync, &expected_stamp.sync),
            "fine write and present copy must share one ResourceSync ledger cell"
        );

        let net = net_access_per_resource(&scheme.desc.ir);
        assert!(
            net[&key].reads && net[&key].writes,
            "scheme net access must include both sides"
        );

        let mut sub1 = scheme.submit().expect("submit frame 1");
        let frame1_tv = sub1.timeline_value();
        {
            let sync = registered.sync.lock().unwrap();
            let read_tv = sync
                .last_reads
                .get(ctx_handle)
                .expect("present-copy read must be on the ledger after submit");
            let write_tv = sync
                .last_write
                .get(ctx_handle)
                .expect("fine-write must be on the ledger after submit");
            assert!(
                read_tv <= frame1_tv && write_tv <= frame1_tv,
                "ledger epochs must not exceed submission high-water (read={read_tv}, write={write_tv}, submit={frame1_tv})"
            );
        }

        consume_present(&present, &mut sub1);

        // Frame 2 submit gate folds the resolved copy easement into foreign_reads.
        let _sub2 = scheme.submit().expect("submit frame 2");
        let present_read_tv = {
            let sync = registered.sync.lock().unwrap();
            sync.foreign_reads
                .get(ctx_handle)
                .expect("foreign_reads after present fold")
        };
        assert!(
            present_read_tv >= frame1_tv,
            "folded copy-read epoch must be at least the frame-1 submit tv"
        );

        // Loop-carried WAR (copy read frame N, fine write frame N+1) must plan a live wait.
        let mut write_only = ResourceKeyMap::default();
        write_only.insert(
            key,
            net_access_per_resource(&scheme.desc.ir)[&key], // reads+writes in IR; override for next-frame write admission
        );
        write_only.get_mut(&key).unwrap().reads = false;
        let ledger = {
            let sync = registered.sync.lock().unwrap().clone();
            let mut ledger = crate::task_graph::cross_submit::LedgerSnapshot::default();
            ledger.insert(key, crate::task_graph::cross_submit::LedgerEntry { sync });
            ledger
        };
        let plan = compute_cross_submit_sync(&write_only, &ledger, ctx_handle);
        assert!(
            !plan.waits.is_empty(),
            "next-frame private write must serialize against prior present read via ledger wait"
        );
        assert_eq!(plan.waits[0].value, present_read_tv);
    }

    /// The actual submit path (not just `compute_cross_submit_sync` planning) must
    /// emit a live queue-wait on frame 2 against the prior frame's present-read
    /// epoch. Goldy `Scheme::submit` never touches `FrameOrchestrator`;
    /// this test isolates ledger enforcement from orchestrator slot stamping.
    #[cfg(feature = "graphics")]
    #[test]
    fn present_war_ledger_live_wait_on_second_submit_path() {
        use crate::task_graph::cross_submit::ResourceKey;
        use crate::timeline::{Epoch, PromiseState};

        let device = mock_runtime();
        let (ctx, spool) = mock_swapchain_pool(&device);
        let lease = spool.lease();
        let tex = mock_direct_texture(&device);
        let pipeline = mock_pipeline(&device, &mock_texture_shader(&device));
        let ctx_handle = ctx.backend_handle();
        let key = ResourceKey::Texture(tex.gpu_handle());

        let mut scheme = Scheme::new(&ctx);
        scheme
            .node("fine_write", &pipeline)
            .with_parcel(&tex, NodeAccess::Write)
            .dispatch(1, 1, 1);
        scheme.copy_texture_to_present(&tex, &lease);
        let present = scheme.register_present_exchange(&lease);

        let mut sub1 = scheme.submit().expect("submit frame 1");
        let compute_tv = sub1.timeline_value();
        // Source WAR resolves at submit from the known copy timeline — before claim consume.
        let copy_tv = {
            let stamp = scheme.desc.resource_stamps().get(&key).expect("out_image stamp");
            match stamp.pending.lock().unwrap()[0].poll() {
                PromiseState::Resolved(tv) => tv,
                other => panic!("present promise must be resolved after submit, got {other:?}"),
            }
        };
        assert_eq!(
            copy_tv, compute_tv,
            "easement epoch must be the present-partition/copy timeline (copy={copy_tv}, compute={compute_tv})"
        );
        consume_present(&present, &mut sub1);

        let waits_before = device.with_mock_backend(|b| b.recorded_waits.len());
        let _sub2 = scheme.submit().expect("submit frame 2");
        let frame2_waits: Vec<Epoch> = device.with_mock_backend(|b| {
            b.recorded_waits[waits_before..]
                .iter()
                .flat_map(|w| w.iter().copied())
                .collect()
        });
        assert!(
            frame2_waits
                .iter()
                .any(|e| e.context == ctx_handle && e.value >= copy_tv),
            "frame 2 submit must live-wait on prior copy read via ledger (need wait>={copy_tv}, got {frame2_waits:?})"
        );
    }

    #[test]
    fn deposit_allocates_instead_of_waiting_while_in_flight() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(64, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();

        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 64))
            .unwrap();

        let payload_a = vec![1u8; 64];
        upload.write(0, &payload_a).unwrap();
        assert_eq!(scheme.deposit_parcel_count(&upload), 1);
        let _sub1 = scheme.submit().unwrap();

        // Mock completes submits immediately; force the physical parcel back in-flight.
        scheme.test_mark_deposit_inflight(&upload, 1_000_000);

        let payload_b = vec![2u8; 64];
        upload.write(0, &payload_b).unwrap();
        assert_eq!(
            scheme.deposit_parcel_count(&upload),
            2,
            "in-flight staging must grow the pool instead of waiting"
        );
        let _sub2 = scheme.submit().unwrap();
    }

    #[test]
    fn deposit_reuses_settled_parcel() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(32, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 32))
            .unwrap();

        upload.write(0, &[7u8; 32]).unwrap();
        let _ = scheme.submit().unwrap();
        upload.write(0, &[8u8; 32]).unwrap();
        assert_eq!(
            scheme.deposit_parcel_count(&upload),
            1,
            "settled staging parcel must be reused"
        );
        let _ = scheme.submit().unwrap();
    }

    #[test]
    fn structural_mutation_rebuilds_cached_submit_analysis() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let a = device
            .acquire_buffer(16, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let b = device
            .acquire_buffer(16, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let memory = MemoryExchange::new(&ctx);
        let mut scheme = Scheme::new(&ctx);

        let _first = memory
            .bind_deposit(&mut scheme, DepositTarget::buffer(a.whole(), 16))
            .unwrap();
        assert_eq!(scheme.ensure_submit_static().deposit_ids, vec![0]);
        assert!(scheme.submit_static.is_some());

        let _second = memory
            .bind_deposit(&mut scheme, DepositTarget::buffer(b.whole(), 16))
            .unwrap();
        assert!(
            scheme.submit_static.is_none(),
            "recording a structural mutation must invalidate topology-derived submit analysis"
        );
        assert_eq!(scheme.ensure_submit_static().deposit_ids, vec![0, 1]);
    }

    #[test]
    fn deposit_rejects_submit_without_stage() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(16, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 16))
            .unwrap();
        let err = scheme.submit().expect_err("must require stage before submit");
        let msg = format!("{err}");
        assert!(msg.contains("was not written"), "unexpected error: {msg}");
        let _ = upload; // binding kept for capacity/topology side effects
    }

    #[test]
    fn deposit_warms_slot_variants_per_physical_parcel() {
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(32, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 32))
            .unwrap();

        upload.write(0, &[1u8; 32]).unwrap();
        let _ = scheme.submit().unwrap();
        assert_eq!(scheme.replay_stats().records, 1);
        assert_eq!(scheme.test_retained_slot_variant_count(), 1);

        upload.write(0, &[2u8; 32]).unwrap();
        let _ = scheme.submit().unwrap();
        assert_eq!(scheme.test_retained_slot_variant_count(), 1);
        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats().resubmit_hits,
            1,
            "reusing the same physical parcel must hit the warmed variant"
        );

        scheme.test_mark_deposit_inflight(&upload, 1_000_000);
        upload.write(0, &[3u8; 32]).unwrap();
        assert_eq!(scheme.deposit_parcel_count(&upload), 2);
        let _ = scheme.submit().unwrap();
        assert_eq!(
            scheme.test_retained_slot_variant_count(),
            2,
            "a newly allocated physical parcel records a new slot variant"
        );
        #[cfg(not(feature = "metal"))]
        assert_eq!(scheme.replay_stats().records, 2);
    }

    #[test]
    fn deposit_to_texture_resolves_at_submit() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let tex = pool
            .acquire_texture(
                1,
                1,
                crate::types::TextureFormat::Rgba8Unorm,
                crate::types::TextureKind::Direct,
                crate::types::TextureFlags::COPY_DST,
                None,
            )
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::texture(&tex, 0, 0, 1, 1, 4, 0))
            .unwrap();
        upload.write(0, &[9, 8, 7, 6]).unwrap();
        let _ = scheme.submit().unwrap();
        assert_eq!(scheme.replay_stats().records, 1);
        assert!(scheme.deposit_parcel_count(&upload) >= 1);
    }

    #[test]
    fn deposit_scheme_drop_returns_parcels() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(16, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 16))
            .unwrap();
        upload.write(0, &[4u8; 16]).unwrap();
        let _ = scheme.submit().unwrap();
        assert_eq!(scheme.deposit_parcel_count(&upload), 1);
        drop(scheme);
        // Drop must not panic and must release CB/parcel ownership back to the context.
        let _ = ctx.gpu_progress();
    }

    #[test]
    fn deposit_disable_cb_reuse_skips_replay_ledger() {
        let _cb = crate::test_support::CbReuseOverride::force_disabled();

        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let pool = &device;
        let dst = pool
            .acquire_buffer(16, BufferKind::Scattered, Some(4), BufferFlags::empty(), None)
            .unwrap();
        let mut scheme = Scheme::new(&ctx);
        let upload = MemoryExchange::new(scheme.context())
            .bind_deposit(&mut scheme, DepositTarget::buffer(dst.whole(), 16))
            .unwrap();
        upload.write(0, &[1u8; 16]).unwrap();
        let _ = scheme.submit().unwrap();
        upload.write(0, &[2u8; 16]).unwrap();
        let _ = scheme.submit().unwrap();

        assert!(
            !scheme.test_has_cb_replay(),
            "CB-reuse disable override must tear down the replay ledger"
        );
        assert_eq!(
            scheme.test_retained_slot_variant_count(),
            0,
            "no slot variants are retained when replay is disabled"
        );
        #[cfg(not(feature = "metal"))]
        assert_eq!(
            scheme.replay_stats().resubmit_hits,
            0,
            "fresh path must not count retention hits"
        );
    }

    fn include_dispatch_child(ctx: &Context, pipeline: &ComputePipeline, buf: &crate::Buffer, label: &str) -> Scheme {
        let mut child = Scheme::new(ctx);
        child
            .node(label, pipeline)
            .with_parcel(buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        child
    }

    #[test]
    fn scheme_new_desc_empty_node_populates_ir_and_stamps() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let mut scheme = Scheme::new(&ctx);
        assert!(scheme.desc.ir.nodes.is_empty());
        assert!(scheme.desc.resource_stamps.is_empty());
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        scheme
            .node("a", &pipeline)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        assert_eq!(scheme.ir_node_count(), 1);
        assert_eq!(scheme.ir_nodes().len(), scheme.desc.ir.nodes.len());
        assert_eq!(scheme.desc.resource_stamps.len(), 1);
    }

    #[test]
    fn include_appends_nodes_with_group_provenance() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let parent_buf = retained_buffer(&device);
        let child_buf = retained_buffer(&device);
        let mut parent = Scheme::new(&ctx);
        parent
            .node("prior", &pipeline)
            .with_parcel(&parent_buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let mut child = Scheme::new(&ctx);
        child
            .node("x", &pipeline)
            .with_parcel(&child_buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        child
            .node("y", &pipeline)
            .with_parcel(&child_buf, NodeAccess::Read)
            .dispatch(1, 1, 1);
        let gid = parent.include("g", &child).expect("include").finish();
        assert_eq!(parent.ir_node_count(), 3);
        assert_eq!(parent.desc.ir.groups[gid.index()].node_range, 1..3);
        assert_eq!(parent.ir_nodes()[1].label.as_str(), "g/x");
        assert_eq!(parent.ir_nodes()[2].label.as_str(), "g/y");
        assert_eq!(parent.ir_nodes()[1].group, Some(gid));
        assert_eq!(parent.ir_nodes()[2].group, Some(gid));
    }

    #[test]
    fn include_is_snapshot() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        let mut parent = Scheme::new(&ctx);
        parent.include("g", &child).expect("include").finish();
        parent.submit().expect("submit parent");
        assert!(!parent.is_dirty());
        let count = parent.ir_node_count();
        child
            .node("later", &pipeline)
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(1, 1, 1);
        assert_eq!(parent.ir_node_count(), count);
        assert!(!parent.is_dirty());
    }

    #[test]
    fn include_marks_structure_dirty() {
        let device = mock_runtime();
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut parent = Scheme::new(&ctx);
        parent
            .node("prior", &pipeline)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        parent.submit().expect("first");
        assert!(!parent.is_dirty());
        let records = parent.replay_stats().records;
        let child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        parent.include("g", &child).expect("include").finish();
        assert!(parent.is_dirty());
        parent.submit().expect("after include");
        assert_eq!(parent.replay_stats().records, records + 1);
        let clean = parent.replay_stats().clean_submits;
        parent.submit().expect("clean");
        assert_eq!(parent.replay_stats().clean_submits, clean + 1);
    }

    #[test]
    fn include_preserves_record_order_edges() {
        use crate::backend::GpuCommand;
        use crate::task_graph::analysis;

        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut parent = Scheme::new(&ctx);
        parent
            .node("write", &pipeline)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let mut child = Scheme::new(&ctx);
        child
            .node("read", &pipeline)
            .with_parcel(&buf, NodeAccess::Read)
            .dispatch(1, 1, 1);
        parent.include("g", &child).expect("include").finish();
        let edges = analysis::build_edges(&parent.desc.ir);
        assert!(
            edges.contains(&(0, 1)),
            "writer must precede included reader: {edges:?}"
        );

        crate::test_support::mock_reset_tracking(&device);
        parent.submit().expect("submit");
        let handle = buf.buffer_handle().unwrap();
        let barriers = crate::test_support::with_mock(&device, |m| {
            let mut n = 0usize;
            for batch in &m.recorded_compute_commands {
                for cmd in batch {
                    if let GpuCommand::ResourceBarrier { buffers, .. } = cmd {
                        n += buffers.iter().filter(|(h, _)| *h == handle).count();
                    }
                }
            }
            n
        });
        assert!(
            barriers > 0,
            "RAW between parent write and included read must emit a barrier"
        );
    }

    #[test]
    fn include_after_adds_precedence() {
        use crate::task_graph::analysis;

        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let a = retained_buffer(&device);
        let b = retained_buffer(&device);
        let child_a = include_dispatch_child(&ctx, &pipeline, &a, "a");
        let child_b = include_dispatch_child(&ctx, &pipeline, &b, "b");
        let mut parent = Scheme::new(&ctx);
        let ga = parent.include("A", &child_a).expect("include a").finish();
        parent.include("B", &child_b).expect("include b").after(ga).finish();
        let edges = analysis::build_edges(&parent.desc.ir);
        let schedule = analysis::schedule_waves(&parent.desc.ir, &edges);
        assert_eq!(schedule.waves.len(), 2);
        assert_eq!(edges, vec![(0, 1)]);
    }

    #[test]
    fn child_remains_submittable() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        child.submit().expect("submit before include");
        let mut parent = Scheme::new(&ctx);
        parent.include("g", &child).expect("include").finish();
        child.submit().expect("submit after include");
    }

    #[test]
    fn include_rejects_cross_context() {
        let device = mock_runtime();
        let ctx_a = device.create_context().unwrap();
        let ctx_b = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let child = include_dispatch_child(&ctx_b, &pipeline, &buf, "x");
        let mut parent = Scheme::new(&ctx_a);
        let err = parent.include("g", &child).err().expect("cross-context");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_deposit_child() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let buf = retained_buffer(&device);
        let mut child = Scheme::new(&ctx);
        MemoryExchange::new(&ctx)
            .bind_deposit(&mut child, DepositTarget::buffer(&buf, buf.byte_size()))
            .expect("bind deposit");
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("deposit");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[cfg(feature = "graphics")]
    #[test]
    fn include_rejects_present_child() {
        let device = mock_runtime();
        let (ctx, pool) = mock_swapchain_pool(&device);
        let lease = pool.lease();
        let mut child = Scheme::new(&ctx);
        let _tx = child.register_present_exchange(&lease);
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("present");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_cpu_node_child() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let buf = u32_buffer(&device, &[1, 2, 3, 4]);
        let mut child = Scheme::new(&ctx);
        child
            .cpu_node("double")
            .with_parcel(&buf, NodeAccess::ReadWrite)
            .dispatch(|data: &mut [u32]| {
                for d in data {
                    *d *= 2;
                }
            })
            .expect("record");
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("cpu");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_transient_child() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let lease = ctx.lease_buffer(64).expect("lease");
        let mut child = Scheme::new(&ctx);
        child
            .node("t", &pipeline)
            .with_parcel(&lease, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("transient");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_yielding_child() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        child
            .yield_stats
            .insert(0, Arc::new(Mutex::new(crate::petition::YieldStats::default())));
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("yielding");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_child_with_record_error() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        child.push_record_error("boom".into());
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("record error");
        assert!(matches!(err, GoldyError::Validation(_)), "{err:?}");
        assert!(err.to_string().contains("boom"), "{err}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn include_rejects_dropped_buffer() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let child = include_dispatch_child(&ctx, &pipeline, &buf, "x");
        drop(buf);
        let mut parent = Scheme::new(&ctx);
        let err = parent.include("g", &child).err().expect("stale");
        assert!(matches!(err, GoldyError::StaleResource), "{err:?}");
        assert_eq!(parent.ir_node_count(), 0);
    }

    #[test]
    fn group_closure_matches_include() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let shader = mock_shader(&device);
        let pipeline = mock_pipeline(&device, &shader);
        let buf = retained_buffer(&device);
        let mut child = Scheme::new(&ctx);
        child
            .node("x", &pipeline)
            .with_parcel(&buf, NodeAccess::Write)
            .dispatch(1, 1, 1);
        let mut via_include = Scheme::new(&ctx);
        via_include.include("g", &child).expect("include").finish();
        let mut via_group = Scheme::new(&ctx);
        via_group
            .group("g", |s| {
                s.node("x", &pipeline)
                    .with_parcel(&buf, NodeAccess::Write)
                    .dispatch(1, 1, 1);
                Ok(())
            })
            .expect("group");
        let labels = |s: &Scheme| {
            s.ir_nodes()
                .iter()
                .map(|n| n.label.as_str().to_string())
                .collect::<Vec<_>>()
        };
        let bindings = |s: &Scheme| s.ir_nodes().iter().map(|n| n.bindings.clone()).collect::<Vec<_>>();
        assert_eq!(labels(&via_include), labels(&via_group));
        assert_eq!(bindings(&via_include), bindings(&via_group));
    }

    #[test]
    fn group_inherits_parent_arithmetic_policy() {
        let device = mock_runtime();
        let ctx = device.create_context().unwrap();
        let mut parent = Scheme::new(&ctx);
        parent.set_arithmetic_policy(crate::ArithmeticPolicy::Relaxed);
        parent
            .group("g", |child| {
                assert_eq!(child.arithmetic_policy(), crate::ArithmeticPolicy::Relaxed);
                Ok(())
            })
            .unwrap();
    }
}

#[cfg(test)]
mod specialization_tests {
    use super::*;
    use crate::compute::ComputePipeline;
    use crate::runtime::Runtime;
    use crate::shader::ShaderModule;
    use crate::specialization::SpecializationPolicy;
    use crate::task_graph::{NodeAccess, NodeKind};
    use crate::test_support::{mock_runtime, with_mock, SpecializationOverride};
    use std::sync::Arc;

    const PROMOTE: u32 = SpecializationPolicy::DEFAULT_PROMOTE_AFTER;

    fn scalar_shader(device: &Runtime) -> ShaderModule {
        ShaderModule::from_slang(
            device,
            r#"
import goldy_exp;
[goldy_compute]
[numthreads(1,1,1)]
void tint(Scattered<uint> buf, ThreadId id, uint a, uint b) { buf[0] = a + b; }
"#,
        )
        .expect("compile shader")
    }

    fn buffer(pool: &Runtime) -> crate::Buffer {
        pool.acquire_buffer(
            32,
            crate::types::BufferKind::Scattered,
            None,
            crate::types::BufferFlags::empty(),
            None,
        )
        .expect("alloc buffer")
    }

    struct Fixture {
        scheme: Scheme,
        node: NodeId,
        universal: ComputePipeline,
        _buf: crate::Buffer,
        _cb: crate::test_support::CbReuseOverride,
        _spec: SpecializationOverride,
    }

    /// A scheme with one dispatch carrying `params`, not yet submitted.
    fn record(device: &Arc<Runtime>, pool: &Runtime, params: &[u32]) -> Fixture {
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let _spec = SpecializationOverride::force_enabled();
        let ctx = device.create_context().unwrap();
        let shader = scalar_shader(device);
        let universal = ComputePipeline::new(device, &shader).expect("pipeline");
        let buf = buffer(pool);
        let mut scheme = Scheme::new(&ctx);
        let mut builder = scheme.node("tint", &universal).with_parcel(&buf, NodeAccess::Write);
        for &p in params {
            builder = builder.with_param(p);
        }
        let node = builder.dispatch(1, 1, 1);
        Fixture {
            scheme,
            node,
            universal,
            _buf: buf,
            _cb,
            _spec,
        }
    }

    /// [`record`], then the first submit, with the compile it started landed.
    fn fixture(device: &Arc<Runtime>, pool: &Runtime, params: &[u32]) -> Fixture {
        let mut f = record(device, pool, params);
        frame(&mut f.scheme);
        f
    }

    fn bound_pipeline(scheme: &Scheme, node: NodeId) -> crate::backend::ComputePipelineHandle {
        match &scheme.desc.ir.nodes[node.index()].kind {
            NodeKind::Dispatch { pipeline, .. } => *pipeline,
            _ => unreachable!(),
        }
    }

    /// A mock runtime whose compiles land inside the submit that starts them, so a test
    /// reads what the predictor decides on each submit.
    fn runtime() -> Arc<Runtime> {
        let device = mock_runtime();
        device.compile_inline();
        device
    }

    fn frame(scheme: &mut Scheme) {
        scheme.submit().unwrap();
    }

    fn frames(scheme: &mut Scheme, n: u32) {
        for _ in 0..n {
            frame(scheme);
        }
    }

    fn variant_compiles(device: &Runtime) -> usize {
        with_mock(device, |m| m.specialized_shader_creates)
    }

    #[test]
    fn recorded_words_bake_at_the_first_submit_and_the_node_rebinds() {
        let device = runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[7, 9]);
        let node = f.node;
        let universal = f.universal.handle;

        // The first submit warms a variant baking both recorded words; it runs universal.
        frame(&mut f.scheme);
        assert_eq!(f.scheme.replay_stats().specialization_warms, 1);
        assert_eq!(variant_compiles(&device), 1);
        assert!(!f.scheme.node_is_specialized(node));
        assert_eq!(bound_pipeline(&f.scheme, node), universal);

        // Words the caller never changed need no proof: the next submit promotes.
        frame(&mut f.scheme);
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.specialization_promotions, 1);
        assert!(f.scheme.node_is_specialized(node));
        assert_ne!(bound_pipeline(&f.scheme, node), universal, "node now runs the variant");
        // The promotion is a params-only re-record: the initial record plus one.
        assert_eq!(stats.records, 2);
        assert!(!f.scheme.is_dirty(), "the promoting submit left the scheme clean");

        // Steady state: nothing else happens, and no submit steps the site.
        assert!(f.scheme.specialization().is_idle());
        frames(&mut f.scheme, 5);
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.records, 2);
        assert_eq!(stats.specialization_warms, 1);
        assert_eq!(stats.specialization_promotions, 1);
        assert_eq!(variant_compiles(&device), 1);
        assert!(f.scheme.specialization().is_idle());
    }

    #[test]
    fn submits_run_the_universal_pipeline_until_the_variant_lands() {
        let device = mock_runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[7, 9]);
        let universal = f.universal.handle;
        let held = device.hold_compiles();
        for _ in 0..20 {
            frame(&mut f.scheme);
            assert!(!f.scheme.node_is_specialized(f.node));
            assert_eq!(bound_pipeline(&f.scheme, f.node), universal);
            assert!(f.scheme.compiles_pending());
        }
        assert_eq!(f.scheme.replay_stats().records, 1);

        drop(held);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while f.scheme.compiles_pending() {
            frame(&mut f.scheme);
            assert!(std::time::Instant::now() < deadline, "the variant never landed");
        }
        assert!(f.scheme.node_is_specialized(f.node));
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.specialization_warms, 1);
        assert_eq!(stats.specialization_promotions, 1);
        assert_eq!(stats.records, 2);
    }

    #[test]
    fn a_change_before_the_first_submit_is_still_recording() {
        let device = runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[7]);
        f.scheme.set_node_param(f.node, 0, 8).unwrap();
        frames(&mut f.scheme, 2);
        assert!(f.scheme.node_is_specialized(f.node));
        assert_eq!(
            f.scheme.specialization().site_held(f.node.index() as u32),
            Some(vec![None])
        );
    }

    #[test]
    fn a_dirty_scheme_still_promotes_its_stable_nodes() {
        let device = runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[0]);
        let stable = f
            .scheme
            .node("tint", &f.universal)
            .with_parcel(&f._buf, NodeAccess::Write)
            .with_param(7)
            .dispatch(1, 1, 1);
        frame(&mut f.scheme);
        // Every frame dirties the scheme through the other node.
        for i in 1..=4u32 {
            f.scheme.set_node_param(f.node, 0, i).unwrap();
            frame(&mut f.scheme);
        }
        assert!(f.scheme.node_is_specialized(stable), "its words never changed");
        assert!(!f.scheme.node_is_specialized(f.node), "its word changes every frame");
    }

    #[test]
    fn demotes_in_set_node_param_when_a_baked_word_changes() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7, 9]);
        let node = f.node;
        let universal = f.universal.handle;
        frames(&mut f.scheme, PROMOTE + 1);
        assert!(f.scheme.node_is_specialized(node));

        f.scheme.set_node_param(node, 0, 8).unwrap();
        assert!(!f.scheme.node_is_specialized(node), "demoted before the next submit");
        assert_eq!(bound_pipeline(&f.scheme, node), universal);
        assert_eq!(f.scheme.replay_stats().specialization_demotions, 1);
        assert!(f.scheme.is_dirty());

        // Same value again: nothing to demote, and the predictor is not consulted.
        frame(&mut f.scheme);
        f.scheme.set_node_param(node, 0, 8).unwrap();
        assert_eq!(f.scheme.replay_stats().specialization_demotions, 1);
        assert!(!f.scheme.is_dirty());
    }

    #[test]
    fn a_changed_slot_must_hold_longer_before_it_is_baked_again() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7, 9]);
        let node = f.node;
        frames(&mut f.scheme, PROMOTE + 1);
        assert!(f.scheme.node_is_specialized(node));
        assert_eq!(variant_compiles(&device), 1);

        f.scheme.set_node_param(node, 0, 8).unwrap();
        // Slot 1 was never changed: a variant baking only slot 1 is compiled and promoted
        // while slot 0 re-earns trust.
        frames(&mut f.scheme, 2);
        assert_eq!(variant_compiles(&device), 2, "variant for {{slot 1}} alone");
        assert!(f.scheme.node_is_specialized(node));
        assert_eq!(f.scheme.replay_stats().specialization_promotions, 2);
        assert_eq!(
            f.scheme.specialization().site_held(node.index() as u32),
            Some(vec![Some(1), None])
        );

        // Slot 0 burned a promotion, so it needs PROMOTE submits (not WARM) before it is
        // baked; once it is, the site widens to both slots.
        frames(&mut f.scheme, PROMOTE);
        assert_eq!(variant_compiles(&device), 3, "widened variant for both slots");
        assert_eq!(f.scheme.replay_stats().specialization_promotions, 3);
        assert!(f.scheme.node_is_specialized(node));
    }

    #[test]
    fn a_word_that_flips_every_frame_is_baked_once_then_left_dynamic() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[0]);
        let node = f.node;
        for i in 1..=30u32 {
            f.scheme.set_node_param(node, 0, i % 2).unwrap();
            frame(&mut f.scheme);
        }
        // The recorded word was baked at the first submit; the first flip dropped that
        // compile before it was promoted, and the slot never holds long enough again.
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.specialization_warms, 1);
        assert_eq!(stats.specialization_promotions, 0);
        assert_eq!(variant_compiles(&device), 1);
    }

    #[test]
    fn a_word_that_flips_every_few_frames_is_burned_and_left_dynamic() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7, 0]);
        let node = f.node;
        // Slot 1 changes every 4th frame: enough to pass WARM, never PROMOTE.
        for i in 1..=60u32 {
            if i % 4 == 0 {
                f.scheme.set_node_param(node, 1, i).unwrap();
            }
            frame(&mut f.scheme);
        }
        let stats = f.scheme.replay_stats();
        assert!(f.scheme.node_is_specialized(node), "slot 0 alone still gets promoted");
        // One compile for {0,1}, promoted and then demoted by the first flip, one for {0};
        // after the burn slot 1 needs PROMOTE submits it never gets.
        assert_eq!(variant_compiles(&device), 2, "warms: {}", stats.specialization_warms);
        assert_eq!(stats.specialization_promotions, 2);
        assert_eq!(stats.specialization_demotions, 1);
    }

    #[test]
    fn a_cached_variant_is_promoted_without_recompiling() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7]);
        let node = f.node;
        frames(&mut f.scheme, PROMOTE + 1);
        assert_eq!(variant_compiles(&device), 1);

        f.scheme.set_node_param(node, 0, 8).unwrap();
        frames(&mut f.scheme, PROMOTE + 2);
        assert_eq!(variant_compiles(&device), 2);
        assert_eq!(f.scheme.replay_stats().specialization_promotions, 2);

        // Back to 7: the slot's threshold doubled again, but the variant is cached.
        f.scheme.set_node_param(node, 0, 7).unwrap();
        frames(&mut f.scheme, 2 * PROMOTE + 2);
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.specialization_promotions, 3);
        assert_eq!(variant_compiles(&device), 2, "third promotion came from the cache");
        assert_eq!(stats.specialization_warms, 2);
        assert!(f.scheme.node_is_specialized(node));
    }

    #[test]
    fn repeated_compile_failures_pin_the_site() {
        let device = runtime();
        let pool = &device;
        with_mock(&device, |m| m.fail_specialized_shader_creates = true);
        let mut f = fixture(&device, &pool, &[7]);
        let node = f.node;
        let universal = f.universal.handle;
        frames(&mut f.scheme, 3 * PROMOTE);
        let stats = f.scheme.replay_stats();
        assert_eq!(
            stats.specialization_warms,
            u64::from(SpecializationPolicy::DEFAULT_MAX_FAILURES)
        );
        assert_eq!(stats.specialization_promotions, 0);
        assert!(f.scheme.specialization().site_is_pinned(node.index() as u32));
        assert!(!f.scheme.specialization().site_has_job(node.index() as u32));
        assert_eq!(bound_pipeline(&f.scheme, node), universal);
        assert_eq!(stats.records, 1, "a pinned site never re-records");
    }

    #[test]
    fn nodes_without_scalar_params_are_not_tracked() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[]);
        frames(&mut f.scheme, 2 * PROMOTE);
        assert_eq!(f.scheme.replay_stats().specialization_warms, 0);
        assert_eq!(variant_compiles(&device), 0);
        assert!(!f.scheme.node_is_specialized(f.node));
    }

    #[test]
    fn off_switch_keeps_every_node_on_the_callers_pipeline() {
        let device = runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[7]);
        let _off = SpecializationOverride::force_disabled();
        frames(&mut f.scheme, 2 * PROMOTE);
        let stats = f.scheme.replay_stats();
        assert_eq!(stats.specialization_warms, 0);
        assert_eq!(variant_compiles(&device), 0);
        assert_eq!(stats.records, 1);
    }

    #[test]
    fn turning_specialization_off_at_runtime_demotes_promoted_sites() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7]);
        let node = f.node;
        let universal = f.universal.handle;
        frames(&mut f.scheme, PROMOTE + 1);
        assert!(f.scheme.node_is_specialized(node));

        let _off = SpecializationOverride::force_disabled();
        frame(&mut f.scheme);
        assert!(!f.scheme.node_is_specialized(node));
        assert_eq!(bound_pipeline(&f.scheme, node), universal);
        assert_eq!(f.scheme.replay_stats().specialization_demotions, 1);
        assert_eq!(f.scheme.replay_stats().records, 3, "record, promotion, demotion");
    }

    #[test]
    fn caller_set_node_pipeline_replaces_the_universal_and_restarts_history() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7]);
        let node = f.node;
        frames(&mut f.scheme, PROMOTE + 1);
        assert!(f.scheme.node_is_specialized(node));

        let shader = scalar_shader(&device);
        let replacement = ComputePipeline::new(&device, &shader).unwrap();
        f.scheme.set_node_pipeline(node, &replacement).unwrap();
        assert!(!f.scheme.node_is_specialized(node));
        assert_eq!(bound_pipeline(&f.scheme, node), replacement.handle);
        assert_eq!(
            f.scheme.specialization().site_held(node.index() as u32),
            Some(vec![None])
        );

        // History restarts against the new universal and promotes a variant of *it*.
        frames(&mut f.scheme, PROMOTE + 1);
        assert!(f.scheme.node_is_specialized(node));
        assert_eq!(variant_compiles(&device), 2);
        assert_ne!(bound_pipeline(&f.scheme, node), replacement.handle);
    }

    #[test]
    fn topology_dirtiness_leaves_a_settled_site_alone() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7, 9]);
        let node = f.node;
        frame(&mut f.scheme);
        assert!(f.scheme.node_is_specialized(node));
        f.scheme.topology_dirty.store(true, Ordering::Release);
        frame(&mut f.scheme);
        assert!(f.scheme.node_is_specialized(node), "no word changed");
        assert!(f.scheme.specialization().is_idle());
        assert_eq!(f.scheme.replay_stats().specialization_warms, 1);
    }

    #[test]
    fn a_job_is_cancelled_when_its_baked_word_moves_before_it_lands() {
        let device = runtime();
        let pool = &device;
        let mut f = record(&device, &pool, &[7]);
        let node = f.node;
        // Do not wait for the compile: the job is in flight (or done) when the word changes.
        f.scheme.submit().unwrap();
        assert!(f.scheme.specialization().site_has_job(node.index() as u32));
        f.scheme.set_node_param(node, 0, 8).unwrap();
        assert!(
            !f.scheme.specialization().site_has_job(node.index() as u32),
            "cancelled on the spot"
        );
        frames(&mut f.scheme, PROMOTE + 2);
        // The burned slot needs PROMOTE frames before it is baked again, then lands.
        assert!(f.scheme.node_is_specialized(node));
        assert_eq!(f.scheme.replay_stats().specialization_promotions, 1);
    }

    #[test]
    fn variants_are_scheme_owned_and_bounded() {
        let device = runtime();
        let pool = &device;
        let mut f = fixture(&device, &pool, &[7]);
        let node = f.node;
        frames(&mut f.scheme, PROMOTE + 1);
        assert_eq!(f.scheme.specialization().cached_variants(), 1);
        f.scheme.set_node_param(node, 0, 8).unwrap();
        frames(&mut f.scheme, PROMOTE + 2);
        assert_eq!(f.scheme.specialization().cached_variants(), 2);
        assert!(f.scheme.specialization().cached_variants() <= SpecializationPolicy::default().max_cached_variants);
    }

    /// One scheme with a dispatch per entry of `words`, each recorded with that word.
    fn record_sites(device: &Arc<Runtime>, words: &[u32]) -> (Scheme, Vec<NodeId>, crate::Buffer) {
        let ctx = device.create_context().unwrap();
        let shader = scalar_shader(device);
        let universal = ComputePipeline::new(device, &shader).expect("pipeline");
        let buf = buffer(device);
        let mut scheme = Scheme::new(&ctx);
        let nodes = words
            .iter()
            .map(|&w| {
                scheme
                    .node("tint", &universal)
                    .with_parcel(&buf, NodeAccess::Write)
                    .with_param(w)
                    .with_param(0)
                    .dispatch(1, 1, 1)
            })
            .collect();
        (scheme, nodes, buf)
    }

    #[test]
    fn variants_beyond_the_cache_all_land_from_one_submit() {
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let _spec = SpecializationOverride::force_enabled();
        let device = runtime();
        let sites = SpecializationPolicy::DEFAULT_MAX_CACHED_VARIANTS as u32 + 8;
        let words: Vec<u32> = (0..sites).collect();
        let (mut scheme, nodes, _buf) = record_sites(&device, &words);
        frames(&mut scheme, 2);
        assert!(nodes.iter().all(|&n| scheme.node_is_specialized(n)));
        assert!(!scheme.compiles_pending());
        let stats = scheme.replay_stats();
        assert_eq!(stats.specialization_warms, u64::from(sites));
        assert_eq!(stats.specialization_promotions, u64::from(sites));
        assert_eq!(variant_compiles(&device), sites as usize);
    }

    #[test]
    fn sites_baking_the_same_words_share_one_compile() {
        let _cb = crate::test_support::CbReuseOverride::force_enabled();
        let _spec = SpecializationOverride::force_enabled();
        let device = runtime();
        let (mut scheme, nodes, _buf) = record_sites(&device, &[7, 7]);
        frames(&mut scheme, 2);
        assert!(nodes.iter().all(|&n| scheme.node_is_specialized(n)));
        assert_eq!(scheme.replay_stats().specialization_warms, 1);
        assert_eq!(variant_compiles(&device), 1);
    }

    mod fused {
        use super::*;
        use crate::kernel::{FusedKernel, Invocation};

        #[goldy::compute(workgroup_size = [64, 1, 1])]
        fn scale(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, factor: f32) {
            let i = goldy::gpu::global_id().x;
            if i < count {
                output[i] = input[i] * factor;
            }
        }

        #[goldy::compute(workgroup_size = [64, 1, 1])]
        fn bias(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, bias: f32) {
            let i = goldy::gpu::global_id().x;
            if i < count {
                output[i] = input[i] + bias;
            }
        }

        struct Kernels {
            scale: scale::Kernel,
            bias: bias::Kernel,
        }

        impl Kernels {
            fn prepare(device: &Runtime) -> Self {
                Self {
                    scale: scale::Kernel::prepare(device).unwrap(),
                    bias: bias::Kernel::prepare(device).unwrap(),
                }
            }

            fn chain<'a>(&'a self, p: &'a [crate::Buffer]) -> Vec<Invocation<'a>> {
                vec![
                    self.scale.invoke(&p[0], &p[1], 64, 2.0).over_1d(64),
                    self.bias.invoke(&p[1], &p[2], 64, 1.0).over_1d(64),
                ]
            }
        }

        fn parcels(device: &Runtime) -> Vec<crate::Buffer> {
            (0..3)
                .map(|_| {
                    device
                        .acquire_buffer(
                            256,
                            crate::types::BufferKind::Scattered,
                            None,
                            crate::types::BufferFlags::empty(),
                            None,
                        )
                        .unwrap()
                })
                .collect()
        }

        #[test]
        fn a_fused_dispatch_specializes_as_one_site_and_demotes_to_its_universal() {
            let _cb = crate::test_support::CbReuseOverride::force_enabled();
            let _spec = SpecializationOverride::force_enabled();
            let device = runtime();
            let k = Kernels::prepare(&device);
            let p = parcels(&device);
            let fused = FusedKernel::prepare(&device, &k.chain(&p)).unwrap();
            let ctx = device.create_context().unwrap();
            let mut scheme = Scheme::new(&ctx);
            let node = fused.record(&mut scheme, "scale+bias", &k.chain(&p)).unwrap().node();
            scheme.submit().unwrap();

            frames(&mut scheme, PROMOTE + 1);
            assert!(scheme.node_is_specialized(node));
            assert_eq!(variant_compiles(&device), 1, "one variant for the whole fused dispatch");
            assert_ne!(bound_pipeline(&scheme, node), fused.pipeline().handle);

            let bias = fused.scalar_slot(1, "bias").expect("stage 1 binds `bias`");
            scheme.set_node_param(node, bias, 3.0f32.to_bits()).unwrap();
            assert!(!scheme.node_is_specialized(node), "demoted inside set_node_param");
            assert_eq!(
                bound_pipeline(&scheme, node),
                fused.pipeline().handle,
                "demotes to the universal fused pipeline, not to the constituents"
            );
            assert_eq!(scheme.ir_node_count(), 1);
            assert_eq!(scheme.replay_stats().specialization_demotions, 1);
        }

        #[test]
        fn fused_kernels_with_one_identity_share_variants() {
            let _cb = crate::test_support::CbReuseOverride::force_enabled();
            let _spec = SpecializationOverride::force_enabled();
            let device = runtime();
            let k = Kernels::prepare(&device);
            let (p, q) = (parcels(&device), parcels(&device));
            let a = FusedKernel::prepare(&device, &k.chain(&p)).unwrap();
            let b = FusedKernel::prepare(&device, &k.chain(&q)).unwrap();
            assert_eq!(
                a.id(),
                b.id(),
                "same constituents and parcel sharing, different parcels"
            );
            assert_ne!(a.pipeline().handle, b.pipeline().handle);

            let ctx = device.create_context().unwrap();
            let mut scheme = Scheme::new(&ctx);
            let node_a = a.record(&mut scheme, "a", &k.chain(&p)).unwrap().node();
            scheme.submit().unwrap();
            frames(&mut scheme, PROMOTE + 1);
            assert!(scheme.node_is_specialized(node_a));
            assert_eq!(variant_compiles(&device), 1);

            let node_b = b.record(&mut scheme, "b", &k.chain(&q)).unwrap().node();
            scheme.submit().unwrap();
            frames(&mut scheme, PROMOTE + 1);
            assert!(scheme.node_is_specialized(node_b));
            assert_eq!(variant_compiles(&device), 1, "b promoted from a's variant");
            assert_eq!(bound_pipeline(&scheme, node_a), bound_pipeline(&scheme, node_b));
        }
    }
}

#[cfg(test)]
mod fusion_plan_tests {
    use super::*;
    use crate::fusion_plan::FusionRegionStatus;
    use crate::runtime::Runtime;
    use crate::specialization::SpecializationPolicy;
    use crate::test_support::{mock_runtime, CbReuseOverride, FusionCompileFault, SpecializationOverride};
    use goldy_shader_ir::FusionRejection;

    #[goldy::compute(workgroup_size = [64, 1, 1])]
    fn scale(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, factor: f32) {
        let i = goldy::gpu::global_id().x;
        if i < count {
            output[i] = input[i] * factor;
        }
    }

    #[goldy::compute(workgroup_size = [64, 1, 1])]
    fn bias(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32, bias: f32) {
        let i = goldy::gpu::global_id().x;
        if i < count {
            output[i] = input[i] + bias;
        }
    }

    #[goldy::compute(workgroup_size = [64, 1, 1])]
    fn shift(input: &[f32], output: goldy::gpu::Scattered<f32>, count: u32) {
        let i = goldy::gpu::global_id().x;
        if i + 1 < count {
            output[i] = input[i + 1];
        }
    }

    #[goldy::compute(workgroup_size = [64, 1, 1])]
    fn offset(input: &[u32], output: goldy::gpu::Scattered<u32>, count: u32, by: u32) {
        let i = goldy::gpu::global_id().x;
        if i < count {
            output[i] = input[i] + by;
        }
    }

    struct Pins {
        _cb: CbReuseOverride,
        _spec: SpecializationOverride,
    }

    fn pins(specialize: bool) -> Pins {
        Pins {
            _cb: CbReuseOverride::force_enabled(),
            _spec: if specialize {
                SpecializationOverride::force_enabled()
            } else {
                SpecializationOverride::force_disabled()
            },
        }
    }

    struct Kernels {
        scale: scale::Kernel,
        bias: bias::Kernel,
        shift: shift::Kernel,
    }

    fn kernels(device: &Runtime) -> Kernels {
        Kernels {
            scale: scale::Kernel::prepare(device).unwrap(),
            bias: bias::Kernel::prepare(device).unwrap(),
            shift: shift::Kernel::prepare(device).unwrap(),
        }
    }

    fn parcels(device: &Runtime, n: usize) -> Vec<crate::Buffer> {
        (0..n)
            .map(|_| {
                device
                    .acquire_buffer(
                        256,
                        crate::types::BufferKind::Scattered,
                        None,
                        crate::types::BufferFlags::empty(),
                        None,
                    )
                    .unwrap()
            })
            .collect()
    }

    /// `scale` then `bias` through `p[1]`: one fusible region.
    fn record_chain(scheme: &mut Scheme, k: &Kernels, p: &[crate::Buffer]) -> (NodeId, NodeId) {
        let a = k.scale.invoke(&p[0], &p[1], 64, 2.0).over_1d(64);
        let b = k.bias.invoke(&p[1], &p[2], 64, 1.0).over_1d(64);
        (
            a.record(scheme, "scale").unwrap().node(),
            b.record(scheme, "bias").unwrap().node(),
        )
    }

    /// A mock runtime whose compiles land inside the submit that starts them, so a test
    /// reads what the planner decides on each submit.
    fn runtime() -> Arc<Runtime> {
        let device = mock_runtime();
        device.compile_inline();
        device
    }

    fn frame(scheme: &mut Scheme) {
        scheme.submit().unwrap();
    }

    fn frames(scheme: &mut Scheme, n: u32) {
        for _ in 0..n {
            frame(scheme);
        }
    }

    fn executed(scheme: &Scheme, exec: usize) -> &TaskNode {
        &executed_ir(&scheme.desc, &scheme.fusion).nodes[exec]
    }

    fn fusing(ctx: &crate::Context) -> Scheme {
        let mut scheme = Scheme::new(ctx);
        scheme.set_automatic_fusion(true);
        scheme
    }

    fn statuses(scheme: &Scheme) -> Vec<FusionRegionStatus> {
        scheme.fusion_report().regions.into_iter().map(|r| r.status).collect()
    }

    #[test]
    fn promotes_once_the_structure_settles_and_then_replays() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        let (a, b) = record_chain(&mut scheme, &k, &p);

        frame(&mut scheme);
        assert!(statuses(&scheme).is_empty(), "a one-shot scheme plans nothing");
        assert_eq!(scheme.executed_node_count(), 2);

        frame(&mut scheme);
        assert_eq!(statuses(&scheme), [FusionRegionStatus::Compiling]);
        assert_eq!(scheme.executed_node_count(), 2, "unfused while compiling");
        assert_eq!(scheme.replay_stats().records, 1);

        frame(&mut scheme);
        assert_eq!(statuses(&scheme), [FusionRegionStatus::Promoted]);
        assert_eq!(scheme.executed_node_count(), 1);
        assert_eq!(scheme.ir_node_count(), 2, "the recorded IR is untouched");
        let stats = scheme.replay_stats();
        assert_eq!(stats.fusion_promotions, 1);
        assert_eq!(stats.records, 2, "promotion is one structural re-record");

        frames(&mut scheme, 3);
        let stats = scheme.replay_stats();
        assert_eq!(stats.records, 2, "a promoted plan replays");
        assert_eq!(stats.clean_submits, 4);

        let report = scheme.fusion_report();
        let region = &report.regions[0];
        assert_eq!(region.nodes, [a, b]);
        assert_eq!(region.labels, ["scale", "bias"]);
        assert_eq!(region.forwarded, 1, "the intermediate is forwarded");
        let fused = executed(&scheme, 0);
        assert_eq!(fused.label.as_str(), "scale+bias");
        assert_eq!(fused.bindings.len(), 3, "one binding per distinct parcel");
    }

    /// Two schemes bind the same parcels. Each one's fusion phase is its own.
    #[test]
    fn an_unsubmitted_scheme_is_not_pending_and_siblings_settle_apart() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 4);
        let ctx = device.create_context().unwrap();
        let mut first = fusing(&ctx);
        let mut second = fusing(&ctx);
        record_chain(&mut first, &k, &p);
        record_chain(&mut second, &k, &p);

        assert!(!first.compiles_pending(), "never submitted");
        assert!(!second.compiles_pending(), "never submitted");

        frame(&mut first);
        assert!(first.compiles_pending(), "submitted, and the plan is not made yet");
        assert!(statuses(&first).is_empty(), "the first submit does not plan");
        assert!(!second.compiles_pending(), "the other scheme was not submitted");

        frame(&mut first);
        assert_eq!(statuses(&first), [FusionRegionStatus::Compiling]);
        assert!(first.compiles_pending(), "the fused compile has not been promoted");
        assert!(!second.compiles_pending());

        frame(&mut first);
        assert_eq!(statuses(&first), [FusionRegionStatus::Promoted]);
        assert!(!first.compiles_pending(), "promoted");
        assert_eq!(first.replay_stats().fusion_promotions, 1);
        assert!(!second.compiles_pending());

        frame(&mut second);
        assert!(
            second.compiles_pending(),
            "this scheme's own submit leaves its plan unmade"
        );
        assert!(!first.compiles_pending(), "the settled scheme stays settled");
        frame(&mut second);
        assert_eq!(statuses(&second), [FusionRegionStatus::Compiling]);
        assert!(second.compiles_pending());
        assert!(!first.compiles_pending());
        frame(&mut second);
        assert_eq!(statuses(&second), [FusionRegionStatus::Promoted]);
        assert!(!second.compiles_pending());
        assert!(!first.compiles_pending());

        k.shift
            .invoke(&p[2], &p[3], 64)
            .over_1d(64)
            .record(&mut first, "shift")
            .unwrap();
        assert!(
            !first.compiles_pending(),
            "a structural change has not survived a submit, so nothing is unplanned or compiling"
        );
        assert!(!second.compiles_pending());
        frame(&mut first);
        assert!(first.compiles_pending(), "that submit leaves the new plan unmade");
        assert!(!second.compiles_pending());
    }

    #[test]
    fn a_compiled_fusion_does_not_outlive_its_runtime() {
        let _pins = pins(false);
        let device = runtime();
        let runtime = Arc::downgrade(&device.inner);
        {
            let k = kernels(&device);
            let p = parcels(&device, 3);
            let ctx = device.create_context().unwrap();
            let mut scheme = fusing(&ctx);
            record_chain(&mut scheme, &k, &p);
            frames(&mut scheme, 3);
            assert_eq!(statuses(&scheme), [FusionRegionStatus::Promoted]);
        }
        drop(device);
        assert!(
            runtime.upgrade().is_none(),
            "the cached fused pipeline holds its runtime"
        );
    }

    #[test]
    fn a_failed_compile_keeps_the_recorded_dispatches() {
        let _pins = pins(false);
        let _fault = FusionCompileFault::install();
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        record_chain(&mut scheme, &k, &p);

        frames(&mut scheme, 5);
        assert_eq!(scheme.executed_node_count(), 2);
        assert!(matches!(&statuses(&scheme)[..], [FusionRegionStatus::Failed(e)] if e.contains("injected")));
        let stats = scheme.replay_stats();
        assert_eq!(stats.fusion_compile_failures, 1);
        assert_eq!(stats.fusion_promotions, 0);
        assert_eq!(stats.records, 1, "a failed compile costs no re-record");
    }

    #[test]
    fn a_structural_change_reverts_and_the_cache_re_promotes() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 4);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        record_chain(&mut scheme, &k, &p);
        frames(&mut scheme, 3);
        assert_eq!(scheme.executed_node_count(), 1);

        // Reads its neighbour's element of the intermediate: may not join the region.
        k.shift
            .invoke(&p[2], &p[3], 64)
            .over_1d(64)
            .record(&mut scheme, "shift")
            .unwrap();
        assert_eq!(scheme.executed_node_count(), 3, "recording drops the plan at once");
        assert_eq!(scheme.replay_stats().fusion_fallbacks, 1);

        let started = ctx.shared_kernels().fusion_compiles.lock().started();
        frame(&mut scheme);
        assert_eq!(scheme.executed_node_count(), 3, "settling");
        frame(&mut scheme);
        assert_eq!(scheme.executed_node_count(), 3, "a cache hit plans like a miss");
        frame(&mut scheme);
        assert_eq!(scheme.executed_node_count(), 2, "and promotes on the next submit");
        assert_eq!(
            ctx.shared_kernels().fusion_compiles.lock().started(),
            started,
            "the cached chain does not compile again"
        );
        let stats = scheme.replay_stats();
        assert_eq!(stats.fusion_promotions, 2);
        assert_eq!(stats.records, 4);

        let report = scheme.fusion_report();
        assert_eq!(report.regions.len(), 1);
        let rejected = &report.rejected[0];
        assert_eq!(rejected.labels.last().map(|l| l.as_str()), Some("shift"));
        assert!(
            matches!(&rejected.reason, FusionRejection::NonLocalDependence { stage: 2, formal, .. } if formal == "input"),
            "{}",
            rejected.reason
        );
    }

    #[test]
    fn matched_rounding_declines_what_the_device_may_contract() {
        use crate::FpContraction::{Anywhere, Expression, Never, Unmarked};
        let _pins = pins(false);
        for (contraction, floats, integers) in [
            (Never, true, true),
            (Expression, true, true),
            (Unmarked, false, true),
            (Anywhere, false, false),
        ] {
            let mut backend = crate::backend::mock::MockBackend::new();
            backend.fp_contraction = contraction;
            let device = Runtime::from_backend(Box::new(backend)).unwrap();
            device.compile_inline();
            let k = kernels(&device);
            let p = parcels(&device, 3);
            let ctx = device.create_context().unwrap();

            let mut scheme = fusing(&ctx);
            record_chain(&mut scheme, &k, &p);
            frames(&mut scheme, 3);
            assert_eq!(scheme.executed_node_count(), 2 - floats as usize, "{contraction:?}");
            let report = scheme.fusion_report();
            let declined = matches!(
                &report.rejected[..],
                [r] if r.reason == FusionRejection::Contraction { stage: 1 } && r.labels == ["scale", "bias"]
            );
            assert_eq!(declined, !floats, "{contraction:?}: {:?}", report.rejected);

            scheme.set_arithmetic_policy(crate::ArithmeticPolicy::Relaxed);
            frames(&mut scheme, 3);
            assert_eq!(scheme.executed_node_count(), 1, "{contraction:?} relaxed");

            // An integer carried between stages rounds nowhere.
            let offset = offset::Kernel::prepare(&device).unwrap();
            let mut scheme = fusing(&ctx);
            offset
                .invoke(&p[0], &p[1], 64, 1)
                .over_1d(64)
                .record(&mut scheme, "a")
                .unwrap();
            offset
                .invoke(&p[1], &p[2], 64, 2)
                .over_1d(64)
                .record(&mut scheme, "b")
                .unwrap();
            frames(&mut scheme, 3);
            assert_eq!(
                scheme.executed_node_count(),
                2 - integers as usize,
                "{contraction:?} integers"
            );
        }
    }

    #[test]
    fn set_node_param_reaches_the_fused_dispatch() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        let (_, b) = record_chain(&mut scheme, &k, &p);
        frames(&mut scheme, 3);
        let records = scheme.replay_stats().records;

        scheme.set_node_param(b, 1, 5.0f32.to_bits()).unwrap();
        let NodeKind::Dispatch { user_slots, .. } = &executed(&scheme, 0).kind else {
            unreachable!()
        };
        // k0_count, k0_factor, k1_count, k1_bias
        assert_eq!(user_slots[3], 5.0f32.to_bits());
        frame(&mut scheme);
        assert_eq!(scheme.replay_stats().records, records + 1, "params-only re-record");
        assert_eq!(scheme.executed_node_count(), 1, "a param change keeps the plan");

        scheme.set_node_dispatch(b, 2, 1, 1).unwrap();
        assert_eq!(
            scheme.executed_node_count(),
            2,
            "a grid change on a constituent drops the plan"
        );
        let NodeKind::Dispatch { user_slots, .. } = &scheme.desc.ir.nodes[b.index()].kind else {
            unreachable!()
        };
        assert_eq!(user_slots[1], 5.0f32.to_bits(), "the recorded node kept the value");
    }

    #[test]
    fn the_fused_dispatch_specializes_and_a_constituent_param_demotes_it() {
        let _pins = pins(true);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        let (a, b) = record_chain(&mut scheme, &k, &p);
        frames(&mut scheme, 3);
        assert_eq!(scheme.executed_node_count(), 1);
        let universal = scheme.fusion.plan().unwrap().fused[0].kernel.pipeline().handle;

        frames(&mut scheme, SpecializationPolicy::DEFAULT_PROMOTE_AFTER + 1);
        assert!(
            scheme.node_is_specialized(a) && scheme.node_is_specialized(b),
            "one fused site"
        );
        let NodeKind::Dispatch { pipeline, .. } = &executed(&scheme, 0).kind else {
            unreachable!()
        };
        assert_ne!(*pipeline, universal);

        scheme.set_node_param(b, 1, 3.0f32.to_bits()).unwrap();
        assert!(!scheme.node_is_specialized(b), "demoted inside set_node_param");
        let NodeKind::Dispatch { pipeline, .. } = &executed(&scheme, 0).kind else {
            unreachable!()
        };
        assert_eq!(*pipeline, universal, "back to the universal fused pipeline");
        assert_eq!(scheme.executed_node_count(), 1);
    }

    /// Submit `scheme` back to back until nothing is pending; returns how many submits
    /// that took. The deadline only turns a hang into a failure.
    fn submit_until_settled(scheme: &mut Scheme) -> u32 {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut submits = 0;
        loop {
            frame(scheme);
            submits += 1;
            if !scheme.compiles_pending() {
                return submits;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "background compiles never settled"
            );
        }
    }

    /// A fresh fusing chain on `ctx`, submitted back to back until nothing is pending,
    /// then checked to be fused, specialized and replaying without re-recording.
    fn settle_chain(ctx: &crate::Context, k: &Kernels, p: &[crate::Buffer]) {
        let mut scheme = fusing(ctx);
        let (a, b) = record_chain(&mut scheme, k, p);
        let submits = submit_until_settled(&mut scheme);
        assert!(
            submits >= 4,
            "settle, plan, promote the plan, promote the fused variant"
        );
        assert_eq!(statuses(&scheme), vec![FusionRegionStatus::Promoted]);
        assert!(scheme.node_is_specialized(a) && scheme.node_is_specialized(b));
        let records = scheme.replay_stats().records;
        frames(&mut scheme, 3);
        assert!(!scheme.compiles_pending());
        assert_eq!(scheme.replay_stats().records, records, "settled submits only replay");
    }

    #[test]
    fn submitting_until_no_compiles_are_pending_reaches_the_steady_state() {
        let _pins = pins(true);
        let device = mock_runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        settle_chain(&ctx, &k, &p);
        settle_chain(&ctx, &k, &p);
        settle_chain(&device.create_context().unwrap(), &k, &p);
    }

    #[test]
    fn submits_run_the_recorded_dispatches_until_the_fused_compile_lands() {
        let _pins = pins(false);
        let device = mock_runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        record_chain(&mut scheme, &k, &p);
        let held = device.hold_compiles();
        frames(&mut scheme, 2);
        assert_eq!(statuses(&scheme), vec![FusionRegionStatus::Compiling]);
        for _ in 0..20 {
            frame(&mut scheme);
            assert_eq!(scheme.executed_node_count(), 2, "unfused while the compile is held");
            assert!(scheme.compiles_pending());
        }
        assert_eq!(scheme.replay_stats().records, 1);
        drop(held);
        submit_until_settled(&mut scheme);
        assert_eq!(statuses(&scheme), vec![FusionRegionStatus::Promoted]);
        assert_eq!(scheme.executed_node_count(), 1);
        assert_eq!(scheme.replay_stats().fusion_promotions, 1);
    }

    #[test]
    fn turning_fusion_off_runs_the_recorded_ir() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        record_chain(&mut scheme, &k, &p);
        frames(&mut scheme, 3);
        assert_eq!(scheme.executed_node_count(), 1);

        scheme.set_automatic_fusion(false);
        assert!(!scheme.automatic_fusion());
        let records = scheme.replay_stats().records;
        frame(&mut scheme);
        assert_eq!(scheme.executed_node_count(), 2);
        let stats = scheme.replay_stats();
        assert_eq!(stats.fusion_fallbacks, 1);
        assert_eq!(stats.records, records + 1);
        assert!(statuses(&scheme).is_empty());
    }

    #[test]
    fn a_group_records_with_its_parents_fusion_setting() {
        let device = runtime();
        let ctx = device.create_context().unwrap();
        for enabled in [true, false] {
            let mut scheme = Scheme::new(&ctx);
            scheme.set_automatic_fusion(enabled);
            let mut seen = None;
            scheme
                .group("g", |child| {
                    seen = Some(child.automatic_fusion());
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen, Some(enabled));
        }
    }

    #[test]
    fn including_a_fused_child_copies_what_it_recorded() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut child = fusing(&ctx);
        record_chain(&mut child, &k, &p);
        frames(&mut child, 3);
        assert_eq!(child.executed_node_count(), 1);

        let mut parent = fusing(&ctx);
        parent.include("child", &child).unwrap().finish();
        assert_eq!(parent.ir_node_count(), 2);
        assert_eq!(parent.executed_node_count(), 2);
        frames(&mut parent, 3);
        assert_eq!(
            parent.executed_node_count(),
            1,
            "the parent fuses its own copy: {:?}",
            parent.fusion_report()
        );
        let fused = executed(&parent, 0);
        assert_eq!(fused.label.as_str(), "child/scale+child/bias");
        assert_eq!(parent.desc.ir.groups[0].node_range, 0..2);
        assert_eq!(parent.fusion.plan().unwrap().ir.groups[0].node_range, 0..1);
    }

    /// Resource each binding of executed node `exec` names.
    fn bound(scheme: &Scheme, exec: usize) -> Vec<ResourceId> {
        executed(scheme, exec).bindings.iter().map(|b| b.resource).collect()
    }

    fn is_pool_buffer(resource: ResourceId) -> bool {
        matches!(resource, ResourceId::Buffer(_))
    }

    #[test]
    fn a_region_local_temporary_is_elided() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 2);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        let t = scheme.temporary_buffer::<f32>(64).unwrap();
        k.scale
            .invoke(&p[0], &t, 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "scale")
            .unwrap();
        k.bias
            .invoke(&t, &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "bias")
            .unwrap();

        frame(&mut scheme);
        assert_eq!(
            scheme.temporary_storage_count(),
            1,
            "unfused, the temporary needs storage"
        );
        let backing = bound(&scheme, 0)[1];
        assert!(is_pool_buffer(backing));
        assert_eq!(bound(&scheme, 1)[0], backing);
        let NodeKind::Dispatch { resource_slots, .. } = &executed(&scheme, 0).kind else {
            unreachable!()
        };
        assert!(!resource_slots.contains(&TEMPORARY_SLOT_PLACEHOLDER));

        frames(&mut scheme, 2);
        assert_eq!(scheme.executed_node_count(), 1);
        let region = &scheme.fusion_report().regions[0];
        assert_eq!((region.forwarded, region.elided), (1, 1));
        assert_eq!(
            bound(&scheme, 0),
            [p[0].whole().resource_id(), p[1].whole().resource_id()]
        );
        assert_eq!(
            scheme.temporary_storage_count(),
            0,
            "elided storage goes back to the pool"
        );
        assert!(!scheme
            .desc
            .resource_stamps()
            .contains_key(&ResourceKey::from_resource_id(backing).unwrap()));
        frames(&mut scheme, 2);
    }

    #[test]
    fn a_temporary_bound_outside_the_region_keeps_its_storage() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = fusing(&ctx);
        let t = scheme.temporary_buffer::<f32>(64).unwrap();
        k.scale
            .invoke(&p[0], &t, 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "scale")
            .unwrap();
        k.bias
            .invoke(&t, &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "bias")
            .unwrap();
        // Reads a neighbour's element, so it cannot join the region.
        k.shift
            .invoke(&t, &p[2], 64)
            .over_1d(64)
            .record(&mut scheme, "shift")
            .unwrap();

        frames(&mut scheme, 3);
        assert_eq!(scheme.executed_node_count(), 2);
        let region = &scheme.fusion_report().regions[0];
        assert_eq!((region.forwarded, region.elided), (1, 0));
        assert_eq!(scheme.temporary_storage_count(), 1);
        let fused = bound(&scheme, 0);
        assert_eq!(fused.len(), 3);
        assert!(is_pool_buffer(fused[1]));
        assert_eq!(
            bound(&scheme, 1)[0],
            fused[1],
            "shift reads what the fused dispatch stored"
        );
    }

    #[test]
    fn temporaries_with_disjoint_lifetimes_share_storage() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 2);
        let ctx = device.create_context().unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(false);
        let t: Vec<Temporary> = (0..3).map(|_| scheme.temporary_buffer::<f32>(64).unwrap()).collect();
        let wide = scheme.temporary_buffer::<f32>(128).unwrap();
        k.scale
            .invoke(&p[0], &t[0], 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "a")
            .unwrap();
        k.bias
            .invoke(&t[0], &t[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "b")
            .unwrap();
        k.scale
            .invoke(&t[1], &t[2], 64, 3.0)
            .over_1d(64)
            .record(&mut scheme, "c")
            .unwrap();
        k.bias
            .invoke(&t[2], &wide, 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "d")
            .unwrap();
        k.scale
            .invoke(&wide, &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "e")
            .unwrap();

        frame(&mut scheme);
        let (t0, t1, t2, w) = (
            bound(&scheme, 0)[1],
            bound(&scheme, 1)[1],
            bound(&scheme, 2)[1],
            bound(&scheme, 3)[1],
        );
        assert_eq!(t0, t2, "t0 is dead before t2 is born");
        assert_ne!(t0, t1);
        assert!(w != t0 && w != t1, "a different size never shares");
        assert_eq!(scheme.temporary_storage_count(), 3);
    }

    #[test]
    fn temporaries_of_parallel_work_do_not_share() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 4);
        let ctx = device.create_context().unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(false);
        let t = [
            scheme.temporary_buffer::<f32>(64).unwrap(),
            scheme.temporary_buffer::<f32>(64).unwrap(),
        ];
        k.scale
            .invoke(&p[0], &t[0], 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "a0")
            .unwrap();
        k.bias
            .invoke(&t[0], &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "b0")
            .unwrap();
        k.scale
            .invoke(&p[2], &t[1], 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "a1")
            .unwrap();
        k.bias
            .invoke(&t[1], &p[3], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "b1")
            .unwrap();

        frame(&mut scheme);
        assert_ne!(
            bound(&scheme, 0)[1],
            bound(&scheme, 2)[1],
            "sharing would serialize the chains"
        );
        assert_eq!(scheme.temporary_storage_count(), 2);
    }

    #[test]
    fn temporaries_stay_on_their_scheme() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 2);
        let ctx = device.create_context().unwrap();
        assert!(Scheme::new(&ctx).temporary_buffer::<f32>(0).is_err());

        let mut owner = Scheme::new(&ctx);
        let t = owner.temporary_buffer::<f32>(64).unwrap();
        let mut other = Scheme::new(&ctx);
        k.scale
            .invoke(&p[0], &t, 64, 2.0)
            .over_1d(64)
            .record(&mut other, "scale")
            .unwrap();
        assert!(matches!(other.submit(), Err(GoldyError::Validation(m)) if m.contains("another scheme")));

        k.scale
            .invoke(&p[0], &t, 64, 2.0)
            .over_1d(64)
            .record(&mut owner, "scale")
            .unwrap();
        k.bias
            .invoke(&t, &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut owner, "bias")
            .unwrap();
        let mut parent = Scheme::new(&ctx);
        assert!(matches!(parent.include("child", &owner), Err(GoldyError::Validation(m)) if m.contains("temporary")));
    }

    #[test]
    fn storage_follows_the_structure_and_returns_on_drop() {
        let _pins = pins(false);
        let device = runtime();
        let k = kernels(&device);
        let p = parcels(&device, 3);
        let ctx = device.create_context().unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(false);
        let t = [
            scheme.temporary_buffer::<f32>(64).unwrap(),
            scheme.temporary_buffer::<f32>(64).unwrap(),
        ];
        k.scale
            .invoke(&p[0], &t[0], 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "a")
            .unwrap();
        k.bias
            .invoke(&t[0], &p[1], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "b")
            .unwrap();
        frames(&mut scheme, 2);
        let first = bound(&scheme, 0)[1];
        assert_eq!(scheme.replay_stats().records, 1, "a clean resubmit does not re-lower");

        // A second chain in the same wave as the first needs a second buffer; the first keeps its own.
        k.scale
            .invoke(&p[0], &t[1], 64, 2.0)
            .over_1d(64)
            .record(&mut scheme, "c")
            .unwrap();
        k.bias
            .invoke(&t[1], &p[2], 64, 1.0)
            .over_1d(64)
            .record(&mut scheme, "d")
            .unwrap();
        frame(&mut scheme);
        assert_eq!(bound(&scheme, 0)[1], first, "lowering keeps a temporary on its buffer");
        assert_eq!(scheme.temporary_storage_count(), 2);
        assert_eq!(bound(&scheme, 2)[1], bound(&scheme, 3)[0]);

        let held = ctx.transient_outstanding_bytes().buffer;
        drop(scheme);
        assert_eq!(
            held - ctx.transient_outstanding_bytes().buffer,
            2 * 256,
            "drop returns storage to the pool"
        );
    }
}
