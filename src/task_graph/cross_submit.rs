//! Cross-submission hazard analysis for independent [`Scheme`] submits.
//!
//! Intra-submission barriers are computed by [`super::analysis`]; this module derives
//! scoped memory barriers and cross-context queue-waits from the runtime's ledger
//! (spec §5): the standing per-parcel ownership record on [`crate::parcel::ParcelStamp`].

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};

#[cfg(feature = "graphics")]
use crate::backend::RenderTargetHandle;
use crate::backend::{AccelerationStructureHandle, BufferHandle, ContextHandle, SubmitSync, TextureHandle};
use crate::parcel::{InteractionEdge, InteractionRole, ParcelStamp};
use crate::task_graph::ir::{
    BarrierSet, BarrierUsage, GraphIR, NodeAccess, NodeKind, ResourceBinding, SlotUsageSet, UsageKindFlags,
};
use crate::task_graph::ResourceId;
use crate::timeline::{Epoch, ResourceSync, WRITE_KINDS_COMPUTE_TRANSFER};

/// Aggregated access for one resource within a single submission.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NetAccess {
    pub reads: bool,
    pub writes: bool,
    /// Barrier-oriented usage kinds (may map render-pass SRV reads to compute).
    pub read_kinds: UsageKindFlags,
    /// Actual pipeline categories that performed reads (render vs compute).
    pub read_pipeline_kinds: UsageKindFlags,
    pub write_kinds: UsageKindFlags,
}

impl NetAccess {
    fn absorb(&mut self, access: NodeAccess, barrier_kind: UsageKindFlags, pipeline_kind: UsageKindFlags) {
        if access.reads() {
            self.reads = true;
            self.read_kinds |= barrier_kind;
            self.read_pipeline_kinds |= pipeline_kind;
        }
        if access.writes() {
            self.writes = true;
            self.write_kinds |= barrier_kind;
        }
    }

    fn union(&mut self, other: Self) {
        self.reads |= other.reads;
        self.writes |= other.writes;
        self.read_kinds |= other.read_kinds;
        self.read_pipeline_kinds |= other.read_pipeline_kinds;
        self.write_kinds |= other.write_kinds;
    }
}

/// Canonical resource key for per-unit ledger (whole buffer, buffer range, texture, or RT).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceKey {
    Buffer(BufferHandle),
    BufferRange {
        parent: BufferHandle,
        offset: u64,
        len: u64,
    },
    Texture(TextureHandle),
    /// Scheme-owned offscreen render target. Not shared across schemes; tracked so
    /// present-easement WAR (copy-to-present readers) can gate the next RT write.
    #[cfg(feature = "graphics")]
    RenderTarget(RenderTargetHandle),
    Accel(AccelerationStructureHandle),
}

impl ResourceKey {
    pub fn from_resource_id(id: ResourceId) -> Option<Self> {
        match id {
            ResourceId::Buffer(h) => Some(Self::Buffer(h)),
            ResourceId::BufferRange { parent, offset, len } => Some(Self::BufferRange { parent, offset, len }),
            ResourceId::Texture(h) => Some(Self::Texture(h)),
            #[cfg(feature = "graphics")]
            ResourceId::RenderTarget(h) => Some(Self::RenderTarget(h)),
            ResourceId::TransientBuffer(_) | ResourceId::TransientTexture(_) => None,
            // SwapchainOutput, PresentLease, and Deposit are owned by scheme/surface
            // infrastructure and not shared as ledger-tracked resources (upload parcels are
            // stamped directly after submit).
            #[cfg(feature = "graphics")]
            ResourceId::SwapchainOutput | ResourceId::PresentLease(_) => None,
            ResourceId::Deposit(_) => None,
            ResourceId::Accel(h) => Some(Self::Accel(h)),
        }
    }

    /// The buffer a buffer key or range addresses; other keys alias only themselves.
    fn buffer(self) -> Option<BufferHandle> {
        match self {
            Self::Buffer(h) | Self::BufferRange { parent: h, .. } => Some(h),
            _ => None,
        }
    }
}

/// FxHash-backed map keyed by [`ResourceKey`] (hot-path lookups use integer handles).
pub type ResourceKeyMap<V> = FxHashMap<ResourceKey, V>;

/// True when two ledger keys refer to overlapping GPU memory for hazard analysis.
pub(crate) fn resource_keys_alias(a: ResourceKey, b: ResourceKey) -> bool {
    use crate::task_graph::analysis::ranges_overlap;
    match (a, b) {
        (ResourceKey::Buffer(x), ResourceKey::Buffer(y)) => x == y,
        (ResourceKey::Buffer(h), ResourceKey::BufferRange { parent, .. })
        | (ResourceKey::BufferRange { parent, .. }, ResourceKey::Buffer(h)) => h == parent,
        (
            ResourceKey::BufferRange {
                parent: p1,
                offset: o1,
                len: l1,
            },
            ResourceKey::BufferRange {
                parent: p2,
                offset: o2,
                len: l2,
            },
        ) => p1 == p2 && ranges_overlap(o1, l1, o2, l2),
        (ResourceKey::Texture(x), ResourceKey::Texture(y)) => x == y,
        #[cfg(feature = "graphics")]
        (ResourceKey::RenderTarget(x), ResourceKey::RenderTarget(y)) => x == y,
        (ResourceKey::Accel(x), ResourceKey::Accel(y)) => x == y,
        _ => false,
    }
}

/// Find and merge all ledger entries that alias `key`.
///
/// Returns an owned, merged [`LedgerEntry`] so that a range read against several
/// independently-tracked producer ranges (e.g. both fields of a partitioned buffer)
/// contributes barriers/waits from every producer, not just the first one found.
fn find_ledger_entry(ledger: &LedgerSnapshot, key: ResourceKey) -> Option<LedgerEntry> {
    // Fast path: exact match — clone once and return.
    if let Some(entry) = ledger.get(&key) {
        return Some(entry.clone());
    }
    // Fallback: merge every aliasing entry so no producer is silently dropped.
    let mut merged: Option<LedgerEntry> = None;
    for (ledger_key, entry) in ledger {
        if !resource_keys_alias(*ledger_key, key) {
            continue;
        }
        match &mut merged {
            None => merged = Some(entry.clone()),
            Some(m) => {
                for (ctx, tv) in entry.sync.last_write.iter() {
                    let kinds = entry
                        .sync
                        .last_write_kinds
                        .get(ctx)
                        .unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER);
                    m.sync.record_write(ctx, tv, kinds);
                }
                for (ctx, tv) in entry.sync.last_reads.iter() {
                    m.sync.record_read(ctx, tv);
                }
                for (ctx, tv) in entry.sync.foreign_reads.iter() {
                    m.sync.record_foreign_read(ctx, tv);
                }
            }
        }
    }
    merged
}

/// Snapshot of one resource's epoch ledger at submit time.
#[derive(Debug, Clone, Default)]
pub struct LedgerEntry {
    pub sync: ResourceSync,
}

/// Per-resource ledger keyed by [`ResourceKey`], populated from parcel stamps.
pub type LedgerSnapshot = ResourceKeyMap<LedgerEntry>;

/// Result of cross-submission hazard analysis for one submit.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CrossSubmitSync {
    /// Same-context memory barriers prepended to the submission command stream.
    pub prologue: BarrierSet,
    /// Cross-context GPU queue-waits (one per producer context, max tv).
    pub waits: Vec<Epoch>,
    /// Cross-context WAR hazards retired on the CPU before GPU enqueue (see [`SubmitSync::cpu_waits`]).
    pub cpu_waits: Vec<Epoch>,
}

fn node_usage_kind(node: &super::ir::TaskNode) -> UsageKindFlags {
    match &node.kind {
        NodeKind::Dispatch { .. } | NodeKind::TraceRays { .. } | NodeKind::MatMul(_) => UsageKindFlags::COMPUTE,
        NodeKind::RenderPass { .. } => UsageKindFlags::RENDER,
        NodeKind::ClearBuffer { .. }
        | NodeKind::WriteBuffer { .. }
        | NodeKind::CopyBuffer { .. }
        | NodeKind::CopyBufferToTexture { .. }
        | NodeKind::WriteTexture { .. }
        | NodeKind::WriteTextureRegion { .. }
        | NodeKind::CopyTexture { .. }
        | NodeKind::CopyTextureRegion { .. }
        | NodeKind::CopyRenderTarget { .. } => UsageKindFlags::TRANSFER,
        NodeKind::BuildAccelerationStructure(_) => UsageKindFlags::TRANSFER,
        // The device-visible footprint of a CPU dispatch is its staging copies.
        NodeKind::CpuDispatch { .. } => UsageKindFlags::TRANSFER,
    }
}

fn barrier_usage_kind_for_binding(
    resource: ResourceId,
    access: NodeAccess,
    node: &super::ir::TaskNode,
) -> UsageKindFlags {
    let kind = node_usage_kind(node);
    let shader_read = !access.writes();
    let non_attachment = matches!(
        resource,
        ResourceId::Buffer(_)
            | ResourceId::BufferRange { .. }
            | ResourceId::TransientBuffer(_)
            | ResourceId::Texture(_)
            | ResourceId::TransientTexture(_)
            | ResourceId::Deposit(_)
            | ResourceId::Accel(_)
    );
    if kind.contains(UsageKindFlags::RENDER) && shader_read && non_attachment {
        UsageKindFlags::COMPUTE
    } else {
        kind
    }
}

/// Union each resource's access across all nodes in `ir`.
pub fn net_access_per_resource(ir: &GraphIR) -> ResourceKeyMap<NetAccess> {
    let mut net: ResourceKeyMap<NetAccess> = ResourceKeyMap::default();
    for node in &ir.nodes {
        absorb_node_net_access(&mut net, node);
    }
    net
}

/// Union each resource's access across the nodes in `waves` (one submit partition).
pub fn net_access_for_waves_into(out: &mut ResourceKeyMap<NetAccess>, ir: &GraphIR, waves: &[super::ir::Wave]) {
    out.clear();
    for wave in waves {
        for &node_idx in &wave.node_indices {
            absorb_node_net_access(out, &ir.nodes[node_idx]);
        }
    }
}

/// Union each resource's access across the nodes in `waves` (one submit partition).
pub fn net_access_for_waves(ir: &GraphIR, waves: &[super::ir::Wave]) -> ResourceKeyMap<NetAccess> {
    let mut net = ResourceKeyMap::default();
    net_access_for_waves_into(&mut net, ir, waves);
    net
}

fn absorb_node_net_access(net: &mut ResourceKeyMap<NetAccess>, node: &super::ir::TaskNode) {
    for binding in &node.bindings {
        let Some(key) = ResourceKey::from_resource_id(binding.resource) else {
            continue;
        };
        let barrier_kind = barrier_usage_kind_for_binding(binding.resource, binding.access, node);
        let pipeline_kind = node_usage_kind(node);
        net.entry(key)
            .or_default()
            .absorb(binding.access, barrier_kind, pipeline_kind);
    }
}

fn merge_barrier(barriers: &mut BarrierSet, key: ResourceKey, usage: BarrierUsage) {
    match key {
        ResourceKey::Buffer(h) | ResourceKey::BufferRange { parent: h, .. } => {
            if let Some((_, existing)) = barriers.buffers.iter_mut().find(|(bh, _)| *bh == h) {
                existing.src.merge(
                    if usage.src.access.writes() {
                        NodeAccess::Write
                    } else {
                        NodeAccess::Read
                    },
                    usage.src.kinds,
                );
                existing.dst.merge(
                    if usage.dst.access.writes() {
                        NodeAccess::Write
                    } else {
                        NodeAccess::Read
                    },
                    usage.dst.kinds,
                );
            } else {
                barriers.buffers.push((h, usage));
            }
        }
        ResourceKey::Texture(h) => {
            if let Some((_, existing)) = barriers.textures.iter_mut().find(|(th, _)| *th == h) {
                existing.src.merge(
                    if usage.src.access.writes() {
                        NodeAccess::Write
                    } else {
                        NodeAccess::Read
                    },
                    usage.src.kinds,
                );
                existing.dst.merge(
                    if usage.dst.access.writes() {
                        NodeAccess::Write
                    } else {
                        NodeAccess::Read
                    },
                    usage.dst.kinds,
                );
            } else {
                barriers.textures.push((h, usage));
            }
        }
        #[cfg(feature = "graphics")]
        ResourceKey::RenderTarget(_) => {
            // BarrierSet has no RT slot; scheme-owned RTs rely on queue ordering for
            // same-context last_reads and on foreign_reads waits for present easement.
        }
        ResourceKey::Accel(_) => {
            // AS builds/reads are ordered by the graph plus backend post-build UAV/RQ barriers.
        }
    }
}

/// Emit RAW / WAW / WAR sync for one net-access key against a ledger sync cell.
#[allow(clippy::too_many_arguments)]
fn apply_cross_submit_hazards_for_resource(
    key: ResourceKey,
    access: NetAccess,
    sync: &ResourceSync,
    submitting_ctx: ContextHandle,
    separate_graphics: bool,
    prologue: &mut BarrierSet,
    wait_map: &mut HashMap<ContextHandle, u64>,
    cpu_wait_map: &mut HashMap<ContextHandle, u64>,
) {
    // RAW: this reads -> hazard vs last_write
    if access.reads {
        for (ctx, tv) in sync.last_write.iter() {
            if ctx == submitting_ctx {
                if separate_graphics && access.read_pipeline_kinds.contains(UsageKindFlags::RENDER) {
                    // Render partitions on DX12 compute-style backends execute on the
                    // device graphics queue while prior compute writes land on the
                    // submitting context's compute queue. Ledger identity matches but
                    // the physical queues differ — emit cross-queue wait + barrier.
                    let prev_write_kinds = UsageKindFlags::from_bits_truncate(
                        sync.last_write_kinds.get(ctx).unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER),
                    );
                    let usage = BarrierUsage {
                        src: {
                            let mut s = SlotUsageSet::default();
                            s.merge(NodeAccess::Write, prev_write_kinds);
                            s
                        },
                        dst: {
                            let mut d = SlotUsageSet::default();
                            d.merge(NodeAccess::Read, access.read_kinds | access.read_pipeline_kinds);
                            d
                        },
                    };
                    merge_barrier(prologue, key, usage);
                    wait_map.entry(ctx).and_modify(|v| *v = (*v).max(tv)).or_insert(tv);
                } else {
                    let prev_write_kinds = UsageKindFlags::from_bits_truncate(
                        sync.last_write_kinds.get(ctx).unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER),
                    );
                    let usage = BarrierUsage {
                        src: {
                            let mut s = SlotUsageSet::default();
                            s.merge(NodeAccess::Write, prev_write_kinds);
                            s
                        },
                        dst: {
                            let mut d = SlotUsageSet::default();
                            d.merge(NodeAccess::Read, access.read_kinds | access.read_pipeline_kinds);
                            d
                        },
                    };
                    merge_barrier(prologue, key, usage);
                }
            } else {
                // Cross-context RAW: queue-wait for producer completion plus a scoped
                // prologue on the consumer queue. Real hardware needs the barrier for
                // UAV→shader-read visibility even after Wait.
                let prev_write_kinds = UsageKindFlags::from_bits_truncate(
                    sync.last_write_kinds.get(ctx).unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER),
                );
                let usage = BarrierUsage {
                    src: {
                        let mut s = SlotUsageSet::default();
                        s.merge(NodeAccess::Write, prev_write_kinds);
                        s
                    },
                    dst: {
                        let mut d = SlotUsageSet::default();
                        d.merge(NodeAccess::Read, access.read_kinds | access.read_pipeline_kinds);
                        d
                    },
                };
                merge_barrier(prologue, key, usage);
                wait_map.entry(ctx).and_modify(|v| *v = (*v).max(tv)).or_insert(tv);
            }
        }
    }

    // WAW + WAR: this writes -> hazard vs last_write and last_reads
    if access.writes {
        for (ctx, tv) in sync.last_write.iter() {
            if ctx == submitting_ctx {
                let prev_write_kinds = UsageKindFlags::from_bits_truncate(
                    sync.last_write_kinds.get(ctx).unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER),
                );
                let usage = BarrierUsage {
                    src: {
                        let mut s = SlotUsageSet::default();
                        s.merge(NodeAccess::Write, prev_write_kinds);
                        s
                    },
                    dst: {
                        let mut d = SlotUsageSet::default();
                        d.merge(NodeAccess::Write, access.write_kinds);
                        d
                    },
                };
                merge_barrier(prologue, key, usage);
            } else {
                wait_map.entry(ctx).and_modify(|v| *v = (*v).max(tv)).or_insert(tv);
            }
        }
        for (ctx, tv) in sync.last_reads.iter() {
            if ctx == submitting_ctx {
                // Same-context WAR: prior submits are strictly ordered on this queue.
                // A live Wait on this context's own fence can wedge the queue when the
                // waited value would be signaled by work still behind that Wait.
                let usage = BarrierUsage {
                    src: {
                        let mut s = SlotUsageSet::default();
                        s.merge(
                            NodeAccess::Read,
                            UsageKindFlags::COMPUTE | UsageKindFlags::RENDER | UsageKindFlags::TRANSFER,
                        );
                        s
                    },
                    dst: {
                        let mut d = SlotUsageSet::default();
                        d.merge(NodeAccess::Write, access.write_kinds);
                        d
                    },
                };
                merge_barrier(prologue, key, usage);
            } else {
                // Cross-context WAR: retire the prior read on the CPU, not via a GPU
                // queue Wait — pairing with a cross-context RAW live wait on the peer
                // context can wedge both per-context queues under pipelined submit.
                cpu_wait_map.entry(ctx).and_modify(|v| *v = (*v).max(tv)).or_insert(tv);
            }
        }
        for (ctx, tv) in sync.foreign_reads.iter() {
            // Same-context WAR against exercised-claim reads (e.g. present easement).
            // Prologue barriers are baked into retained CBs and stripped on resubmit;
            // a live queue wait survives `submit_sync_waits_only`.
            wait_map.entry(ctx).and_modify(|v| *v = (*v).max(tv)).or_insert(tv);
        }
    }
}

/// Derive cross-submission sync from this submission's net access and the resource ledger.
pub fn compute_cross_submit_sync_into(
    out: &mut SubmitSync,
    wait_map: &mut HashMap<ContextHandle, u64>,
    cpu_wait_map: &mut HashMap<ContextHandle, u64>,
    net: &ResourceKeyMap<NetAccess>,
    ledger: &LedgerSnapshot,
    submitting_ctx: ContextHandle,
    separate_graphics: bool,
) {
    out.prologue.buffers.clear();
    out.prologue.textures.clear();
    out.prologue.transient_ids.clear();
    wait_map.clear();
    cpu_wait_map.clear();

    for (key, access) in net {
        let Some(entry) = find_ledger_entry(ledger, *key) else {
            continue;
        };
        apply_cross_submit_hazards_for_resource(
            *key,
            *access,
            &entry.sync,
            submitting_ctx,
            separate_graphics,
            &mut out.prologue,
            wait_map,
            cpu_wait_map,
        );
    }

    out.waits.clear();
    out.waits
        .extend(wait_map.drain().map(|(context, value)| Epoch { context, value }));
    out.waits.sort_by_key(|e| (e.context, e.value));
    out.cpu_waits.clear();
    out.cpu_waits
        .extend(cpu_wait_map.drain().map(|(context, value)| Epoch { context, value }));
    out.cpu_waits.sort_by_key(|e| (e.context, e.value));
}

/// Registry positions grouped by the buffer their key addresses, built on first use.
#[derive(Default)]
pub(crate) struct BufferKeyIndex {
    built: bool,
    /// The last position on each buffer; `next` chains to the one before it.
    last: FxHashMap<BufferHandle, usize>,
    next: Vec<usize>,
}

impl BufferKeyIndex {
    fn clear(&mut self) {
        self.built = false;
        self.last.clear();
        self.next.clear();
    }

    /// Positions in `registry` of the keys on `buffer`.
    fn of(
        &mut self,
        buffer: BufferHandle,
        registry: &[(ResourceKey, Arc<ParcelStamp>)],
    ) -> impl Iterator<Item = usize> + '_ {
        if !self.built {
            self.built = true;
            for (i, (key, _)) in registry.iter().enumerate() {
                let before = key.buffer().and_then(|b| self.last.insert(b, i));
                self.next.push(before.unwrap_or(usize::MAX));
            }
        }
        let mut at = self.last.get(&buffer).copied().unwrap_or(usize::MAX);
        std::iter::from_fn(move || {
            let i = at;
            (i != usize::MAX).then(|| {
                at = self.next[i];
                i
            })
        })
    }
}

/// [`compute_cross_submit_sync_into`] over live stamps instead of a [`LedgerSnapshot`].
///
/// Each key's hazards are derived under that stamp's sync lock, so no ledger is cloned.
/// `index` is scratch mapping each registry key to its position; `by_buffer` is
/// scratch for the keys that only alias a registered one, such as a range of a
/// registered buffer, so each is matched against its own buffer's keys alone.
#[allow(clippy::too_many_arguments)]
fn compute_cross_submit_sync_from_stamps_into(
    out: &mut SubmitSync,
    wait_map: &mut HashMap<ContextHandle, u64>,
    cpu_wait_map: &mut HashMap<ContextHandle, u64>,
    index: &mut ResourceKeyMap<usize>,
    by_buffer: &mut BufferKeyIndex,
    net: &ResourceKeyMap<NetAccess>,
    registry: &[(ResourceKey, Arc<ParcelStamp>)],
    submitting_ctx: ContextHandle,
    separate_graphics: bool,
) {
    out.prologue.buffers.clear();
    out.prologue.textures.clear();
    out.prologue.transient_ids.clear();
    wait_map.clear();
    cpu_wait_map.clear();
    index.clear();
    by_buffer.clear();
    for (i, (key, _)) in registry.iter().enumerate() {
        index.entry(*key).or_insert(i);
    }

    for (key, access) in net {
        if let Some(&i) = index.get(key) {
            let sync = registry[i].1.sync.lock().unwrap();
            apply_cross_submit_hazards_for_resource(
                *key,
                *access,
                &sync,
                submitting_ctx,
                separate_graphics,
                &mut out.prologue,
                wait_map,
                cpu_wait_map,
            );
            continue;
        }
        let Some(buffer) = key.buffer() else {
            continue;
        };
        let aliasing: LedgerSnapshot = by_buffer
            .of(buffer, registry)
            .map(|i| &registry[i])
            .filter(|(k, _)| resource_keys_alias(*k, *key))
            .map(|(k, stamp)| {
                (
                    *k,
                    LedgerEntry {
                        sync: stamp.sync.lock().unwrap().clone(),
                    },
                )
            })
            .collect();
        let Some(entry) = find_ledger_entry(&aliasing, *key) else {
            continue;
        };
        apply_cross_submit_hazards_for_resource(
            *key,
            *access,
            &entry.sync,
            submitting_ctx,
            separate_graphics,
            &mut out.prologue,
            wait_map,
            cpu_wait_map,
        );
    }

    out.waits.clear();
    out.waits
        .extend(wait_map.drain().map(|(context, value)| Epoch { context, value }));
    out.waits.sort_by_key(|e| (e.context, e.value));
    out.cpu_waits.clear();
    out.cpu_waits
        .extend(cpu_wait_map.drain().map(|(context, value)| Epoch { context, value }));
    out.cpu_waits.sort_by_key(|e| (e.context, e.value));
}

/// Derive cross-submission sync from this submission's net access and the resource ledger.
#[allow(
    dead_code,
    reason = "allocating convenience wrapper; hot path uses CrossSubmitScratch"
)]
pub fn compute_cross_submit_sync(
    net: &ResourceKeyMap<NetAccess>,
    ledger: &LedgerSnapshot,
    submitting_ctx: crate::backend::ContextHandle,
) -> CrossSubmitSync {
    let mut sync = SubmitSync::default();
    let mut wait_map = HashMap::new();
    let mut cpu_wait_map = HashMap::new();
    compute_cross_submit_sync_into(
        &mut sync,
        &mut wait_map,
        &mut cpu_wait_map,
        net,
        ledger,
        submitting_ctx,
        false,
    );
    CrossSubmitSync {
        prologue: sync.prologue,
        waits: sync.waits,
        cpu_waits: sync.cpu_waits,
    }
}

/// Build a ledger snapshot from registered stamp bindings.
pub fn build_ledger_snapshot_into(out: &mut LedgerSnapshot, stamps: &[(ResourceKey, Arc<ParcelStamp>)]) {
    out.clear();
    for (key, stamp) in stamps {
        out.entry(*key).or_insert_with(|| LedgerEntry {
            sync: stamp.sync.lock().unwrap().clone(),
        });
    }
}

/// Build a ledger snapshot from registered stamp bindings.
#[allow(
    dead_code,
    reason = "allocating convenience wrapper; hot path uses CrossSubmitScratch"
)]
pub fn build_ledger_snapshot(stamps: &[(ResourceKey, Arc<ParcelStamp>)]) -> LedgerSnapshot {
    let mut ledger = LedgerSnapshot::default();
    build_ledger_snapshot_into(&mut ledger, stamps);
    ledger
}

/// Collect unique resource keys from IR that have registered stamps.
pub fn resource_stamps_from_ir_into(
    out: &mut Vec<(ResourceKey, Arc<ParcelStamp>)>,
    seen: &mut FxHashSet<ResourceKey>,
    ir: &GraphIR,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
) {
    out.clear();
    seen.clear();
    for node in &ir.nodes {
        for ResourceBinding { resource, .. } in &node.bindings {
            let Some(key) = ResourceKey::from_resource_id(*resource) else {
                continue;
            };
            if !seen.insert(key) {
                continue;
            }
            if let Some(stamp) = resource_stamps.get(&key) {
                out.push((key, Arc::clone(stamp)));
            }
        }
    }
}

/// Collect unique resource keys from IR that have registered stamps.
#[allow(
    dead_code,
    reason = "allocating convenience wrapper; hot path uses CrossSubmitScratch"
)]
pub fn resource_stamps_from_ir(
    ir: &GraphIR,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
) -> Vec<(ResourceKey, Arc<ParcelStamp>)> {
    let mut seen = FxHashSet::default();
    let mut out = Vec::new();
    resource_stamps_from_ir_into(&mut out, &mut seen, ir, resource_stamps);
    out
}

/// Reusable scratch for [`CrossSubmitScratch::plan`] — cleared and refilled per partition.
///
/// Retains container capacity across frames so steady-state cross-submit planning avoids
/// repeated HashMap/Vec/HashSet allocations.
pub(crate) struct CrossSubmitScratch {
    net: ResourceKeyMap<NetAccess>,
    registry: Vec<(ResourceKey, Arc<ParcelStamp>)>,
    seen: FxHashSet<ResourceKey>,
    registry_index: ResourceKeyMap<usize>,
    registry_by_buffer: BufferKeyIndex,
    wait_map: HashMap<ContextHandle, u64>,
    cpu_wait_map: HashMap<ContextHandle, u64>,
    submit_sync: SubmitSync,
}

impl Default for CrossSubmitScratch {
    fn default() -> Self {
        Self {
            net: {
                let mut m = ResourceKeyMap::default();
                m.reserve(32);
                m
            },
            registry: Vec::with_capacity(32),
            seen: {
                let mut s = FxHashSet::default();
                s.reserve(32);
                s
            },
            registry_index: {
                let mut m = ResourceKeyMap::default();
                m.reserve(32);
                m
            },
            registry_by_buffer: BufferKeyIndex::default(),
            wait_map: HashMap::with_capacity(4),
            cpu_wait_map: HashMap::with_capacity(4),
            submit_sync: SubmitSync::default(),
        }
    }
}

impl CrossSubmitScratch {
    pub fn new() -> Self {
        Self::default()
    }

    fn clear(&mut self) {
        self.net.clear();
        self.registry.clear();
        self.seen.clear();
        self.registry_index.clear();
        self.registry_by_buffer.clear();
        self.wait_map.clear();
        self.cpu_wait_map.clear();
        self.submit_sync.prologue.buffers.clear();
        self.submit_sync.prologue.textures.clear();
        self.submit_sync.prologue.transient_ids.clear();
        self.submit_sync.waits.clear();
        self.submit_sync.cpu_waits.clear();
    }

    /// Plan cross-submit sync for one partition, reusing internal buffers.
    pub fn plan(
        &mut self,
        ir: &GraphIR,
        resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
        submitting_ctx: ContextHandle,
        waves: &[super::ir::Wave],
        separate_graphics: bool,
    ) -> &SubmitSync {
        self.clear();
        {
            let _tz = crate::tracy_zone!("goldy.cross_sync.net_access");
            net_access_for_waves_into(&mut self.net, ir, waves);
        }
        {
            let _tz = crate::tracy_zone!("goldy.cross_sync.stamp_registry");
            resource_stamps_from_ir_into(&mut self.registry, &mut self.seen, ir, resource_stamps);
        }
        {
            let _tz = crate::tracy_zone!("goldy.cross_sync.compute_sync");
            compute_cross_submit_sync_from_stamps_into(
                &mut self.submit_sync,
                &mut self.wait_map,
                &mut self.cpu_wait_map,
                &mut self.registry_index,
                &mut self.registry_by_buffer,
                &self.net,
                &self.registry,
                submitting_ctx,
                separate_graphics,
            );
        }
        &self.submit_sync
    }

    /// Plan dynamic ledger waits from topology-derived access and stamp inputs.
    ///
    /// Clean retained submits cache these inputs so the hot path only reads
    /// current epochs and derives waits; it does not rescan GraphIR.
    #[allow(dead_code)]
    pub fn plan_precomputed(
        &mut self,
        net: &ResourceKeyMap<NetAccess>,
        registry: &[(ResourceKey, Arc<ParcelStamp>)],
        submitting_ctx: ContextHandle,
        separate_graphics: bool,
    ) -> &SubmitSync {
        self.clear();
        {
            let _tz = crate::tracy_zone!("goldy.cross_sync.compute_sync");
            compute_cross_submit_sync_from_stamps_into(
                &mut self.submit_sync,
                &mut self.wait_map,
                &mut self.cpu_wait_map,
                &mut self.registry_index,
                &mut self.registry_by_buffer,
                net,
                registry,
                submitting_ctx,
                separate_graphics,
            );
        }
        &self.submit_sync
    }

    /// Plan cross-submit sync from pre-folded per-stamp entries.
    ///
    /// Many sub-range views on one slab or packed buffer share a single
    /// [`ParcelStamp`] and barrier handle. Folding them once when building the
    /// static partition plan avoids rebuilding `registry_index` and re-locking
    /// the same stamp hundreds of times per partition.
    pub(crate) fn plan_folded(
        &mut self,
        folded: &FoldedPartitionStamps,
        submitting_ctx: ContextHandle,
        separate_graphics: bool,
    ) -> &SubmitSync {
        self.wait_map.clear();
        self.cpu_wait_map.clear();
        self.submit_sync.prologue.buffers.clear();
        self.submit_sync.prologue.textures.clear();
        self.submit_sync.prologue.transient_ids.clear();
        self.submit_sync.waits.clear();
        self.submit_sync.cpu_waits.clear();
        {
            let _tz = crate::tracy_zone!("goldy.cross_sync.compute_sync_folded");
            for entry in &folded.hazards {
                let sync = entry.stamp.sync.lock().unwrap();
                apply_cross_submit_hazards_for_resource(
                    entry.carrier_key,
                    entry.access,
                    &sync,
                    submitting_ctx,
                    separate_graphics,
                    &mut self.submit_sync.prologue,
                    &mut self.wait_map,
                    &mut self.cpu_wait_map,
                );
            }
            for entry in &folded.aliased_hazards {
                let mut merged = ResourceSync::default();
                for (idx, stamp) in entry.stamps.iter().enumerate() {
                    let sync = stamp.sync.lock().unwrap();
                    if idx == 0 {
                        merged = sync.clone();
                    } else {
                        for (ctx, tv) in sync.last_write.iter() {
                            let kinds = sync.last_write_kinds.get(ctx).unwrap_or(WRITE_KINDS_COMPUTE_TRANSFER);
                            merged.record_write(ctx, tv, kinds);
                        }
                        for (ctx, tv) in sync.last_reads.iter() {
                            merged.record_read(ctx, tv);
                        }
                        for (ctx, tv) in sync.foreign_reads.iter() {
                            merged.record_foreign_read(ctx, tv);
                        }
                    }
                }
                apply_cross_submit_hazards_for_resource(
                    entry.carrier_key,
                    entry.access,
                    &merged,
                    submitting_ctx,
                    separate_graphics,
                    &mut self.submit_sync.prologue,
                    &mut self.wait_map,
                    &mut self.cpu_wait_map,
                );
            }
            self.submit_sync
                .waits
                .extend(self.wait_map.drain().map(|(context, value)| Epoch { context, value }));
            self.submit_sync.waits.sort_by_key(|e| (e.context, e.value));
            self.submit_sync.cpu_waits.extend(
                self.cpu_wait_map
                    .drain()
                    .map(|(context, value)| Epoch { context, value }),
            );
            self.submit_sync.cpu_waits.sort_by_key(|e| (e.context, e.value));
        }
        &self.submit_sync
    }
}

fn carrier_key_for_barrier(key: ResourceKey) -> ResourceKey {
    match key {
        ResourceKey::Buffer(h) | ResourceKey::BufferRange { parent: h, .. } => ResourceKey::Buffer(h),
        other => other,
    }
}

pub(crate) struct FoldedHazardEntry {
    carrier_key: ResourceKey,
    access: NetAccess,
    stamp: Arc<ParcelStamp>,
}

pub(crate) struct FoldedAliasedHazardEntry {
    carrier_key: ResourceKey,
    access: NetAccess,
    stamps: Vec<Arc<ParcelStamp>>,
}

pub(crate) struct FoldedStampUpdate {
    stamp: Arc<ParcelStamp>,
    writes: bool,
    write_kind_bits: u8,
    reads: bool,
}

/// Pre-folded per-partition stamp table deduplicating sub-range keys that share
/// a single [`ParcelStamp`] and barrier handle.
#[derive(Default)]
pub(crate) struct FoldedPartitionStamps {
    hazards: Vec<FoldedHazardEntry>,
    aliased_hazards: Vec<FoldedAliasedHazardEntry>,
    updates: Vec<FoldedStampUpdate>,
}

impl FoldedPartitionStamps {
    pub(crate) fn build(
        net: &ResourceKeyMap<NetAccess>,
        registry: &[(ResourceKey, Arc<ParcelStamp>)],
        resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
    ) -> Self {
        let mut reg_index: ResourceKeyMap<usize> = ResourceKeyMap::default();
        for (i, (key, _)) in registry.iter().enumerate() {
            reg_index.entry(*key).or_insert(i);
        }
        let mut by_buffer = BufferKeyIndex::default();
        let mut hazards: Vec<FoldedHazardEntry> = Vec::new();
        let mut hazard_slots: FxHashMap<(ResourceKey, usize), usize> = FxHashMap::default();
        let mut aliased_hazards: Vec<FoldedAliasedHazardEntry> = Vec::new();

        let mut fold_single = |carrier_key: ResourceKey, access: NetAccess, stamp: &Arc<ParcelStamp>| {
            let stamp_id = Arc::as_ptr(stamp) as usize;
            if let Some(&slot) = hazard_slots.get(&(carrier_key, stamp_id)) {
                hazards[slot].access.union(access);
            } else {
                let slot = hazards.len();
                hazards.push(FoldedHazardEntry {
                    carrier_key,
                    access,
                    stamp: Arc::clone(stamp),
                });
                hazard_slots.insert((carrier_key, stamp_id), slot);
            }
        };

        for (key, access) in net {
            let carrier = carrier_key_for_barrier(*key);
            if let Some(&i) = reg_index.get(key) {
                fold_single(carrier, *access, &registry[i].1);
                continue;
            }
            let Some(buffer) = key.buffer() else {
                continue;
            };
            let mut matched_stamps: Vec<Arc<ParcelStamp>> = Vec::new();
            let mut seen_ids: FxHashSet<usize> = FxHashSet::default();
            for i in by_buffer.of(buffer, registry) {
                let (reg_key, reg_stamp) = &registry[i];
                if resource_keys_alias(*reg_key, *key) && seen_ids.insert(Arc::as_ptr(reg_stamp) as usize) {
                    matched_stamps.push(Arc::clone(reg_stamp));
                }
            }
            match matched_stamps.len() {
                0 => {}
                1 => fold_single(carrier, *access, &matched_stamps[0]),
                _ => aliased_hazards.push(FoldedAliasedHazardEntry {
                    carrier_key: carrier,
                    access: *access,
                    stamps: matched_stamps,
                }),
            }
        }

        let mut updates: Vec<FoldedStampUpdate> = Vec::new();
        let mut update_slots: FxHashMap<usize, usize> = FxHashMap::default();
        for (key, access) in net {
            let Some(stamp) = resource_stamps.get(key) else {
                continue;
            };
            let stamp_id = Arc::as_ptr(stamp) as usize;
            let write_bits = if access.writes { access.write_kinds.bits() } else { 0 };
            if let Some(&slot) = update_slots.get(&stamp_id) {
                updates[slot].writes |= access.writes;
                updates[slot].write_kind_bits |= write_bits;
                updates[slot].reads |= access.reads;
            } else {
                let slot = updates.len();
                updates.push(FoldedStampUpdate {
                    stamp: Arc::clone(stamp),
                    writes: access.writes,
                    write_kind_bits: write_bits,
                    reads: access.reads,
                });
                update_slots.insert(stamp_id, slot);
            }
        }

        Self {
            hazards,
            aliased_hazards,
            updates,
        }
    }
}

/// Record post-submit epochs using pre-folded per-stamp entries.
pub(crate) fn apply_folded_stamp_updates(folded: &FoldedPartitionStamps, ctx: crate::backend::ContextHandle, tv: u64) {
    for u in &folded.updates {
        let mut sync = u.stamp.sync.lock().unwrap();
        if u.writes {
            sync.record_write(ctx, tv, u.write_kind_bits);
        }
        if u.reads {
            sync.record_read(ctx, tv);
        }
    }
}

/// After a successful submit, record this submission's access on each touched stamp.
pub fn apply_resource_sync_updates(
    net: &ResourceKeyMap<NetAccess>,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
    ctx: crate::backend::ContextHandle,
    tv: u64,
) {
    for (key, access) in net {
        let Some(stamp) = resource_stamps.get(key) else {
            continue;
        };
        let mut sync = stamp.sync.lock().unwrap();
        if access.writes {
            sync.record_write(ctx, tv, access.write_kinds.bits());
        }
        if access.reads {
            sync.record_read(ctx, tv);
        }
    }
}

/// Legacy post-submit stamp: mark merged epoch for every registered stamp target.
pub fn apply_stamp_targets_legacy(targets: &[Arc<ParcelStamp>], ctx: crate::backend::ContextHandle, tv: u64) {
    for stamp in targets {
        let mut sync = stamp.sync.lock().unwrap();
        sync.record_any(ctx, tv);
    }
}

/// Prepend a cross-submission prologue barrier to a command slice.
pub fn prepend_prologue(
    commands: &[crate::backend::GpuCommand],
    prologue: &BarrierSet,
) -> Vec<crate::backend::GpuCommand> {
    if prologue.is_empty() {
        return commands.to_vec();
    }
    let mut out = Vec::with_capacity(1 + commands.len());
    out.push(crate::backend::GpuCommand::ResourceBarrier {
        buffers: prologue.buffers.clone(),
        textures: prologue.textures.clone(),
    });
    out.extend_from_slice(commands);
    out
}

fn edge_matches(edge: &InteractionEdge, role: InteractionRole, kind_bits: u8, ctx: ContextHandle) -> bool {
    edge.role == role && edge.kind_bits == kind_bits && edge.ctx == ctx
}

fn prune_dead_edges(edges: &mut Vec<InteractionEdge>) {
    edges.retain(|edge| edge.dirty_flag.upgrade().is_some());
}

fn dirty_foreign_schemes(edges: &mut [InteractionEdge], scheme_id: u64) {
    for edge in edges.iter_mut() {
        if edge.scheme_id == scheme_id {
            continue;
        }
        if let Some(flag) = edge.dirty_flag.upgrade() {
            flag.store(true, Ordering::Release);
        }
    }
}

type SelfTopologyEdge = (InteractionRole, u8, ContextHandle);

/// Identity of a parcel's shared interaction set. Tensor views bind their parcel's stamp
/// under several resource keys (the whole buffer and byte ranges of it), and every key of
/// that family shares one set.
fn interaction_set_id(stamp: &ParcelStamp) -> usize {
    Arc::as_ptr(&stamp.interaction_set) as usize
}

/// This scheme's interaction with each shared set, folded over every key that reaches it:
/// it writes the set if any key writes, with the union of the writing keys' kinds;
/// otherwise it reads with the union of read kinds. A set holds one edge per scheme, so
/// per-key edges of one scheme would overwrite each other on every record and dirty peers.
fn net_by_interaction_set(
    net: &ResourceKeyMap<NetAccess>,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
) -> Vec<(Arc<ParcelStamp>, InteractionRole, u8)> {
    let mut index: FxHashMap<usize, usize> = FxHashMap::default();
    let mut out: Vec<(Arc<ParcelStamp>, bool, u8, u8)> = Vec::new();
    for (key, access) in net {
        let Some(stamp) = resource_stamps.get(key) else {
            continue;
        };
        let slot = *index.entry(interaction_set_id(stamp)).or_insert_with(|| {
            out.push((Arc::clone(stamp), false, 0, 0));
            out.len() - 1
        });
        let entry = &mut out[slot];
        if access.writes {
            entry.1 = true;
            entry.2 |= access.write_kinds.bits();
        } else {
            entry.3 |= access.read_kinds.bits();
        }
    }
    out.into_iter()
        .map(|(stamp, writes, write_bits, read_bits)| {
            if writes {
                (stamp, InteractionRole::Writes, write_bits)
            } else {
                (stamp, InteractionRole::Reads, read_bits)
            }
        })
        .collect()
}

/// Remove this scheme's edges from every parcel in `prev_parcels` without notifying peers.
/// Returns the removed edge per interaction set.
pub(crate) fn clear_scheme_topology_registration(
    scheme_id: u64,
    prev_parcels: &[(ResourceKey, Arc<ParcelStamp>)],
) -> FxHashMap<usize, SelfTopologyEdge> {
    let mut removed = FxHashMap::default();
    for (_, stamp) in prev_parcels {
        let mut edges = stamp.interaction_set.lock().unwrap();
        if let Some(idx) = edges.iter().position(|edge| edge.scheme_id == scheme_id) {
            let edge = edges.remove(idx);
            removed
                .entry(interaction_set_id(stamp))
                .or_insert((edge.role, edge.kind_bits, edge.ctx));
        }
        prune_dead_edges(&mut edges);
    }
    removed
}

fn topology_parcels_from_net(
    net: &ResourceKeyMap<NetAccess>,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
) -> Vec<(ResourceKey, Arc<ParcelStamp>)> {
    net.keys()
        .filter_map(|key| resource_stamps.get(key).map(|stamp| (*key, Arc::clone(stamp))))
        .collect()
}

/// Insert/update this scheme's edges for the current submission and dirty foreign schemes
/// when a parcel's interaction set actually changes.
pub(crate) fn update_scheme_topology(
    net: &ResourceKeyMap<NetAccess>,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
    scheme_id: u64,
    ctx: ContextHandle,
    dirty_flag: &Arc<AtomicBool>,
    previous_self_edges: &FxHashMap<usize, SelfTopologyEdge>,
) {
    let weak_dirty = Arc::downgrade(dirty_flag);

    for (stamp, role, kind_bits) in net_by_interaction_set(net, resource_stamps) {
        let new_edge = (role, kind_bits, ctx);
        let mut edges = stamp.interaction_set.lock().unwrap();
        prune_dead_edges(&mut edges);

        let existing = edges.iter().position(|edge| edge.scheme_id == scheme_id);
        let topology_changed = match existing {
            Some(idx) => !edge_matches(&edges[idx], role, kind_bits, ctx),
            None => previous_self_edges.get(&interaction_set_id(&stamp)) != Some(&new_edge),
        };

        if topology_changed {
            dirty_foreign_schemes(&mut edges, scheme_id);
            let edge = InteractionEdge {
                scheme_id,
                role,
                kind_bits,
                ctx,
                dirty_flag: Arc::downgrade(dirty_flag),
            };
            match existing {
                Some(idx) => edges[idx] = edge,
                None => edges.push(edge),
            }
        } else if let Some(idx) = existing {
            edges[idx].dirty_flag = weak_dirty.clone();
        } else {
            edges.push(InteractionEdge {
                scheme_id,
                role,
                kind_bits,
                ctx,
                dirty_flag: weak_dirty.clone(),
            });
        }
    }
}

/// Clear prior cross-scheme registration, register the current footprint, return the new set.
pub(crate) fn reregister_scheme_topology(
    net: &ResourceKeyMap<NetAccess>,
    resource_stamps: &ResourceKeyMap<Arc<ParcelStamp>>,
    prev_parcels: &[(ResourceKey, Arc<ParcelStamp>)],
    scheme_id: u64,
    ctx: ContextHandle,
    dirty_flag: &Arc<AtomicBool>,
) -> Vec<(ResourceKey, Arc<ParcelStamp>)> {
    let previous_self_edges = clear_scheme_topology_registration(scheme_id, prev_parcels);
    update_scheme_topology(net, resource_stamps, scheme_id, ctx, dirty_flag, &previous_self_edges);
    topology_parcels_from_net(net, resource_stamps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::ContextHandle;
    use crate::task_graph::ir::{GraphIR, NodeAccess, NodeKind, ResourceBinding, TaskNode};
    use crate::task_graph::ResourceId;
    use crate::timeline::{ResourceSync, WRITE_KINDS_COMPUTE_TRANSFER};
    use std::sync::Weak;

    fn buf_key(h: u64) -> ResourceKey {
        ResourceKey::Buffer(h)
    }

    fn empty_stamp() -> Arc<ParcelStamp> {
        Arc::new(ParcelStamp::new(Weak::new()))
    }

    fn ledger_with_write(ctx: ContextHandle, key: ResourceKey, tv: u64) -> LedgerSnapshot {
        let mut sync = ResourceSync::default();
        sync.record_write(ctx, tv, WRITE_KINDS_COMPUTE_TRANSFER);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync });
        ledger
    }

    fn ledger_with_write_kinds(ctx: ContextHandle, key: ResourceKey, tv: u64, kinds: UsageKindFlags) -> LedgerSnapshot {
        let mut sync = ResourceSync::default();
        sync.record_write(ctx, tv, kinds.bits());
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync });
        ledger
    }

    fn ledger_with_read(ctx: ContextHandle, key: ResourceKey, tv: u64) -> LedgerSnapshot {
        let mut sync = ResourceSync::default();
        sync.record_read(ctx, tv);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync });
        ledger
    }

    fn single_binding_ir(resource: ResourceId, access: NodeAccess) -> GraphIR {
        GraphIR {
            nodes: vec![TaskNode {
                group: None,
                label: "n".into(),
                bindings: vec![ResourceBinding { resource, access }],
                kind: NodeKind::Dispatch {
                    pipeline: 1,
                    resource_slots: vec![],
                    user_slots: vec![],
                    launch_words: Vec::new(),
                    dispatch: super::super::ir::DispatchDim::Direct { x: 1, y: 1, z: 1 },
                },
            }],
            ..Default::default()
        }
    }

    #[test]
    fn war_same_context_write_after_read_uses_prologue_not_live_wait() {
        let ctx = 1;
        let key = ResourceKey::Texture(4);
        let mut sync = ResourceSync::default();
        sync.record_write(ctx, 44, WRITE_KINDS_COMPUTE_TRANSFER);
        sync.record_read(ctx, 45);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync });

        let mut ir = GraphIR::default();
        ir.nodes.push(TaskNode {
            group: None,
            label: "write_tex".into(),
            bindings: vec![ResourceBinding {
                resource: ResourceId::Texture(4),
                access: NodeAccess::Write,
            }],
            kind: NodeKind::Dispatch {
                pipeline: 1,
                resource_slots: vec![],
                user_slots: vec![],
                launch_words: Vec::new(),
                dispatch: super::super::ir::DispatchDim::Direct { x: 1, y: 1, z: 1 },
            },
        });
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert!(
            sync.waits.is_empty(),
            "same-context WAR must not live-wait on own queue"
        );
        assert!(
            !sync.prologue.textures.is_empty(),
            "loop-carried WAW and same-context WAR need baked prologue barriers"
        );
    }

    #[test]
    fn war_foreign_read_same_context_emits_wait() {
        let ctx = 1;
        let key = ResourceKey::Texture(4);
        let mut sync = ResourceSync::default();
        sync.record_write(ctx, 44, WRITE_KINDS_COMPUTE_TRANSFER);
        sync.record_foreign_read(ctx, 45);
        assert!(sync.last_reads.is_empty());
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync });

        let mut ir = GraphIR::default();
        ir.nodes.push(TaskNode {
            group: None,
            label: "write_tex".into(),
            bindings: vec![ResourceBinding {
                resource: ResourceId::Texture(4),
                access: NodeAccess::Write,
            }],
            kind: NodeKind::Dispatch {
                pipeline: 1,
                resource_slots: vec![],
                user_slots: vec![],
                launch_words: Vec::new(),
                dispatch: super::super::ir::DispatchDim::Direct { x: 1, y: 1, z: 1 },
            },
        });
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert_eq!(sync.waits.len(), 1, "foreign same-context WAR must emit a live wait");
        assert_eq!(sync.waits[0].value, 45);
    }

    #[test]
    fn aliased_ledger_merge_preserves_foreign_read_provenance() {
        let ctx = 1;
        let parent: BufferHandle = 10;
        let mut sync_a = ResourceSync::default();
        sync_a.record_foreign_read(ctx, 7);
        let mut sync_b = ResourceSync::default();
        sync_b.record_read(ctx, 9);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 0,
                len: 32,
            },
            LedgerEntry { sync: sync_a },
        );
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 32,
                len: 32,
            },
            LedgerEntry { sync: sync_b },
        );

        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 0,
                len: 64,
            },
            NodeAccess::Write,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert_eq!(sync.waits.len(), 1);
        assert_eq!(
            sync.waits[0].value, 7,
            "foreign same-context WAR still uses a live wait; scheduled reads use prologue"
        );
        assert_eq!(sync.prologue.buffers.len(), 1);
    }

    #[test]
    fn raw_same_context_emits_buffer_barrier_no_waits() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_write(ctx, key, 5);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(sync.waits.is_empty());
        assert_eq!(sync.prologue.buffers.len(), 1);
        assert_eq!(sync.prologue.buffers[0].0, 10);
    }

    /// Regression: the producer-side barrier must reflect the *actual* recorded
    /// write kind, not a hardcoded `COMPUTE | TRANSFER`. A buffer last written by
    /// a transfer (copy) only must NOT produce a COMPUTE barrier source — that is
    /// what made non-storage buffers get illegal UAV access bits on DX12.
    #[test]
    fn raw_barrier_src_uses_recorded_write_kinds_transfer_only() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_write_kinds(ctx, key, 5, UsageKindFlags::TRANSFER);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert_eq!(sync.prologue.buffers.len(), 1);
        let src_kinds = sync.prologue.buffers[0].1.src.kinds;
        assert!(src_kinds.contains(UsageKindFlags::TRANSFER));
        assert!(
            !src_kinds.contains(UsageKindFlags::COMPUTE),
            "transfer-only producer must not synthesize a COMPUTE barrier source"
        );
    }

    /// Same invariant for the WAW edge.
    #[test]
    fn waw_barrier_src_uses_recorded_write_kinds_compute_only() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_write_kinds(ctx, key, 2, UsageKindFlags::COMPUTE);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert_eq!(sync.prologue.buffers.len(), 1);
        let src_kinds = sync.prologue.buffers[0].1.src.kinds;
        assert!(src_kinds.contains(UsageKindFlags::COMPUTE));
        assert!(!src_kinds.contains(UsageKindFlags::TRANSFER));
    }

    /// `apply_resource_sync_updates` must persist the write kinds it observed so a
    /// later submission's barrier analysis can recover them.
    #[test]
    fn apply_updates_round_trips_write_kinds() {
        use std::sync::Arc;

        let ctx = 1;
        let key = buf_key(10);
        let stamp = empty_stamp();
        let mut stamps: ResourceKeyMap<Arc<ParcelStamp>> = ResourceKeyMap::default();
        stamps.insert(key, Arc::clone(&stamp));

        let mut net: ResourceKeyMap<NetAccess> = ResourceKeyMap::default();
        net.insert(
            key,
            NetAccess {
                reads: false,
                writes: true,
                read_kinds: UsageKindFlags::empty(),
                read_pipeline_kinds: UsageKindFlags::empty(),
                write_kinds: UsageKindFlags::TRANSFER,
            },
        );

        apply_resource_sync_updates(&net, &stamps, ctx, 9);

        let sync = stamp.sync.lock().unwrap();
        assert_eq!(sync.last_write.get(ctx), Some(9));
        assert_eq!(sync.last_write_kinds.get(ctx), Some(UsageKindFlags::TRANSFER.bits()));
    }

    /// Reading stamps in place must plan exactly what a cloned ledger snapshot plans,
    /// including a key with no stamp of its own that merges aliasing range producers.
    #[test]
    fn stamp_plan_matches_snapshot_plan() {
        let (ctx, peer) = (1, 2);
        let range = |offset| ResourceKey::BufferRange {
            parent: 20,
            offset,
            len: 16,
        };
        let stamped = |f: &dyn Fn(&mut ResourceSync)| {
            let stamp = empty_stamp();
            f(&mut stamp.sync.lock().unwrap());
            stamp
        };
        let registry = vec![
            (
                buf_key(10),
                stamped(&|s| s.record_write(ctx, 5, WRITE_KINDS_COMPUTE_TRANSFER)),
            ),
            (
                buf_key(11),
                stamped(&|s| s.record_write(peer, 7, UsageKindFlags::COMPUTE.bits())),
            ),
            (
                buf_key(12),
                stamped(&|s| {
                    s.record_read(ctx, 8);
                    s.record_read(peer, 9);
                    s.record_foreign_read(peer, 3);
                }),
            ),
            (
                range(0),
                stamped(&|s| s.record_write(ctx, 4, WRITE_KINDS_COMPUTE_TRANSFER)),
            ),
            (
                range(16),
                stamped(&|s| s.record_write(peer, 6, UsageKindFlags::COMPUTE.bits())),
            ),
        ];
        let read = NetAccess {
            reads: true,
            read_kinds: UsageKindFlags::COMPUTE,
            ..Default::default()
        };
        let write = NetAccess {
            writes: true,
            write_kinds: UsageKindFlags::COMPUTE,
            ..Default::default()
        };
        let mut net: ResourceKeyMap<NetAccess> = ResourceKeyMap::default();
        net.insert(buf_key(10), read);
        net.insert(buf_key(11), write);
        net.insert(buf_key(12), write);
        net.insert(buf_key(20), read);
        net.insert(buf_key(99), write);
        // Ranges of stamped whole buffers, and of a stamped range, have no stamp of their own.
        let part = |parent, offset| ResourceKey::BufferRange { parent, offset, len: 4 };
        net.insert(part(10, 4), write);
        net.insert(part(12, 0), read);
        net.insert(part(20, 20), write);
        net.insert(part(99, 0), read);

        let ledger = build_ledger_snapshot(&registry);
        for separate_graphics in [false, true] {
            let mut expected = SubmitSync::default();
            compute_cross_submit_sync_into(
                &mut expected,
                &mut HashMap::new(),
                &mut HashMap::new(),
                &net,
                &ledger,
                ctx,
                separate_graphics,
            );
            let mut scratch = CrossSubmitScratch::new();
            let actual = scratch.plan_precomputed(&net, &registry, ctx, separate_graphics);
            assert_eq!(format!("{actual:?}"), format!("{expected:?}"));
            assert!(!expected.waits.is_empty() && !expected.cpu_waits.is_empty());
            assert!(expected.prologue.buffers.iter().any(|(h, _)| *h == 20));
        }
    }

    /// A scheme that reads a whole tensor and writes a range of it reaches one interaction
    /// set through two keys. Re-registering that footprint unchanged must not dirty a peer
    /// scheme with the same footprint (the shape of per-pass schemes sharing layer scratch).
    #[test]
    fn view_keys_of_one_parcel_rerecord_without_dirtying_peers() {
        let ctx = 1;
        let whole = buf_key(10);
        let range = ResourceKey::BufferRange {
            parent: 10,
            offset: 0,
            len: 32,
        };
        let parcel = ParcelStamp::new(Weak::new());
        let access = |writes: bool| NetAccess {
            reads: !writes,
            writes,
            read_kinds: if writes {
                UsageKindFlags::empty()
            } else {
                UsageKindFlags::COMPUTE
            },
            read_pipeline_kinds: UsageKindFlags::empty(),
            write_kinds: if writes {
                UsageKindFlags::COMPUTE
            } else {
                UsageKindFlags::empty()
            },
        };
        let mut net: ResourceKeyMap<NetAccess> = ResourceKeyMap::default();
        net.insert(whole, access(false));
        net.insert(range, access(true));
        let scheme_stamps = || {
            let mut stamps: ResourceKeyMap<Arc<ParcelStamp>> = ResourceKeyMap::default();
            stamps.insert(whole, Arc::new(parcel.clone_shared_cells()));
            stamps.insert(range, Arc::new(parcel.clone_shared_cells()));
            stamps
        };
        let (stamps_a, stamps_b) = (scheme_stamps(), scheme_stamps());
        let (dirty_a, dirty_b) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));

        let mut prev_a = reregister_scheme_topology(&net, &stamps_a, &[], 1, ctx, &dirty_a);
        let mut prev_b = reregister_scheme_topology(&net, &stamps_b, &[], 2, ctx, &dirty_b);
        assert!(dirty_a.load(Ordering::Acquire), "a new peer dirties the first scheme");
        dirty_a.store(false, Ordering::Release);

        for _ in 0..3 {
            prev_a = reregister_scheme_topology(&net, &stamps_a, &prev_a, 1, ctx, &dirty_a);
            prev_b = reregister_scheme_topology(&net, &stamps_b, &prev_b, 2, ctx, &dirty_b);
        }
        assert!(
            !dirty_a.load(Ordering::Acquire),
            "unchanged peer footprint must not dirty"
        );
        assert!(
            !dirty_b.load(Ordering::Acquire),
            "unchanged peer footprint must not dirty"
        );
        let edges = parcel.interaction_set.lock().unwrap();
        assert_eq!(edges.len(), 2, "one edge per scheme per interaction set");
        assert!(edges.iter().all(|edge| edge.role == InteractionRole::Writes));
    }

    #[test]
    fn rar_same_context_empty() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_read(ctx, key, 5);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(sync.prologue.is_empty() && sync.waits.is_empty() && sync.cpu_waits.is_empty());
    }

    #[test]
    fn raw_cross_context_emits_wait() {
        let producer = 1;
        let consumer = 2;
        let key = buf_key(10);
        let ledger = ledger_with_write(producer, key, 7);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert_eq!(sync.prologue.buffers.len(), 1);
        assert_eq!(
            sync.waits,
            vec![Epoch {
                context: producer,
                value: 7
            }]
        );
    }

    #[test]
    fn first_use_empty_ledger() {
        let ctx = 1;
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &LedgerSnapshot::default(), ctx);
        assert!(sync.prologue.is_empty() && sync.waits.is_empty() && sync.cpu_waits.is_empty());
    }

    #[test]
    fn war_same_context_emits_prologue_not_live_wait() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_read(ctx, key, 3);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(sync.waits.is_empty());
        assert_eq!(sync.prologue.buffers.len(), 1);
        assert!(sync.prologue.buffers[0].1.dst.access.writes());
    }

    #[test]
    fn waw_same_context_emits_write_barrier() {
        let ctx = 1;
        let key = buf_key(10);
        let ledger = ledger_with_write(ctx, key, 2);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(sync.waits.is_empty());
        assert_eq!(sync.prologue.buffers.len(), 1);
        assert!(sync.prologue.buffers[0].1.dst.access.writes());
    }

    #[test]
    fn no_alias_resources_empty() {
        let ctx = 1;
        let ledger = ledger_with_write(ctx, buf_key(10), 5);
        let ir = single_binding_ir(ResourceId::Buffer(20), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(sync.prologue.is_empty() && sync.waits.is_empty() && sync.cpu_waits.is_empty());
    }

    #[test]
    fn war_cross_context_emits_cpu_wait_from_reads() {
        let producer = 1;
        let consumer = 2;
        let key = buf_key(10);
        let ledger = ledger_with_read(producer, key, 4);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert!(sync.prologue.is_empty());
        assert!(sync.waits.is_empty());
        assert_eq!(
            sync.cpu_waits,
            vec![Epoch {
                context: producer,
                value: 4
            }]
        );
    }

    #[test]
    fn waw_cross_context_emits_wait_from_write() {
        let producer = 1;
        let consumer = 2;
        let key = buf_key(10);
        let ledger = ledger_with_write(producer, key, 9);
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Write);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert_eq!(
            sync.waits,
            vec![Epoch {
                context: producer,
                value: 9
            }]
        );
    }

    #[test]
    fn render_pass_read_includes_render_pipeline_kind() {
        let producer = 1;
        let consumer = 2;
        let key = buf_key(10);
        let ledger = ledger_with_write(producer, key, 1);
        let ir = GraphIR {
            nodes: vec![TaskNode {
                group: None,
                label: "draw".into(),
                bindings: vec![ResourceBinding {
                    resource: ResourceId::Buffer(10),
                    access: NodeAccess::Read,
                }],
                kind: NodeKind::RenderPass {
                    target: 1,
                    color_load: crate::types::TargetLoad::Clear(crate::types::Color::BLACK),
                    commands: vec![],
                },
            }],
            ..Default::default()
        };
        let net = net_access_per_resource(&ir);
        assert!(net[&key].read_pipeline_kinds.contains(UsageKindFlags::RENDER));
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert_eq!(sync.prologue.buffers.len(), 1);
        assert_eq!(
            sync.waits,
            vec![Epoch {
                context: producer,
                value: 1
            }]
        );
    }

    #[test]
    fn multiple_predecessors_merge_waits_and_prologue() {
        let ctx_a = 1;
        let ctx_b = 2;
        let consumer = 3;
        let key = buf_key(10);
        let mut sync_state = ResourceSync::default();
        sync_state.record_write(ctx_a, 3, WRITE_KINDS_COMPUTE_TRANSFER);
        sync_state.record_write(ctx_b, 7, WRITE_KINDS_COMPUTE_TRANSFER);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync: sync_state });
        let ir = single_binding_ir(ResourceId::Buffer(10), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert_eq!(sync.waits.len(), 2);
        assert!(sync.waits.contains(&Epoch {
            context: ctx_a,
            value: 3
        }));
        assert!(sync.waits.contains(&Epoch {
            context: ctx_b,
            value: 7
        }));
    }

    #[test]
    fn whole_resource_disjoint_ranges_barrier_on_parent() {
        let producer = 1;
        let consumer = 2;
        let parent: BufferHandle = 10;
        let key = ResourceKey::Buffer(parent);
        let ledger = ledger_with_write(producer, key, 2);
        let ir = GraphIR {
            nodes: vec![TaskNode {
                group: None,
                label: "read_tail".into(),
                bindings: vec![ResourceBinding {
                    resource: ResourceId::BufferRange {
                        parent,
                        offset: 64,
                        len: 64,
                    },
                    access: NodeAccess::Read,
                }],
                kind: NodeKind::Dispatch {
                    pipeline: 1,
                    resource_slots: vec![],
                    user_slots: vec![],
                    launch_words: Vec::new(),
                    dispatch: super::super::ir::DispatchDim::Direct { x: 1, y: 1, z: 1 },
                },
            }],
            ..Default::default()
        };
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);
        assert_eq!(sync.prologue.buffers[0].0, parent);
        assert_eq!(
            sync.waits,
            vec![Epoch {
                context: producer,
                value: 2
            }]
        );
    }

    #[test]
    fn mixed_read_write_considers_both_hazards() {
        let ctx = 1;
        let key = buf_key(10);
        let mut sync_state = ResourceSync::default();
        sync_state.record_write(ctx, 5, WRITE_KINDS_COMPUTE_TRANSFER);
        sync_state.record_read(ctx, 3);
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(key, LedgerEntry { sync: sync_state });
        let ir = GraphIR {
            nodes: vec![TaskNode {
                group: None,
                label: "rw".into(),
                bindings: vec![ResourceBinding {
                    resource: ResourceId::Buffer(10),
                    access: NodeAccess::ReadWrite,
                }],
                kind: NodeKind::Dispatch {
                    pipeline: 1,
                    resource_slots: vec![],
                    user_slots: vec![],
                    launch_words: Vec::new(),
                    dispatch: super::super::ir::DispatchDim::Direct { x: 1, y: 1, z: 1 },
                },
            }],
            ..Default::default()
        };
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);
        assert!(!sync.prologue.buffers.is_empty());
    }

    #[test]
    fn byte_range_disjoint_submissions_no_hazard() {
        use crate::task_graph::analysis::ranges_overlap;
        assert!(!ranges_overlap(0, 32, 64, 32));
        let ctx = 1;
        let parent: BufferHandle = 5;
        let ledger_key = ResourceKey::BufferRange {
            parent,
            offset: 0,
            len: 32,
        };
        let ledger = ledger_with_write(ctx, ledger_key, 1);
        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 64,
                len: 32,
            },
            NodeAccess::Read,
        );
        let sync = compute_cross_submit_sync(&net_access_per_resource(&ir), &ledger, ctx);
        assert_eq!(sync.prologue.buffers.len(), 0, "disjoint buffer ranges must not hazard");
    }

    // ---- find_ledger_entry: multi-producer aliasing -------------------------
    //
    // The following tests guard the fix to find_ledger_entry: when a queried
    // key aliases *several* ledger entries, all of them must contribute to the
    // hazard analysis, not just the first one encountered.

    fn range_ledger_with_two_writes(
        parent: BufferHandle,
        ctx_a: ContextHandle,
        tv_a: u64,
        kinds_a: UsageKindFlags,
        ctx_b: ContextHandle,
        tv_b: u64,
        kinds_b: UsageKindFlags,
    ) -> LedgerSnapshot {
        let mut sync_a = ResourceSync::default();
        sync_a.record_write(ctx_a, tv_a, kinds_a.bits());
        let mut sync_b = ResourceSync::default();
        sync_b.record_write(ctx_b, tv_b, kinds_b.bits());
        let mut ledger = LedgerSnapshot::default();
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 0,
                len: 32,
            },
            LedgerEntry { sync: sync_a },
        );
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 32,
                len: 32,
            },
            LedgerEntry { sync: sync_b },
        );
        ledger
    }

    /// A spanning range that overlaps two disjoint producer ranges (same ctx) must
    /// barrier against the *later* of the two write epochs.
    /// Before the fix, only the first-found aliasing entry contributed: the other
    /// epoch was silently dropped, potentially emitting a barrier against a stale write.
    #[test]
    fn spanning_range_read_merges_both_same_ctx_producers_into_one_barrier() {
        let ctx = 1;
        let parent: BufferHandle = 10;
        let ledger =
            range_ledger_with_two_writes(parent, ctx, 5, UsageKindFlags::COMPUTE, ctx, 9, UsageKindFlags::COMPUTE);

        // Reader spans the full [0, 64) — overlaps both [0,32) and [32,32).
        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 0,
                len: 64,
            },
            NodeAccess::Read,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert!(sync.waits.is_empty(), "same-ctx: no queue-wait expected");
        assert_eq!(sync.prologue.buffers.len(), 1, "one barrier for the parent buffer");
    }

    /// Same scenario but both producers are on different contexts: the consumer must
    /// emit a queue-wait against *both* producer contexts, not just the first alias.
    #[test]
    fn spanning_range_read_emits_waits_for_both_cross_ctx_producers() {
        let producer_a = 1;
        let producer_b = 2;
        let consumer = 3;
        let parent: BufferHandle = 10;
        let ledger = range_ledger_with_two_writes(
            parent,
            producer_a,
            5,
            UsageKindFlags::COMPUTE,
            producer_b,
            7,
            UsageKindFlags::COMPUTE,
        );

        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 0,
                len: 64,
            },
            NodeAccess::Read,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);

        assert_eq!(
            sync.prologue.buffers.len(),
            1,
            "cross-ctx RAW also emits consumer prologue"
        );
        assert_eq!(sync.waits.len(), 2, "must wait on both producer contexts");
        assert!(
            sync.waits.iter().any(|e| e.context == producer_a && e.value == 5),
            "wait on producer_a tv=5 missing"
        );
        assert!(
            sync.waits.iter().any(|e| e.context == producer_b && e.value == 7),
            "wait on producer_b tv=7 missing"
        );
    }

    /// A partial-overlap read (covers only [0,48)) must still see *both* aliasing
    /// producers (the second range [32,32) partially overlaps [0,48)).
    #[test]
    fn partial_overlap_read_sees_all_aliasing_producers() {
        let producer_a = 1;
        let producer_b = 2;
        let consumer = 3;
        let parent: BufferHandle = 10;
        let ledger = range_ledger_with_two_writes(
            parent,
            producer_a,
            3,
            UsageKindFlags::COMPUTE,
            producer_b,
            8,
            UsageKindFlags::TRANSFER,
        );

        // [0, 48) overlaps both [0,32) and [32,32).
        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 0,
                len: 48,
            },
            NodeAccess::Read,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);

        assert_eq!(sync.waits.len(), 2, "both producers must be seen");
    }

    /// Three-producer scenario: ledger has three disjoint ranges; a whole-parent
    /// read keyed Buffer(parent) must alias all three and emit waits for all three.
    #[test]
    fn three_range_producers_all_contribute_to_whole_parent_read() {
        let ctx_a = 1;
        let ctx_b = 2;
        let ctx_c = 3;
        let consumer = 4;
        let parent: BufferHandle = 20;

        let mut sync_a = ResourceSync::default();
        sync_a.record_write(ctx_a, 2, UsageKindFlags::COMPUTE.bits());
        let mut sync_b = ResourceSync::default();
        sync_b.record_write(ctx_b, 5, UsageKindFlags::COMPUTE.bits());
        let mut sync_c = ResourceSync::default();
        sync_c.record_write(ctx_c, 9, UsageKindFlags::TRANSFER.bits());

        let mut ledger = LedgerSnapshot::default();
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 0,
                len: 32,
            },
            LedgerEntry { sync: sync_a },
        );
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 32,
                len: 32,
            },
            LedgerEntry { sync: sync_b },
        );
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 64,
                len: 32,
            },
            LedgerEntry { sync: sync_c },
        );

        // Consumer reads the whole parent — Buffer(parent) aliases all three ranges.
        let ir = single_binding_ir(ResourceId::Buffer(parent), NodeAccess::Read);
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, consumer);

        assert_eq!(sync.prologue.buffers.len(), 1);
        assert_eq!(sync.waits.len(), 3, "all three cross-ctx producers must be waited on");
        assert!(sync.waits.iter().any(|e| e.context == ctx_a && e.value == 2));
        assert!(sync.waits.iter().any(|e| e.context == ctx_b && e.value == 5));
        assert!(sync.waits.iter().any(|e| e.context == ctx_c && e.value == 9));
    }

    /// Same-ctx multi-producer: two writes from the same ctx at tv=3 and tv=9;
    /// a spanning write (WAW) must see the max epoch (tv=9) as the existing write to
    /// barrier against, not a stale tv=3 from whichever alias was found first.
    #[test]
    fn spanning_write_waw_sees_max_epoch_from_two_same_ctx_producers() {
        let ctx = 1;
        let parent: BufferHandle = 10;
        let ledger =
            range_ledger_with_two_writes(parent, ctx, 3, UsageKindFlags::COMPUTE, ctx, 9, UsageKindFlags::COMPUTE);

        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 0,
                len: 64,
            },
            NodeAccess::Write,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert!(sync.waits.is_empty(), "same-ctx WAW must emit a barrier, not a wait");
        assert_eq!(sync.prologue.buffers.len(), 1, "WAW barrier required");
        assert!(sync.prologue.buffers[0].1.dst.access.writes());
    }

    /// Regression guard: the existing disjoint-range no-hazard property must be
    /// preserved — find_ledger_entry must not accidentally merge entries whose ranges
    /// do not alias the queried key.
    #[test]
    fn non_overlapping_range_in_multi_producer_ledger_not_merged() {
        let ctx = 1;
        let parent: BufferHandle = 10;

        // Producer writes [0,32) and [128,32) — two disjoint ranges.
        // Consumer reads [64,32) — overlaps neither.
        let mut sync_a = ResourceSync::default();
        sync_a.record_write(ctx, 5, UsageKindFlags::COMPUTE.bits());
        let mut sync_b = ResourceSync::default();
        sync_b.record_write(ctx, 9, UsageKindFlags::COMPUTE.bits());

        let mut ledger = LedgerSnapshot::default();
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 0,
                len: 32,
            },
            LedgerEntry { sync: sync_a },
        );
        ledger.insert(
            ResourceKey::BufferRange {
                parent,
                offset: 128,
                len: 32,
            },
            LedgerEntry { sync: sync_b },
        );

        let ir = single_binding_ir(
            ResourceId::BufferRange {
                parent,
                offset: 64,
                len: 32,
            },
            NodeAccess::Read,
        );
        let net = net_access_per_resource(&ir);
        let sync = compute_cross_submit_sync(&net, &ledger, ctx);

        assert!(
            sync.prologue.is_empty(),
            "non-overlapping producers must not contribute barriers"
        );
        assert!(
            sync.waits.is_empty(),
            "non-overlapping producers must not contribute waits"
        );
    }

    #[test]
    fn folded_partition_stamps_match_precomputed_sync_and_updates() {
        let ctx_local: ContextHandle = 1;
        let ctx_peer: ContextHandle = 2;
        let slab_buf = 10u64;
        let split_buf = 20u64;

        // One shared stamp bound under 8 distinct sub-range keys (slab pattern).
        let slab_stamp = empty_stamp();
        {
            let mut s = slab_stamp.sync.lock().unwrap();
            s.record_write(ctx_peer, 17, WRITE_KINDS_COMPUTE_TRANSFER);
            s.record_read(ctx_peer, 21);
        }

        // Two distinct stamps on disjoint sub-ranges of `split_buf`, read via whole-buffer key.
        let split_stamp_a = empty_stamp();
        let split_stamp_b = empty_stamp();
        {
            split_stamp_a
                .sync
                .lock()
                .unwrap()
                .record_write(ctx_peer, 9, UsageKindFlags::TRANSFER.bits());
            split_stamp_b
                .sync
                .lock()
                .unwrap()
                .record_write(ctx_peer, 25, UsageKindFlags::COMPUTE.bits());
            split_stamp_b.sync.lock().unwrap().record_foreign_read(ctx_local, 31);
        }

        let mut resource_stamps: ResourceKeyMap<Arc<ParcelStamp>> = ResourceKeyMap::default();
        let mut registry: Vec<(ResourceKey, Arc<ParcelStamp>)> = Vec::new();
        let mut net: ResourceKeyMap<NetAccess> = ResourceKeyMap::default();

        for idx in 0..8u64 {
            let key = ResourceKey::BufferRange {
                parent: slab_buf,
                offset: idx * 64,
                len: 64,
            };
            resource_stamps.insert(key, Arc::clone(&slab_stamp));
            registry.push((key, Arc::clone(&slab_stamp)));
            let mut acc = NetAccess::default();
            acc.absorb(
                if idx % 2 == 0 {
                    NodeAccess::Read
                } else {
                    NodeAccess::Write
                },
                UsageKindFlags::COMPUTE,
                UsageKindFlags::COMPUTE,
            );
            net.insert(key, acc);
        }

        let range_a = ResourceKey::BufferRange {
            parent: split_buf,
            offset: 0,
            len: 64,
        };
        let range_b = ResourceKey::BufferRange {
            parent: split_buf,
            offset: 64,
            len: 64,
        };
        resource_stamps.insert(range_a, Arc::clone(&split_stamp_a));
        resource_stamps.insert(range_b, Arc::clone(&split_stamp_b));
        registry.push((range_a, Arc::clone(&split_stamp_a)));
        registry.push((range_b, Arc::clone(&split_stamp_b)));

        let mut whole_acc = NetAccess::default();
        whole_acc.absorb(NodeAccess::ReadWrite, UsageKindFlags::COMPUTE, UsageKindFlags::COMPUTE);
        net.insert(ResourceKey::Buffer(split_buf), whole_acc);

        let folded = FoldedPartitionStamps::build(&net, &registry, &resource_stamps);
        assert_eq!(folded.hazards.len(), 1, "8 slab ranges collapse to 1 folded hazard");
        assert_eq!(folded.aliased_hazards.len(), 1, "2-stamp whole-buffer alias preserved");
        assert_eq!(folded.updates.len(), 1, "8 slab ranges collapse to 1 stamp update");

        let mut scratch_ref = CrossSubmitScratch::new();
        let expected = scratch_ref.plan_precomputed(&net, &registry, ctx_local, false).clone();
        let mut scratch_folded = CrossSubmitScratch::new();
        let actual = scratch_folded.plan_folded(&folded, ctx_local, false).clone();
        assert_eq!(actual, expected);

        apply_folded_stamp_updates(&folded, ctx_local, 99);
        let updated = slab_stamp.sync.lock().unwrap().clone();
        assert_eq!(updated.last_write.get(ctx_local), Some(99));
        assert_eq!(updated.last_reads.get(ctx_local), Some(99));
    }
}
