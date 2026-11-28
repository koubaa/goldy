//! Submission/timeline context bound to a [`Runtime`].
//!
//! A [`Context`] holds an `Arc` clone of the device substrate so the device
//! outlives every context. Submit, wait, signal, and reclamation APIs live here.

use crate::backend::ContextHandle;
use crate::deposit_pool::DepositExchangePool;
use crate::error::GoldyError;
use crate::host_read_pool::HostReadStagingPool;
use crate::parcel::BytesByKind;
use crate::runtime::{Runtime, SharedKernels};
#[cfg(test)]
use crate::timeline::is_ready;
use crate::timeline::{ReferenceTable, TimelineValue};
use crate::transient_pool::TransientPool;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Cumulative GPU execution timing observed for completed submissions on a [`Context`].
///
/// Backends with native command-buffer hardware timestamps (such as Metal)
/// populate `busy_ns` as the interval union of `[gpu_start, gpu_end]` across
/// completed command buffers on this context, avoiding double-counting when
/// submissions overlap. Backends without lightweight per-submission timestamps
/// leave both fields at `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ContextGpuTiming {
    /// Cumulative non-overlapping GPU execution nanoseconds observed so far.
    pub busy_ns: u64,
    /// Number of completed command buffers folded into this snapshot.
    pub completed_command_buffers: u64,
}

/// Maximum disjoint intervals retained for out-of-order completion callbacks before
/// retiring the oldest interval into `settled_busy_ns`.
#[cfg(any(all(target_os = "macos", feature = "metal"), test))]
const GPU_TIMING_REORDER_WINDOW: usize = 64;

#[cfg(any(all(target_os = "macos", feature = "metal"), test))]
#[derive(Default)]
struct GpuTimingState {
    base_time_s: Option<f64>,
    settled_busy_ns: u64,
    /// Sorted, disjoint `[start_ns, end_ns)` intervals (`start < end`).
    window: Vec<(u64, u64)>,
    completed_cbs: u64,
}

#[derive(Default)]
pub(crate) struct GpuTimingAccumulator {
    #[cfg(any(all(target_os = "macos", feature = "metal"), test))]
    state: Mutex<GpuTimingState>,
}

impl GpuTimingAccumulator {
    #[cfg(any(all(target_os = "macos", feature = "metal"), test))]
    pub(crate) fn record_interval_secs(&self, start_s: f64, end_s: f64) {
        let mut st = self.state.lock().unwrap();
        st.completed_cbs = st.completed_cbs.saturating_add(1);
        if !(start_s.is_finite() && end_s.is_finite() && start_s > 0.0 && end_s > start_s) {
            return;
        }
        // Anchor one hour before the first observed timestamp so an earlier command
        // buffer whose completion handler arrives slightly later still converts to a
        // positive relative nanosecond offset well within f64's 53-bit integer range.
        let base_s = *st.base_time_s.get_or_insert_with(|| (start_s - 3600.0).max(0.0));
        let rel_start_ns = ((start_s - base_s).max(0.0) * 1e9).round() as u64;
        let rel_end_ns = ((end_s - base_s).max(0.0) * 1e9).round() as u64;
        if rel_end_ns <= rel_start_ns {
            return;
        }

        let mut merged_start = rel_start_ns;
        let mut merged_end = rel_end_ns;
        let first = st.window.partition_point(|&(_, end)| end < merged_start);
        let mut last = first;
        while last < st.window.len() && st.window[last].0 <= merged_end {
            merged_start = merged_start.min(st.window[last].0);
            merged_end = merged_end.max(st.window[last].1);
            last += 1;
        }
        st.window
            .splice(first..last, std::iter::once((merged_start, merged_end)));
        while st.window.len() > GPU_TIMING_REORDER_WINDOW {
            let (old_start, old_end) = st.window.remove(0);
            st.settled_busy_ns = st.settled_busy_ns.saturating_add(old_end - old_start);
        }
    }

    pub(crate) fn snapshot(&self) -> ContextGpuTiming {
        #[cfg(any(all(target_os = "macos", feature = "metal"), test))]
        {
            let st = self.state.lock().unwrap();
            let window_ns: u64 = st.window.iter().map(|&(s, e)| e - s).sum();
            ContextGpuTiming {
                busy_ns: st.settled_busy_ns.saturating_add(window_ns),
                completed_command_buffers: st.completed_cbs,
            }
        }
        #[cfg(not(any(all(target_os = "macos", feature = "metal"), test)))]
        {
            ContextGpuTiming::default()
        }
    }
}

/// GPU submission/timeline context for a single device.
///
/// Clone is cheap (`Arc` bump). Multiple contexts may be created per device; each
/// owns its own submission timeline (semaphore/fence/event, signal queue, and on
/// Vulkan/DX12 a fence poller). [`Runtime`] substrate (deletion queue, VRAM ring,
/// placement heap) stays device-scoped.
pub struct Context {
    pub(crate) inner: Arc<ContextInner>,
}

pub(crate) struct ContextInner {
    device: Runtime,
    /// Holds the runtime's [`SharedKernels`] alive for this context's schemes.
    kernels: Arc<SharedKernels>,
    handle: ContextHandle,
    deletion_flush: Option<Arc<dyn crate::backend::ContextDeferredDeletionFlush>>,
    gpu_progress: Option<Arc<dyn crate::backend::ContextGpuProgress>>,
    gpu_timing: Arc<GpuTimingAccumulator>,
    reclamation_scope: Option<Arc<dyn crate::backend::ContextReclamationScope>>,
    submit_session: Option<Arc<dyn crate::backend::ContextSubmitSession>>,
    high_water_timeline: AtomicU64,
    /// Epoch-gated transient parcel pool backing context-minted leases.
    transient_pool: Mutex<TransientPool>,
    /// Exchange-owned CPU-writable staging for memory deposits.
    deposit_pool: Arc<DepositExchangePool>,
    /// Context-owned READBACK staging for host-claim copies.
    host_read_pool: Arc<HostReadStagingPool>,
}

impl Clone for Context {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl std::fmt::Debug for Context {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        self.deposit_pool.drain_backend(&self.device, self.handle);
        self.host_read_pool.drain_backend(&self.device, self.handle);
        // Drop the transient pool (and its parked parcels) while the device is alive.
        if let Ok(mut pool_guard) = self.transient_pool.lock() {
            *pool_guard = TransientPool::new();
        }
        // Release cloned per-context backend handles before teardown.
        // Backends expect sole ownership of the per-context Arc at teardown.
        self.deletion_flush.take();
        self.gpu_progress.take();
        self.reclamation_scope.take();
        self.submit_session.take();
        // Runs while `Context` still holds `Arc<Runtime>`; joins per-context pollers
        // (Vulkan/DX12) before [`DeviceInner::drop`] calls `device_wait_idle`.
        crate::backend::destroy_context(&self.device.inner.backend, self.handle);
    }
}

impl Context {
    pub(crate) fn new(device: Runtime) -> Result<Self, GoldyError> {
        let handle = {
            let mut backend = device.inner.backend.lock().unwrap();
            backend
                .create_context(device.inner.handle)
                .map_err(GoldyError::Backend)?
        };
        let (deletion_flush, reclamation_scope) = {
            let backend = device.inner.backend.lock().unwrap();
            let deletion_flush = backend
                .clone_context_deletion_flush(handle)
                .ok_or_else(|| GoldyError::Backend(anyhow::anyhow!("missing context deletion flush")))?;
            let reclamation_scope = backend.clone_context_reclamation_scope(handle);
            (deletion_flush, reclamation_scope)
        };
        let (submit_session, gpu_progress, gpu_timing) = {
            let backend = device.inner.backend.lock().unwrap();
            (
                backend.clone_context_submit_session(handle, Arc::clone(&device.inner.backend)),
                backend.clone_context_gpu_progress(handle),
                backend.clone_context_gpu_timing(handle),
            )
        };
        let kernels = device.shared_kernels();
        Ok(Self {
            inner: Arc::new(ContextInner {
                device,
                kernels,
                handle,
                deletion_flush: Some(deletion_flush),
                gpu_progress,
                gpu_timing,
                reclamation_scope: Some(reclamation_scope),
                submit_session: Some(submit_session),
                high_water_timeline: AtomicU64::new(0),
                transient_pool: Mutex::new(TransientPool::new()),
                deposit_pool: Arc::new(DepositExchangePool::new()),
                host_read_pool: Arc::new(HostReadStagingPool::new()),
            }),
        })
    }

    /// The runtime this context is bound to.
    pub fn runtime(&self) -> &Runtime {
        &self.inner.device
    }

    pub(crate) fn shared_kernels(&self) -> &Arc<SharedKernels> {
        &self.inner.kernels
    }

    /// Snapshot cumulative non-overlapping GPU execution timing on this context.
    ///
    /// Subtract two snapshots taken around a steady-state loop (after draining or
    /// settling in-flight work) to compute GPU busy time and GPU idle fraction
    /// relative to wall-clock elapsed time.
    pub fn gpu_timing(&self) -> ContextGpuTiming {
        self.inner.gpu_timing.snapshot()
    }

    #[allow(dead_code)]
    pub(crate) fn retained_evictions(&self) -> u64 {
        self.inner
            .submit_session
            .as_ref()
            .map(|session| session.retained_evictions(self.inner.handle))
            .unwrap_or(0)
    }

    #[allow(dead_code)]
    pub(crate) fn waits_for_retained_storage(&self) -> bool {
        self.inner
            .submit_session
            .as_ref()
            .is_none_or(|session| session.requires_retained_storage_retirement())
    }

    pub(crate) fn backend_handle(&self) -> ContextHandle {
        self.inner.handle
    }

    pub(crate) fn submit_session(&self) -> &dyn crate::backend::ContextSubmitSession {
        self.inner.submit_session.as_ref().expect("submit session").as_ref()
    }

    /// Test-only access to the backend context id.
    #[doc(hidden)]
    pub fn test_backend_handle(&self) -> ContextHandle {
        self.backend_handle()
    }

    /// Run `f` with exclusive access to this context's transient parcel pool.
    pub(crate) fn with_transient_pool<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut TransientPool) -> R,
    {
        let mut pool = self.inner.transient_pool.lock().unwrap();
        f(&mut pool)
    }

    pub(crate) fn deposit_pool(&self) -> &Arc<DepositExchangePool> {
        &self.inner.deposit_pool
    }

    pub(crate) fn host_read_pool(&self) -> &Arc<HostReadStagingPool> {
        &self.inner.host_read_pool
    }

    /// Fresh host-read staging allocations made by this context.
    #[doc(hidden)]
    pub fn host_read_staging_alloc_count(&self) -> usize {
        self.inner.host_read_pool.alloc_count()
    }

    /// Fresh deposit-staging allocations made by this context's memory exchange.
    #[doc(hidden)]
    pub fn deposit_staging_alloc_count(&self) -> usize {
        self.inner.deposit_pool.alloc_count()
    }

    /// Live deposit-staging backings currently owned by the exchange pool.
    #[doc(hidden)]
    pub fn deposit_staging_live_count(&self) -> usize {
        self.inner.deposit_pool.live_count()
    }

    /// Acquire a one-submission texture from this context's transient pool.
    pub fn acquire_transient_texture(
        &self,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
        access: crate::types::TextureKind,
        flags: crate::types::TextureFlags,
    ) -> anyhow::Result<crate::Texture> {
        self.with_transient_pool(|pool| pool.acquire_texture(self, width, height, format, access, flags))
    }

    /// Return a transient texture to this context's pool for epoch-gated reuse.
    pub fn return_transient_texture(&self, texture: crate::Texture) {
        let ready_after = texture.last_referenced();
        self.with_transient_pool(|pool| pool.return_texture(texture, ready_after));
    }

    /// Drop all parked transient textures (Metal resize purge).
    pub fn clear_transient_textures(&self) {
        self.with_transient_pool(|pool| pool.clear_textures());
    }

    /// Acquire a one-submission buffer from this context's transient pool.
    pub fn acquire_transient_buffer(
        &self,
        size: u64,
        kind: crate::types::BufferKind,
        flags: crate::types::BufferFlags,
        element_stride: Option<u32>,
    ) -> anyhow::Result<crate::parcel::Buffer> {
        self.with_transient_pool(|pool| pool.acquire_whole_buffer(self, size, kind, flags, element_stride))
    }

    /// Return a transient buffer to this context's pool for epoch-gated reuse.
    pub fn return_transient_buffer(&self, buf: crate::parcel::Buffer) {
        let ready_after = buf.last_referenced();
        match buf.into_transient_parcel() {
            Ok(parcel) => {
                self.with_transient_pool(|pool| pool.return_buffer_parcel(parcel, ready_after));
            }
            Err(e) => {
                tracing::warn!("return_transient_buffer: dropping non-binneable buffer: {e}");
            }
        }
    }

    /// Bytes held outside this context's transient pool (leased or otherwise acquired).
    ///
    /// Aggregate memory telemetry for debug checking and tracing
    /// Not a synchronization primitive — use [`crate::Parcel::is_settled`] for parcel currency.
    /// The pool's internal recycle bins and pending counts are never exposed.
    pub fn transient_outstanding_bytes(&self) -> BytesByKind {
        self.with_transient_pool(|pool| pool.outstanding_bytes())
    }

    /// Total number of fresh GPU buffer allocations made by this context's transient pool.
    ///
    /// Does not increment when a retired bin entry is reused. Monotonically increasing.
    /// Useful in tests to assert that the pool's recycling path fires (alloc count stays
    /// flat across a lease reuse cycle, mirroring [`Self::transient_texture_alloc_count`]).
    pub fn transient_buffer_alloc_count(&self) -> usize {
        self.with_transient_pool(|pool| pool.buffer_alloc_count())
    }

    /// Total number of fresh GPU texture allocations made by this context's transient pool.
    ///
    /// Does not increment when a retired bin entry is reused. Monotonically increasing.
    pub fn transient_texture_alloc_count(&self) -> usize {
        self.with_transient_pool(|pool| pool.texture_alloc_count())
    }

    /// Mint a transient texture lease from this context's pool.
    ///
    /// The lease is self-describing and may be bound by any scheme on this context.
    /// Schemes intern a clone on first use; pool return happens when the last clone
    /// is dropped, gated by the parcel's last-referenced epoch.
    pub fn lease_texture(
        &self,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
        access: crate::types::TextureKind,
        flags: crate::types::TextureFlags,
    ) -> Result<crate::scheme::Lease<crate::scheme::LeaseTexture>, GoldyError> {
        crate::scheme::Lease::mint_texture(self, width, height, format, access, flags)
    }

    /// Mint a transient buffer lease from this context's pool.
    ///
    /// # Write-first invariant
    ///
    /// The pool may reissue a previously-used buffer parcel whose epoch has retired.
    /// The recycled bytes are **not** cleared. The first node that accesses this lease
    /// must declare [`crate::NodeAccess::Write`], [`crate::NodeAccess::Overwrite`], or
    /// `ReadWrite`, never pure `Read` — otherwise the shader observes the previous
    /// tenant's data.
    ///
    /// A full inaugural-write shape check (unique-minimal-write scheme validation per
    /// design §8) is not yet implemented; callers are responsible for this invariant today.
    pub fn lease_buffer(&self, size: u64) -> Result<crate::scheme::Lease<crate::scheme::LeaseBuffer>, GoldyError> {
        self.lease_buffer_with(
            size,
            crate::types::BufferKind::Scattered,
            crate::types::BufferFlags::empty(),
        )
    }

    /// Like [`Self::lease_buffer`] but with explicit kind and flags.
    ///
    /// Use this when the shader requires a buffer kind other than `Scattered` (e.g.
    /// `Broadcast` for uniform buffers). The pool bins buffers by `(size, kind, flags)`,
    /// so only identically-described buffers are ever reused across submissions.
    pub fn lease_buffer_with(
        &self,
        size: u64,
        kind: crate::types::BufferKind,
        flags: crate::types::BufferFlags,
    ) -> Result<crate::scheme::Lease<crate::scheme::LeaseBuffer>, GoldyError> {
        crate::scheme::Lease::mint_buffer(self, size, kind, flags)
    }

    /// Mint a render-target lease allocated on this context's device.
    ///
    /// Render targets are not pooled yet; dropping the last lease clone frees the GPU
    /// object. Stamp registration happens when a scheme first binds the lease.
    #[cfg(feature = "graphics")]
    pub fn lease_render_target(
        &self,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
        depth_format: Option<crate::types::DepthFormat>,
    ) -> Result<crate::scheme::Lease<crate::scheme::LeaseRenderTarget>, GoldyError> {
        crate::scheme::Lease::mint_render_target(self, width, height, format, depth_format)
    }

    pub(crate) fn classify(&self, e: anyhow::Error) -> GoldyError {
        if self.runtime().is_device_lost() {
            return GoldyError::DeviceLost;
        }
        GoldyError::Backend(e)
    }

    /// Latest GPU completion counter on this context's timeline.
    pub(crate) fn gpu_progress(&self) -> TimelineValue {
        let _tz = crate::tracy_zone!("context.gpu_progress");
        let _query = crate::tracy_zone!("context.gpu_progress.query");
        if let Some(progress) = &self.inner.gpu_progress {
            return progress.gpu_progress();
        }
        self.inner
            .device
            .inner
            .backend
            .lock()
            .unwrap()
            .gpu_progress(self.inner.handle)
    }

    /// Block until the timeline reaches at least `value`.
    pub(crate) fn wait_until(&self, value: TimelineValue) -> Result<(), GoldyError> {
        self.wait_until_context(self.inner.handle, value)
    }

    /// Block until the producer context named by `epoch` has retired `epoch.value`.
    ///
    /// Used by CPU dispatches to retire cross-context dependencies on the host before
    /// the host function runs (there is no GPU queue to carry the wait).
    pub(crate) fn wait_until_epoch(&self, epoch: crate::timeline::Epoch) -> Result<(), GoldyError> {
        self.wait_until_context(epoch.context, epoch.value)
    }

    fn wait_until_context(&self, ctx: ContextHandle, value: TimelineValue) -> Result<(), GoldyError> {
        let _tz = crate::tracy_zone!("context.wait_until");
        let progress = self.gpu_progress();
        let already_complete = if ctx == self.inner.handle {
            progress >= value
        } else {
            self.inner.device.context_gpu_progress(ctx).is_some_and(|p| p >= value)
        };
        let backend_mutex = &self.inner.device.inner.backend;
        if !already_complete {
            // Do not call `classify` while holding the backend mutex: `classify` →
            // `Runtime::is_device_lost` re-locks the same mutex (non-recursive → deadlock).
            let submission_wait = {
                let _lock = crate::tracy_zone!("context.wait_until.lock");
                let backend = backend_mutex.lock().unwrap();
                backend.take_timeline_submission_epoch_wait(ctx, value)
            };
            let submission_wait = submission_wait.map_err(|e| self.classify(e))?;
            if let Some(wait) = submission_wait {
                let _sw = crate::tracy_zone!("context.wait_until.submission_worker");
                wait.wait().map_err(|e| self.classify(e))?;
            }
            let blocking = {
                let _lock = crate::tracy_zone!("context.wait_until.lock");
                let backend = backend_mutex.lock().unwrap();
                let _prepare = crate::tracy_zone!("context.wait_until.prepare");
                backend.take_timeline_blocking_wait(ctx, value)
            };
            let blocking = blocking.map_err(|e| self.classify(e))?;
            if let Some(wait) = blocking {
                let _block = crate::tracy_zone!("context.wait_until.block");
                wait.block().map_err(|e| self.classify(e))?;
            }
        }
        {
            let _lock = crate::tracy_zone!("context.wait_until.lock");
            let mut backend = backend_mutex.lock().unwrap();
            let _finish = crate::tracy_zone!("context.wait_until.finish");
            backend.finish_timeline_wait(ctx, value).map_err(|e| {
                drop(backend);
                self.classify(e)
            })?;
        }
        Ok(())
    }

    /// Like [`wait_until`](Self::wait_until) but returns `Err(`[`GoldyError::SubmitTimeout`]`)` on timeout.
    pub(crate) fn wait_until_timeout(&self, value: TimelineValue, timeout_ms: u32) -> Result<(), GoldyError> {
        let ctx = self.inner.handle;
        let already_complete = self.gpu_progress() >= value;
        let backend_mutex = &self.inner.device.inner.backend;
        if !already_complete {
            // See `wait_until_context`: classify must not run under the backend lock.
            let submission_wait = {
                let _lock = crate::tracy_zone!("context.wait_until.lock");
                let backend = backend_mutex.lock().unwrap();
                backend.take_timeline_submission_epoch_wait(ctx, value)
            };
            let submission_wait = submission_wait.map_err(|e| self.classify(e))?;
            if let Some(wait) = submission_wait {
                let _sw = crate::tracy_zone!("context.wait_until.submission_worker");
                wait.wait().map_err(|e| self.classify(e))?;
            }
            let blocking = {
                let _lock = crate::tracy_zone!("context.wait_until.lock");
                let backend = backend_mutex.lock().unwrap();
                backend.take_timeline_blocking_wait(ctx, value)
            };
            let blocking = blocking.map_err(|e| self.classify(e))?;
            if let Some(wait) = blocking {
                let _block = crate::tracy_zone!("context.wait_until.block");
                if !wait.block_timeout(timeout_ms).map_err(|e| self.classify(e))? {
                    return Err(GoldyError::SubmitTimeout);
                }
            }
        }
        {
            let _lock = crate::tracy_zone!("context.wait_until.lock");
            let mut backend = backend_mutex.lock().unwrap();
            let _finish = crate::tracy_zone!("context.wait_until.finish");
            backend.finish_timeline_wait(ctx, value).map_err(|e| {
                drop(backend);
                self.classify(e)
            })
        }
    }

    /// Block until every submission scheduled on this context has retired.
    ///
    /// Use before destroying surfaces or other resources that may still be
    /// referenced by in-flight work. Prefer [`crate::Submission::wait_until_settled`]
    /// when waiting for a specific receipt.
    pub fn wait_until_idle(&self) -> Result<(), GoldyError> {
        let hw = self.high_water_timeline();
        if hw == 0 {
            return Ok(());
        }
        self.wait_until(hw)
    }

    /// The largest [`TimelineValue`] ever returned by a scheme submit on this context.
    pub(crate) fn high_water_timeline(&self) -> TimelineValue {
        self.inner.high_water_timeline.load(Ordering::Relaxed)
    }

    pub(crate) fn advance_high_water_timeline(&self, tv: TimelineValue) {
        self.inner.high_water_timeline.fetch_max(tv, Ordering::Relaxed);
    }

    /// Drain pending backend signals (GPU completion, swapchain, oversubscribed).
    ///
    /// Boundary-crossed events are included for internal servicing only; prefer
    /// [`Self::poll_signals_and_service`] which reclaims and returns client-visible signals.
    pub(crate) fn poll_signals_queued(&self) -> Vec<crate::signal::QueuedSignal> {
        let progress = self.gpu_progress();
        let mut backend = self.inner.device.inner.backend.lock().unwrap();
        backend.poll_signals(self.inner.handle, progress)
    }

    /// Drain pending backend signals (swapchain, oversubscribed). Boundary-crossed is omitted.
    pub fn poll_signals(&self) -> Vec<crate::signal::Signal> {
        self.poll_signals_queued()
            .into_iter()
            .filter_map(|s| match s {
                crate::signal::QueuedSignal::Client(c) => Some(c),
                crate::signal::QueuedSignal::BoundaryCrossed { .. } => None,
            })
            .collect()
    }

    /// Drain pending signals, service boundary-crossed reclamation, return client-visible signals.
    pub fn poll_signals_and_service(&self) -> Vec<crate::signal::Signal> {
        let _tz = crate::tracy_zone!("context.poll_signals_and_service");
        let queued = self.poll_signals_queued();
        let latest_boundary = queued.iter().fold(None, |latest, signal| match signal {
            crate::signal::QueuedSignal::BoundaryCrossed { epoch } => Some(latest.unwrap_or(0).max(*epoch)),
            _ => latest,
        });
        if let Some(epoch) = latest_boundary {
            self.boundary_crossed(epoch);
        }
        queued
            .into_iter()
            .filter_map(|s| match s {
                crate::signal::QueuedSignal::Client(c) => Some(c),
                crate::signal::QueuedSignal::BoundaryCrossed { .. } => None,
            })
            .collect()
    }

    /// Process deferred GPU deletions and reclaim VRAM-ring payloads whose epoch has retired.
    ///
    /// The device-installed deferred VRAM ring ([`Runtime::vram_allocator`]) is drained
    /// against [`Runtime::timeline_retired`] (max completed over all live contexts). Any
    /// context may call this after a `BoundaryCrossed` signal; defer/release epochs are
    /// device-global submission sequence values, so `device_retired >= epoch` proves the GPU
    /// work is done regardless of which context originally submitted the payload.
    ///
    /// Per-handle last-touch reclamation (tighter than `device_retired` for the VRAM ring)
    /// is a future optimization.
    pub(crate) fn boundary_crossed(&self, epoch: TimelineValue) {
        self.boundary_crossed_inner(epoch, self.runtime().timeline_retired());
    }

    fn boundary_crossed_inner(&self, epoch: TimelineValue, vram_retire: TimelineValue) {
        let _tz = crate::tracy_zone!("context.boundary_crossed");
        {
            let _tz = crate::tracy_zone!("context.boundary_crossed.flush_pre");
            self.inner.deletion_flush.as_ref().expect("deletion flush").flush();
        }
        {
            let _tz = crate::tracy_zone!("context.boundary_crossed.reclaim");
            self.inner
                .reclamation_scope
                .as_ref()
                .expect("reclamation scope")
                .set_epoch(Some(epoch));
        }
        {
            let _tz = crate::tracy_zone!("context.boundary_crossed.drain_vram");
            self.runtime().vram_allocator().boundary_crossed(vram_retire);
        }
        {
            let _tz = crate::tracy_zone!("context.boundary_crossed.drain_transient_pool");
            // `Context::release_*` parks parcels here for epoch-gated reuse (leases,
            // future scheme-held transients). When callers park buffers here but do not
            // acquire through the transient pool, those parked buffers are not re-issued
            // — only dropped once `ready_after` retires. Without this drain at every frame
            // boundary, `release` leaks GPU heap (e.g. Metal buffer heaps exhausted).
            //
            // `drain_ready` snapshots GPU progress once (after `flush_pre` already polled
            // the ledger) rather than querying per parked parcel.
            self.with_transient_pool(|pool| pool.drain_ready(self));
        }
        {
            let _tz = crate::tracy_zone!("context.boundary_crossed.flush_post");
            self.inner
                .reclamation_scope
                .as_ref()
                .expect("reclamation scope")
                .set_epoch(None);
            self.inner.deletion_flush.as_ref().expect("deletion flush").flush();
        }
    }

    /// Pull-side reclamation using this context's current GPU progress.
    ///
    /// Uses per-context fence progress for the VRAM ring (not the device-wide
    /// retired timeline), so device-queue work (e.g. texture upload on DIRECT)
    /// cannot advance reclamation past in-flight compute submits on this
    /// context's queue.
    pub fn flush_deferred_deletions(&self) {
        let _tz = crate::tracy_zone!("context.flush_deferred_deletions");
        let progress = self.gpu_progress();
        self.boundary_crossed_inner(progress, progress);
    }

    pub fn has_deferred_payloads(&self) -> bool {
        self.runtime().vram_allocator().has_deferred_payloads()
    }

    pub fn defer_release(&self, epoch: TimelineValue, payload: crate::vram_allocator::DeferredPayload) {
        self.runtime().vram_allocator().defer_release(epoch, payload);
    }

    #[cfg(test)]
    pub(crate) fn defer_until<T: Send + 'static>(&self, epoch: TimelineValue, resource: T) {
        let mut payload = crate::vram_allocator::DeferredPayload::new();
        payload.push(resource);
        self.runtime().vram_allocator().defer_release(epoch, payload);
    }

    #[doc(hidden)]
    pub fn deferred_deletion_pending_count(&self) -> usize {
        let backend = self.inner.device.inner.backend.lock().unwrap();
        backend.deferred_deletion_pending_count(self.inner.handle)
    }

    #[doc(hidden)]
    pub fn in_flight_command_buffer_count(&self) -> usize {
        let backend = self.inner.device.inner.backend.lock().unwrap();
        backend.in_flight_command_buffer_count(self.inner.handle)
    }

    /// Snapshot GPU progress for each distinct context handle, querying each at most once.
    ///
    /// The home context uses [`Self::gpu_progress`] (lock-free poller path on CUDA/DX12).
    /// Foreign contexts go through [`Runtime::context_gpu_progress`].
    pub(crate) fn snapshot_gpu_progress(
        &self,
        contexts: impl IntoIterator<Item = ContextHandle>,
    ) -> HashMap<ContextHandle, TimelineValue> {
        let mut progress = HashMap::new();
        for ctx in contexts {
            if progress.contains_key(&ctx) {
                continue;
            }
            let p = if ctx == self.inner.handle {
                self.gpu_progress()
            } else {
                self.inner
                    .device
                    .context_gpu_progress(ctx)
                    .unwrap_or(crate::timeline::CONTEXT_DESTROYED_PROGRESS)
            };
            progress.insert(ctx, p);
        }
        progress
    }

    /// Snapshot progress for every context referenced by the given epoch tables.
    pub(crate) fn snapshot_gpu_progress_for_tables<'a>(
        &self,
        tables: impl IntoIterator<Item = &'a ReferenceTable>,
    ) -> HashMap<ContextHandle, TimelineValue> {
        let mut keys = Vec::new();
        for table in tables {
            keys.extend(table.keys());
        }
        self.snapshot_gpu_progress(keys)
    }

    /// True when every context in `refs` has retired the stamped timeline values.
    ///
    /// Prefer [`crate::Parcel::is_settled`] when checking a single parcel the caller holds.
    #[cfg(test)]
    pub(crate) fn parcel_ready(&self, refs: &ReferenceTable) -> bool {
        if refs.is_empty() {
            return true;
        }
        let progress = self.snapshot_gpu_progress(refs.keys());
        is_ready(refs, &progress)
    }

    pub fn try_resubmit_retained(&self, key: u64) -> Result<Option<TimelineValue>, GoldyError> {
        if crate::validation_env::retained_cb_reuse_disabled() {
            return Ok(None);
        }
        let result = self
            .submit_session()
            .try_resubmit_retained(self.inner.handle, key, None)
            .map_err(|e| self.classify(e))?;
        if let Some(tv) = result {
            self.inner.high_water_timeline.fetch_max(tv, Ordering::Relaxed);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::mock::MockBackend;
    use crate::runtime::Runtime;
    use crate::test_support::scheme_advance_timeline;
    use std::sync::Arc;

    fn test_device() -> Runtime {
        Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
    }

    #[test]
    fn parcel_ready_empty_and_snapshot_dedupe() {
        use crate::timeline::{mark_reference, ReferenceTable};

        let device = test_device();
        let ctx = device.create_context().unwrap();
        assert!(ctx.parcel_ready(&ReferenceTable::new()));

        let mut refs = ReferenceTable::new();
        mark_reference(&mut refs, ctx.test_backend_handle(), 0);
        assert!(ctx.parcel_ready(&refs), "tv 0 is always retired");

        let snap = ctx.snapshot_gpu_progress([ctx.test_backend_handle(), ctx.test_backend_handle()]);
        assert_eq!(snap.len(), 1, "duplicate context handles queried once");
    }

    #[test]
    fn device_outlives_context() {
        let device = test_device();
        let ctx = device.create_context().unwrap();
        assert_eq!(Arc::strong_count(&device.inner), 2);
        drop(device);
        assert_eq!(ctx.gpu_progress(), 0);
        assert_eq!(Arc::strong_count(&ctx.runtime().inner), 1);
    }

    #[test]
    fn device_inner_dropped_only_after_context() {
        let device = test_device();
        let weak = Arc::downgrade(&device.inner);
        let ctx = device.create_context().unwrap();
        drop(device);
        assert!(weak.upgrade().is_some());
        drop(ctx);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn adapter_outlives_device() {
        let device = test_device();
        let adapter = device.adapter().clone();
        let weak = Arc::downgrade(&adapter.inner);
        drop(device);
        assert!(weak.upgrade().is_some());
    }

    #[test]
    fn context_wait_until_after_scheme_submit() {
        let device = test_device();
        let ctx = device.create_context().unwrap();
        let tv = scheme_advance_timeline(&ctx);
        ctx.wait_until(tv).unwrap();
        assert!(ctx.gpu_progress() >= tv);
    }

    #[test]
    fn high_water_timeline_starts_at_zero() {
        let device = test_device();
        let ctx = device.create_context().unwrap();
        assert_eq!(ctx.high_water_timeline(), 0);
    }

    #[test]
    fn high_water_timeline_advances_after_scheme_submit() {
        let device = test_device();
        let ctx = device.create_context().unwrap();
        assert_eq!(ctx.high_water_timeline(), 0);
        let tv = scheme_advance_timeline(&ctx);
        assert!(tv > 0);
        assert_eq!(ctx.high_water_timeline(), tv);
        let tv2 = scheme_advance_timeline(&ctx);
        assert!(tv2 > tv);
        assert_eq!(ctx.high_water_timeline(), tv2);
    }

    #[test]
    fn gpu_timing_accumulator_unions_overlapping_intervals() {
        let acc = super::GpuTimingAccumulator::default();
        // [100.001, 100.003] -> 2.0 ms
        acc.record_interval_secs(100.001, 100.003);
        // [100.0025, 100.0045] overlaps by 0.5 ms -> adds 1.5 ms (total 3.5 ms)
        acc.record_interval_secs(100.0025, 100.0045);
        // [100.0030, 100.0040] nested inside [100.001, 100.0045] -> adds 0 ms
        acc.record_interval_secs(100.0030, 100.0040);
        // [100.0055, 100.0065] disjoint after 1 ms gap -> adds 1.0 ms (total 4.5 ms)
        acc.record_interval_secs(100.0055, 100.0065);

        let snap = acc.snapshot();
        assert_eq!(snap.completed_command_buffers, 4);
        assert_eq!(snap.busy_ns, 4_500_000);
    }

    #[test]
    fn gpu_timing_accumulator_handles_out_of_order_completions() {
        let acc = super::GpuTimingAccumulator::default();
        // Later CB's handler runs first on a concurrent completion queue: [500.010, 500.012] -> 2.0 ms
        acc.record_interval_secs(500.010, 500.012);
        // Earlier CBs arrive out of order: [500.002, 500.005] -> 3.0 ms, [500.004, 500.007] -> +2.0 ms
        acc.record_interval_secs(500.004, 500.007);
        acc.record_interval_secs(500.002, 500.005);
        // Bridge interval merging [500.002, 500.007] and [500.010, 500.012] across [500.006, 500.011] -> total [500.002, 500.012] = 10.0 ms
        acc.record_interval_secs(500.006, 500.011);

        let snap = acc.snapshot();
        assert_eq!(snap.completed_command_buffers, 4);
        assert_eq!(snap.busy_ns, 10_000_000);
    }
}
