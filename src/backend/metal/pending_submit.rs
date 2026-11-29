//! Async GPU submission work enqueued on the per-device submission worker.
//!
//! Uses `cocoa::base::id` for drawable retain/release; see `surface.rs` for the
//! objc2 migration note.
#![allow(deprecated)]

use super::super::SurfaceHandle;
use super::objc_id::id;
use super::types::{SharedLogicalDevice, SharedMetalSubmissionContext, TimelineWaiter};
use crate::backend::submission_worker::{allocate_timeline_value, PendingSubmit};
use crate::timeline::TimelineValue;
use ::metal as mtl;
use anyhow::Result;
use block::ConcreteBlock;
use objc::rc::autoreleasepool;
use objc::{msg_send, sel, sel_impl};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

/// Host-observed timeline waits and deferred CPU writes resolved at enqueue time.
pub(super) struct MetalHostSidecar {
    pub host_observed: Vec<(TimelineWaiter, TimelineValue)>,
    pub deferred_writes: Vec<MetalDeferredHostWrite>,
}

/// Deferred CPU write with the buffer's logical size captured at enqueue.
///
/// Bounds are checked against [`Self::logical_size`] (not `MTLBuffer::length()`), using
/// checked arithmetic so a wrapping `offset + len` cannot bypass the guard and feed
/// `ptr.add` an invalid offset from safe Rust.
pub(super) struct MetalDeferredHostWrite {
    pub buffer: mtl::Buffer,
    pub offset: u64,
    /// API-visible size from [`super::types::BufferState::size`] at enqueue.
    pub logical_size: u64,
    pub data: Arc<[u8]>,
}

fn apply_host_sidecar_before_gpu(sidecar: &MetalHostSidecar) -> Result<()> {
    if sidecar.host_observed.is_empty() && sidecar.deferred_writes.is_empty() {
        return Ok(());
    }
    let _tz = crate::tracy_zone!("goldy.submit_worker.mtl.apply_host_sidecar_before_gpu");
    for (waiter, value) in &sidecar.host_observed {
        if !waiter.wait_until(*value, std::time::Duration::from_secs(120)) {
            anyhow::bail!("host-observed wait timed out waiting for timeline value {value}");
        }
    }
    for w in &sidecar.deferred_writes {
        let end = w.offset.checked_add(w.data.len() as u64).ok_or_else(|| {
            anyhow::anyhow!(
                "deferred host write: offset+len overflow (offset={}, len={})",
                w.offset,
                w.data.len()
            )
        })?;
        if end > w.logical_size {
            anyhow::bail!(
                "deferred host write: write exceeds logical buffer size (offset={}, len={}, logical_size={})",
                w.offset,
                w.data.len(),
                w.logical_size
            );
        }
        let offset_usize = usize::try_from(w.offset)
            .map_err(|_| anyhow::anyhow!("deferred host write: offset {} does not fit usize", w.offset))?;
        if w.buffer.storage_mode() == mtl::MTLStorageMode::Private {
            anyhow::bail!("deferred host write: buffer is Private and has no CPU mapping");
        }
        let ptr = w.buffer.contents();
        if ptr.is_null() {
            anyhow::bail!("deferred host write: MTLBuffer contents() returned null");
        }
        unsafe {
            std::ptr::copy_nonoverlapping(w.data.as_ptr(), ptr.add(offset_usize) as *mut u8, w.data.len());
        }
    }
    Ok(())
}

pub(super) fn preallocate_device_timeline(ld: &SharedLogicalDevice) -> TimelineValue {
    let v = allocate_timeline_value(&ld.timeline_next);
    ld.timeline_scheduled_max.fetch_max(v, Ordering::Relaxed);
    v
}

fn track_in_flight_cb(
    sc_arc: &SharedMetalSubmissionContext,
    signal_value: TimelineValue,
    command_buffer: &mtl::CommandBuffer,
) -> Arc<crate::context::GpuTimingAccumulator> {
    let mut sc = sc_arc.lock().unwrap();
    sc.in_flight_command_buffers
        .push_back((signal_value, command_buffer.to_owned()));
    super::drain_completed_cbs(&mut sc);
    Arc::clone(&sc.gpu_timing)
}

fn untrack_in_flight_cb(sc_arc: &SharedMetalSubmissionContext, signal_value: TimelineValue) {
    let mut sc = sc_arc.lock().unwrap();
    if sc
        .in_flight_command_buffers
        .back()
        .is_some_and(|(tv, _)| *tv == signal_value)
    {
        sc.in_flight_command_buffers.pop_back();
    }
}

struct MetalCommitPendingSubmit {
    logical_device: SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    gpu_timing: Option<Arc<crate::context::GpuTimingAccumulator>>,
    host_sidecar: MetalHostSidecar,
    log_kind: &'static str,
    api_log_commit: bool,
    compute_commit_instant: Option<Instant>,
}

impl PendingSubmit for MetalCommitPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        autoreleasepool(|| {
            let _tz = crate::tracy_zone!("goldy.submit_worker.mtl.commit", self.log_kind);
            // Match DX12/Vulkan: host-observed waits + deferred writes run *before*
            // taking `queue_lock`. A stuck 120s wait must not pin the device queue and
            // block presents; failure leaves the timeline unsignaled via worker error.
            apply_host_sidecar_before_gpu(&self.host_sidecar)?;
            let command_buffer_ref = self.command_buffer.as_ref();
            let _queue_guard = self.logical_device.queue_lock.lock().unwrap();
            if self.api_log_commit && super::api_log::enabled() {
                super::api_log::log_commit(self.signal_value);
            }
            let signal_value = self.signal_value;
            let waiter = self.waiter.clone();
            let gpu_timing = self.gpu_timing;
            let log_kind = self.log_kind;
            let commit_instant = self.compute_commit_instant;
            let stall_trace = std::env::var_os("GOLDY_STALL_TRACE").is_some();
            let t_commit_exec = Instant::now();
            let handler = ConcreteBlock::new(move |cb: &mtl::CommandBufferRef| {
                let status = cb.status();
                if status != mtl::MTLCommandBufferStatus::Completed {
                    let description = super::compute::read_command_buffer_error_description(cb);
                    tracing::error!(
                        "GPU command buffer ({log_kind}, timeline={signal_value}) finished with status={status:?}: {description}"
                    );
                }
                let need_gpu_times = stall_trace
                    || gpu_timing.is_some()
                    || commit_instant.is_some()
                    || crate::gpu_profiler::gpu_profile_enabled();
                if need_gpu_times {
                    let (gpu_start, gpu_end): (f64, f64) = unsafe {
                        (
                            msg_send![cb, GPUStartTime],
                            msg_send![cb, GPUEndTime],
                        )
                    };
                    if let Some(ref timing) = gpu_timing {
                        timing.record_interval_secs(gpu_start, gpu_end);
                    }
                    let gpu_ms = (gpu_end - gpu_start) * 1000.0;
                    if stall_trace {
                        let wall_ms = t_commit_exec.elapsed().as_secs_f64() * 1000.0;
                        eprintln!(
                            "[STALL_TRACE] cb_done kind={log_kind} sig={signal_value} \
                             wall={wall_ms:.2}ms gpu={gpu_ms:.2}ms gpu_start={gpu_start:.6} gpu_end={gpu_end:.6}"
                        );
                    }
                    if let Some(start) = commit_instant {
                        let cpu_lifetime = start.elapsed();
                        tracing::debug!(
                            "[mtl.cb_done] kind={log_kind} signal_value={signal_value} commit_to_complete={cpu_lifetime:?} gpu_exec={gpu_ms:.3}ms"
                        );
                    }
                    if crate::gpu_profiler::gpu_profile_enabled() {
                        crate::gpu_profiler::log_cb_timing("metal", signal_value, gpu_ms);
                    }
                }
                waiter.signal(signal_value);
            })
            .copy();
            command_buffer_ref.add_completed_handler(&handler);
            command_buffer_ref.encode_signal_event(self.timeline_event.as_ref(), signal_value);
            tracing::debug!(
                "[mtl.cb_commit] kind={} signal_value={signal_value} queue=command_queue",
                self.log_kind
            );
            {
                let _commit = crate::tracy_zone!("goldy.submit_worker.mtl.execute_and_signal");
                let t_c = Instant::now();
                command_buffer_ref.commit();
                if stall_trace {
                    let c_ms = t_c.elapsed().as_secs_f64() * 1000.0;
                    eprintln!(
                        "[STALL_TRACE] cb_commit kind={} sig={signal_value} commit_call={c_ms:.2}ms",
                        self.log_kind
                    );
                }
            }

            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_metal_commit(
    ld: &SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    host_sidecar: MetalHostSidecar,
    sc_arc: Option<SharedMetalSubmissionContext>,
    log_kind: &'static str,
    api_log_commit: bool,
    compute_commit_instant: Option<Instant>,
) -> Result<()> {
    ld.submission_worker.check_error()?;
    let gpu_timing = sc_arc
        .as_ref()
        .map(|sc| track_in_flight_cb(sc, signal_value, &command_buffer));
    // A commit with no host-side wait or write cannot block, so with nothing queued
    // ahead of it the caller commits it and the GPU starts without a thread handoff.
    let inline = host_sidecar.host_observed.is_empty()
        && host_sidecar.deferred_writes.is_empty()
        && ld.submission_worker.is_idle();
    let work = Box::new(MetalCommitPendingSubmit {
        logical_device: std::sync::Arc::clone(ld),
        command_buffer,
        signal_value,
        timeline_event,
        waiter,
        gpu_timing,
        host_sidecar,
        log_kind,
        api_log_commit,
        compute_commit_instant,
    });
    let submitted = if inline {
        ld.submission_worker.execute_immediately(signal_value, work)
    } else {
        ld.submission_worker.enqueue(signal_value, work)
    };
    match submitted {
        Ok(()) => Ok(()),
        Err(e) => {
            if let Some(ref sc_arc) = sc_arc {
                untrack_in_flight_cb(sc_arc, signal_value);
            }
            Err(e)
        }
    }
}

struct MetalPresentPendingSubmit {
    logical_device: SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    gpu_timing: Arc<crate::context::GpuTimingAccumulator>,
    surface: SurfaceHandle,
    drawable_ptr: usize,
    return_image: Option<u32>,
    signal_queue_present: std::sync::Arc<crate::signal::SignalQueue>,
    return_pending: std::sync::Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
}

impl PendingSubmit for MetalPresentPendingSubmit {
    fn execute(self: Box<Self>) -> Result<()> {
        autoreleasepool(|| {
            let _tz = crate::tracy_zone!("goldy.submit_worker.mtl.present");

            let command_buffer = self.command_buffer.as_ref();
            let _queue_guard = self.logical_device.queue_lock.lock().unwrap();
            let signal_value = self.signal_value;
            let drawable_ptr = self.drawable_ptr as id;
            let drawable_ref: &mtl::DrawableRef = unsafe { &*(drawable_ptr as *const mtl::DrawableRef) };

            command_buffer.encode_signal_event(self.timeline_event.as_ref(), signal_value);
            let return_image = self.return_image;
            let surface = self.surface;
            let signal_queue_present = std::sync::Arc::clone(&self.signal_queue_present);
            let return_pending = std::sync::Arc::clone(&self.return_pending);
            let waiter = self.waiter.clone();
            let gpu_timing = self.gpu_timing;
            let handler = ConcreteBlock::new(move |cb: &mtl::CommandBufferRef| {
                let (gpu_start, gpu_end): (f64, f64) =
                    unsafe { (msg_send![cb, GPUStartTime], msg_send![cb, GPUEndTime]) };
                gpu_timing.record_interval_secs(gpu_start, gpu_end);
                waiter.signal(signal_value);
                if let Some(idx) = return_image {
                    signal_queue_present.push(crate::signal::Signal::SwapchainReturned { image_index: idx });
                    if let Ok(mut pending) = return_pending.lock() {
                        pending.push((surface, idx));
                    }
                }
            })
            .copy();
            command_buffer.add_completed_handler(&handler);
            command_buffer.present_drawable(drawable_ref);
            if super::api_log::enabled() {
                super::api_log::log_present_drawable(signal_value);
            }
            {
                let _commit = crate::tracy_zone!("goldy.submit_worker.mtl.execute_and_signal");
                command_buffer.commit();
            }

            unsafe {
                let (): () = msg_send![drawable_ptr, release];
            }

            Ok(())
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enqueue_metal_present(
    ld: &SharedLogicalDevice,
    command_buffer: mtl::CommandBuffer,
    signal_value: TimelineValue,
    timeline_event: mtl::SharedEvent,
    waiter: TimelineWaiter,
    sc_arc: SharedMetalSubmissionContext,
    surface: SurfaceHandle,
    drawable_ptr: usize,
    return_image: Option<u32>,
    signal_queue_present: std::sync::Arc<crate::signal::SignalQueue>,
    return_pending: std::sync::Arc<std::sync::Mutex<Vec<(SurfaceHandle, u32)>>>,
) -> Result<()> {
    ld.timeline_scheduled_max.fetch_max(signal_value, Ordering::Relaxed);
    ld.submission_worker.check_error()?;
    let gpu_timing = track_in_flight_cb(&sc_arc, signal_value, &command_buffer);
    match ld.submission_worker.enqueue(
        signal_value,
        Box::new(MetalPresentPendingSubmit {
            logical_device: std::sync::Arc::clone(ld),
            command_buffer,
            signal_value,
            timeline_event,
            waiter,
            gpu_timing,
            surface,
            drawable_ptr,
            return_image,
            signal_queue_present,
            return_pending,
        }),
    ) {
        Ok(()) => Ok(()),
        Err(e) => {
            untrack_in_flight_cb(&sc_arc, signal_value);
            Err(e)
        }
    }
}
