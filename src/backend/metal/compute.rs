//! Compute pipeline and dispatch logic.

use super::super::shared;
use super::super::{
    ComputePipelineHandle, ContextHandle, DeviceHandle, GpuCommand, GraphCommand, RenderCommand, ShaderHandle,
    SubmitSync,
};
use super::staging::TextureStagingEntry;
use super::types::MetalSlotKey;
use super::types::RESOURCE_SLOT_BUFFER;
use super::types::{ComputePipelineState, MetalState, PushLayout};
use crate::slang::parse_numthreads;
use crate::slang::SlangStage;
use crate::tracy_zone;
use std::borrow::Borrow;
use std::sync::Arc;

/// Fallback workgroup size used when a compute shader's `[numthreads]` annotation
/// cannot be parsed. Matches the Metal/Slang default used elsewhere in the codebase.
const DEFAULT_WORKGROUP: [u32; 3] = [64, 1, 1];
use crate::timeline::TimelineValue;
use crate::types::{BufferFlags, BufferKind, ResourceCategory};
use objc::rc::autoreleasepool;

/// True when this submission records GPU encoder work beyond CPU-only `WriteBuffer` nodes.
///
/// CPU-mapped `WriteBuffer` fast paths are only sound when a dispatch (or other GPU
/// command) in the *same* command buffer follows the write. Upload-only submissions
/// must use the blit slow path so a later submission on the queue observes the data.
fn submission_has_gpu_encoder_work<C: Borrow<GpuCommand>>(commands: &[C]) -> bool {
    commands.iter().any(|c| {
        !matches!(
            c.borrow(),
            GpuCommand::WriteBuffer { .. } | GpuCommand::FrameTableStaging { .. } | GpuCommand::ResourceBarrier { .. }
        )
    })
}

fn metal_slot_key_from_category(cat: ResourceCategory, index: u32) -> Option<MetalSlotKey> {
    match cat {
        ResourceCategory::Scattered => Some(MetalSlotKey::StorageBuffer(index)),
        ResourceCategory::Broadcast => Some(MetalSlotKey::UniformBuffer(index)),
        ResourceCategory::Texture => Some(MetalSlotKey::Texture(index)),
        ResourceCategory::StorageImage => Some(MetalSlotKey::StorageImage(index)),
        ResourceCategory::Sampler => None,
        ResourceCategory::Accel => Some(MetalSlotKey::Accel(index)),
    }
}

fn collect_metal_slots_from_raw_bind(indices: &[u32], categories: &[Option<ResourceCategory>]) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    for (i, &idx) in indices.iter().enumerate() {
        if let Some(Some(cat)) = categories.get(i) {
            if let Some(key) = metal_slot_key_from_category(*cat, idx) {
                slots.push(key);
            }
        }
    }
    slots
}

fn collect_metal_slots_from_graph_commands(state: &MetalState, commands: &[GraphCommand]) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_compute_pipeline = None;
    let mut current_render_pipeline = None;
    for gc in commands {
        match gc {
            GraphCommand::Compute(cmd) => {
                collect_metal_slots_from_gpu_command(state, cmd, &mut current_compute_pipeline, &mut slots);
            }
            GraphCommand::Render {
                commands: render_cmds, ..
            } => {
                for rc in render_cmds {
                    match rc {
                        RenderCommand::SetPipeline(p) | RenderCommand::SetMeshPipeline(p) => {
                            current_render_pipeline = Some(*p)
                        }
                        RenderCommand::BindResources { buffers: buf_handles } => {
                            for h in buf_handles {
                                if let Some(buf) = state.buffers.get(h) {
                                    slots.push(MetalSlotKey::from_buffer(buf.access, buf.arg_buffer_index));
                                }
                            }
                        }
                        RenderCommand::BindResourcesRaw { indices, .. } => {
                            if let Some(h) = current_render_pipeline {
                                if let Some(p) = state.pipelines.get(&h) {
                                    slots.extend(collect_metal_slots_from_raw_bind(
                                        indices,
                                        &p.push_constant_categories,
                                    ));
                                }
                            }
                        }
                        RenderCommand::BindResourcesTyped { handles } => {
                            for h in handles {
                                if let Some(key) = metal_slot_key_from_category(h.category(), h.index()) {
                                    slots.push(key);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    slots
}

fn graph_slot_set(state: &MetalState, commands: &[GraphCommand]) -> Arc<[MetalSlotKey]> {
    let mut slots = collect_metal_slots_from_graph_commands(state, commands);
    slots.sort_unstable();
    slots.dedup();
    slots.into()
}

fn collect_metal_slots_from_gpu_commands(state: &MetalState, commands: &[GpuCommand]) -> Vec<MetalSlotKey> {
    let mut slots = Vec::new();
    let mut current_pipeline = None;
    for cmd in commands {
        collect_metal_slots_from_gpu_command(state, cmd, &mut current_pipeline, &mut slots);
    }
    slots
}

fn collect_metal_slots_from_gpu_command(
    state: &MetalState,
    cmd: &GpuCommand,
    current_pipeline: &mut Option<ComputePipelineHandle>,
    slots: &mut Vec<MetalSlotKey>,
) {
    match cmd {
        GpuCommand::SetPipeline(p) => *current_pipeline = Some(*p),
        GpuCommand::BindResourcesRaw { indices, .. } => {
            if let Some(h) = *current_pipeline {
                if let Some(p) = state.compute_pipelines.get(&h) {
                    slots.extend(collect_metal_slots_from_raw_bind(indices, &p.push_constant_categories));
                }
            }
        }
        _ => {}
    }
}

fn remove_retained_graph(state: &MetalState, ctx: ContextHandle, key: u64) -> Option<super::types::MetalRetainedGraph> {
    let device_handle = super::context::context_device(state, ctx);
    let removed = state.contexts.get(&ctx)?.lock().unwrap().retained_graphs.remove(&key);
    if let Some(graph) = removed {
        if let Some(device) = state.devices.get(&device_handle) {
            let mut registry = device.descriptors.lock().unwrap();
            let last_seq = graph.last_submitted_seq.load(Ordering::Relaxed);
            if last_seq > 0 {
                registry.record_slot_usage(ctx, last_seq, graph.used_slots.iter().copied());
            }
            registry.unpin_retained_slots(graph.used_slots.iter().copied());
            drop(registry);
            if let Some(row) = graph.persistent_row {
                super::frame_table::free_persistent_row_for_device(device, row);
            }
        }
        Some(graph)
    } else {
        None
    }
}

/// Evict every retained graph on `device` whose baked bindless slots intersect `slots`.
///
/// Called when a buffer/texture is destroyed so retained-CB pins do not block deferred
/// free, and so schemes cannot silently replay against a dead resource.
pub(super) fn evict_retained_graphs_using_slots(
    state: &MetalState,
    device: DeviceHandle,
    slots: &[super::types::MetalSlotKey],
) {
    if slots.is_empty() {
        return;
    }
    let slot_set: std::collections::HashSet<_> = slots.iter().copied().collect();
    let mut to_evict: Vec<(ContextHandle, u64)> = Vec::new();
    for (&ctx, sc_arc) in &state.contexts {
        if super::context::context_device(state, ctx) != device {
            continue;
        }
        let sc = sc_arc.lock().unwrap();
        for (&key, graph) in &sc.retained_graphs {
            if graph.used_slots.iter().any(|s| slot_set.contains(s)) {
                to_evict.push((ctx, key));
            }
        }
    }
    for (ctx, key) in to_evict {
        let _ = remove_retained_graph(state, ctx, key);
    }
}

/// Encode GPU-side waits on producer-context shared events before consumer work.
fn apply_cpu_epoch_waits(state: &MetalState, sync: Option<&SubmitSync>) -> Result<()> {
    let Some(s) = sync else {
        return Ok(());
    };
    if s.cpu_waits.is_empty() {
        return Ok(());
    }
    for epoch in &s.cpu_waits {
        let waiter = state
            .contexts
            .get(&epoch.context)
            .with_context(|| format!("cross-submit cpu wait: unknown producer context {:?}", epoch.context))?
            .lock()
            .unwrap()
            .timeline_waiter
            .clone();
        if !waiter.wait_until(epoch.value, std::time::Duration::from_secs(120)) {
            anyhow::bail!(
                "cross-submit cpu wait timed out waiting for context {:?} value {}",
                epoch.context,
                epoch.value
            );
        }
    }
    Ok(())
}

/// Resolve host-observed waits and deferred CPU writes for the submission worker.
///
/// **Enqueue-time resolution:** Metal binds `BufferHandle → mtl::Buffer` here on the
/// render/submit-enqueue thread and ships owned `MTLBuffer` refs in the sidecar. DX12
/// instead keeps `BufferHandle`s and re-resolves `cpu_writable_upload_mapped` at execute
/// time on the worker. If a buffer is physically reallocated between enqueue and commit,
/// Metal therefore writes the *old* allocation — consistent with the command buffer that
/// was recorded against those handles, but a semantic divergence from DX12's execute-time
/// lookup.
fn resolve_host_sidecar(
    state: &MetalState,
    sync: Option<&SubmitSync>,
) -> Result<super::pending_submit::MetalHostSidecar> {
    let Some(s) = sync else {
        return Ok(super::pending_submit::MetalHostSidecar {
            host_observed: Vec::new(),
            deferred_writes: Vec::new(),
        });
    };
    let mut host_observed = Vec::with_capacity(s.host_observed_waits.len());
    for epoch in &s.host_observed_waits {
        let waiter = state
            .contexts
            .get(&epoch.context)
            .with_context(|| format!("host-observed wait: unknown producer context {:?}", epoch.context))?
            .lock()
            .unwrap()
            .timeline_waiter
            .clone();
        host_observed.push((waiter, epoch.value));
    }
    let mut deferred_writes = Vec::with_capacity(s.deferred_host_writes.len());
    for w in &s.deferred_host_writes {
        let buffer_state = state
            .buffers
            .get(&w.buffer)
            .with_context(|| format!("deferred host write: invalid buffer handle {}", w.buffer))?;
        // Align with DX12's `cpu_writable_upload_mapped` gate: only CPU_WRITABLE staging.
        if !buffer_state.flags.contains(BufferFlags::CPU_WRITABLE) {
            anyhow::bail!("deferred host write requires CPU_WRITABLE buffer (handle={})", w.buffer);
        }
        let end = w.offset.checked_add(w.data.len() as u64).ok_or_else(|| {
            anyhow::anyhow!(
                "deferred host write: offset+len overflow (handle={}, offset={}, len={})",
                w.buffer,
                w.offset,
                w.data.len()
            )
        })?;
        if end > buffer_state.size {
            anyhow::bail!(
                "deferred host write exceeds logical buffer size (handle={}, offset={}, len={}, size={})",
                w.buffer,
                w.offset,
                w.data.len(),
                buffer_state.size
            );
        }
        deferred_writes.push(super::pending_submit::MetalDeferredHostWrite {
            buffer: buffer_state.buffer.clone(),
            offset: w.offset,
            logical_size: buffer_state.size,
            data: Arc::clone(&w.data),
        });
    }
    Ok(super::pending_submit::MetalHostSidecar {
        host_observed,
        deferred_writes,
    })
}

fn encode_wait_for_epochs(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    sync: Option<&SubmitSync>,
) -> Result<()> {
    apply_cpu_epoch_waits(state, sync)?;
    let Some(s) = sync else {
        return Ok(());
    };
    for epoch in &s.waits {
        let producer_event = state
            .contexts
            .get(&epoch.context)
            .with_context(|| format!("cross-submit wait: unknown producer context {:?}", epoch.context))?
            .lock()
            .unwrap()
            .timeline_event
            .clone();
        command_buffer.encode_wait_for_event(producer_event.as_ref(), epoch.value);
    }
    Ok(())
}

fn buffer_stride_for_arg_index(state: &MetalState, index: u32, cat: ResourceCategory) -> Option<u32> {
    let expected_kind = match cat {
        ResourceCategory::Scattered => BufferKind::Scattered,
        ResourceCategory::Broadcast => BufferKind::Broadcast,
        _ => return None,
    };
    state
        .buffers
        .values()
        .find(|b| {
            !b.is_withdraw_staging && !b.is_deposit_staging && b.arg_buffer_index == index && b.access == expected_kind
        })
        .and_then(|b| b.element_stride)
}
use anyhow::{Context, Result};
use metal as mtl;
use mtl::{MTLBlitOption, MTLOrigin, MTLSize};
use objc::{msg_send, sel, sel_impl};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// Submit counter for `goldy::diag::mem` throttling.
static MEM_DIAG_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Cadence for `goldy::diag::mem` snapshots. Reads `GOLDY_MEM_CADENCE` once, defaults to 60.
fn mem_diag_cadence() -> u64 {
    static CADENCE: OnceLock<u64> = OnceLock::new();
    *CADENCE.get_or_init(|| {
        std::env::var("GOLDY_MEM_CADENCE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(60)
    })
}

fn maybe_log_mem_diag(ld: &super::types::LogicalDevice) {
    if tracing::enabled!(target: "goldy::diag::mem", tracing::Level::INFO) {
        let n = MEM_DIAG_COUNTER.fetch_add(1, Ordering::Relaxed);
        if n.is_multiple_of(mem_diag_cadence()) {
            let mib = ld.device.current_allocated_size() / (1024 * 1024);
            let ha = ld.heap_allocator.lock().unwrap();
            let heap_primary_mib = ha.primary_size() / (1024 * 1024);
            let heap_overflow = ha.overflow_count();
            let heap_hwm_mib = ha.high_water_mark() / (1024 * 1024);
            tracing::info!(
                target: "goldy::diag::mem",
                metal_current_allocated_mib = mib,
                heap_primary_mib,
                heap_overflow,
                heap_hwm_mib,
                "metal-alloc"
            );
        }
    }
}

/// Pre-scan a `GpuCommand` slice and return a compact submit summary for logging.
///
/// Collects the unique sequence of pipeline names (in order of first appearance)
/// and counts total dispatch calls. Used by `submit` / `submit_graph` when
/// `goldy::diag::submit` is enabled in `RUST_LOG`.
fn summarise_commands<'a>(commands: impl Iterator<Item = &'a super::super::GpuCommand>) -> (usize, Vec<&'a str>) {
    let mut dispatch_count = 0usize;
    let mut pipeline_names: Vec<&'a str> = Vec::new();
    let mut pending_label: Option<&str> = None;
    for cmd in commands {
        match cmd {
            super::super::GpuCommand::SetPipeline(_) => {
                // label is attached to the following Dispatch; reset pending
                pending_label = None;
            }
            super::super::GpuCommand::Dispatch { label, .. }
            | super::super::GpuCommand::DispatchIndirect { label, .. }
            | super::super::GpuCommand::DispatchBatch { label, .. } => {
                dispatch_count += match cmd {
                    super::super::GpuCommand::DispatchBatch { count, .. } => *count as usize,
                    _ => 1,
                };
                if let Some(name) = label.as_deref().or(pending_label) {
                    if !pipeline_names.contains(&name) {
                        pipeline_names.push(name);
                    }
                }
                pending_label = None;
            }
            _ => {}
        }
    }
    (dispatch_count, pipeline_names)
}

/// Compile a compute shader stage (if uncached) and build its `MTLComputePipelineState`
/// off the backend lock.
pub(super) fn prepare_unlocked(
    state: &MetalState,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Option<crate::backend::UnlockedComputePrepare> {
    struct ComputeCompileInputs {
        slang_source: String,
        search_paths: Vec<String>,
        defines: Vec<(String, String)>,
        layout_checks: Vec<crate::slang::OwnedLayoutCheck>,
        optimization_level: crate::types::OptimizationLevel,
    }

    let shader = state.shaders.get(&compute_shader)?;
    if shader.stage_slot_remaps.contains_key(&SlangStage::Compute) {
        return None;
    }
    let ld = state.devices.get(&shader.device_handle)?;
    let mtl_dev = ld.device.clone();
    let supports_raytracing = ld.device.supports_raytracing();
    let compiler = state.slang_compiler.clone();
    let existing_library = shader.compute_library.clone();
    let shader_debug_name = debug_name
        .map(str::to_owned)
        .unwrap_or_else(|| format!("compute_shader#{compute_shader}"));

    let compile_inputs = if existing_library.is_none() {
        Some(ComputeCompileInputs {
            slang_source: shader.slang_source.clone(),
            search_paths: shader.search_paths.clone(),
            defines: shader.defines.clone(),
            layout_checks: shader.layout_checks.clone(),
            optimization_level: shader.optimization_level,
        })
    } else {
        None
    };

    Some(Box::new(move || {
        autoreleasepool(|| {
            let (compiled_library, reflection, clear_layout_checks) = if let Some(inputs) = compile_inputs {
                let compiler = match compiler {
                    Some(c) => c,
                    None => Arc::new(crate::slang::SlangCompiler::new().context("Failed to create Slang compiler")?),
                };
                let search_path_refs: Vec<&str> = inputs.search_paths.iter().map(String::as_str).collect();
                let mut extra_defines: Vec<(&str, &str)> =
                    inputs.defines.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                if extra_defines.iter().all(|(k, _)| *k != "GOLDY_RAY_QUERY") && supports_raytracing {
                    extra_defines.push(("GOLDY_RAY_QUERY", "1"));
                }
                let compile_desc = shared::ShaderStageCompileDesc {
                    slang_source: &inputs.slang_source,
                    search_paths: &search_path_refs,
                    entry_point: "cs_main",
                    stage: SlangStage::Compute,
                    extra_defines: &extra_defines,
                    layout_checks: &inputs.layout_checks,
                    optimization_level: inputs.optimization_level,
                };
                let (library, reflection) =
                    super::shader::compile_stage_with_reflection(&compiler, &mtl_dev, &compile_desc)?;
                let reflection = reflection.map(|mut r| {
                    if r.push_constant_categories.is_empty() {
                        r.push_constant_categories =
                            crate::slang::virtual_main::extract_push_constant_categories(&inputs.slang_source);
                    }
                    r
                });
                (Some(library), reflection, !inputs.layout_checks.is_empty())
            } else {
                (None, None, false)
            };

            let library_ref = compiled_library
                .as_ref()
                .or(existing_library.as_ref())
                .expect("compute library must exist");
            library_ref.set_label(&shader_debug_name);

            let function = library_ref
                .get_function("cs_main", None)
                .map_err(|e| anyhow::anyhow!("Failed to get compute function: {}", e))?;
            function.set_label(&shader_debug_name);

            let desc = mtl::ComputePipelineDescriptor::new();
            desc.set_label(&shader_debug_name);
            desc.set_compute_function(Some(&function));
            let pipeline = mtl_dev
                .new_compute_pipeline_state(&desc)
                .map_err(|e| anyhow::anyhow!("Failed to create compute pipeline: {}", e))?;

            Ok(Box::new(super::types::PreparedComputePipeline {
                library: compiled_library,
                reflection,
                clear_layout_checks,
                pipeline,
                shader_debug_name,
            }) as Box<dyn std::any::Any + Send>)
        })
    }))
}

/// Create a compute pipeline.
pub(super) fn create(
    state: &mut MetalState,
    device_handle: DeviceHandle,
    compute_shader: ShaderHandle,
    debug_name: Option<&str>,
) -> Result<ComputePipelineHandle> {
    let prepared = state.prepared_compute_pipelines.remove(&compute_shader);
    let (pipeline, shader_debug_name) = if let Some(prepared) = prepared {
        state.devices.get(&device_handle).context("Invalid device handle")?;
        let shader = state
            .shaders
            .get_mut(&compute_shader)
            .context("Invalid compute shader")?;
        if shader.compute_library.is_none() {
            shader.compute_library = prepared.library;
        }
        if shader.reflection.is_none() {
            shader.reflection = prepared.reflection;
        }
        if prepared.clear_layout_checks {
            shader.layout_checks.clear();
        }
        (prepared.pipeline, prepared.shader_debug_name)
    } else {
        super::shader::ensure_stage_compiled(state, compute_shader, SlangStage::Compute)?;

        let logical_device = state.devices.get(&device_handle).context("Invalid device handle")?;
        let shader = state.shaders.get(&compute_shader).context("Invalid compute shader")?;

        let library = shader
            .compute_library
            .as_ref()
            .expect("compute library must be compiled before pipeline creation");

        let shader_debug_name = debug_name
            .map(str::to_owned)
            .unwrap_or_else(|| format!("compute_shader#{compute_shader}"));

        library.set_label(&shader_debug_name);

        let function = library
            .get_function("cs_main", None)
            .map_err(|e| anyhow::anyhow!("Failed to get compute function: {}", e))?;
        function.set_label(&shader_debug_name);

        // Build via descriptor so the PSO itself carries the human-readable label
        // (visible in Instruments / Xcode Metal Debugger).
        let desc = mtl::ComputePipelineDescriptor::new();
        desc.set_label(&shader_debug_name);
        desc.set_compute_function(Some(&function));
        let pipeline = logical_device
            .device
            .new_compute_pipeline_state(&desc)
            .map_err(|e| anyhow::anyhow!("Failed to create compute pipeline: {}", e))?;
        (pipeline, shader_debug_name)
    };

    let shader = state.shaders.get(&compute_shader).context("Invalid compute shader")?;
    let workgroup_size = parse_numthreads(&shader.slang_source).unwrap_or_else(|| {
        tracing::warn!(
            "Could not parse [numthreads] annotation for compute shader {}; \
             using default workgroup {:?}",
            compute_shader,
            DEFAULT_WORKGROUP
        );
        DEFAULT_WORKGROUP
    });

    let (cats, strides) = shader
        .reflection
        .as_ref()
        .map(|r| (r.push_constant_categories.clone(), r.binding_element_strides.clone()))
        .unwrap_or_default();

    let handle = state.next_compute_pipeline_handle;
    state.next_compute_pipeline_handle += 1;

    state.compute_pipelines.insert(
        handle,
        ComputePipelineState {
            device_handle,
            pipeline,
            workgroup_size,
            push_constant_categories: cats,
            binding_element_strides: strides,
            shader_debug_name,
        },
    );

    tracing::debug!(
        "Created compute pipeline (handle={}, workgroup_size={:?})",
        handle,
        workgroup_size
    );
    Ok(handle)
}

/// Destroy a compute pipeline.
pub(super) fn destroy(state: &mut MetalState, pipeline_handle: ComputePipelineHandle) {
    state.compute_pipelines.remove(&pipeline_handle);
}

/// Begin a fresh compute encoder on the command buffer with heap and argument buffer bindings.
///
/// Calls `useResources:count:usage:` (batch form) on all device-owned buffers and textures
/// so Metal's hazard tracking can detect cross-encoder dependencies (e.g. compute→blit→compute).
/// `use_heap` alone provides residency but NOT hazard tracking — without per-resource
/// declarations, Metal GPU Validation rejects dispatches that touch heap-resident
/// resources via argument buffers.
///
/// Using the batched form reduces Objective-C msg_send overhead from O(N) per encoder open
/// to O(1) regardless of how many resources the device owns.
///
fn resolve_context_residency(
    state: &MetalState,
    ctx: ContextHandle,
    logical_device: &super::types::LogicalDevice,
) -> Arc<super::residency::ResidencyLists> {
    if let Some(sc_arc) = state.contexts.get(&ctx) {
        sc_arc.lock().unwrap().residency.resolve(&logical_device.residency)
    } else {
        logical_device.residency.snapshot()
    }
}

/// `pass` carries counter sample attachments when dispatch timing is on.
pub(super) fn begin_compute_encoder<'a>(
    command_buffer: &'a mtl::CommandBufferRef,
    pass: Option<&mtl::ComputePassDescriptorRef>,
    _state: &MetalState,
    logical_device: &super::types::LogicalDevice,
    residency: &super::residency::ResidencyLists,
) -> &'a mtl::ComputeCommandEncoderRef {
    super::frame_table::stage_bindless_uploads(logical_device, command_buffer);
    let encoder = match pass {
        Some(pass) => command_buffer.compute_command_encoder_with_descriptor(pass),
        None => command_buffer.new_compute_command_encoder(),
    };
    logical_device
        .heap_allocator
        .lock()
        .unwrap()
        .use_heaps_for_compute(encoder);
    logical_device
        .texture_heap
        .lock()
        .unwrap()
        .use_heaps_for_compute(encoder);

    // Safety: `_state: &MetalState` guarantees no concurrent resource-table removals can
    // release any backing Objective-C `MTLResource` referenced by `residency`.
    unsafe {
        residency.declare_for_compute(encoder);
    }

    // Frame-table device table (not in state.buffers).  Selector is intentionally
    // omitted: Metal shaders use absolute offsets via `_reserved[0]`, not the selector.
    const _: () = assert!(std::mem::size_of::<&mtl::ResourceRef>() == std::mem::size_of::<usize>());
    {
        let ft = logical_device.frame_table.lock().unwrap();
        let tbl_ref: &mtl::BufferRef = ft.table_buffer();
        let tbl_res = unsafe { std::mem::transmute::<&mtl::BufferRef, &mtl::ResourceRef>(tbl_ref) };
        encoder.use_resources(&[tbl_res], mtl::MTLResourceUsage::Read);
    }

    encoder.set_buffer(0, Some(logical_device.gpu_argument_buffer()), 0);
    encoder
}

/// Guard that ensures Metal command encoders are ended on all exit paths
/// (including early `?` returns). Metal asserts at dealloc time if an encoder
/// was never ended, so this prevents crashes on error paths.
pub(super) struct EncoderGuard<'a> {
    pub(super) compute: Option<&'a mtl::ComputeCommandEncoderRef>,
    pub(super) blit: Option<&'a mtl::BlitCommandEncoderRef>,
}

impl Drop for EncoderGuard<'_> {
    fn drop(&mut self) {
        if let Some(enc) = self.blit.take() {
            enc.end_encoding();
        }
        if let Some(enc) = self.compute.take() {
            enc.end_encoding();
        }
    }
}

/// Record compute commands to a command buffer (shared by submit and dispatch).
///
/// Uses a **single-pass** structure that lazily transitions between blit and
/// compute encoders as needed. Consecutive blit commands (clears, uploads)
/// share one blit encoder; consecutive compute commands share one compute
/// encoder. When a command of the other type is encountered, the active
/// encoder is ended before the new one begins. Metal guarantees sequential
/// execution of encoders within a command buffer, so this preserves the
/// caller's intended ordering (e.g. dispatch → clear → dispatch).
///
/// `belt_slices` and `texture_scratches` are pre-staged data produced by
/// [`stage_uploads`].  `belt_idx` and `tex_idx` are advanced in-place so
/// callers that invoke this function multiple times (e.g. `submit_graph`)
/// can share a single staging pre-pass across all compute batches.
///
/// `gpu_idle` must equal `last_committed_timeline.map(|l| signaled >= l).unwrap_or(true)`
/// as computed by the caller before the pre-pass.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_commands_to_buffer<C: Borrow<GpuCommand>>(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    logical_device: &super::types::LogicalDevice,
    residency: &super::residency::ResidencyLists,
    commands: &[C],
    belt_slices: &[(mtl::Buffer, u64)],
    texture_scratches: &[TextureStagingEntry],
    belt_idx: &mut usize,
    tex_idx: &mut usize,
    gpu_idle: bool,
    prologue_row: Option<u32>,
    accel_uploads: &mut Vec<mtl::Buffer>,
) -> Result<()> {
    let mut guard = EncoderGuard {
        compute: None,
        blit: None,
    };
    let mut current_pipeline: Option<&ComputePipelineState> = None;
    let debug_groups = super::metal_capture::debug_groups();

    // Set to true once any GPU command (blit or compute) has been recorded
    // into the current command buffer. The WriteBuffer CPU memcpy fast path
    // must be skipped when this is true, because prior recorded commands
    // (e.g. ClearBuffer fill_buffer) haven't executed yet and would overwrite
    // the memcpy result when the command buffer is later committed.
    let mut has_recorded_gpu_work = false;

    // Tracks which buffer/texture handles have been touched in the current blit
    // encoder session. Metal does not guarantee ordering between two blit ops on
    // the same resource within one encoder (e.g. fill_buffer → copy_from_buffer on
    // the same buffer). We end+reopen the encoder only when the incoming command
    // targets a handle already touched in this session; distinct-handle blit ops
    // share the encoder and avoid the per-command encoder-open overhead.
    let mut blit_touched_bufs: Vec<super::BufferHandle> = Vec::new();
    let mut blit_touched_texs: Vec<super::TextureHandle> = Vec::new();

    // `GOLDY_METAL_DISPATCH_TIMING`: one encoder per dispatch, so the frame-table push
    // bytes must be re-applied whenever a new encoder opens.
    let mut timer = if super::dispatch_timing::enabled() {
        let dispatches = commands
            .iter()
            .filter(|c| matches!((*c).borrow(), GpuCommand::Dispatch { .. }))
            .count();
        super::dispatch_timing::DispatchTimer::new(&logical_device.device, dispatches)
    } else {
        None
    };
    let mut last_push_bytes: Option<Vec<u8>> = None;

    macro_rules! end_compute {
        () => {
            if let Some(enc) = guard.compute.take() {
                if super::api_log::enabled() {
                    super::api_log::log_encoder_end("compute");
                }
                enc.end_encoding();
            }
        };
    }

    macro_rules! end_blit {
        () => {
            if let Some(enc) = guard.blit.take() {
                if super::api_log::enabled() {
                    super::api_log::log_encoder_end("blit");
                }
                enc.end_encoding();
            }
        };
    }

    macro_rules! ensure_compute {
        () => {
            end_blit!();
            blit_touched_bufs.clear();
            blit_touched_texs.clear();
            if guard.compute.is_none() {
                if super::api_log::enabled() {
                    super::api_log::log_encoder_open("compute");
                }
                let pass = timer.as_mut().and_then(|t| t.next_pass());
                let enc = begin_compute_encoder(command_buffer, pass.as_deref(), state, logical_device, residency);
                if let Some(pipeline) = current_pipeline {
                    enc.set_compute_pipeline_state(&pipeline.pipeline);
                }
                if let (Some(_), Some(bytes)) = (&timer, &last_push_bytes) {
                    enc.set_bytes(
                        RESOURCE_SLOT_BUFFER,
                        bytes.len() as u64,
                        bytes.as_ptr() as *const _,
                    );
                }
                guard.compute = Some(enc);
            }
            has_recorded_gpu_work = true;
        };
    }

    /// Open a new blit encoder, clearing both touched-handle sets.
    macro_rules! open_blit {
        () => {
            end_compute!();
            end_blit!();
            if super::api_log::enabled() {
                super::api_log::log_encoder_open("blit");
            }
            guard.blit = Some(command_buffer.new_blit_command_encoder());
            blit_touched_bufs.clear();
            blit_touched_texs.clear();
            has_recorded_gpu_work = true;
        };
    }

    /// Ensure a blit encoder is open, splitting only if `$buf` (a BufferHandle)
    /// has already been written in the current encoder session.
    macro_rules! ensure_blit_buf {
        ($handle:expr) => {
            if guard.blit.is_none() || blit_touched_bufs.contains(&$handle) {
                open_blit!();
            }
            blit_touched_bufs.push($handle);
        };
    }

    /// Ensure a blit encoder is open, splitting only if `$tex` (a TextureHandle)
    /// has already been written in the current encoder session.
    macro_rules! ensure_blit_tex {
        ($handle:expr) => {
            if guard.blit.is_none() || blit_touched_texs.contains(&$handle) {
                open_blit!();
            }
            blit_touched_texs.push($handle);
        };
    }

    for cmd in commands.iter().map(Borrow::borrow) {
        match cmd {
            GpuCommand::FrameTableStaging { .. } => {}
            GpuCommand::ClearBuffer { buffer, offset, size } => {
                let buf_state = state
                    .buffers
                    .get(buffer)
                    .context("ClearBuffer: invalid buffer handle")?;
                let clear_size = if *size == 0 {
                    buf_state.size.saturating_sub(*offset)
                } else {
                    *size
                };
                if clear_size > 0 {
                    ensure_blit_buf!(*buffer);
                    let range = mtl::NSRange::new(*offset, clear_size);
                    if super::api_log::enabled() {
                        super::api_log::log_fill_buffer(*buffer, clear_size);
                    }
                    guard.blit.unwrap().fill_buffer(&buf_state.buffer, range, 0);
                }
            }
            GpuCommand::WriteBuffer {
                buffer: buf_handle,
                offset,
                data,
            } => {
                let buf_state = state
                    .buffers
                    .get(buf_handle)
                    .context("WriteBuffer: invalid buffer handle")?;
                if data.is_empty() {
                    continue;
                }
                anyhow::ensure!(
                    *offset + data.len() as u64 <= buf_state.size,
                    "WriteBuffer: write exceeds buffer bounds"
                );
                // Direct CPU memcpy is safe only when (a) no previously-committed GPU
                // work is still in flight AND (b) no GPU commands have been recorded
                // into the current command buffer. Condition (b) is critical: a prior
                // ClearBuffer fill_buffer is recorded but hasn't executed; a CPU memcpy
                // here would be overwritten when the command buffer commits.
                const SMALL_WRITE_THRESHOLD: usize = 4096;
                if gpu_idle
                    && !has_recorded_gpu_work
                    && submission_has_gpu_encoder_work(commands)
                    && buf_state.placement.host_mapped()
                    && data.len() <= SMALL_WRITE_THRESHOLD
                {
                    let ptr = buf_state.buffer.contents();
                    if !ptr.is_null() {
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                data.as_ptr(),
                                (ptr as *mut u8).add(*offset as usize),
                                data.len(),
                            );
                        }
                        continue;
                    }
                }

                // Slow path: consume the pre-staged belt slice for this write.
                ensure_blit_buf!(*buf_handle);
                let (stg_buf, stg_off) = belt_slices
                    .get(*belt_idx)
                    .context("WriteBuffer: belt_slices index out of range (pre-pass mismatch)")?;
                *belt_idx += 1;
                guard
                    .blit
                    .unwrap()
                    .copy_from_buffer(stg_buf, *stg_off, &buf_state.buffer, *offset, data.len() as u64);
            }
            GpuCommand::WriteTexture {
                texture: tex_handle,
                data,
                width,
                height,
            } => {
                let tex_state = state
                    .textures
                    .get(tex_handle)
                    .context("WriteTexture: invalid texture handle")?;
                anyhow::ensure!(
                    *width == tex_state.width && *height == tex_state.height,
                    "WriteTexture: dimension mismatch"
                );
                let bpp = tex_state.format.bytes_per_pixel();
                let expected = (*width as usize) * (*height as usize) * (bpp as usize);
                anyhow::ensure!(
                    data.len() == expected,
                    "WriteTexture: expected {} bytes for {}x{}, got {}",
                    expected,
                    width,
                    height,
                    data.len()
                );
                if expected == 0 {
                    continue;
                }
                // Consume the pre-staged texture entry for this upload.
                ensure_blit_tex!(*tex_handle);
                let scratch = texture_scratches
                    .get(*tex_idx)
                    .context("WriteTexture: texture_scratches index out of range")?;
                *tex_idx += 1;
                let bytes_per_row = (*width as u64) * (bpp as u64);
                if super::api_log::enabled() {
                    super::api_log::log_write_texture(*tex_handle, *width, *height, data.len());
                }
                guard.blit.unwrap().copy_from_buffer_to_texture(
                    &scratch.buffer,
                    0,
                    bytes_per_row,
                    0,
                    MTLSize {
                        width: *width as u64,
                        height: *height as u64,
                        depth: 1,
                    },
                    &tex_state.texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    mtl::MTLBlitOption::empty(),
                );
            }
            GpuCommand::WriteTextureRegion {
                texture: tex_handle,
                x,
                y,
                width,
                height,
                data,
            } => {
                let tex_state = state
                    .textures
                    .get(tex_handle)
                    .context("WriteTextureRegion: invalid texture handle")?;
                anyhow::ensure!(
                    *x + *width <= tex_state.width && *y + *height <= tex_state.height,
                    "WriteTextureRegion: region out of bounds"
                );
                let bpp = tex_state.format.bytes_per_pixel();
                let expected = (*width as usize) * (*height as usize) * (bpp as usize);
                anyhow::ensure!(
                    data.len() == expected,
                    "WriteTextureRegion: expected {} bytes, got {}",
                    expected,
                    data.len()
                );
                if expected == 0 {
                    continue;
                }
                // Consume the pre-staged texture entry for this upload.
                ensure_blit_tex!(*tex_handle);
                let scratch = texture_scratches
                    .get(*tex_idx)
                    .context("WriteTextureRegion: texture_scratches index out of range")?;
                *tex_idx += 1;
                let bytes_per_row = (*width as u64) * (bpp as u64);
                guard.blit.unwrap().copy_from_buffer_to_texture(
                    &scratch.buffer,
                    0,
                    bytes_per_row,
                    0,
                    MTLSize {
                        width: *width as u64,
                        height: *height as u64,
                        depth: 1,
                    },
                    &tex_state.texture,
                    0,
                    0,
                    MTLOrigin {
                        x: *x as u64,
                        y: *y as u64,
                        z: 0,
                    },
                    mtl::MTLBlitOption::empty(),
                );
            }
            GpuCommand::CopyBufferToTexture {
                dst: tex_handle,
                x,
                y,
                width,
                height,
                ..
            } => {
                let tex_state = state
                    .textures
                    .get(tex_handle)
                    .context("CopyBufferToTexture: invalid texture handle")?;
                anyhow::ensure!(
                    *x + *width <= tex_state.width && *y + *height <= tex_state.height,
                    "CopyBufferToTexture: region out of bounds"
                );
                let bpp = tex_state.format.bytes_per_pixel();
                let expected = (*width as usize) * (*height as usize) * (bpp as usize);
                if expected == 0 {
                    continue;
                }
                ensure_blit_tex!(*tex_handle);
                let scratch = texture_scratches
                    .get(*tex_idx)
                    .context("CopyBufferToTexture: texture_scratches index out of range")?;
                *tex_idx += 1;
                let bytes_per_row = (*width as u64) * (bpp as u64);
                guard.blit.unwrap().copy_from_buffer_to_texture(
                    &scratch.buffer,
                    0,
                    bytes_per_row,
                    0,
                    MTLSize {
                        width: *width as u64,
                        height: *height as u64,
                        depth: 1,
                    },
                    &tex_state.texture,
                    0,
                    0,
                    MTLOrigin {
                        x: *x as u64,
                        y: *y as u64,
                        z: 0,
                    },
                    mtl::MTLBlitOption::empty(),
                );
            }
            GpuCommand::SetPipeline(handle) => {
                ensure_compute!();
                if let Some(pipeline) = state.compute_pipelines.get(handle) {
                    guard
                        .compute
                        .expect("encoder must be set after ensure_compute!()")
                        .set_compute_pipeline_state(&pipeline.pipeline);
                    current_pipeline = Some(pipeline);
                }
            }
            GpuCommand::BindResourcesRaw {
                indices: raw_indices,
                user: raw_user,
                frame_table_base,
            } => {
                ensure_compute!();
                if let Some(pipeline) = current_pipeline {
                    crate::backend::with_layout_validation(state.validation, || {
                        crate::backend::validate_raw_binding_strides(
                            raw_indices,
                            &pipeline.push_constant_categories,
                            &pipeline.binding_element_strides,
                            |idx, cat| buffer_stride_for_arg_index(state, idx, cat),
                            &pipeline.shader_debug_name,
                        )
                    })?;
                }
                let absolute_base =
                    prologue_row.unwrap_or(0) * crate::frame_table::FRAME_TABLE_ROW_STRIDE + frame_table_base;
                let mut layout = PushLayout::default();
                shared::fill_frame_table_dispatch(&mut layout, absolute_base, raw_user);
                // Metal's frame table is device-level at fixed arg slots (selector
                // unused; table at slot 1); the slots still travel via push words
                // so the shared shader preamble reads them uniformly.
                shared::set_frame_table_slots(
                    &mut layout,
                    crate::frame_table::FRAME_TABLE_SELECTOR_SLOT,
                    crate::frame_table::FRAME_TABLE_DEVICE_SLOT,
                );
                let layout_bytes = layout.as_bytes();
                guard
                    .compute
                    .expect("encoder must be set after ensure_compute!()")
                    .set_bytes(
                        RESOURCE_SLOT_BUFFER,
                        layout_bytes.len() as u64,
                        layout_bytes.as_ptr() as *const _,
                    );
                if timer.is_some() {
                    last_push_bytes = Some(layout_bytes.to_vec());
                }
            }
            GpuCommand::Dispatch {
                label,
                workgroups_x,
                workgroups_y,
                workgroups_z,
            } => {
                ensure_compute!();
                if let Some(pipeline) = current_pipeline {
                    let threads_per_group = MTLSize {
                        width: pipeline.workgroup_size[0] as u64,
                        height: pipeline.workgroup_size[1] as u64,
                        depth: pipeline.workgroup_size[2] as u64,
                    };
                    let threadgroups = MTLSize {
                        width: *workgroups_x as u64,
                        height: *workgroups_y as u64,
                        depth: *workgroups_z as u64,
                    };
                    if super::api_log::enabled() {
                        super::api_log::log_dispatch(label.as_deref(), *workgroups_x, *workgroups_y, *workgroups_z);
                    }
                    let enc = guard.compute.expect("encoder must be set after ensure_compute!()");
                    let group = label.as_deref().filter(|_| debug_groups);
                    if let Some(name) = group {
                        enc.push_debug_group(name);
                    }
                    enc.dispatch_thread_groups(threadgroups, threads_per_group);
                    if group.is_some() {
                        enc.pop_debug_group();
                    }
                    if let Some(t) = timer.as_mut() {
                        t.label_current(label.as_deref());
                        end_compute!();
                    }
                }
            }
            GpuCommand::DispatchBatch { label, arg_data, count } => {
                ensure_compute!();
                if super::api_log::enabled() {
                    super::api_log::log_dispatch_batch(label.as_deref(), *count);
                }
                if let Some(pipeline) = current_pipeline {
                    let push_size = std::mem::size_of::<PushLayout>();
                    let stride = shared::DISPATCH_BATCH_STRIDE;
                    let entry_count = *count as usize;
                    let needed = entry_count
                        .checked_mul(stride)
                        .context("DispatchBatch: stride overflow")?;
                    anyhow::ensure!(
                        arg_data.len() >= needed,
                        "DispatchBatch: arg_data len {} < {} entries × stride {}",
                        arg_data.len(),
                        entry_count,
                        stride,
                    );
                    let threads_per_group = MTLSize {
                        width: pipeline.workgroup_size[0] as u64,
                        height: pipeline.workgroup_size[1] as u64,
                        depth: pipeline.workgroup_size[2] as u64,
                    };
                    let row_offset = prologue_row.map_or(0, |r| r * crate::frame_table::FRAME_TABLE_ROW_STRIDE);
                    let enc = guard.compute.expect("encoder must be set after ensure_compute!()");
                    let group = label.as_deref().filter(|_| debug_groups);
                    if let Some(name) = group {
                        enc.push_debug_group(name);
                    }
                    for i in 0..entry_count {
                        let base = i * stride;
                        let layout_slice = &arg_data[base..base + push_size];
                        if prologue_row.is_some() {
                            // Patch _reserved[0] to carry the absolute table row offset.
                            let mut patched = PushLayout::default();
                            bytemuck::bytes_of_mut(&mut patched).copy_from_slice(layout_slice);
                            patched._reserved[0] = patched._reserved[0].wrapping_add(row_offset);
                            shared::set_frame_table_slots(
                                &mut patched,
                                crate::frame_table::FRAME_TABLE_SELECTOR_SLOT,
                                crate::frame_table::FRAME_TABLE_DEVICE_SLOT,
                            );
                            enc.set_bytes(
                                RESOURCE_SLOT_BUFFER,
                                std::mem::size_of::<PushLayout>() as u64,
                                &patched as *const PushLayout as *const _,
                            );
                        } else {
                            enc.set_bytes(
                                RESOURCE_SLOT_BUFFER,
                                layout_slice.len() as u64,
                                layout_slice.as_ptr() as *const _,
                            );
                        }
                        let wg_off = base + push_size;
                        let wg_x = u32::from_ne_bytes(arg_data[wg_off..wg_off + 4].try_into()?);
                        let wg_y = u32::from_ne_bytes(arg_data[wg_off + 4..wg_off + 8].try_into()?);
                        let wg_z = u32::from_ne_bytes(arg_data[wg_off + 8..wg_off + 12].try_into()?);
                        let threadgroups = MTLSize {
                            width: wg_x as u64,
                            height: wg_y as u64,
                            depth: wg_z as u64,
                        };
                        enc.dispatch_thread_groups(threadgroups, threads_per_group);
                    }
                    if group.is_some() {
                        enc.pop_debug_group();
                    }
                }
            }
            GpuCommand::DispatchIndirect { label, buffer, offset } => {
                ensure_compute!();
                let buf_state = state
                    .buffers
                    .get(buffer)
                    .context("DispatchIndirect: invalid buffer handle")?;
                let pipeline = current_pipeline.context("DispatchIndirect: no pipeline bound")?;
                let threads_per_group = MTLSize {
                    width: pipeline.workgroup_size[0] as u64,
                    height: pipeline.workgroup_size[1] as u64,
                    depth: pipeline.workgroup_size[2] as u64,
                };
                if super::api_log::enabled() {
                    super::api_log::log_dispatch_indirect(label.as_deref(), *buffer, *offset);
                }
                let enc = guard.compute.expect("encoder must be set after ensure_compute!()");
                let group = label.as_deref().filter(|_| debug_groups);
                if let Some(name) = group {
                    enc.push_debug_group(name);
                }
                enc.dispatch_thread_groups_indirect(&buf_state.buffer, *offset, threads_per_group);
                if group.is_some() {
                    enc.pop_debug_group();
                }
            }
            GpuCommand::CopyTexture { src, dst } => {
                ensure_blit_tex!(*src);
                ensure_blit_tex!(*dst);
                let src_state = state.textures.get(src).context("CopyTexture: src texture not found")?;
                let dst_state = state.textures.get(dst).context("CopyTexture: dst texture not found")?;
                let w = src_state.width as u64;
                let h = src_state.height as u64;
                if super::api_log::enabled() {
                    super::api_log::log_copy_texture(*src, *dst, w, h);
                }
                guard.blit.unwrap().copy_from_texture(
                    &src_state.texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                    &dst_state.texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            GpuCommand::CopyTextureRegion {
                src,
                dst,
                src_x,
                src_y,
                dst_x,
                dst_y,
                width,
                height,
            } => {
                ensure_blit_tex!(*src);
                ensure_blit_tex!(*dst);
                let src_state = state
                    .textures
                    .get(src)
                    .context("CopyTextureRegion: src texture not found")?;
                let dst_state = state
                    .textures
                    .get(dst)
                    .context("CopyTextureRegion: dst texture not found")?;
                guard.blit.unwrap().copy_from_texture(
                    &src_state.texture,
                    0,
                    0,
                    MTLOrigin {
                        x: *src_x as u64,
                        y: *src_y as u64,
                        z: 0,
                    },
                    MTLSize {
                        width: *width as u64,
                        height: *height as u64,
                        depth: 1,
                    },
                    &dst_state.texture,
                    0,
                    0,
                    MTLOrigin {
                        x: *dst_x as u64,
                        y: *dst_y as u64,
                        z: 0,
                    },
                );
            }
            GpuCommand::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                ensure_blit_buf!(*src);
                ensure_blit_buf!(*dst);
                let (src_mtl, dst_mtl) = {
                    let src_state = state.buffers.get(src).context("CopyBuffer: invalid src")?;
                    let dst_state = state.buffers.get(dst).context("CopyBuffer: invalid dst")?;
                    if src_offset.saturating_add(*size) > src_state.size
                        || dst_offset.saturating_add(*size) > dst_state.size
                    {
                        anyhow::bail!("CopyBuffer: size exceeds buffer bounds");
                    }
                    (src_state.buffer.clone(), dst_state.buffer.clone())
                };
                if super::api_log::enabled() {
                    super::api_log::log_copy_buffer(*src, *dst, *size);
                }
                guard
                    .blit
                    .unwrap()
                    .copy_from_buffer(&src_mtl, *src_offset, &dst_mtl, *dst_offset, *size);
            }
            GpuCommand::CopyToCpuReadableTwin { .. } => {
                anyhow::bail!("CopyToCpuReadableTwin is DX12-only");
            }
            GpuCommand::CopyTextureToReadback { src, dst, layout } => {
                ensure_blit_buf!(*dst);
                let (src_tex, dst_mtl, bytes_per_row) = {
                    let src_state = state.textures.get(src).context("CopyTextureToReadback: invalid src")?;
                    let dst_state = state.buffers.get(dst).context("CopyTextureToReadback: invalid dst")?;
                    (
                        src_state.texture.clone(),
                        dst_state.buffer.clone(),
                        layout.tight_row_bytes() as u64,
                    )
                };
                guard.blit.unwrap().copy_from_texture_to_buffer(
                    &src_tex,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize {
                        width: layout.width as u64,
                        height: layout.height as u64,
                        depth: 1,
                    },
                    &dst_mtl,
                    layout.footprint_offset,
                    bytes_per_row,
                    layout.staging_bytes,
                    MTLBlitOption::empty(),
                );
            }
            GpuCommand::CopyRenderTarget { src, dst } => {
                ensure_blit_tex!(*dst);
                let src_state = state
                    .render_targets
                    .get(src)
                    .context("CopyRenderTarget: src render target not found")?;
                let dst_state = state
                    .textures
                    .get(dst)
                    .context("CopyRenderTarget: dst texture not found")?;
                let w = src_state.width as u64;
                let h = src_state.height as u64;
                guard.blit.unwrap().copy_from_texture(
                    &src_state.texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                    MTLSize {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                    &dst_state.texture,
                    0,
                    0,
                    MTLOrigin { x: 0, y: 0, z: 0 },
                );
            }
            GpuCommand::BuildAccelerationStructure(build) => {
                end_compute!();
                end_blit!();
                super::accel::encode_build(state, command_buffer, build, accel_uploads)?;
                has_recorded_gpu_work = true;
            }
            GpuCommand::SetRayTracingPipeline(_) | GpuCommand::TraceRays { .. } => {
                anyhow::bail!("Metal backend does not support ray tracing pipelines");
            }
            GpuCommand::MatMul { label, desc, a, b, c } => {
                end_compute!();
                end_blit!();
                super::matmul::encode(state, command_buffer, label.as_deref(), *desc, *a, *b, *c)?;
                has_recorded_gpu_work = true;
            }
            GpuCommand::ResourceBarrier {
                buffers: buf_entries,
                textures: tex_entries,
                ..
            } => {
                if let Some(enc) = guard.compute {
                    let mut resources: Vec<&mtl::ResourceRef> = Vec::new();
                    for (handle, _) in buf_entries {
                        if let Some(buf_state) = state.buffers.get(handle) {
                            let buf_ref: &mtl::BufferRef = &buf_state.buffer;
                            resources
                                .push(unsafe { std::mem::transmute::<&mtl::BufferRef, &mtl::ResourceRef>(buf_ref) });
                        }
                    }
                    for (handle, _) in tex_entries {
                        if let Some(tex_state) = state.textures.get(handle) {
                            let tex_ref: &mtl::TextureRef = &tex_state.texture;
                            resources
                                .push(unsafe { std::mem::transmute::<&mtl::TextureRef, &mtl::ResourceRef>(tex_ref) });
                        }
                    }
                    if !resources.is_empty() {
                        if super::api_log::enabled() {
                            super::api_log::log_resource_barrier(buf_entries.len(), tex_entries.len());
                        }
                        let count: mtl::NSUInteger = resources.len() as mtl::NSUInteger;
                        let ptr = resources.as_ptr();
                        let () = unsafe { msg_send![enc, memoryBarrierWithResources: ptr count: count] };
                    }
                }
            }
        }
    }

    // Explicit cleanup (guard's Drop also handles early-return paths).
    end_blit!();
    end_compute!();
    if let Some(t) = timer {
        t.attach(command_buffer);
    }
    Ok(())
}

// ── Staging pre-pass ─────────────────────────────────────────────────────────

type StagedBufferUpload = (mtl::Buffer, u64);
type StagedUploads = (Vec<StagedBufferUpload>, Vec<TextureStagingEntry>, bool);

/// Reclaim completed staging resources and pre-stage all upload commands.
///
/// Returns `(belt_slices, texture_scratches, gpu_idle)`.
///
/// `belt_slices[i]` corresponds to the i-th non-fast-path `WriteBuffer` command
/// in `commands` (in source order).  `texture_scratches[i]` corresponds to the
/// i-th `WriteTexture` or `WriteTextureRegion` command in `commands`.
///
/// `gpu_idle` is `true` when no previously-committed GPU work is still in flight
/// (i.e. the GPU timeline has caught up to `last_committed_timeline`).  It is
/// forwarded to `record_commands_to_buffer` so the fast-path check there uses the
/// same value computed here — keeping the pre-pass and command loop in sync.
fn stage_uploads<C: Borrow<GpuCommand>>(
    state: &mut MetalState,
    ctx: ContextHandle,
    device_handle: super::super::DeviceHandle,
    commands: &[C],
) -> Result<StagedUploads> {
    let has_upload = commands.iter().any(|c| {
        matches!(
            c.borrow(),
            GpuCommand::WriteBuffer { .. }
                | GpuCommand::WriteTexture { .. }
                | GpuCommand::WriteTextureRegion { .. }
                | GpuCommand::CopyBufferToTexture { .. }
        )
    });

    let gpu_idle = state
        .contexts
        .get(&ctx)
        .map(|sc_arc| {
            let sc = sc_arc.lock().unwrap();
            sc.last_committed_timeline
                .map(|last| sc.timeline_event.as_ref().signaled_value() >= last)
                .unwrap_or(true)
        })
        .unwrap_or(true);

    if !has_upload {
        return Ok((Vec::new(), Vec::new(), gpu_idle));
    }

    // Reclaim: return completed in-flight resources to the free lists.
    {
        if let Some(sc_arc) = state.contexts.get(&ctx) {
            let mut sc = sc_arc.lock().unwrap();
            let completed = sc.timeline_event.as_ref().signaled_value();
            sc.staging_belt.reclaim(completed);
            sc.texture_staging_pool.reclaim(completed);
        }
    }

    // Pre-pass: stage data for every command that will need the slow path.
    //
    // We shadow `would_have_gpu_work` to mirror the `has_recorded_gpu_work`
    // flag in `record_commands_to_buffer` so the fast-path eligibility check
    // here is identical to the one in the command loop.
    let mut belt_slices: Vec<(mtl::Buffer, u64)> = Vec::new();
    let mut texture_scratches: Vec<TextureStagingEntry> = Vec::new();
    let mut would_have_gpu_work = false;

    // Cache the device pointer once to avoid repeated HashMap lookups.
    let device_mtl: mtl::Device = state
        .devices
        .get(&device_handle)
        .context("stage_uploads: invalid device handle")?
        .device
        .clone();

    const SMALL_WRITE_THRESHOLD: usize = 4096;

    for cmd in commands.iter().map(Borrow::borrow) {
        match cmd {
            GpuCommand::WriteBuffer {
                buffer: buf_handle,
                data,
                ..
            } => {
                if data.is_empty() {
                    continue;
                }
                // Extract only what we need so the borrow of state.buffers ends
                // before we mutably borrow state.devices below.
                let (host_mapped, contents_null) = state
                    .buffers
                    .get(buf_handle)
                    .map(|b| {
                        let mapped = b.placement.host_mapped();
                        // `contents()` on a Private buffer aborts under Metal validation.
                        let null = !mapped || b.buffer.contents().is_null();
                        (mapped, null)
                    })
                    .unwrap_or((false, true));

                let fast_path = gpu_idle
                    && !would_have_gpu_work
                    && submission_has_gpu_encoder_work(commands)
                    && host_mapped
                    && data.len() <= SMALL_WRITE_THRESHOLD
                    && !contents_null;

                if fast_path {
                    // Fast path will do a direct CPU memcpy; no staging needed.
                    // The fast path does NOT open an encoder, so would_have_gpu_work stays as-is.
                } else {
                    let sc_arc = state
                        .contexts
                        .get(&ctx)
                        .context("stage_uploads: invalid context handle")?;
                    let (buf, off) = sc_arc.lock().unwrap().staging_belt.write(&device_mtl, data)?;
                    belt_slices.push((buf, off));
                    // Slow-path WriteBuffer opens a blit encoder.
                    would_have_gpu_work = true;
                }
            }
            GpuCommand::WriteTexture { data, .. } | GpuCommand::WriteTextureRegion { data, .. } => {
                if data.is_empty() {
                    continue;
                }
                let sc_arc = state
                    .contexts
                    .get(&ctx)
                    .context("stage_uploads: invalid context handle")?;
                let entry = sc_arc
                    .lock()
                    .unwrap()
                    .texture_staging_pool
                    .acquire(&device_mtl, data.len() as u64)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), entry.mapped_ptr(), data.len());
                }
                texture_scratches.push(entry);
                would_have_gpu_work = true;
            }
            GpuCommand::CopyBufferToTexture {
                src,
                src_offset,
                dst,
                width,
                height,
                ..
            } => {
                let tex = state
                    .textures
                    .get(dst)
                    .context("CopyBufferToTexture: invalid texture handle")?;
                let bpp = tex.format.bytes_per_pixel();
                let flat_len = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|h| h.checked_mul(bpp as usize))
                    .context("CopyBufferToTexture: flat byte size overflow")?;
                if flat_len == 0 {
                    continue;
                }
                let data = super::buffer::cpu_writable_flat_slice(&state.buffers, *src, *src_offset, flat_len)?;
                let sc_arc = state
                    .contexts
                    .get(&ctx)
                    .context("stage_uploads: invalid context handle")?;
                let entry = sc_arc
                    .lock()
                    .unwrap()
                    .texture_staging_pool
                    .acquire(&device_mtl, flat_len as u64)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), entry.mapped_ptr(), flat_len);
                }
                texture_scratches.push(entry);
                would_have_gpu_work = true;
            }
            // Commands that open an encoder set would_have_gpu_work.
            GpuCommand::ClearBuffer { .. }
            | GpuCommand::CopyBuffer { .. }
            | GpuCommand::CopyTexture { .. }
            | GpuCommand::CopyTextureRegion { .. }
            | GpuCommand::CopyTextureToReadback { .. }
            | GpuCommand::CopyToCpuReadableTwin { .. }
            | GpuCommand::CopyRenderTarget { .. }
            | GpuCommand::SetPipeline(_)
            | GpuCommand::BindResourcesRaw { .. }
            | GpuCommand::Dispatch { .. }
            | GpuCommand::DispatchBatch { .. }
            | GpuCommand::DispatchIndirect { .. } => {
                would_have_gpu_work = true;
            }
            GpuCommand::FrameTableStaging { .. } => {}
            GpuCommand::ResourceBarrier { .. } => {}
            GpuCommand::BuildAccelerationStructure(_) => {
                would_have_gpu_work = true;
            }
            GpuCommand::SetRayTracingPipeline(_) | GpuCommand::TraceRays { .. } => {}
            GpuCommand::MatMul { .. } => {
                would_have_gpu_work = true;
            }
        }
    }

    Ok((belt_slices, texture_scratches, gpu_idle))
}

/// Submit compute commands without blocking. Returns the timeline value signaled when the work completes.
pub(super) fn submit(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    // Metal encode (`new_command_buffer`, encoders, argument buffers) autoreleases.
    // The render thread has no NSRunLoop pool, so drain here or malloc_blocks climb
    // by tens per Scheme::submit (Clock canvas ~40, present ~36, encode ~20).
    let result = autoreleasepool(|| submit_inner(state, ctx, commands, sync));
    result
}

fn submit_inner(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[GpuCommand],
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit");
    if state.device_lost.load(Ordering::Relaxed) {
        anyhow::bail!("GPU device is lost (earlier wait timed out); refusing to submit new work");
    }

    let mut owned_commands = commands.to_vec();
    crate::frame_table::lower_gpu_commands(&mut owned_commands);
    let commands = owned_commands.as_slice();

    if tracing::enabled!(target: "goldy::diag::submit", tracing::Level::INFO) {
        let (dispatch_count, pipeline_names) = summarise_commands(commands.iter());
        tracing::info!(
            target: "goldy::diag::submit",
            dispatch_count,
            ?pipeline_names,
            "gpu.submit kind=compute"
        );
    }

    let device_handle = super::context::context_device(state, ctx);

    let prologue_row = if let Some(data) = super::frame_table::extract_staging_from_commands(commands) {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        Some(super::frame_table::run_prologue_for_device(
            state,
            device_handle,
            ld,
            &data,
        )?)
    } else {
        None
    };

    let (_capture_session, owned_command_buffer) = {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        let capture_session = super::metal_capture::CaptureSession::start(ld.command_queue.as_ref());
        let cb = ld.command_queue.new_command_buffer().to_owned();
        if capture_session.is_active() {
            cb.set_label("goldy.capture.submit");
        }
        (capture_session, cb)
    };
    let command_buffer_ref = owned_command_buffer.as_ref();
    encode_wait_for_epochs(state, command_buffer_ref, sync)?;

    // Reclaim and pre-stage all uploads before recording.
    let (belt_slices, texture_scratches, gpu_idle) = stage_uploads(state, ctx, device_handle, commands)?;

    let mut accel_uploads = {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        let residency = resolve_context_residency(state, ctx, ld);
        let mut belt_idx = 0usize;
        let mut tex_idx = 0usize;
        let mut accel_uploads = Vec::new();
        record_commands_to_buffer(
            state,
            command_buffer_ref,
            ld,
            &residency,
            commands,
            &belt_slices,
            &texture_scratches,
            &mut belt_idx,
            &mut tex_idx,
            gpu_idle,
            prologue_row,
            &mut accel_uploads,
        )?;
        accel_uploads
    };

    let ld = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let sc_arc = state.contexts.get(&ctx).context("Invalid context handle")?.clone();
    let waiter = sc_arc.lock().unwrap().timeline_waiter.clone();
    let timeline_event = sc_arc.lock().unwrap().timeline_event.clone();

    let compute_commit_instant = std::time::Instant::now();
    let signal_value = super::pending_submit::preallocate_device_timeline(&ld);
    let used_slots = collect_metal_slots_from_gpu_commands(state, commands);
    ld.descriptors
        .lock()
        .unwrap()
        .record_slot_usage(ctx, signal_value, used_slots);
    let host_sidecar = resolve_host_sidecar(state, sync)?;
    super::pending_submit::enqueue_metal_commit(
        &ld,
        owned_command_buffer,
        signal_value,
        timeline_event,
        waiter,
        host_sidecar,
        Some(sc_arc),
        "compute",
        true,
        Some(compute_commit_instant),
    )?;
    // CaptureSession drops here (after commit) and stops the capture.

    // Post-submit: tag in-flight staging resources with the timeline signal value.
    if let Some(sc_arc) = state.contexts.get(&ctx) {
        let mut sc = sc_arc.lock().unwrap();
        sc.staging_belt.finish(signal_value);
        sc.texture_staging_pool.release(signal_value, texture_scratches);
        sc.last_committed_timeline = Some(signal_value);
        sc.last_submitted_seq = signal_value;
        for buffer in accel_uploads.drain(..) {
            sc.deletion_queue
                .queue(signal_value, super::types::PendingDeletion::AccelUpload { buffer });
        }
    }
    if let Some(row) = prologue_row {
        if let Some(ld) = state.devices.get(&device_handle) {
            super::frame_table::record_submission_for_device(ld, row, signal_value);
        }
    }
    // Drain per-context deletion queue on the context's own clock (hot path),
    // then the device-level queue as the async GC safety net (see issue #190).
    if let Some(ld) = state.devices.get(&device_handle) {
        if let Some(sc_arc) = state.contexts.get(&ctx) {
            let mut sc = sc_arc.lock().unwrap();
            let ctx_signaled = sc.timeline_event.as_ref().signaled_value();
            super::drain_context_deletion_queue_up_to(ld, &mut sc, ctx_signaled);
        }
        let retired = super::context::device_retired(state, device_handle);
        super::process_device_deletions_up_to(state, device_handle, retired);
        maybe_log_mem_diag(ld);
    }

    Ok(signal_value)
}

/// Submit a mixed compute + render graph in a single command buffer.
///
/// Unlike the default `submit_graph` which does CPU waits between compute
/// batches and render passes, this records everything into one `MTLCommandBuffer`
/// by switching between compute, blit, and render encoders. Metal guarantees
/// sequential execution of encoders within a command buffer, so GPU ordering
/// is preserved without any CPU-side synchronization.
pub(super) fn submit_graph(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[super::super::GraphCommand],
    retain_key: Option<u64>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    submit_graph_with_slots(state, ctx, commands, retain_key, None, None, sync)
}

/// [`submit_graph`] given `slots` (the [`graph_slot_set`] of `commands` when known)
/// and an optional pre-allocated persistent frame-table row.
fn submit_graph_with_slots(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[super::super::GraphCommand],
    retain_key: Option<u64>,
    slots: Option<Arc<[MetalSlotKey]>>,
    persistent_row: Option<u32>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let result = autoreleasepool(|| submit_graph_inner(state, ctx, commands, retain_key, slots, persistent_row, sync));
    result
}

fn stall_trace_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GOLDY_STALL_TRACE").is_some())
}

fn submit_graph_inner(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[super::super::GraphCommand],
    retain_key: Option<u64>,
    slots: Option<Arc<[MetalSlotKey]>>,
    existing_persistent_row: Option<u32>,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    let _tz = tracy_zone!("mtl.submit_graph");
    let trace = stall_trace_enabled();
    let t_start = std::time::Instant::now();
    use super::super::GraphCommand;

    if state.device_lost.load(Ordering::Relaxed) {
        anyhow::bail!("GPU device is lost (earlier wait timed out); refusing to submit new work");
    }

    if tracing::enabled!(target: "goldy::diag::submit", tracing::Level::INFO) {
        let gpu_cmds = commands.iter().filter_map(|c| {
            if let GraphCommand::Compute(gc) = c {
                Some(gc)
            } else {
                None
            }
        });
        let (dispatch_count, pipeline_names) = summarise_commands(gpu_cmds);
        let render_passes = commands
            .iter()
            .filter(|c| matches!(c, GraphCommand::Render { .. }))
            .count();
        tracing::info!(
            target: "goldy::diag::submit",
            dispatch_count,
            render_passes,
            ?pipeline_names,
            "gpu.submit kind=graph"
        );
    }

    let device_handle = super::context::context_device(state, ctx);

    let pure_compute_no_upload = commands.iter().all(|c| match c {
        GraphCommand::Compute(gc) => !matches!(
            gc,
            GpuCommand::WriteBuffer { .. }
                | GpuCommand::WriteTexture { .. }
                | GpuCommand::WriteTextureRegion { .. }
                | GpuCommand::CopyBufferToTexture { .. }
        ),
        GraphCommand::Render { .. } => false,
    });
    let staging_data = if existing_persistent_row.is_none() {
        super::frame_table::extract_staging_from_graph(commands)
    } else {
        None
    };
    let mut using_persistent_row = existing_persistent_row.is_some();
    let mut allocated_persistent_row = None;
    let t_prologue = std::time::Instant::now();
    let mut prologue_row = if let Some(row) = existing_persistent_row {
        Some(row)
    } else if let Some(ref data) = staging_data {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        if retain_key.is_some() && pure_compute_no_upload {
            if let Some(row) = super::frame_table::try_alloc_persistent_row_for_device(state, device_handle, ld, data)?
            {
                allocated_persistent_row = Some(row);
                using_persistent_row = true;
                Some(row)
            } else {
                Some(super::frame_table::run_prologue_for_device(
                    state,
                    device_handle,
                    ld,
                    data,
                )?)
            }
        } else {
            Some(super::frame_table::run_prologue_for_device(
                state,
                device_handle,
                ld,
                data,
            )?)
        }
    } else {
        None
    };
    let prologue_ms = t_prologue.elapsed().as_secs_f64() * 1000.0;

    let t_new_cb = std::time::Instant::now();
    let (_capture_session, owned_command_buffer) = {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        let capture_session = super::metal_capture::CaptureSession::start(ld.command_queue.as_ref());
        let cb = ld.command_queue.new_command_buffer().to_owned();
        if capture_session.is_active() {
            cb.set_label("goldy.capture.submit_graph");
        }
        (capture_session, cb)
    };
    let new_cb_ms = t_new_cb.elapsed().as_secs_f64() * 1000.0;
    let command_buffer_ref = owned_command_buffer.as_ref();
    encode_wait_for_epochs(state, command_buffer_ref, sync)?;

    // Pre-pass: collect all compute commands across the entire graph into a flat
    // list, run the staging pre-pass once, then replay the graph using shared
    // belt/tex indices that advance across compute batches.
    let all_compute_cmds: Vec<&GpuCommand> = commands
        .iter()
        .filter_map(|c| {
            if let GraphCommand::Compute(gpu_cmd) = c {
                Some(gpu_cmd)
            } else {
                None
            }
        })
        .collect();

    let t_stage = std::time::Instant::now();
    let (belt_slices, texture_scratches, gpu_idle) = stage_uploads(state, ctx, device_handle, &all_compute_cmds)?;
    let stage_ms = t_stage.elapsed().as_secs_f64() * 1000.0;

    // Walk GraphCommands, collecting contiguous compute batches and recording
    // render passes inline. Encoder transitions within a single command buffer
    // provide implicit full pipeline barriers on Metal.
    //
    // belt_idx and tex_idx advance across all compute-batch calls to
    // record_commands_to_buffer so they consume the single pre-pass result.
    let t_record = std::time::Instant::now();
    let mut accel_uploads = {
        let ld = state.devices.get(&device_handle).context("Invalid device handle")?;
        let residency = resolve_context_residency(state, ctx, ld);

        let mut compute_batch: Vec<&GpuCommand> = Vec::with_capacity(all_compute_cmds.len());
        let mut belt_idx = 0usize;
        let mut tex_idx = 0usize;
        let mut accel_uploads = Vec::new();

        for cmd in commands {
            match cmd {
                GraphCommand::Compute(c) => {
                    compute_batch.push(c);
                }
                GraphCommand::Render {
                    target,
                    color_load,
                    commands: render_cmds,
                } => {
                    // Flush any pending compute work first.
                    if !compute_batch.is_empty() {
                        record_commands_to_buffer(
                            state,
                            command_buffer_ref,
                            ld,
                            &residency,
                            &compute_batch,
                            &belt_slices,
                            &texture_scratches,
                            &mut belt_idx,
                            &mut tex_idx,
                            gpu_idle,
                            prologue_row,
                            &mut accel_uploads,
                        )?;
                        compute_batch.clear();
                    }

                    let (render_staging, lowered_render, has_render_bindings) =
                        super::frame_table::prepare_render_commands(
                            state.validation,
                            &state.buffers,
                            &state.pipelines,
                            render_cmds,
                        )?;
                    if has_render_bindings {
                        if let Some(row) = prologue_row {
                            let graph_staging = super::frame_table::extract_staging_from_graph(commands)
                                .map(|data| data.to_vec())
                                .unwrap_or_else(|| vec![0u32; crate::frame_table::FRAME_TABLE_TABLE_U32S]);
                            let sync_data =
                                super::frame_table::merge_staging_for_render_sync(&graph_staging, &render_staging);
                            super::frame_table::sync_table_row_to_device(ld, &sync_data, row)?;
                        } else {
                            prologue_row = Some(super::frame_table::run_prologue_for_device(
                                state,
                                device_handle,
                                ld,
                                &render_staging,
                            )?);
                        }
                    }

                    record_render_pass_to_buffer(
                        state,
                        command_buffer_ref,
                        ld,
                        device_handle,
                        *target,
                        *color_load,
                        &lowered_render,
                        prologue_row,
                    )?;
                }
            }
        }

        // Flush trailing compute work.
        if !compute_batch.is_empty() {
            record_commands_to_buffer(
                state,
                command_buffer_ref,
                ld,
                &residency,
                &compute_batch,
                &belt_slices,
                &texture_scratches,
                &mut belt_idx,
                &mut tex_idx,
                gpu_idle,
                prologue_row,
                &mut accel_uploads,
            )?;
        }
        accel_uploads
    };
    let record_ms = t_record.elapsed().as_secs_f64() * 1000.0;

    // Signal timeline and commit — same pattern as `submit`.
    let ld = state
        .devices
        .get(&device_handle)
        .context("Invalid device handle")?
        .clone();
    let sc_arc = state.contexts.get(&ctx).context("Invalid context handle")?.clone();
    let waiter = sc_arc.lock().unwrap().timeline_waiter.clone();
    let timeline_event = sc_arc.lock().unwrap().timeline_event.clone();

    let signal_value = super::pending_submit::preallocate_device_timeline(&ld);
    let used_slots = slots.unwrap_or_else(|| graph_slot_set(state, commands));
    ld.descriptors
        .lock()
        .unwrap()
        .record_slot_usage(ctx, signal_value, used_slots.iter().copied());
    let host_sidecar = resolve_host_sidecar(state, sync)?;
    let t_commit = std::time::Instant::now();
    super::pending_submit::enqueue_metal_commit(
        &ld,
        owned_command_buffer,
        signal_value,
        timeline_event,
        waiter,
        host_sidecar,
        Some(sc_arc),
        "graph",
        false,
        None,
    )?;
    let commit_ms = t_commit.elapsed().as_secs_f64() * 1000.0;

    let t_post = std::time::Instant::now();
    // Post-submit: tag in-flight staging resources with the timeline signal value.
    if let Some(sc_arc) = state.contexts.get(&ctx) {
        let mut sc = sc_arc.lock().unwrap();
        sc.staging_belt.finish(signal_value);
        sc.texture_staging_pool.release(signal_value, texture_scratches);
        sc.last_committed_timeline = Some(signal_value);
        sc.last_submitted_seq = signal_value;
        for buffer in accel_uploads.drain(..) {
            sc.deletion_queue
                .queue(signal_value, super::types::PendingDeletion::AccelUpload { buffer });
        }
    }
    if let Some(row) = prologue_row {
        if let Some(ld) = state.devices.get(&device_handle) {
            if using_persistent_row {
                super::frame_table::record_persistent_submission_for_device(ld, row, signal_value);
            } else {
                super::frame_table::record_submission_for_device(ld, row, signal_value);
            }
        }
    }
    // Drain per-context deletion queue on the context's own clock (hot path),
    // then the device-level queue as the async GC safety net (see issue #190).
    if let Some(ld) = state.devices.get(&device_handle) {
        if let Some(sc_arc) = state.contexts.get(&ctx) {
            let mut sc = sc_arc.lock().unwrap();
            let ctx_signaled = sc.timeline_event.as_ref().signaled_value();
            super::drain_context_deletion_queue_up_to(ld, &mut sc, ctx_signaled);
        }
        let retired = super::context::device_retired(state, device_handle);
        super::process_device_deletions_up_to(state, device_handle, retired);
        maybe_log_mem_diag(ld);
    }

    if let Some(key) = retain_key {
        let pure_compute = pure_compute_no_upload.then(|| {
            let flat: Vec<GpuCommand> = commands
                .iter()
                .filter_map(|c| match c {
                    GraphCommand::Compute(gc) => Some(gc.clone()),
                    GraphCommand::Render { .. } => None,
                })
                .collect();
            Arc::<[GpuCommand]>::from(flat)
        });
        let compiled_tape = if let Some(ref flat) = pure_compute {
            if let Some(ld) = state.devices.get(&device_handle) {
                let residency = resolve_context_residency(state, ctx, ld);
                try_compile_compute_tape(state, &residency, flat, allocated_persistent_row)
            } else {
                None
            }
        } else {
            None
        };
        let graph = super::types::MetalRetainedGraph {
            commands: commands.into(),
            pure_compute,
            compiled_tape,
            staging_data,
            persistent_row: allocated_persistent_row,
            used_slots: used_slots.clone(),
            last_submitted_seq: Arc::new(std::sync::atomic::AtomicU64::new(signal_value)),
        };
        if let Some(sc_arc) = state.contexts.get(&ctx) {
            let replaced = sc_arc.lock().unwrap().retained_graphs.insert(key, graph);
            if let Some(old) = replaced {
                if let Some(device) = state.devices.get(&device_handle) {
                    let mut registry = device.descriptors.lock().unwrap();
                    let last_seq = old.last_submitted_seq.load(Ordering::Relaxed);
                    if last_seq > 0 {
                        registry.record_slot_usage(ctx, last_seq, old.used_slots.iter().copied());
                    }
                    registry.unpin_retained_slots(old.used_slots.iter().copied());
                    drop(registry);
                    if let Some(old_row) = old.persistent_row {
                        super::frame_table::free_persistent_row_for_device(device, old_row);
                    }
                }
            }
            if let Some(device) = state.devices.get(&device_handle) {
                device
                    .descriptors
                    .lock()
                    .unwrap()
                    .pin_retained_slots(used_slots.iter().copied());
            }
        }
    }

    if trace {
        let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[STALL_TRACE] submit_graph ctx={ctx:?} sig={signal_value} retain={retain_key:?} \
             persistent_row={allocated_persistent_row:?} prologue_row={prologue_row:?} \
             total={total_ms:.2}ms (prologue={prologue_ms:.2} new_cb={new_cb_ms:.2} \
             stage={stage_ms:.2} record={record_ms:.2} commit={commit_ms:.2} post={post_ms:.2})"
        );
    }

    Ok(signal_value)
}

fn try_compile_compute_tape(
    state: &MetalState,
    residency_snapshot: &Arc<super::residency::ResidencyLists>,
    commands: &[GpuCommand],
    persistent_row: Option<u32>,
) -> Option<Arc<super::types::MetalCompiledComputeTape>> {
    use super::types::{MetalCompiledComputeTape, MetalTapeOp};

    let mut pipelines: Vec<mtl::ComputePipelineState> = Vec::new();
    let mut pipeline_map: std::collections::HashMap<ComputePipelineHandle, (u32, MTLSize)> =
        std::collections::HashMap::new();
    let mut buffers: Vec<mtl::Buffer> = Vec::new();
    let mut buffer_map: std::collections::HashMap<super::BufferHandle, (u32, u64)> = std::collections::HashMap::new();
    let mut textures: Vec<mtl::Texture> = Vec::new();
    let mut texture_map: std::collections::HashMap<super::TextureHandle, u32> = std::collections::HashMap::new();
    let mut barrier_resources: Vec<usize> = Vec::new();
    let mut ops: Vec<MetalTapeOp> = Vec::with_capacity(commands.len());

    let mut in_compute = false;
    let mut in_blit = false;
    let mut current_pipeline: Option<(u32, MTLSize)> = None;
    let mut bound_pipeline_in_encoder: Option<u32> = None;
    let mut pending_layout: Option<PushLayout> = None;
    let mut blit_touched_bufs: Vec<super::BufferHandle> = Vec::new();

    let row_baked = persistent_row.is_some();
    let row_base = persistent_row.unwrap_or(0) * crate::frame_table::FRAME_TABLE_ROW_STRIDE;

    fn intern_tape_buf(
        state: &MetalState,
        buffers: &mut Vec<mtl::Buffer>,
        buffer_map: &mut std::collections::HashMap<super::BufferHandle, (u32, u64)>,
        handle: super::BufferHandle,
    ) -> Option<(u32, u64)> {
        if let Some(&entry) = buffer_map.get(&handle) {
            return Some(entry);
        }
        let buf_state = state.buffers.get(&handle)?;
        let idx = u32::try_from(buffers.len()).ok()?;
        buffers.push(buf_state.buffer.clone());
        buffer_map.insert(handle, (idx, buf_state.size));
        Some((idx, buf_state.size))
    }

    macro_rules! ensure_compute_compile {
        () => {
            if !in_compute {
                in_compute = true;
                in_blit = false;
                blit_touched_bufs.clear();
                bound_pipeline_in_encoder = None;
                if let Some((p_idx, _)) = current_pipeline {
                    ops.push(MetalTapeOp::SetPipeline { pipeline_idx: p_idx });
                    bound_pipeline_in_encoder = Some(p_idx);
                }
            }
        };
    }

    for cmd in commands {
        match cmd {
            GpuCommand::FrameTableStaging { .. } => {}
            GpuCommand::SetPipeline(handle) => {
                let (p_idx, tpg) = if let Some(&cached) = pipeline_map.get(handle) {
                    cached
                } else {
                    let p = state.compute_pipelines.get(handle)?;
                    let idx = u32::try_from(pipelines.len()).ok()?;
                    let tpg = MTLSize {
                        width: p.workgroup_size[0] as u64,
                        height: p.workgroup_size[1] as u64,
                        depth: p.workgroup_size[2] as u64,
                    };
                    pipelines.push(p.pipeline.clone());
                    pipeline_map.insert(*handle, (idx, tpg));
                    (idx, tpg)
                };
                current_pipeline = Some((p_idx, tpg));
                ensure_compute_compile!();
                if bound_pipeline_in_encoder != Some(p_idx) {
                    ops.push(MetalTapeOp::SetPipeline { pipeline_idx: p_idx });
                    bound_pipeline_in_encoder = Some(p_idx);
                }
            }
            GpuCommand::BindResourcesRaw {
                user: raw_user,
                frame_table_base,
                ..
            } => {
                ensure_compute_compile!();
                let mut layout = PushLayout::default();
                shared::fill_frame_table_dispatch(&mut layout, row_base + frame_table_base, raw_user);
                shared::set_frame_table_slots(
                    &mut layout,
                    crate::frame_table::FRAME_TABLE_SELECTOR_SLOT,
                    crate::frame_table::FRAME_TABLE_DEVICE_SLOT,
                );
                pending_layout = Some(layout);
            }
            GpuCommand::Dispatch {
                workgroups_x,
                workgroups_y,
                workgroups_z,
                ..
            } => {
                let (_, threads_per_group) = current_pipeline?;
                ensure_compute_compile!();
                let (layout, has_layout) = match pending_layout.take() {
                    Some(l) => (l, true),
                    None => (PushLayout::default(), false),
                };
                ops.push(MetalTapeOp::Dispatch {
                    layout,
                    has_layout,
                    threadgroups: MTLSize {
                        width: *workgroups_x as u64,
                        height: *workgroups_y as u64,
                        depth: *workgroups_z as u64,
                    },
                    threads_per_group,
                });
            }
            GpuCommand::DispatchIndirect { buffer, offset, .. } => {
                let (_, threads_per_group) = current_pipeline?;
                let (buffer_idx, _) = intern_tape_buf(state, &mut buffers, &mut buffer_map, *buffer)?;
                ensure_compute_compile!();
                let (layout, has_layout) = match pending_layout.take() {
                    Some(l) => (l, true),
                    None => (PushLayout::default(), false),
                };
                ops.push(MetalTapeOp::DispatchIndirect {
                    layout,
                    has_layout,
                    buffer_idx,
                    offset: *offset,
                    threads_per_group,
                });
            }
            GpuCommand::ResourceBarrier {
                buffers: buf_entries,
                textures: tex_entries,
                ..
            } => {
                if in_compute {
                    let start = u32::try_from(barrier_resources.len()).ok()?;
                    for (handle, _) in buf_entries {
                        if let Some((buf_idx, _)) = intern_tape_buf(state, &mut buffers, &mut buffer_map, *handle) {
                            let buf_ref: &mtl::BufferRef = &buffers[buf_idx as usize];
                            let res_ref = unsafe { std::mem::transmute::<&mtl::BufferRef, &mtl::ResourceRef>(buf_ref) };
                            barrier_resources.push(std::ptr::from_ref(res_ref) as usize);
                        }
                    }
                    for (handle, _) in tex_entries {
                        let tex_idx = if let Some(&idx) = texture_map.get(handle) {
                            Some(idx)
                        } else if let Some(tex_state) = state.textures.get(handle) {
                            let idx = u32::try_from(textures.len()).ok()?;
                            textures.push(tex_state.texture.clone());
                            texture_map.insert(*handle, idx);
                            Some(idx)
                        } else {
                            None
                        };
                        if let Some(idx) = tex_idx {
                            let tex_ref: &mtl::TextureRef = &textures[idx as usize];
                            let res_ref =
                                unsafe { std::mem::transmute::<&mtl::TextureRef, &mtl::ResourceRef>(tex_ref) };
                            barrier_resources.push(std::ptr::from_ref(res_ref) as usize);
                        }
                    }
                    let count = u32::try_from(barrier_resources.len()).ok()?.saturating_sub(start);
                    if count > 0 {
                        ops.push(MetalTapeOp::ResourceBarrier { start, count });
                    }
                }
            }
            GpuCommand::ClearBuffer { buffer, offset, size } => {
                let (buffer_idx, buf_size) = intern_tape_buf(state, &mut buffers, &mut buffer_map, *buffer)?;
                let clear_size = if *size == 0 {
                    buf_size.saturating_sub(*offset)
                } else {
                    *size
                };
                if clear_size > 0 {
                    let reopen_blit = in_compute || !in_blit || blit_touched_bufs.contains(buffer);
                    if reopen_blit {
                        in_compute = false;
                        in_blit = true;
                        bound_pipeline_in_encoder = None;
                        pending_layout = None;
                        blit_touched_bufs.clear();
                    }
                    blit_touched_bufs.push(*buffer);
                    ops.push(MetalTapeOp::ClearBuffer {
                        reopen_blit,
                        buffer_idx,
                        offset: *offset,
                        size: clear_size,
                    });
                }
            }
            GpuCommand::CopyBuffer {
                src,
                src_offset,
                dst,
                dst_offset,
                size,
            } => {
                let (src_idx, src_size) = intern_tape_buf(state, &mut buffers, &mut buffer_map, *src)?;
                let (dst_idx, dst_size) = intern_tape_buf(state, &mut buffers, &mut buffer_map, *dst)?;
                if src_offset.saturating_add(*size) > src_size || dst_offset.saturating_add(*size) > dst_size {
                    return None;
                }
                let mut reopen_blit = in_compute || !in_blit || blit_touched_bufs.contains(src);
                if reopen_blit {
                    in_compute = false;
                    in_blit = true;
                    bound_pipeline_in_encoder = None;
                    pending_layout = None;
                    blit_touched_bufs.clear();
                }
                blit_touched_bufs.push(*src);
                if blit_touched_bufs.contains(dst) {
                    reopen_blit = true;
                    blit_touched_bufs.clear();
                }
                blit_touched_bufs.push(*dst);
                ops.push(MetalTapeOp::CopyBuffer {
                    reopen_blit,
                    src_idx,
                    src_offset: *src_offset,
                    dst_idx,
                    dst_offset: *dst_offset,
                    size: *size,
                });
            }
            _ => return None,
        }
    }

    Some(Arc::new(MetalCompiledComputeTape {
        residency_snapshot: Arc::downgrade(residency_snapshot),
        row_baked,
        pipelines: pipelines.into_boxed_slice(),
        buffers: buffers.into_boxed_slice(),
        _textures: textures.into_boxed_slice(),
        barrier_resources: barrier_resources.into_boxed_slice(),
        ops: ops.into_boxed_slice(),
    }))
}

fn record_compiled_compute_tape(
    tape: &super::types::MetalCompiledComputeTape,
    command_buffer: &mtl::CommandBufferRef,
    state: &MetalState,
    logical_device: &super::types::LogicalDevice,
    residency: &super::residency::ResidencyLists,
    prologue_row: Option<u32>,
) {
    use super::types::MetalTapeOp;

    let mut compute_enc: Option<&mtl::ComputeCommandEncoderRef> = None;
    let mut blit_enc: Option<&mtl::BlitCommandEncoderRef> = None;
    let row_add = if tape.row_baked {
        0
    } else {
        prologue_row.unwrap_or(0) * crate::frame_table::FRAME_TABLE_ROW_STRIDE
    };
    let base_word = crate::frame_table::dispatch_table_base_word_index();

    for op in tape.ops.iter() {
        match op {
            MetalTapeOp::SetPipeline { pipeline_idx } => {
                if let Some(b) = blit_enc.take() {
                    b.end_encoding();
                }
                let enc = *compute_enc.get_or_insert_with(|| {
                    begin_compute_encoder(command_buffer, None, state, logical_device, residency)
                });
                enc.set_compute_pipeline_state(&tape.pipelines[*pipeline_idx as usize]);
            }
            MetalTapeOp::Dispatch {
                layout,
                has_layout,
                threadgroups,
                threads_per_group,
            } => {
                if let Some(b) = blit_enc.take() {
                    b.end_encoding();
                }
                let enc = *compute_enc.get_or_insert_with(|| {
                    begin_compute_encoder(command_buffer, None, state, logical_device, residency)
                });
                if *has_layout {
                    if row_add == 0 {
                        let bytes = layout.as_bytes();
                        enc.set_bytes(RESOURCE_SLOT_BUFFER, bytes.len() as u64, bytes.as_ptr() as *const _);
                    } else {
                        let mut patched = *layout;
                        patched._reserved[base_word] = patched._reserved[base_word].wrapping_add(row_add);
                        let bytes = patched.as_bytes();
                        enc.set_bytes(RESOURCE_SLOT_BUFFER, bytes.len() as u64, bytes.as_ptr() as *const _);
                    }
                }
                enc.dispatch_thread_groups(*threadgroups, *threads_per_group);
            }
            MetalTapeOp::DispatchIndirect {
                layout,
                has_layout,
                buffer_idx,
                offset,
                threads_per_group,
            } => {
                if let Some(b) = blit_enc.take() {
                    b.end_encoding();
                }
                let enc = *compute_enc.get_or_insert_with(|| {
                    begin_compute_encoder(command_buffer, None, state, logical_device, residency)
                });
                if *has_layout {
                    if row_add == 0 {
                        let bytes = layout.as_bytes();
                        enc.set_bytes(RESOURCE_SLOT_BUFFER, bytes.len() as u64, bytes.as_ptr() as *const _);
                    } else {
                        let mut patched = *layout;
                        patched._reserved[base_word] = patched._reserved[base_word].wrapping_add(row_add);
                        let bytes = patched.as_bytes();
                        enc.set_bytes(RESOURCE_SLOT_BUFFER, bytes.len() as u64, bytes.as_ptr() as *const _);
                    }
                }
                enc.dispatch_thread_groups_indirect(&tape.buffers[*buffer_idx as usize], *offset, *threads_per_group);
            }
            MetalTapeOp::ResourceBarrier { start, count } => {
                if let Some(enc) = compute_enc {
                    let s = *start as usize;
                    let n = *count as mtl::NSUInteger;
                    let ptr = tape.barrier_resources[s..].as_ptr().cast::<&mtl::ResourceRef>();
                    let () = unsafe { msg_send![enc, memoryBarrierWithResources: ptr count: n] };
                }
            }
            MetalTapeOp::ClearBuffer {
                reopen_blit,
                buffer_idx,
                offset,
                size,
            } => {
                if *reopen_blit {
                    if let Some(c) = compute_enc.take() {
                        c.end_encoding();
                    }
                    if let Some(b) = blit_enc.take() {
                        b.end_encoding();
                    }
                    blit_enc = Some(command_buffer.new_blit_command_encoder());
                }
                let b = blit_enc.unwrap_or_else(|| {
                    let enc = command_buffer.new_blit_command_encoder();
                    blit_enc = Some(enc);
                    enc
                });
                b.fill_buffer(
                    &tape.buffers[*buffer_idx as usize],
                    mtl::NSRange::new(*offset, *size),
                    0,
                );
            }
            MetalTapeOp::CopyBuffer {
                reopen_blit,
                src_idx,
                src_offset,
                dst_idx,
                dst_offset,
                size,
            } => {
                if *reopen_blit {
                    if let Some(c) = compute_enc.take() {
                        c.end_encoding();
                    }
                    if let Some(b) = blit_enc.take() {
                        b.end_encoding();
                    }
                    blit_enc = Some(command_buffer.new_blit_command_encoder());
                }
                let b = blit_enc.unwrap_or_else(|| {
                    let enc = command_buffer.new_blit_command_encoder();
                    blit_enc = Some(enc);
                    enc
                });
                b.copy_from_buffer(
                    &tape.buffers[*src_idx as usize],
                    *src_offset,
                    &tape.buffers[*dst_idx as usize],
                    *dst_offset,
                    *size,
                );
            }
        }
    }

    if let Some(b) = blit_enc.take() {
        b.end_encoding();
    }
    if let Some(c) = compute_enc.take() {
        c.end_encoding();
    }
}

/// Record, submit, and retain graph commands keyed by `key` for future resubmission.
pub(super) fn submit_graph_and_retain(
    state: &mut MetalState,
    ctx: ContextHandle,
    commands: &[super::super::GraphCommand],
    key: u64,
    sync: Option<&SubmitSync>,
) -> Result<TimelineValue> {
    // Evict only the slot for this key; other schemes' retained graphs are unaffected.
    let _ = remove_retained_graph(state, ctx, key);
    submit_graph(state, ctx, commands, Some(key), sync).inspect_err(|e| {
        tracing::error!(
            target: "goldy::diag::submit",
            ctx = ?ctx,
            key,
            "submit_graph_and_retain: submit failed after evicting retained snapshot: {e:#}"
        );
    })
}

/// Re-record and submit a previously retained graph without rebuilding the IR.
pub(super) fn try_resubmit_retained(
    state: &mut MetalState,
    ctx: ContextHandle,
    key: u64,
    sync: Option<&SubmitSync>,
) -> Result<Option<TimelineValue>> {
    let sc_arc = state.contexts.get(&ctx).context("Invalid context handle")?.clone();
    let lookup = {
        let sc = sc_arc.lock().unwrap();
        let Some(g) = sc.retained_graphs.get(&key) else {
            return Ok(None);
        };
        if let Some(ref pure_compute) = g.pure_compute {
            let sc_completed = sc.timeline_event.as_ref().signaled_value();
            let gpu_idle = sc.last_committed_timeline.is_none_or(|last| sc_completed >= last);
            Ok((
                Arc::clone(pure_compute),
                g.compiled_tape.clone(),
                Arc::clone(&g.last_submitted_seq),
                g.persistent_row,
                g.staging_data.clone(),
                gpu_idle,
                sc.timeline_waiter.clone(),
                sc.timeline_event.clone(),
            ))
        } else {
            Err((
                Arc::clone(&g.commands),
                Arc::clone(&g.used_slots),
                g.persistent_row,
                Arc::clone(&g.last_submitted_seq),
            ))
        }
    };

    match lookup {
        Ok((
            pure_compute,
            cached_tape,
            last_submitted_seq,
            persistent_row,
            staging_data,
            gpu_idle,
            waiter,
            timeline_event,
        )) => autoreleasepool(|| {
            let _tz = tracy_zone!("mtl.resubmit_retained_fast");
            if state.device_lost.load(Ordering::Relaxed) {
                anyhow::bail!("GPU device is lost (earlier wait timed out); refusing to submit new work");
            }
            let device_handle = super::context::context_device(state, ctx);
            let ld = state
                .devices
                .get(&device_handle)
                .context("Invalid device handle")?
                .clone();

            let prologue_row = if let Some(row) = persistent_row {
                Some(row)
            } else if let Some(ref data) = staging_data {
                Some(super::frame_table::run_prologue_for_device(
                    state,
                    device_handle,
                    &ld,
                    data,
                )?)
            } else {
                None
            };

            let (capture_session, owned_command_buffer) = {
                let capture_session = super::metal_capture::CaptureSession::start(ld.command_queue.as_ref());
                let cb = ld.command_queue.new_command_buffer().to_owned();
                if capture_session.is_active() {
                    cb.set_label("goldy.capture.resubmit_retained");
                }
                (capture_session, cb)
            };
            let command_buffer_ref = owned_command_buffer.as_ref();
            encode_wait_for_epochs(state, command_buffer_ref, sync)?;

            let mut accel_uploads = Vec::new();
            {
                let residency = resolve_context_residency(state, ctx, &ld);
                let can_use_tape = !state.validation.layout
                    && !super::api_log::enabled()
                    && !super::dispatch_timing::enabled()
                    && !super::metal_capture::debug_groups()
                    && !capture_session.is_active();
                let active_tape = if can_use_tape {
                    match cached_tape {
                        Some(ref t)
                            if t.residency_snapshot
                                .upgrade()
                                .is_some_and(|snap| Arc::ptr_eq(&snap, &residency)) =>
                        {
                            Some(Arc::clone(t))
                        }
                        _ => {
                            let fresh = try_compile_compute_tape(state, &residency, &pure_compute, persistent_row);
                            if let Some(ref built) = fresh {
                                if let Some(g) = sc_arc.lock().unwrap().retained_graphs.get_mut(&key) {
                                    g.compiled_tape = Some(Arc::clone(built));
                                }
                            }
                            fresh
                        }
                    }
                } else {
                    None
                };

                if let Some(ref tape) = active_tape {
                    record_compiled_compute_tape(tape, command_buffer_ref, state, &ld, &residency, prologue_row);
                } else {
                    let mut belt_idx = 0usize;
                    let mut tex_idx = 0usize;
                    record_commands_to_buffer(
                        state,
                        command_buffer_ref,
                        &ld,
                        &residency,
                        &pure_compute,
                        &[],
                        &[],
                        &mut belt_idx,
                        &mut tex_idx,
                        gpu_idle,
                        prologue_row,
                        &mut accel_uploads,
                    )?;
                }
            }

            let signal_value = super::pending_submit::preallocate_device_timeline(&ld);
            last_submitted_seq.store(signal_value, Ordering::Relaxed);
            let host_sidecar = resolve_host_sidecar(state, sync)?;
            super::pending_submit::enqueue_metal_commit(
                &ld,
                owned_command_buffer,
                signal_value,
                timeline_event,
                waiter,
                host_sidecar,
                Some(Arc::clone(&sc_arc)),
                "graph",
                false,
                None,
            )?;
            drop(capture_session);

            if let Some(row) = prologue_row {
                if persistent_row == Some(row) {
                    super::frame_table::record_persistent_submission_for_device(&ld, row, signal_value);
                } else {
                    super::frame_table::record_submission_for_device(&ld, row, signal_value);
                }
            }

            {
                let mut sc = sc_arc.lock().unwrap();
                sc.last_committed_timeline = Some(signal_value);
                sc.last_submitted_seq = signal_value;
                for buffer in accel_uploads.drain(..) {
                    sc.deletion_queue
                        .queue(signal_value, super::types::PendingDeletion::AccelUpload { buffer });
                }
                let ctx_signaled = sc.timeline_event.as_ref().signaled_value();
                super::drain_context_deletion_queue_up_to(&ld, &mut sc, ctx_signaled);
            }
            let retired = super::context::device_retired(state, device_handle);
            super::process_device_deletions_up_to(state, device_handle, retired);
            maybe_log_mem_diag(&ld);

            Ok(Some(signal_value))
        }),
        Err((commands, slots, persistent_row, last_submitted_seq)) => {
            let tv = submit_graph_with_slots(state, ctx, &commands, None, Some(slots), persistent_row, sync)?;
            last_submitted_seq.store(tv, Ordering::Relaxed);
            Ok(Some(tv))
        }
    }
}

/// Drop the retained graph entry for `key` on this context.
pub(super) fn evict_retained(state: &mut MetalState, ctx: ContextHandle, key: u64) {
    let _ = remove_retained_graph(state, ctx, key);
}

/// Record an offscreen render pass into an existing command buffer (no commit/wait).
fn record_render_pass_to_buffer(
    state: &MetalState,
    command_buffer: &mtl::CommandBufferRef,
    logical_device: &super::types::LogicalDevice,
    device_handle: DeviceHandle,
    target: super::super::RenderTargetHandle,
    color_load: crate::types::TargetLoad,
    commands: &[super::super::RenderCommand],
    prologue_row: Option<u32>,
) -> Result<()> {
    let render_target = state.render_targets.get(&target).context("Invalid render target")?;

    let clear_depth = commands.iter().find_map(|cmd| match cmd {
        super::super::RenderCommand::ClearDepth(depth) => Some(*depth),
        _ => None,
    });

    let render_pass = super::render_commands::create_render_pass(
        &render_target.texture,
        render_target.depth_texture.as_deref(),
        color_load,
        clear_depth,
    );

    let is_mesh = super::render_commands::commands_use_mesh(commands);
    if is_mesh {
        eprintln!("[goldy-mesh] record_render_pass_to_buffer is_mesh=true");
    }
    super::frame_table::stage_bindless_uploads(logical_device, command_buffer);
    let encoder = if is_mesh {
        super::objc_catch::catch_objc("new_render_command_encoder(mesh)", || {
            command_buffer.new_render_command_encoder(render_pass)
        })?
    } else {
        command_buffer.new_render_command_encoder(render_pass)
    };
    super::render_commands::declare_pass_resources(
        encoder,
        logical_device,
        &state.buffers,
        &state.textures,
        device_handle,
        is_mesh,
    )?;

    encoder.set_viewport(mtl::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: render_target.width as f64,
        height: render_target.height as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    encoder.set_scissor_rect(mtl::MTLScissorRect {
        x: 0,
        y: 0,
        width: render_target.width as u64,
        height: render_target.height as u64,
    });

    super::render_commands::record(encoder, commands, &state.pipelines, &state.buffers, prologue_row)?;

    if is_mesh {
        super::objc_catch::catch_objc("end_encoding(mesh)", || encoder.end_encoding())?;
    } else {
        encoder.end_encoding();
    }
    Ok(())
}

/// Extract `localizedDescription` from an `MTLCommandBuffer`'s `error` property.
/// Returns `"<none>"` when the buffer has no attached error, or a best-effort
/// diagnostic string when it does.
pub(super) fn read_command_buffer_error_description(buf: &mtl::CommandBufferRef) -> String {
    use objc::runtime::Object;
    unsafe {
        let err: *mut Object = msg_send![buf, error];
        if err.is_null() {
            return "<none>".into();
        }
        let nsstr: *mut Object = msg_send![err, localizedDescription];
        if nsstr.is_null() {
            return "<error with no description>".into();
        }
        let utf8: *const std::os::raw::c_char = msg_send![nsstr, UTF8String];
        if utf8.is_null() {
            return "<error with null UTF8>".into();
        }
        std::ffi::CStr::from_ptr(utf8).to_string_lossy().into_owned()
    }
}
