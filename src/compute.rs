//! Compute pipeline management.

use crate::backend::{ComputePipelineHandle, GpuBackend};
use crate::runtime::Runtime;
use crate::shader::ShaderModule;
use anyhow::Result;
use std::sync::{Arc, Mutex};

/// Native compute PSO lifetime. [`ComputePipeline`] and interned scheme nodes share this
/// so dropping the caller's pipeline does not destroy a handle still recorded in GraphIR.
pub(crate) struct ComputePipelineGpu {
    backend: Arc<Mutex<Box<dyn GpuBackend>>>,
    handle: ComputePipelineHandle,
}

impl Drop for ComputePipelineGpu {
    fn drop(&mut self) {
        tracing::trace!("Destroying compute pipeline");
        if let Ok(mut backend) = self.backend.lock() {
            backend.destroy_compute_pipeline(self.handle);
        }
    }
}

/// A compute pipeline.
///
/// Compute pipelines run compute shaders on the GPU, enabling general-purpose
/// GPU computing (GPGPU). They process data in parallel across many threads.
///
/// # Example
///
/// ```rust,no_run
/// use goldy::{ComputePipeline, Context, RuntimeDescriptor, Instance, RequestAdapterOptions, Scheme, ShaderModule};
///
/// let instance = Instance::new()?;
/// let device = instance
///     .request_adapter(&RequestAdapterOptions::default())?
///     .request_runtime(&RuntimeDescriptor::default())?;
/// let ctx = device.create_context()?;
///
/// let shader = ShaderModule::from_slang(&device, r#"
///     import goldy_exp;
///
///     [goldy_compute]
///     [numthreads(64, 1, 1)]
///     void cs_main(Scattered<float> data, ThreadId id) {
///         data[id.x] = data[id.x] * 2.0;
///     }
/// "#)?;
///
/// let pipeline = ComputePipeline::new(&device, &shader)?;
/// let mut scheme = Scheme::new(&ctx);
/// scheme.node("main", &pipeline).dispatch(1, 1, 1);
/// scheme.submit()?;
/// # Ok::<(), anyhow::Error>(())
/// ```
///
/// Recording a dispatch interns this object's GPU lifetime on the [`crate::Scheme`], so the
/// scheme can be submitted after the caller's [`ComputePipeline`] is dropped.
pub struct ComputePipeline {
    _device: Runtime,
    pub(crate) handle: ComputePipelineHandle,
    /// Per push-constant resource slot (shader-signature order), the descriptor
    /// access the shader signature requires. Used by [`crate::Scheme`] recording to
    /// pick the correct SRV/UAV descriptor independent of the graph access (which
    /// only drives barriers). Empty when the backend reports no reflection.
    pub(crate) slot_access: Vec<Option<crate::types::ResourceAccess>>,
    /// Compile inputs of the shader this pipeline was built from, so a scheme can compile
    /// specialized variants of it without the caller keeping the [`ShaderModule`] alive.
    pub(crate) provenance: Arc<crate::shader::ShaderProvenance>,
    /// Continuation pipelines when the shader is a yielding script (see [`crate::petition`]).
    pub(crate) yielding: Option<Arc<crate::petition::YieldPipelines>>,
    gpu: Arc<ComputePipelineGpu>,
}

impl ComputePipeline {
    /// Create a new compute pipeline.
    pub fn new(device: &Runtime, compute_shader: &ShaderModule) -> Result<Self> {
        Self::new_with_label(device, compute_shader, None)
    }

    /// Create a compute pipeline with an optional debug label for GPU tools.
    ///
    /// On Metal the label is applied to the `MTLFunction` and compute PSO so
    /// Instruments / Xcode Metal Debugger can distinguish shaders (e.g. `"fine_area"`
    /// instead of a generic `cs_main`). Other backends store it for CPU-side
    /// diagnostics.
    pub fn new_with_label(device: &Runtime, compute_shader: &ShaderModule, label: Option<&str>) -> Result<Self> {
        tracing::debug!(?label, "Creating compute pipeline");

        let seeded = {
            #[cfg(any(feature = "vulkan", feature = "dx12"))]
            let _st = crate::shader_timing::scope("compute.slang_unlocked", label.unwrap_or(""));
            compile_compute_stage_unlocked(device, compute_shader)?
        };
        let prepared = match seeded {
            Some(_) => None,
            None => {
                let job = device
                    .inner
                    .backend
                    .lock()
                    .unwrap()
                    .unlocked_compute_prepare(compute_shader.handle, label);
                job.map(|job| job()).transpose()?
            }
        };

        let mut backend = device.inner.backend.lock().unwrap();
        if let Some((bytecode, reflection)) = seeded {
            backend.seed_compute_stage(compute_shader.handle, &bytecode, reflection)?;
        }
        if let Some(prepared) = prepared {
            backend.seed_compute_pipeline(compute_shader.handle, prepared)?;
        }

        let handle = {
            let _tz = crate::tracy_zone!("goldy.compute_pipeline.create_pso");
            backend.create_compute_pipeline(device.inner.handle, compute_shader.handle, label)?
        };

        tracing::debug!("Compute pipeline created");

        let slot_access = backend.compute_pipeline_slot_access(handle);
        drop(backend);

        let yielding = match compute_shader.provenance().yielding() {
            Some(script) => {
                let mut continuations = Vec::with_capacity(script.reflection.continuations.len());
                for c in &script.reflection.continuations {
                    let module = compute_shader.continuation_module(&c.fn_name)?;
                    // Colons (and path separators) in the debug label become DXC
                    // "filename" tokens on the WebGPU/DX12 path (`error reading 'yield:cs_resume'`).
                    let raw = format!("{}_{}", label.unwrap_or("yield"), c.fn_name);
                    let sub_label: String = raw
                        .chars()
                        .map(|ch| if matches!(ch, ':' | '/' | '\\') { '_' } else { ch })
                        .collect();
                    continuations.push(Arc::new(Self::new_with_label(device, &module, Some(&sub_label))?));
                }
                Some(Arc::new(crate::petition::YieldPipelines {
                    script: Arc::clone(script),
                    continuations,
                }))
            }
            None => None,
        };

        Ok(Self {
            _device: device.clone(),
            handle,
            slot_access,
            provenance: Arc::clone(compute_shader.provenance()),
            yielding,
            gpu: Arc::new(ComputePipelineGpu {
                backend: Arc::clone(&device.inner.backend),
                handle,
            }),
        })
    }

    /// Whether this pipeline was built from a yielding script (`$yield` / `[goldy_resume]`).
    pub fn is_yielding(&self) -> bool {
        self.yielding.is_some()
    }

    pub(crate) fn intern_gpu(&self) -> Arc<ComputePipelineGpu> {
        Arc::clone(&self.gpu)
    }
}

/// Compile the compute stage without holding `device.inner.backend`.
///
/// Returns `None` when the backend has no Slang compute target (mock, CPU, Metal/WebGPU/CUDA
/// until those implement [`GpuBackend::seed_compute_stage`]) or when a frontend Slang session
/// cannot be created; PSO creation then compiles under the lock as before.
fn compile_compute_stage_unlocked(
    device: &Runtime,
    shader: &ShaderModule,
) -> Result<Option<(Vec<u8>, crate::slang::ShaderReflection)>> {
    let target = {
        let backend = device.inner.backend.lock().unwrap();
        backend.compute_shader_target()
    };
    let Some(target) = target else {
        return Ok(None);
    };

    let compiler = match device.inner.slang.get() {
        Some(compiler) => Arc::clone(compiler),
        None => {
            let created = match crate::slang::SlangCompiler::new() {
                Ok(compiler) => Arc::new(compiler),
                Err(err) => {
                    tracing::debug!(
                        ?err,
                        "frontend Slang init failed; compute compile stays under the backend lock"
                    );
                    return Ok(None);
                }
            };
            let _ = device.inner.slang.set(Arc::clone(&created));
            device.inner.slang.get().cloned().unwrap_or(created)
        }
    };

    let path_refs: Vec<&str> = shader.search_paths().iter().map(|s| s.as_str()).collect();
    let mut extra_defines: Vec<(&str, &str)> = shader.defines().iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let caps = device.capabilities();
    if (caps.ray_query || caps.ray_tracing_pipelines) && extra_defines.iter().all(|(k, _)| *k != "GOLDY_RAY_QUERY") {
        extra_defines.push(("GOLDY_RAY_QUERY", "1"));
    }
    let result = compiler.compile_bindless_with_reflection_effective(
        shader.source(),
        shader.effective_source(),
        target,
        &[("cs_main", crate::slang::SlangStage::Compute)],
        &path_refs,
        &extra_defines,
        shader.layout_checks(),
        shader.optimization_level(),
    )?;

    let mut reflection = result.reflection;
    if reflection.push_constant_categories.is_empty() {
        reflection.push_constant_categories =
            crate::slang::virtual_main::extract_push_constant_categories(shader.source());
    }
    #[cfg(all(feature = "dx12", target_os = "windows"))]
    if reflection.push_constant_slot_kinds.is_empty() {
        reflection.push_constant_slot_kinds =
            crate::slang::virtual_main::extract_push_constant_slot_kinds(shader.source());
    }

    Ok(Some((result.shader.data, reflection)))
}
