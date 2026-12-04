//! GPU runtime — the public machine root.
//!
//! [`Runtime`] is the cloneable, device-scoped agent: it owns retained parcels,
//! warehouse policy, shader and pipeline creation, capabilities, and diagnostics.
//! [`crate::Context`] is a per-submission timeline with transient/deposit pools.
//!
//! # Thread Safety
//!
//! Goldy uses a single-threaded command submission model with lock-free command recording:
//!
//! - **Scheme Recording**: [`crate::Scheme`] records commands without touching the GPU backend.
//!   You can build schemes on any thread.
//!
//! - **Resource Creation**: Creating resources ([`crate::Buffer`],
//!   [`RenderPipeline`](crate::RenderPipeline), etc.) acquires the backend lock.
//!   These operations are safe from any thread but serialize internally.
//!
//! - **Command Submission**: Submitting via [`crate::Scheme::submit`] or
//!   presenting a surface frame acquires the backend lock.
//!
//! ## Best Practices
//!
//! For optimal performance:
//! 1. Create resources during initialization, not per-frame
//! 2. Record schemes on any thread; declare buffer/parcel dependencies on each node
//! 3. Submit from a single thread (typically the main/render thread)
//!
//! This model is sufficient for most applications. Future versions may add
//! multi-queue support for parallel command submission if needed.

use crate::backend::{self, GpuBackend};
use crate::error::GoldyError;
use crate::handles::DeviceHandle;
use crate::shader_library::ShaderLibrary;
use crate::slang::{ShaderTarget, SlangCompiler, StructLayout};
use crate::types::*;
use crate::validation_env::Validation;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Unique ID generator for temp directories
static REGISTRY_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Information about a GPU adapter (physical device).
#[derive(Debug, Clone)]
pub struct AdapterInfo {
    /// Adapter index.
    pub id: u32,
    /// Runtime name.
    pub name: String,
    /// Vendor name.
    pub vendor: String,
    /// Backend type.
    pub backend: BackendType,
    /// Runtime type (discrete, integrated, etc.).
    pub device_type: DeviceType,
}

/// Process GPU memory usage reported by the OS / driver (when available).
///
/// On DX12 this comes from `IDXGIAdapter3::QueryVideoMemoryInfo`. Other backends
/// may leave this unset; callers can still use tracked allocator bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VideoMemoryInfo {
    /// Bytes currently used in the local (device) memory segment.
    pub local_current_bytes: u64,
    /// OS-reported budget for the local segment.
    pub local_budget_bytes: u64,
    /// Bytes currently used in the non-local (system / shared) segment, if queried.
    pub non_local_current_bytes: u64,
    /// OS-reported budget for the non-local segment.
    pub non_local_budget_bytes: u64,
}

/// Snapshot of a Metal buffer heap allocator's state.
#[derive(Debug, Clone, Copy, Default)]
pub struct BufferHeapStats {
    /// Total number of buffers ever allocated from the heap hierarchy (monotonically increasing).
    /// This counter does NOT decrease when buffers are freed.
    pub buffer_count: u32,
    /// Number of overflow heaps currently alive (0 in steady state).
    pub overflow_count: usize,
    /// Peak total bytes used across all heaps since last reset.
    pub high_water_bytes: u64,
    /// Size of the primary heap in bytes.
    pub primary_heap_bytes: u64,
}

/// Snapshot of a Metal texture heap allocator's state.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureHeapStats {
    /// Number of live textures currently allocated from the heap hierarchy.
    pub texture_count: u32,
    /// Number of overflow heaps currently alive (0 in steady state).
    pub overflow_count: usize,
}

/// GPU instance - entry point for Goldy.
///
/// Create an instance to enumerate adapters and create devices.
pub struct Instance {
    backend: Arc<Mutex<Box<dyn GpuBackend>>>,
}

impl Instance {
    /// Create a new Goldy instance, validating as [`Validation::from_env`] requests.
    pub fn new() -> Result<Self> {
        Self::with_validation(Validation::from_env())
    }

    /// Create a new Goldy instance whose backend and runtimes run the checks in `validation`.
    ///
    /// Some API-level switches are process-wide by nature: Metal reads
    /// `MTL_SHADER_VALIDATION` once, before its first device exists.
    pub fn with_validation(validation: Validation) -> Result<Self> {
        let backend = backend::create_shared_backend(validation)?;
        let backend_type = backend.lock().unwrap().backend_type();
        tracing::info!(?backend_type, ?validation, "Goldy instance created");
        Ok(Self { backend })
    }

    fn adapter_from_info(&self, info: AdapterInfo) -> Adapter {
        let caps = self.backend.lock().unwrap().adapter_capabilities(info.id);
        Adapter {
            inner: Arc::new(AdapterInner {
                backend: Arc::clone(&self.backend),
                info,
                caps,
            }),
        }
    }

    /// Enumerate available GPU adapters.
    pub fn enumerate_adapters(&self) -> Vec<Adapter> {
        let infos = self.backend.lock().unwrap().enumerate_adapters();
        let adapters: Vec<Adapter> = infos.into_iter().map(|info| self.adapter_from_info(info)).collect();
        tracing::debug!(count = adapters.len(), "Enumerated GPU adapters");
        for adapter in &adapters {
            tracing::debug!(
                id = adapter.inner.info.id,
                name = %adapter.inner.info.name,
                vendor = %adapter.inner.info.vendor,
                device_type = ?adapter.inner.info.device_type,
                "  adapter"
            );
        }
        adapters
    }

    /// Request an adapter matching the given options (wgpu-style).
    pub fn request_adapter(&self, opts: &RequestAdapterOptions) -> Result<Adapter> {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if self.backend_type() == BackendType::Dx12 && opts.force_fallback_adapter {
                tracing::info!("Using WARP fallback adapter");
                return self.adapter_for_id(crate::backend::dx12::WARP_ADAPTER_ID);
            }
        }

        tracing::info!(?opts.power_preference, "Requesting GPU adapter");
        let adapters = self.enumerate_adapters();
        anyhow::ensure!(!adapters.is_empty(), "No GPU adapters available");

        let adapter = match opts.power_preference {
            PowerPreference::HighPerformance => adapters
                .iter()
                .find(|a| a.device_type() == DeviceType::DiscreteGpu)
                .or_else(|| adapters.iter().find(|a| a.device_type() == DeviceType::IntegratedGpu))
                .or_else(|| adapters.iter().find(|a| a.device_type() == DeviceType::Other))
                .or(adapters.first()),
            PowerPreference::LowPower => adapters
                .iter()
                .find(|a| a.device_type() == DeviceType::IntegratedGpu)
                .or_else(|| adapters.iter().find(|a| a.device_type() == DeviceType::Cpu))
                .or(adapters.first()),
            PowerPreference::None => adapters.first(),
        }
        .context("No GPU adapters available")?;

        tracing::info!(
            adapter_id = adapter.inner.info.id,
            adapter_name = %adapter.inner.info.name,
            adapter_type = ?adapter.inner.info.device_type,
            "Selected GPU adapter"
        );

        Ok(adapter.clone())
    }

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    fn adapter_for_id(&self, adapter_id: u32) -> Result<Adapter> {
        let info = self
            .backend
            .lock()
            .unwrap()
            .enumerate_adapters()
            .into_iter()
            .find(|a| a.id == adapter_id)
            .with_context(|| format!("Invalid adapter ID: {adapter_id}"))?;
        Ok(self.adapter_from_info(info))
    }

    /// Get the backend type (Vulkan, Metal, DX12).
    pub fn backend_type(&self) -> BackendType {
        self.backend.lock().unwrap().backend_type()
    }
}

/// Options for [`Instance::request_adapter`].
#[derive(Debug, Clone)]
pub struct RequestAdapterOptions {
    /// Prefer a high-performance or low-power adapter when multiple are available.
    pub power_preference: PowerPreference,
    /// When true on DX12, select the WARP software adapter.
    pub force_fallback_adapter: bool,
}

impl Default for RequestAdapterOptions {
    fn default() -> Self {
        #[cfg(all(feature = "dx12", target_os = "windows"))]
        let force_fallback_adapter = crate::backend::dx12::env_force_warp();
        #[cfg(not(all(feature = "dx12", target_os = "windows")))]
        let force_fallback_adapter = false;
        Self {
            power_preference: PowerPreference::HighPerformance,
            force_fallback_adapter,
        }
    }
}

/// Power preference for adapter selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerPreference {
    /// No preference — use the first enumerated adapter.
    None,
    /// Prefer integrated / low-power GPUs.
    LowPower,
    /// Prefer discrete / high-performance GPUs, with integrated and other fallbacks.
    HighPerformance,
}

/// Descriptor for [`Adapter::request_runtime`].
#[derive(Debug, Clone, Default)]
pub struct RuntimeDescriptor {
    /// Optional debug label for the logical device.
    pub label: Option<String>,

    /// How large pure-compute partitions are subdivided into submissions.
    ///
    /// `None` keeps the backend default ([`ComputePartitionSplit::None`] on Metal, CUDA,
    /// and WebGPU; [`ComputePartitionSplit::BarrierCost`] on Vulkan, DX12, and CPU).
    /// `GOLDY_PARTITION_SPLIT` overrides this when it parses as `none`, `barrier`,
    /// `overlap`, or `overlap:<head>,<growth>`. An unrecognized value is logged and ignored.
    pub compute_partition_split: Option<ComputePartitionSplit>,

    /// Bytes one storage binding may address, when below the adapter's
    /// [`RuntimeCapabilities::storage_binding_range`]. At least 4096.
    ///
    /// Buffers larger than the effective range bind through windows of it, so a
    /// small value runs those paths on any adapter.
    pub storage_binding_range: Option<u64>,
}

/// The smallest [`RuntimeDescriptor::storage_binding_range`].
const MIN_STORAGE_BINDING_RANGE: u64 = 4096;

pub(crate) struct AdapterInner {
    backend: Arc<Mutex<Box<dyn GpuBackend>>>,
    info: AdapterInfo,
    caps: RuntimeCapabilities,
}

/// A physical GPU adapter with immutable capabilities.
#[derive(Clone)]
pub struct Adapter {
    pub(crate) inner: Arc<AdapterInner>,
}

impl std::fmt::Debug for Adapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Adapter")
            .field("info", &self.inner.info)
            .finish_non_exhaustive()
    }
}

impl Adapter {
    /// Immutable adapter metadata (name, vendor, device type, backend).
    pub fn get_info(&self) -> AdapterInfo {
        self.inner.info.clone()
    }

    /// Immutable capability snapshot for this adapter.
    pub fn capabilities(&self) -> RuntimeCapabilities {
        self.inner.caps.clone()
    }

    pub(crate) fn cpu_emulated(&self) -> bool {
        self.inner.caps.cpu_emulated
    }

    /// Create a logical [`Runtime`] on this adapter.
    pub fn request_runtime(&self, desc: &RuntimeDescriptor) -> Result<Runtime> {
        let compute_partition_split =
            resolve_compute_partition_split(self.inner.caps.compute_partition_split, desc.compute_partition_split);
        let storage_binding_range = match desc.storage_binding_range {
            Some(bytes) if bytes < MIN_STORAGE_BINDING_RANGE => {
                anyhow::bail!("storage_binding_range {bytes} is below {MIN_STORAGE_BINDING_RANGE} bytes")
            }
            Some(bytes) => bytes.min(self.inner.caps.storage_binding_range),
            None => self.inner.caps.storage_binding_range,
        };
        tracing::debug!(adapter_id = self.inner.info.id, "Creating device for adapter");
        let mut backend = self.inner.backend.lock().unwrap();
        let handle = backend.create_device(self.inner.info.id)?;
        if storage_binding_range < self.inner.caps.storage_binding_range {
            backend.limit_storage_binding_range(handle, storage_binding_range);
        }
        let validation = backend.validation();

        #[cfg(all(feature = "dx12", target_os = "windows"))]
        {
            if self.inner.info.id == crate::backend::dx12::WARP_ADAPTER_ID
                && backend.backend_type() == BackendType::Dx12
            {
                crate::backend::dx12::log_warp_module_path_once();
            }
        }

        drop(backend);

        let mut registry = ShaderLibraryRegistry::new();
        registry.register(ShaderLibrary::goldy_experimental())?;

        tracing::info!(
            adapter_id = self.inner.info.id,
            device_type = ?self.inner.info.device_type,
            ?compute_partition_split,
            "GPU device created"
        );

        Ok(Runtime {
            inner: Arc::new(DeviceInner {
                backend: Arc::clone(&self.inner.backend),
                handle,
                adapter: self.clone(),
                library_registry: Arc::new(Mutex::new(registry)),
                vram_allocator: Arc::new(crate::vram_allocator::DefaultVramAllocator::new()),
                bookkeeping: Arc::new(crate::parcel::PoolBookkeeping::new()),
                owns_backend_device: true,
                slang: Arc::new(OnceLock::new()),
                shared_kernels: Arc::default(),
                validation,
                compute_partition_split,
                storage_binding_range,
                #[cfg(test)]
                compile_gate: Arc::default(),
            }),
        })
    }

    /// Get the adapter ID.
    pub fn id(&self) -> u32 {
        self.inner.info.id
    }

    /// Get the adapter name.
    pub fn name(&self) -> &str {
        &self.inner.info.name
    }

    /// Get the device type.
    pub fn device_type(&self) -> DeviceType {
        self.inner.info.device_type
    }

    /// Get the vendor name.
    pub fn vendor(&self) -> &str {
        &self.inner.info.vendor
    }
}

/// How a large pure-compute partition is subdivided into separate submissions.
///
/// Present, render-pass, CPU-dispatch, and retainability boundaries always split a
/// schedule; this policy only refines the pure-compute partitions between them.
/// Every choice is a function of the schedule's shape alone, so a retained scheme
/// splits identically on every submit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputePartitionSplit {
    /// One submission per partition.
    None,
    /// Split once at the wave boundary with the most barriered resources (typically
    /// coarse→fine), so the two halves can overlap in the GPU pipeline.
    BarrierCost,
    /// Commit a short head early so the GPU executes it while the CPU encodes the
    /// rest. Chunks are counted in schedule nodes: the first holds `head`, and each
    /// later chunk holds `growth` times the previous one, so each chunk can be encoded
    /// while the GPU runs the one before it. A remainder smaller than `head` joins the
    /// last chunk, and partitions under `2 * head` nodes stay whole.
    EncodeOverlap { head: u32, growth: u32 },
}

impl ComputePartitionSplit {
    /// Preset for [`Self::EncodeOverlap`]. On an M1 llama decode step (about 63
    /// dispatches), heads of 4–16 nodes and growth from 2 up to a plain two-way split
    /// all measured within noise.
    pub const ENCODE_OVERLAP_DEFAULT: Self = Self::EncodeOverlap { head: 8, growth: 2 };

    fn parse(v: &str) -> Option<Self> {
        match v {
            "none" => Some(Self::None),
            "barrier" => Some(Self::BarrierCost),
            "overlap" => Some(Self::ENCODE_OVERLAP_DEFAULT),
            _ => {
                let (head, growth) = v.strip_prefix("overlap:")?.split_once(',')?;
                Some(Self::EncodeOverlap {
                    head: head.trim().parse().ok().filter(|&h| h > 0)?,
                    growth: growth.trim().parse().ok().filter(|&g| g > 0)?,
                })
            }
        }
    }
}

/// `GOLDY_PARTITION_SPLIT`, when it parses, wins over `requested` and `backend`.
///
/// An unrecognized value is logged once per runtime and ignored. The result is fixed
/// when the runtime is created: retained partition plans are cached against it.
fn resolve_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
) -> ComputePartitionSplit {
    let env = std::env::var("GOLDY_PARTITION_SPLIT").ok();
    select_compute_partition_split(backend, requested, env.as_deref())
}

fn select_compute_partition_split(
    backend: ComputePartitionSplit,
    requested: Option<ComputePartitionSplit>,
    env: Option<&str>,
) -> ComputePartitionSplit {
    let fallback = requested.unwrap_or(backend);
    let Some(value) = env else {
        return fallback;
    };
    match ComputePartitionSplit::parse(value) {
        Some(split) => split,
        None => {
            tracing::warn!(
                %value,
                "unrecognized GOLDY_PARTITION_SPLIT; using the runtime's partition split"
            );
            fallback
        }
    }
}

/// Runtime capabilities and format preferences.
///
/// Use this to query the optimal formats and limits for your use case.
#[derive(Debug, Clone)]
pub struct RuntimeCapabilities {
    /// Preferred format for window surfaces (swapchains).
    /// For windowed apps, use this for `RenderPipelineDesc::target_format`.
    pub preferred_surface_format: TextureFormat,

    /// Preferred format for off-screen render targets.
    /// For headless rendering (video encoding, CPU readback), use this format.
    pub preferred_render_target_format: TextureFormat,

    /// Formats supported for window surfaces.
    pub supported_surface_formats: Vec<TextureFormat>,

    /// Formats supported for render targets.
    pub supported_render_target_formats: Vec<TextureFormat>,

    /// Whether [`crate::types::BufferFlags::CPU_READABLE`] scattered buffers can be read from CPU
    /// without a GPU copy.
    ///
    /// `true` on Vulkan (`HOST_VISIBLE` storage) and Metal (Shared storage). `false` on Direct3D 12
    /// (requires GPU copy to a READBACK heap).
    pub has_zero_copy_storage_readback: bool,

    /// How costly in-place buffer resize (`resize_to`) is on this device.
    pub buffer_resize_cost: BufferResizeCost,

    /// Sparse / tile page size when applicable; informational for aligning resize hints.
    pub buffer_page_size: u64,

    /// Whether `hint_unused_above` on backing buffer allocations can return physical memory to the system.
    pub buffer_decommit_supported: bool,

    /// Whether [`crate::Scheme::defer_host_write`] / host-observed waits are applied before
    /// GPU execute (DX12, Vulkan, and Metal submission workers; WebGPU at enqueue on the
    /// caller thread via queue-ordered `Queue::write_buffer`).
    ///
    /// When `true`, Ekrano uses nonblocking resource reuse (ledger epochs) instead of a
    /// coarse `begin_frame` GPU wait. When `false`, callers must keep synchronous host
    /// writes and render-thread reuse gates.
    pub host_sidecar_on_submit_worker: bool,

    /// How large pure-compute partitions are subdivided into separate submissions.
    ///
    /// On an [`Adapter`] this is the backend default: [`ComputePartitionSplit::None`] on
    /// Metal, CUDA, and WebGPU, and [`ComputePartitionSplit::BarrierCost`] on Vulkan,
    /// DX12, and CPU. On a [`Runtime`] it is that default, then
    /// [`RuntimeDescriptor::compute_partition_split`], then `GOLDY_PARTITION_SPLIT`
    /// when the variable parses.
    pub compute_partition_split: ComputePartitionSplit,

    /// Whether the fresh Scheme submit path may fuse an upload-only partition with
    /// the immediately following compute partition into one command buffer.
    ///
    /// Enabled on Metal so blit uploads and compute dispatches share one
    /// `MTLCommandBuffer` (blit encoder → compute encoder). Disabled elsewhere:
    /// upload and compute partitions remain separate submissions.
    pub fuse_upload_with_compute_partitions: bool,

    /// Adapter exposes inline ray queries (Vulkan `VK_KHR_ray_query` + acceleration
    /// structures, DXR tier 1.1, Metal `supportsRaytracing`).
    ///
    /// When `true`, [`crate::AccelerationStructure`] create/build and `Accel` shader
    /// parameters are available. WebGPU reports `false` until WGSL inline ray query
    /// is wired through Slang.
    pub ray_query: bool,

    /// Adapter exposes ray-tracing pipelines (Vulkan `VK_KHR_ray_tracing_pipeline`,
    /// DXR tier 1.0+). Metal reports this as `false` (use [`Self::ray_query`] instead).
    ///
    /// When `true`, [`crate::RayTracingPipeline`] and [`crate::Scheme::trace_rays`] are available.
    pub ray_tracing_pipelines: bool,

    /// Adapter exposes mesh shaders (Vulkan `VK_EXT_mesh_shader`, DX12 mesh-shader
    /// tier 1, Metal Apple7 / Mac2 / Metal3).
    ///
    /// When `true`, [`crate::MeshPipeline`] and [`crate::SchemeRenderPassBuilder::dispatch_mesh`]
    /// are available on Vulkan, DX12, and Metal.
    pub mesh_shaders: bool,

    /// Adapter exposes amplification / task / object shaders with mesh shaders.
    ///
    /// When `true`, [`crate::MeshPipelineDesc::amplification`] may be set.
    pub amplification_shaders: bool,

    /// Threads per subgroup (warp, wave) of a compute workgroup, when every subgroup
    /// has exactly this many and holds consecutive local invocations of a
    /// one-dimensional workgroup. `None` when the width can vary or is unknown.
    ///
    /// Automatic fusion exchanges partial sums through subgroup reads when it is set.
    pub subgroup_width: Option<u32>,

    /// Whether a subgroup multiplies 16×16 f16 matrices into f32 accumulators on
    /// matrix units (CUDA tensor cores from compute capability 8.0).
    ///
    /// Automatic fusion uses them only for schemes that admit
    /// [`crate::ContractionPrecision::F16Factors`].
    pub matrix_multiply: bool,

    /// Where the device's shader compilers may fuse floating-point operations the
    /// source rounds separately, such as a product into the sum that reads it.
    ///
    /// Under [`crate::ArithmeticPolicy::MatchRecorded`], automatic fusion declines
    /// whatever this exposes, so fused results stay bit-identical to the recorded
    /// dispatches. Unknown devices report [`crate::FpContraction::Anywhere`].
    pub fp_contraction: crate::FpContraction,

    /// The device runs shaders on the CPU (a software implementation).
    ///
    /// Vulkan sets this from `VkPhysicalDeviceProperties::deviceType ==
    /// VK_PHYSICAL_DEVICE_TYPE_CPU`. Other backends set it from the same kind of
    /// device-type report, not from the device's name. Automatic fusion stays off
    /// when this is set, unless `GOLDY_FUSION=1`.
    pub cpu_emulated: bool,

    /// Bytes one storage-buffer binding may address (Vulkan `maxStorageBufferRange`).
    /// `u64::MAX` where bindings are unbounded.
    ///
    /// A larger buffer binds through windows of this range; see
    /// [`Runtime::storage_binding_range`].
    pub storage_binding_range: u64,
}

impl Default for RuntimeCapabilities {
    fn default() -> Self {
        Self {
            preferred_surface_format: TextureFormat::Bgra8UnormSrgb,
            preferred_render_target_format: TextureFormat::Rgba8Unorm,
            supported_surface_formats: vec![TextureFormat::Bgra8UnormSrgb, TextureFormat::Bgra8Unorm],
            supported_render_target_formats: vec![
                TextureFormat::Rgba8Unorm,
                TextureFormat::Rgba8UnormSrgb,
                TextureFormat::Bgra8Unorm,
                TextureFormat::Bgra8UnormSrgb,
                TextureFormat::Rgba16Float,
                TextureFormat::Rgba32Float,
            ],
            has_zero_copy_storage_readback: true,
            buffer_resize_cost: BufferResizeCost::Copy,
            buffer_page_size: 64 * 1024,
            buffer_decommit_supported: false,
            host_sidecar_on_submit_worker: false,
            compute_partition_split: ComputePartitionSplit::BarrierCost,
            fuse_upload_with_compute_partitions: false,
            ray_query: false,
            ray_tracing_pipelines: false,
            mesh_shaders: false,
            amplification_shaders: false,
            subgroup_width: None,
            matrix_multiply: false,
            fp_contraction: crate::FpContraction::Anywhere,
            cpu_emulated: false,
            storage_binding_range: u64::MAX,
        }
    }
}

/// A GPU device - used to create resources and render.
///
/// `Runtime` is a lightweight, cloneable handle (internally reference-counted).
/// Cloning a `Runtime` is cheap (`Arc` bump) and gives you another handle to the
/// same underlying GPU device. The physical device is only torn down once every
/// `Runtime` handle **and** every resource created from it have been dropped.
///
/// # Thread Safety
///
/// Internally, `Runtime` uses a `Mutex` to serialize backend operations. This means:
/// - Resource creation is thread-safe but serializes internally
/// - Scheme recording via [`crate::Scheme`] is lock-free on the CPU side
/// - Scheme submission acquires the lock
///
/// See the [module documentation](self) for best practices.
///
/// # Shader Libraries
///
/// The device maintains a registry of shader libraries that are automatically
/// available to all shaders compiled for this device. The built-in `goldy`
/// library is registered by default.
///
/// ```rust,ignore
/// use goldy::ShaderLibrary;
///
/// // Register a custom library
/// runtime.register_library(ShaderLibrary::from_source("mylib", "module mylib;"))?;
///
/// // Check if a library is registered
/// assert!(runtime.has_library("goldy"));
/// ```
pub struct Runtime {
    pub(crate) inner: Arc<DeviceInner>,
}

pub(crate) struct DeviceInner {
    pub(crate) backend: Arc<Mutex<Box<dyn GpuBackend>>>,
    pub(crate) handle: DeviceHandle,
    adapter: Adapter,
    library_registry: Arc<Mutex<ShaderLibraryRegistry>>,
    vram_allocator: Arc<dyn crate::vram_allocator::VramAllocatorAlloc>,
    /// Byte ledger for parcels acquired through [`Runtime::acquire_buffer`] / `acquire_texture`.
    pub(crate) bookkeeping: Arc<crate::parcel::PoolBookkeeping>,
    /// When `false`, this [`Runtime`] is a logical alias (e.g. [`Runtime::with_vram_allocator`]);
    /// dropping it must not call [`GpuBackend::destroy_device`] on the shared handle.
    pub(crate) owns_backend_device: bool,
    /// Frontend Slang session for compile-outside-mutex. Shared across device aliases.
    pub(crate) slang: Arc<OnceLock<Arc<SlangCompiler>>>,
    /// The contexts' [`SharedKernels`], held weakly. Shared across device aliases.
    shared_kernels: Arc<Mutex<Weak<SharedKernels>>>,
    /// The backend's [`Validation`], read once so hot paths need not lock the backend.
    pub(crate) validation: Validation,
    /// Partition policy for this runtime. See [`resolve_compute_partition_split`].
    compute_partition_split: ComputePartitionSplit,
    /// Bytes one storage binding addresses on this runtime. See [`Runtime::storage_binding_range`].
    storage_binding_range: u64,
    #[cfg(test)]
    compile_gate: Arc<CompileGate>,
}

/// How this runtime runs its background compiles (specialized variants, fused kernels)
/// in tests.
#[cfg(test)]
#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum CompileMode {
    /// On worker threads, as outside tests.
    #[default]
    Background,
    /// On worker threads that wait to start until the [`CompileHold`] drops, so a test can
    /// submit while compiles are outstanding however fast they would run.
    Held,
    /// To completion inside the submit that starts them, so a test of what the predictor
    /// or planner decides on each submit does not depend on compile timing.
    Inline,
}

#[cfg(test)]
#[derive(Default)]
pub(crate) struct CompileGate {
    mode: Mutex<CompileMode>,
    released: std::sync::Condvar,
}

/// Releases a [`CompileGate`] held by [`Runtime::hold_compiles`] when dropped.
#[cfg(test)]
pub(crate) struct CompileHold(Arc<CompileGate>);

#[cfg(test)]
impl Drop for CompileHold {
    fn drop(&mut self) {
        *self.0.mode.lock().unwrap() = CompileMode::Background;
        self.0.released.notify_all();
    }
}

/// Kernels compiled once for every context on a runtime.
///
/// Each cached pipeline holds its runtime, so the runtime holds this only weakly:
/// the contexts own it, and it drops with the last of them.
#[derive(Default)]
pub(crate) struct SharedKernels {
    /// Fused-kernel compiles, shared by every scheme on this runtime.
    pub(crate) fusion_compiles: Arc<crate::fusion_plan::CompileCache>,
    /// Lazily compiled stdlib MatMul kernels, indexed by [`crate::ops::matmul::MatMulFallback`].
    stdlib_matmul:
        Mutex<[Option<Arc<crate::ops::matmul::StdlibMatMulPipelines>>; crate::ops::matmul::MatMulFallback::COUNT]>,
}

impl SharedKernels {
    pub(crate) fn stdlib_matmul_f32(
        &self,
        runtime: &Runtime,
        kind: crate::ops::matmul::MatMulFallback,
        policy: crate::ArithmeticPolicy,
    ) -> Result<Arc<crate::compute::ComputePipeline>, GoldyError> {
        let index = kind as usize;
        if let Some(kernel) = self.stdlib_matmul.lock().unwrap()[index].clone() {
            return kernel.select(policy).map_err(GoldyError::Backend);
        }
        let kernel = Arc::new(crate::ops::matmul::prepare_stdlib(runtime, kind, policy).map_err(GoldyError::Backend)?);
        let mut slots = self.stdlib_matmul.lock().unwrap();
        if let Some(existing) = slots[index].as_ref() {
            return existing.select(policy).map_err(GoldyError::Backend);
        }
        slots[index] = Some(Arc::clone(&kernel));
        kernel.select(policy).map_err(GoldyError::Backend)
    }
}

impl Clone for Runtime {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Internal registry for shader libraries.
struct ShaderLibraryRegistry {
    libraries: HashMap<String, ShaderLibrary>,
    /// Temp directory for library sources (lazily created)
    temp_dir: Option<PathBuf>,
    /// Whether temp files are out of sync with libraries
    dirty: bool,
}

impl ShaderLibraryRegistry {
    fn new() -> Self {
        Self {
            libraries: HashMap::new(),
            temp_dir: None,
            dirty: true,
        }
    }

    fn register(&mut self, library: ShaderLibrary) -> Result<()> {
        let name = library.name().to_string();
        if self.libraries.contains_key(&name) {
            anyhow::bail!("Library '{}' is already registered", name);
        }
        self.libraries.insert(name, library);
        self.dirty = true;
        Ok(())
    }

    fn unregister(&mut self, name: &str) -> bool {
        if self.libraries.remove(name).is_some() {
            self.dirty = true;
            true
        } else {
            false
        }
    }

    fn has(&self, name: &str) -> bool {
        self.libraries.contains_key(name)
    }

    fn list(&self) -> Vec<&str> {
        self.libraries.keys().map(|s| s.as_str()).collect()
    }

    /// Ensure temp files are written and return search paths.
    fn get_search_paths(&mut self) -> Result<Vec<PathBuf>> {
        if self.libraries.is_empty() {
            return Ok(vec![]);
        }

        // Create temp directory if needed
        if self.temp_dir.is_none() {
            let unique_id = REGISTRY_COUNTER.fetch_add(1, Ordering::Relaxed);
            let temp_dir = std::env::temp_dir().join(format!("goldy-shaders-{}-{}", std::process::id(), unique_id));
            std::fs::create_dir_all(&temp_dir).context("Failed to create shader library temp directory")?;
            self.temp_dir = Some(temp_dir);
        }

        // Write library files if dirty
        if self.dirty {
            let temp_dir = self.temp_dir.as_ref().unwrap();

            for library in self.libraries.values() {
                for (module_path, source) in library.modules() {
                    // Convert module path (with forward slashes) to OS-appropriate file path
                    let mut file_path = temp_dir.clone();
                    for component in module_path.split('/') {
                        file_path = file_path.join(component);
                    }
                    file_path.set_extension("slang");

                    // Ensure parent directories exist
                    if let Some(parent) = file_path.parent() {
                        std::fs::create_dir_all(parent).context("Failed to create module directory")?;
                    }

                    std::fs::write(&file_path, source)
                        .with_context(|| format!("Failed to write module: {}", module_path))?;
                }
            }

            self.dirty = false;
        }

        Ok(vec![self.temp_dir.clone().unwrap()])
    }
}

impl Drop for ShaderLibraryRegistry {
    fn drop(&mut self) {
        // Clean up temp directory
        if let Some(temp_dir) = self.temp_dir.take() {
            let _ = std::fs::remove_dir_all(temp_dir);
        }
    }
}

impl Runtime {
    // =======================================================================
    // VramAllocator
    // =======================================================================

    /// Returns the currently installed [`VramAllocator`].
    ///
    /// The default is [`DefaultVramAllocator`] which delegates directly to the
    /// backend with no overhead.
    ///
    /// [`VramAllocator`]: crate::vram_allocator::VramAllocator
    /// [`DefaultVramAllocator`]: crate::vram_allocator::DefaultVramAllocator
    pub(crate) fn vram_allocator(&self) -> &dyn crate::vram_allocator::VramAllocator {
        self.inner.vram_allocator.as_ref()
    }

    /// Returns a clone of the [`Arc`] holding the current buffer allocator.
    ///
    /// [`VramAllocatorAlloc`]: crate::vram_allocator::VramAllocatorAlloc
    #[allow(dead_code)] // device alias tests
    pub(crate) fn vram_allocator_arc(&self) -> Arc<dyn crate::vram_allocator::VramAllocatorAlloc> {
        Arc::clone(&self.inner.vram_allocator)
    }

    /// Create a new `Runtime` handle sharing the same GPU device but using
    /// a different [`VramAllocator`].
    ///
    /// All resources created through the returned handle will go through the
    /// new allocator. Resources created through the original handle are
    /// unaffected.
    ///
    /// [`VramAllocator`]: crate::vram_allocator::VramAllocator
    #[allow(dead_code)] // device alias tests
    pub(crate) fn with_vram_allocator(&self, allocator: Arc<dyn crate::vram_allocator::VramAllocatorAlloc>) -> Self {
        Self {
            inner: Arc::new(DeviceInner {
                backend: Arc::clone(&self.inner.backend),
                handle: self.inner.handle,
                adapter: self.inner.adapter.clone(),
                library_registry: Arc::clone(&self.inner.library_registry),
                vram_allocator: allocator,
                bookkeeping: Arc::new(crate::parcel::PoolBookkeeping::new()),
                owns_backend_device: false,
                slang: Arc::clone(&self.inner.slang),
                shared_kernels: Arc::clone(&self.inner.shared_kernels),
                validation: self.inner.validation,
                compute_partition_split: self.inner.compute_partition_split,
                storage_binding_range: self.inner.storage_binding_range,
                #[cfg(test)]
                compile_gate: Arc::clone(&self.inner.compile_gate),
            }),
        }
    }

    /// Install an [`AllocationPolicy`](crate::allocation_policy::AllocationPolicy) on the
    /// device's [`DefaultVramAllocator`](crate::vram_allocator::DefaultVramAllocator).
    ///
    /// Fails if a policy is already installed.
    #[cfg(test)]
    pub(crate) fn set_allocation_policy(
        &self,
        policy: Arc<dyn crate::allocation_policy::AllocationPolicy>,
    ) -> anyhow::Result<()> {
        self.inner.vram_allocator.set_allocation_policy(policy)
    }

    /// Install an allocation policy if the device still has the default no-op policy.
    ///
    /// Pass a [`BudgetPolicy`](crate::BudgetPolicy) for live-byte tracking (and optional budget).
    pub fn ensure_allocation_policy(&self, policy: Arc<crate::allocation_policy::BudgetPolicy>) -> anyhow::Result<()> {
        self.inner.vram_allocator.ensure_allocation_policy(policy)
    }

    fn parcel_deed(&self) -> crate::vram_allocator::ParcelDeed {
        crate::vram_allocator::ParcelDeed::new(Arc::downgrade(&self.inner.vram_allocator))
    }

    fn finish_buffer_alloc(&self, mut buf: crate::buffer::Allocation) -> anyhow::Result<crate::buffer::Allocation> {
        buf.set_deed(self.parcel_deed());
        Ok(buf)
    }

    fn finish_texture_alloc(
        &self,
        mut tex: crate::texture::TextureBacking,
    ) -> anyhow::Result<crate::texture::TextureBacking> {
        tex.set_deed(self.parcel_deed());
        Ok(tex)
    }

    /// Allocate a GPU buffer through the device's [`VramAllocator`].
    ///
    /// Crate-internal entry point for runtime allocators and pools. Application code should
    /// use [`Runtime::acquire_buffer`](crate::Runtime::acquire_buffer) instead.
    /// Allocations receive an accounting deed and honor the installed allocator's budget
    /// and telemetry.
    ///
    /// [`VramAllocator`]: crate::vram_allocator::VramAllocator
    /// [`VramAllocator::alloc_buffer`]: crate::vram_allocator::VramAllocator::alloc_buffer
    pub(crate) fn alloc_buffer(
        &self,
        size: u64,
        access: BufferKind,
        element_stride: Option<u32>,
        flags: BufferFlags,
    ) -> anyhow::Result<crate::buffer::Allocation> {
        let buf = self
            .inner
            .vram_allocator
            .alloc_buffer(self, size, access, element_stride, flags)?;
        self.finish_buffer_alloc(buf)
    }

    /// Allocate a GPU buffer with a capacity hint through the device's [`VramAllocator`].
    ///
    /// [`VramAllocator`]: crate::vram_allocator::VramAllocator
    #[cfg(test)]
    pub(crate) fn alloc_buffer_with_capacity(
        &self,
        initial_size: u64,
        expected_max: u64,
        access: BufferKind,
        flags: BufferFlags,
    ) -> anyhow::Result<crate::buffer::Allocation> {
        let buf =
            self.inner
                .vram_allocator
                .alloc_buffer_with_capacity(self, initial_size, expected_max, access, flags)?;
        self.finish_buffer_alloc(buf)
    }

    /// Allocate a buffer initialized with typed data (element stride from `T`).
    #[cfg(test)]
    pub(crate) fn alloc_buffer_with_data<T: crate::buffer::StructuredBufferElement>(
        &self,
        data: &[T],
        access: BufferKind,
    ) -> anyhow::Result<crate::buffer::Allocation> {
        let encoded = T::gpu_encode_slice(data);
        let bytes = encoded.as_ref();
        let stride = T::gpu_element_stride() as u32;
        self.alloc_buffer_with_bytes_stride(bytes, access, stride)
    }

    /// Allocate a buffer initialized with raw bytes and a custom element stride.
    #[cfg(test)]
    pub(crate) fn alloc_buffer_with_bytes_stride(
        &self,
        data: &[u8],
        access: BufferKind,
        element_stride: u32,
    ) -> anyhow::Result<crate::buffer::Allocation> {
        self.alloc_buffer_with_bytes_stride_and_flags(data, access, element_stride, BufferFlags::empty())
    }

    /// Like [`Self::alloc_buffer_with_bytes_stride`], with explicit [`BufferFlags`].
    pub(crate) fn alloc_buffer_with_bytes_stride_and_flags(
        &self,
        data: &[u8],
        access: BufferKind,
        element_stride: u32,
        flags: BufferFlags,
    ) -> anyhow::Result<crate::buffer::Allocation> {
        let buf = self.alloc_buffer(data.len() as u64, access, Some(element_stride), flags)?;
        buf.write(0, data)?;
        Ok(buf)
    }

    /// Allocate a GPU texture through the device's [`VramAllocator`].
    ///
    /// All public texture creation goes through this method. Allocations receive an
    /// accounting deed and honor the installed allocator's budget and telemetry.
    ///
    /// [`VramAllocator`]: crate::vram_allocator::VramAllocator
    /// [`VramAllocatorAlloc::alloc_texture`]: crate::vram_allocator::VramAllocatorAlloc::alloc_texture
    pub(crate) fn alloc_texture(
        &self,
        width: u32,
        height: u32,
        format: TextureFormat,
        access: TextureKind,
        flags: TextureFlags,
    ) -> anyhow::Result<crate::texture::TextureBacking> {
        let tex = self
            .inner
            .vram_allocator
            .alloc_texture(self, width, height, format, access, flags)?;
        self.finish_texture_alloc(tex)
    }

    // =======================================================================
    // Runtime metadata
    // =======================================================================

    /// Physical adapter this device was created from.
    pub fn adapter(&self) -> &Adapter {
        &self.inner.adapter
    }

    /// Get the adapter ID this device was created on.
    pub fn adapter_id(&self) -> u32 {
        self.inner.adapter.id()
    }

    /// Identity of this handle's device substrate. Clones of the same [`Runtime`] share it.
    pub fn substrate_ptr(&self) -> *const () {
        Arc::as_ptr(&self.inner).cast()
    }

    /// Get the device type (discrete GPU, integrated GPU, CPU/software, etc.).
    pub fn device_type(&self) -> DeviceType {
        self.inner.adapter.device_type()
    }

    /// [`RuntimeCapabilities::cpu_emulated`], without cloning the capability snapshot.
    pub(crate) fn cpu_emulated(&self) -> bool {
        self.adapter().cpu_emulated()
    }

    /// Resources one fused kernel may bind: the dispatch cap, or fewer when the
    /// device's shader-stage storage-buffer limit is smaller (WebGPU).
    pub(crate) fn fusion_resource_limit(&self) -> usize {
        use crate::backend::shared::MAX_DISPATCH_RESOURCES;
        let cap = self
            .inner
            .backend
            .lock()
            .unwrap()
            .max_shader_storage_buffers(self.inner.handle);
        (cap as usize).min(MAX_DISPATCH_RESOURCES)
    }

    /// Graphics backend used by this device (Vulkan, Dx12, Metal, ...).
    pub fn backend_type(&self) -> BackendType {
        self.inner.backend.lock().unwrap().backend_type()
    }

    /// The checks this runtime's backend runs (see [`Instance::with_validation`]).
    pub fn validation(&self) -> Validation {
        self.inner.validation
    }

    /// The kernels every live context on this runtime shares; a new set when none is live.
    pub(crate) fn shared_kernels(&self) -> Arc<SharedKernels> {
        let mut slot = self.inner.shared_kernels.lock().unwrap();
        slot.upgrade().unwrap_or_else(|| {
            let kernels = Arc::new(SharedKernels::default());
            *slot = Arc::downgrade(&kernels);
            kernels
        })
    }

    /// Check if the device is still valid.
    pub fn is_valid(&self) -> bool {
        self.inner.backend.lock().unwrap().is_device_valid(self.inner.handle)
    }

    /// Create a submission/timeline context bound to this device.
    ///
    /// The context holds an `Arc` clone of the device substrate, so the device
    /// outlives the context. Submit, wait, signal, and reclamation APIs live on [`Context`].
    pub fn create_context(&self) -> Result<crate::context::Context, GoldyError> {
        crate::context::Context::new(self.clone())
    }

    /// Latest device-global submission sequence retired on the GPU.
    ///
    /// Epochs from any [`crate::Scheme::submit`] on this device share one value space; use this
    /// when reclaiming deferred frees keyed by timeline value (e.g. heap transient allocator).
    pub(crate) fn timeline_retired(&self) -> crate::timeline::TimelineValue {
        self.inner
            .backend
            .lock()
            .unwrap()
            .device_timeline_retired(self.inner.handle)
    }

    /// GPU progress for a live context on this device (for ledger / parcel queries).
    pub(crate) fn context_gpu_progress(
        &self,
        ctx: crate::backend::ContextHandle,
    ) -> Option<crate::timeline::TimelineValue> {
        Some(self.inner.backend.lock().unwrap().gpu_progress(ctx))
    }

    /// Block until the device-global timeline has retired at least `value`.
    ///
    /// Unlike [`Context::wait_until`], this does not require the caller to hold the same
    /// [`Context`] that submitted `value`. The backend searches across all live contexts
    /// on this device for the one that produced `value` and waits on its native primitive
    /// (Metal `MTLSharedEvent`, Vulkan timeline semaphore, DX12 fence).
    ///
    /// Use this from allocators and other device-scoped objects that receive epoch values
    /// from external contexts they do not own.
    ///
    /// [`Context::wait_until`]: crate::Context::wait_until
    pub(crate) fn wait_until_retired(&self, value: crate::timeline::TimelineValue) -> Result<(), GoldyError> {
        let mut backend = self.inner.backend.lock().unwrap();
        backend.device_wait_until(self.inner.handle, value).map_err(|e| {
            drop(backend);
            GoldyError::Backend(e)
        })
    }

    /// Wait for all GPU work, then drop deferred VRAM payloads (test fixture reset).
    ///
    /// Used by [`crate::test_support::SerialGpuRuntime::exclusive`] after taking exclusive
    /// ownership of the shared CUDA lib-test device. Not `cfg(test)`-only because
    /// `test_support` is linked into integration tests as well.
    #[cfg(all(feature = "cuda", feature = "graphics", feature = "dx12", target_os = "windows"))]
    pub(crate) fn wait_idle_and_drain_deferred_for_test(&self) {
        {
            let mut backend = self.inner.backend.lock().unwrap();
            let _ = backend.device_wait_idle(self.inner.handle);
        }
        self.vram_allocator().drain();
    }

    /// Returns `true` if the device has been permanently lost.
    ///
    /// After this returns `true`, all further submit / wait calls will fail with
    /// [`GoldyError::DeviceLost`]. The device should be dropped and re-created.
    pub fn is_device_lost(&self) -> bool {
        self.inner.backend.lock().unwrap().is_device_lost(self.inner.handle)
    }

    /// Live VRAM bytes tracked by the device's allocation policy (allocations − frees).
    ///
    /// Requires an installed [`BudgetPolicy`](crate::BudgetPolicy) (or equivalent). Returns 0
    /// when no tracking policy is installed.
    pub fn tracked_vram_bytes(&self) -> u64 {
        self.inner.vram_allocator.allocated_bytes()
    }

    /// OS/driver video-memory usage for this device, when the backend can query it.
    ///
    /// On DX12 this is `IDXGIAdapter3::QueryVideoMemoryInfo` (local + non-local segments).
    pub fn video_memory_info(&self) -> Option<VideoMemoryInfo> {
        self.inner.backend.lock().unwrap().query_video_memory(self.inner.handle)
    }

    /// Number of bindless descriptor slots still available for allocation in
    /// the given `category`.
    ///
    /// Use this to check remaining capacity and make adaptive cleanup
    /// decisions (e.g. calling [`Context::flush_deferred_deletions`](crate::Context::flush_deferred_deletions)
    /// when slots are low) rather than relying on fixed heuristics.
    ///
    /// Returns `u32::MAX` on backends that don't enforce a per-category cap
    /// (currently Vulkan and DX12, which support 16 384+ per category).
    pub fn available_bindless_slots(&self, category: ResourceCategory) -> u32 {
        let backend = self.inner.backend.lock().unwrap();
        backend.available_bindless_slots(self.inner.handle, category)
    }

    /// Maximum number of bindless descriptor slots per category for this device.
    ///
    /// Returns `u32::MAX` on backends that don't enforce a meaningful per-category cap.
    pub fn max_bindless_slots_per_category(&self, category: ResourceCategory) -> u32 {
        let backend = self.inner.backend.lock().unwrap();
        backend.max_bindless_slots_per_category(self.inner.handle, category)
    }

    /// Maximum concurrent [`crate::Context`]s this device can create.
    ///
    /// On Vulkan this is the size of the per-device compute-queue pool (fixed at
    /// device create). On DX12/Metal it is effectively unlimited (`u32::MAX`).
    pub fn max_submission_contexts(&self) -> u32 {
        let backend = self.inner.backend.lock().unwrap();
        backend.max_submission_contexts(self.inner.handle)
    }

    /// Snapshot of the Metal buffer heap allocator state.
    /// Returns `None` on non-Metal backends.
    #[doc(hidden)]
    pub fn buffer_heap_stats(&self) -> Option<BufferHeapStats> {
        let backend = self.inner.backend.lock().unwrap();
        backend.buffer_heap_stats(self.inner.handle)
    }

    /// Snapshot of the Metal texture heap allocator state.
    /// Returns `None` on non-Metal backends.
    #[doc(hidden)]
    pub fn texture_heap_stats(&self) -> Option<TextureHeapStats> {
        let backend = self.inner.backend.lock().unwrap();
        backend.texture_heap_stats(self.inner.handle)
    }

    /// Bindless buffer/texture destroys that may span contexts (device-level deferred queue).
    #[doc(hidden)]
    pub fn device_deferred_deletion_pending_count(&self) -> usize {
        let backend = self.inner.backend.lock().unwrap();
        backend.device_deferred_deletion_pending_count(self.inner.handle)
    }

    /// Get device capabilities and format preferences.
    ///
    /// Use this to query optimal formats for your use case:
    /// - Windowed apps: use `preferred_surface_format` for pipelines
    /// - Headless/streaming: use `preferred_render_target_format` for RenderTarget
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// use goldy::{RuntimeDescriptor, Instance, RequestAdapterOptions};
    ///
    /// let instance = Instance::new()?;
    /// let adapter = instance.request_adapter(&RequestAdapterOptions::default())?;
    /// let device = adapter.request_runtime(&RuntimeDescriptor::default())?;
    /// let caps = device.capabilities();
    ///
    /// println!("Surface format: {:?}", caps.preferred_surface_format);
    /// println!("RenderTarget format: {:?}", caps.preferred_render_target_format);
    /// println!("Zero-copy CPU storage readback: {}", caps.has_zero_copy_storage_readback);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn capabilities(&self) -> RuntimeCapabilities {
        let mut caps = self.inner.adapter.capabilities();
        caps.compute_partition_split = self.inner.compute_partition_split;
        caps.storage_binding_range = self.inner.storage_binding_range;
        caps
    }

    /// Bytes one storage binding addresses on this runtime: the adapter's
    /// [`RuntimeCapabilities::storage_binding_range`], or the smaller
    /// [`RuntimeDescriptor::storage_binding_range`].
    ///
    /// A buffer larger than this binds through overlapping windows of it, each starting
    /// half a range after the last, so any span of up to half the range has one.
    pub fn storage_binding_range(&self) -> u64 {
        self.inner.storage_binding_range
    }

    // --- Shader Library Management ---

    /// Register a shader library for use in shader imports.
    ///
    /// After registration, shaders can use `import <library_name>;` to access
    /// the library's modules.
    ///
    /// # Errors
    ///
    /// Returns an error if a library with the same name is already registered.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// use goldy::ShaderLibrary;
    ///
    /// let my_lib = ShaderLibrary::from_source("myutils", r#"
    ///     module myutils;
    ///     public float3 custom_color() { return float3(1, 0, 0); }
    /// "#);
    ///
    /// device.register_library(my_lib)?;
    ///
    /// // Now shaders can use: import myutils;
    /// ```
    pub fn register_library(&self, library: ShaderLibrary) -> Result<()> {
        tracing::debug!(library_name = %library.name(), "Registering shader library");
        self.inner.library_registry.lock().unwrap().register(library)
    }

    /// Unregister a shader library.
    ///
    /// Returns `true` if the library was found and removed, `false` if it
    /// wasn't registered.
    ///
    /// # Note
    ///
    /// Unregistering the built-in `goldy` library is allowed but not recommended,
    /// as many shader utilities depend on it.
    pub fn unregister_library(&self, name: &str) -> bool {
        self.inner.library_registry.lock().unwrap().unregister(name)
    }

    /// Check if a shader library is registered.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// // The goldy library is registered by default
    /// assert!(device.has_library("goldy"));
    /// ```
    pub fn has_library(&self, name: &str) -> bool {
        self.inner.library_registry.lock().unwrap().has(name)
    }

    /// List all registered shader libraries.
    ///
    /// Returns the names of all currently registered libraries.
    pub fn list_libraries(&self) -> Vec<String> {
        self.inner
            .library_registry
            .lock()
            .unwrap()
            .list()
            .iter()
            .map(|s| s.to_string())
            .collect()
    }

    /// Notify the backend that all transient buffers have been freed and the
    /// underlying heap/allocator bookkeeping should be rebalanced. On Metal
    /// this replaces the primary heap (right-sized to recent peak usage) and
    /// drops overflow heaps, so subsequent frames allocate from one contiguous
    /// heap instead of chasing overflow after overflow.
    ///
    /// The backend is responsible for making the call safe: it will block
    /// until in-flight GPU work finishes before touching the heaps, so
    /// callers do not need to issue their own `wait_fence` first. They must
    /// however have already dropped any Rust-side references to buffers
    /// allocated from these heaps (otherwise the underlying Metal allocation
    /// remains alive and the reset is a no-op for that range).
    ///
    /// Typical use is just before a large reallocation (e.g. recreating a
    /// long-lived pool backing buffer) or at a natural steady-state boundary
    /// such as a resize or scene change.
    pub fn reset_buffer_heaps(&self) {
        self.inner.backend.lock().unwrap().reset_buffer_heaps(self.inner.handle);
    }

    /// Ensure the internal heap can accommodate at least `min_capacity` bytes
    /// in a single allocation without overflow. Call after `reset_buffer_heaps`
    /// and before creating large pool backing buffers.
    pub fn ensure_buffer_heap_capacity(&self, min_capacity: u64) {
        self.inner
            .backend
            .lock()
            .unwrap()
            .ensure_buffer_heap_capacity(self.inner.handle, min_capacity);
    }

    /// Drop empty overflow heaps (both buffer and texture) after frame cleanup.
    ///
    /// Safe to call after retired buffers/textures have been dropped. On Metal
    /// this releases `MTLHeap` objects that accumulated during frames when the
    /// primary heaps couldn't satisfy all allocations.
    pub fn compact_overflow_heaps(&self) {
        self.inner
            .backend
            .lock()
            .unwrap()
            .compact_overflow_heaps(self.inner.handle);
    }

    /// Drop backend-held Slang / driver compiler session state to reduce host RSS.
    ///
    /// On Metal this frees the persistent Slang compiler that usually holds large
    /// IR caches. Call after all pipelines you need are created; any later lazy
    /// compile will re-instantiate the compiler.
    pub fn release_idle_shader_compiler(&self) {
        self.inner.backend.lock().unwrap().release_idle_shader_compiler();
    }

    /// Query the platform row-pitch and staging buffer layout for an UPLOAD from a 2-D texture region.
    ///
    /// On DX12 rows are padded to 256-byte alignment; on Vulkan and Metal rows are tight
    /// (`width × bpp`).  Use the returned [`crate::TextureCopyFootprint`] to allocate
    /// a `CPU_WRITABLE` buffer of `staging_bytes` capacity and write each row at `row_pitch`
    /// stride starting from byte `footprint_offset` — then pass `row_pitch` as the
    /// `src_row_pitch` argument to [`crate::Scheme::copy_buffer_to_texture_parcel`] so the
    /// backend can skip the intermediate repack step.
    pub fn texture_copy_footprint(
        &self,
        width: u32,
        height: u32,
        format: crate::types::TextureFormat,
    ) -> Result<crate::texture::TextureCopyFootprint, GoldyError> {
        let backend = self.inner.backend.lock().unwrap();
        backend
            .query_texture_copy_footprint(self.inner.handle, width, height, format)
            .map_err(GoldyError::Backend)
    }

    /// Get search paths for shader compilation (internal use).
    pub(crate) fn get_shader_search_paths(&self) -> Result<Vec<PathBuf>> {
        self.inner.library_registry.lock().unwrap().get_search_paths()
    }

    /// Reflect the memory layout of a Slang `struct` by compiling `shader_source` once for reflection.
    ///
    /// Search paths include registered shader libraries (same as [`ShaderModule::from_slang`](crate::ShaderModule::from_slang)). The
    /// active backend's codegen target (SPIR-V / DXIL / Metal) is used so reported layout matches
    /// real shader compilation.
    ///
    /// `shader_source` must declare a vertex entry point named **`vs_main`**.
    pub fn reflect_struct(&self, shader_source: &str, type_name: &str) -> Result<StructLayout> {
        let paths = self.get_shader_search_paths()?;
        let path_strings: Vec<String> = paths.iter().map(|p| p.to_string_lossy().into_owned()).collect();
        let path_refs: Vec<&str> = path_strings.iter().map(|s| s.as_str()).collect();
        let target = match self.inner.backend.lock().unwrap().backend_type() {
            BackendType::Vulkan => ShaderTarget::Spirv,
            BackendType::Dx12 => ShaderTarget::Dxil,
            BackendType::Metal => ShaderTarget::Metal,
            BackendType::WebGpu => ShaderTarget::Wgsl,
            BackendType::Cuda => ShaderTarget::Ptx,
            BackendType::Cpu => ShaderTarget::HostCallable,
        };
        let compiler = SlangCompiler::new().context("Failed to create Slang compiler for reflect_struct")?;
        compiler.reflect_struct_layout(shader_source, target, &path_refs, type_name)
    }

    /// Create a device from a backend for testing purposes.
    #[doc(hidden)]
    pub(crate) fn from_backend(backend: Box<dyn GpuBackend>) -> anyhow::Result<Self> {
        let backend = Arc::new(Mutex::new(backend));
        let adapter_info = {
            let b = backend.lock().unwrap();
            b.enumerate_adapters().into_iter().next().unwrap_or(AdapterInfo {
                id: 0,
                name: "Test GPU".to_string(),
                vendor: "Goldy Test".to_string(),
                backend: BackendType::Vulkan,
                device_type: DeviceType::Other,
            })
        };
        let caps = backend.lock().unwrap().adapter_capabilities(adapter_info.id);
        let compute_partition_split = resolve_compute_partition_split(caps.compute_partition_split, None);
        let storage_binding_range = caps.storage_binding_range;
        let adapter = Adapter {
            inner: Arc::new(AdapterInner {
                backend: Arc::clone(&backend),
                info: adapter_info,
                caps,
            }),
        };
        let (handle, validation) = {
            let mut b = backend.lock().unwrap();
            (b.create_device(adapter.id())?, b.validation())
        };

        let mut registry = ShaderLibraryRegistry::new();
        registry.register(ShaderLibrary::goldy_experimental())?;

        Ok(Self {
            inner: Arc::new(DeviceInner {
                backend,
                handle,
                adapter,
                library_registry: Arc::new(Mutex::new(registry)),
                vram_allocator: Arc::new(crate::vram_allocator::DefaultVramAllocator::new()),
                bookkeeping: Arc::new(crate::parcel::PoolBookkeeping::new()),
                owns_backend_device: true,
                slang: Arc::new(OnceLock::new()),
                shared_kernels: Arc::default(),
                validation,
                compute_partition_split,
                storage_binding_range,
                #[cfg(test)]
                compile_gate: Arc::default(),
            }),
        })
    }

    /// Hold every background compile on this runtime at its start until the returned
    /// guard drops.
    #[cfg(test)]
    pub(crate) fn hold_compiles(&self) -> CompileHold {
        *self.inner.compile_gate.mode.lock().unwrap() = CompileMode::Held;
        CompileHold(Arc::clone(&self.inner.compile_gate))
    }

    /// Run every background compile on this runtime inside the submit that starts it.
    #[cfg(test)]
    pub(crate) fn compile_inline(&self) {
        *self.inner.compile_gate.mode.lock().unwrap() = CompileMode::Inline;
    }

    #[cfg(test)]
    pub(crate) fn compiles_inline(&self) -> bool {
        *self.inner.compile_gate.mode.lock().unwrap() == CompileMode::Inline
    }

    /// Called by a background compile before it starts; returns once compiles are not held.
    #[cfg(test)]
    pub(crate) fn pass_compile_gate(&self) {
        let gate = &self.inner.compile_gate;
        let mut mode = gate.mode.lock().unwrap();
        while *mode == CompileMode::Held {
            mode = gate.released.wait(mode).unwrap();
        }
    }

    #[doc(hidden)]
    #[allow(private_bounds)]
    pub fn with_mock_backend<R>(&self, f: impl FnOnce(&mut crate::backend::mock::MockBackend) -> R) -> R {
        let mut guard = self.inner.backend.lock().unwrap();
        let mock = guard
            .as_mut()
            .as_any_mut()
            .downcast_mut::<crate::backend::mock::MockBackend>()
            .expect("Runtime::with_mock_backend: backend is not MockBackend");
        f(mock)
    }

    /// Snapshot CUDA retained-frame counters for integration tests.
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    pub fn cuda_path_stats_for_test(&self) -> Option<crate::cuda_test_stats::CudaGraphStatsSnapshot> {
        let mut guard = self.inner.backend.lock().unwrap();
        guard
            .as_mut()
            .as_any_mut()
            .downcast_mut::<crate::backend::cuda::CudaBackend>()
            .map(|backend| backend.graph_stats_snapshot())
    }

    /// Live CUDA graph-stats handle for unit tests (shared-device safe).
    #[cfg(feature = "cuda")]
    #[doc(hidden)]
    pub fn cuda_graph_stats_for_test(&self) -> Option<std::sync::Arc<crate::cuda_test_stats::CudaGraphStats>> {
        let mut guard = self.inner.backend.lock().unwrap();
        guard
            .as_mut()
            .as_any_mut()
            .downcast_mut::<crate::backend::cuda::CudaBackend>()
            .map(|backend| backend.graph_stats())
    }

    /// Late-physicalization kind for a buffer handle (`"deferred"|"native"|"shared"|"native_and_twin"`).
    #[cfg(all(feature = "cuda", feature = "graphics", feature = "dx12", target_os = "windows"))]
    #[doc(hidden)]
    pub fn cuda_buffer_phys_kind_for_test(&self, buffer: crate::backend::BufferHandle) -> Option<&'static str> {
        let mut guard = self.inner.backend.lock().unwrap();
        guard
            .as_mut()
            .as_any_mut()
            .downcast_mut::<crate::backend::cuda::CudaBackend>()
            .and_then(|backend| backend.buffer_phys_kind_for_test(buffer))
    }

    /// Access the inner [`MockBackend`] for test introspection.
    ///
    /// Panics if the device was not created with `Runtime::from_backend(Box::new(MockBackend::new()))`.
    #[cfg(test)]
    pub(crate) fn with_mock<R>(&self, f: impl FnOnce(&mut crate::backend::mock::MockBackend) -> R) -> R {
        self.with_mock_backend(f)
    }
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        tracing::debug!(
            %self.handle,
            adapter_id = self.adapter.id(),
            device_type = ?self.adapter.device_type(),
            owns_backend = self.owns_backend_device,
            "Dropping GPU device handle"
        );
        // Wait for all GPU work on this device to complete before tearing down resources.
        // Contexts must be dropped before DeviceInner; device_wait_idle is the device-wide fence.
        // Skip if already lost: the hardware cannot make progress and destroy_device orders teardown.
        if let Ok(mut backend) = self.backend.lock() {
            if !backend.is_device_lost(self.handle) {
                let _ = backend.device_wait_idle(self.handle);
            }
        }
        // Drop all deferred payloads after the idle wait.
        self.vram_allocator.drain();
        // The placement heap is owned per-`Context` and dropped in `ContextInner::drop`,
        // which runs before this (contexts hold a `Runtime` clone, so they outlive nothing
        // but are dropped first by users tearing down renderers before devices).
        if let Some(slang) = self.slang.get() {
            slang.flush_disk_cache();
        }
        if self.owns_backend_device {
            if let Ok(mut backend) = self.backend.lock() {
                backend.destroy_device(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::mock::MockBackend;

    fn test_device() -> Runtime {
        Runtime::from_backend(Box::new(MockBackend::new())).unwrap()
    }

    #[test]
    fn partition_split_override_parses() {
        use ComputePartitionSplit as S;
        assert_eq!(S::parse("none"), Some(S::None));
        assert_eq!(S::parse("barrier"), Some(S::BarrierCost));
        assert_eq!(S::parse("overlap"), Some(S::ENCODE_OVERLAP_DEFAULT));
        assert_eq!(S::parse("overlap:4, 3"), Some(S::EncodeOverlap { head: 4, growth: 3 }));
        assert_eq!(S::parse("overlap:0,2"), None);
        assert_eq!(S::parse("overlap:4"), None);
        assert_eq!(S::parse("fast"), None);
    }

    #[test]
    fn partition_split_selection_prefers_env_then_descriptor_then_backend() {
        use ComputePartitionSplit as S;
        let backend = S::BarrierCost;
        let requested = Some(S::None);
        assert_eq!(select_compute_partition_split(backend, requested, None), S::None);
        assert_eq!(select_compute_partition_split(backend, None, None), backend);
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("overlap")),
            S::ENCODE_OVERLAP_DEFAULT
        );
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("overlap:4,3")),
            S::EncodeOverlap { head: 4, growth: 3 }
        );
        assert_eq!(
            select_compute_partition_split(backend, requested, Some("fast")),
            S::None
        );
    }

    #[test]
    fn with_vram_allocator_alias_does_not_destroy_backend_device() {
        use std::sync::Arc;

        let device = test_device();
        let alias = device.with_vram_allocator(Arc::new(crate::vram_allocator::DefaultVramAllocator::new()));
        assert!(device.is_valid());
        drop(alias);
        assert!(
            device.is_valid(),
            "dropping a with_vram_allocator alias must not destroy the backend device"
        );
    }

    /// A panic while the backend lock is held must not turn later teardown into a
    /// second panic, which aborts the process when it happens during unwinding.
    #[test]
    fn teardown_tolerates_poisoned_backend_lock() {
        use std::sync::Arc;

        let device = test_device();
        let ctx = device.create_context().unwrap();
        let buffer = device
            .acquire_buffer_with_data(&[0u32; 4], crate::BufferKind::Scattered)
            .unwrap();
        let backend = Arc::clone(&device.inner.backend);
        let _ = std::thread::spawn(move || {
            let _guard = backend.lock().unwrap();
            panic!("poison the backend lock");
        })
        .join();
        assert!(device.inner.backend.is_poisoned());

        drop(buffer);
        drop(ctx);
        drop(device);
    }

    #[test]
    fn test_goldy_library_registered_by_default() {
        let device = test_device();
        assert!(device.has_library("goldy_exp"));
    }

    #[test]
    fn test_register_custom_library() {
        let device = test_device();

        let lib = ShaderLibrary::from_source("custom", "module custom;");
        device.register_library(lib).unwrap();

        assert!(device.has_library("custom"));
    }

    #[test]
    fn test_register_duplicate_fails() {
        let device = test_device();

        let lib1 = ShaderLibrary::from_source("mylib", "module mylib;");
        let lib2 = ShaderLibrary::from_source("mylib", "module mylib;");

        device.register_library(lib1).unwrap();
        let result = device.register_library(lib2);

        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("already registered"));
    }

    #[test]
    fn test_unregister_library() {
        let device = test_device();

        let lib = ShaderLibrary::from_source("temp", "module temp;");
        device.register_library(lib).unwrap();
        assert!(device.has_library("temp"));

        assert!(device.unregister_library("temp"));
        assert!(!device.has_library("temp"));
    }

    #[test]
    fn test_unregister_nonexistent_returns_false() {
        let device = test_device();
        assert!(!device.unregister_library("nonexistent"));
    }

    #[test]
    fn test_list_libraries() {
        let device = test_device();

        let libs = device.list_libraries();
        assert!(libs.contains(&"goldy_exp".to_string()));

        device
            .register_library(ShaderLibrary::from_source("extra", "module extra;"))
            .unwrap();
        let libs = device.list_libraries();
        assert!(libs.contains(&"goldy_exp".to_string()));
        assert!(libs.contains(&"extra".to_string()));
    }

    #[test]
    fn test_search_paths_writes_files() {
        let device = test_device();

        let paths = device.get_shader_search_paths().unwrap();
        assert_eq!(paths.len(), 1);

        // Verify goldy_exp files were written
        let goldy_file = paths[0].join("goldy_exp.slang");
        assert!(goldy_file.exists(), "goldy_exp.slang should exist at {:?}", goldy_file);

        let math_file = paths[0].join("goldy_exp/math.slang");
        assert!(
            math_file.exists(),
            "goldy_exp/math.slang should exist at {:?}",
            math_file
        );
    }
}
