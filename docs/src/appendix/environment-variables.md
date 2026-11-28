# Environment Variables

Goldy reads several environment variables at runtime for backend selection, validation, debugging, and Slang configuration.

## General

| Variable | Values | Default | Description |
|----------|--------|---------|-------------|
| `GOLDY_BACKEND` | `vulkan`, `vk`, `dx12`, `d3d12`, `directx`, `metal`, `mtl`, `cuda`, `webgpu`, `wgpu`, `cpu` | Platform default (macOS → Metal, Windows → DX12, Linux → Vulkan) | Override backend selection at runtime. Shipped: Vulkan, DX12, Metal. In progress: CUDA, WebGPU. `cpu` is a compute-only host-callable JIT path (never a platform default). |
| `GOLDY_MATMUL` | `library` (`native`, `cublas`, `mps`), `fallback` (`stdlib`, `goldy`) | *(not set)* | Select the MatMul implementation. Unset uses cuBLAS on CUDA except for GEMV (Goldy `gemv_f32`), MPS on Metal, and the Goldy stdlib kernels on other backends. `library` uses cuBLAS / MPS for every shape on a device that supports them (`RuntimeCapabilities::library_matmul`). `fallback` always uses the portable stdlib kernels (for differential tests). See [Matrix Multiply](../compute/matmul.md). |
| `GOLDY_SLANG_PATH` | File path | *(not set)* | Override the path to the Slang shared library (`slang.dll` / `libslang.dylib` / `libslang.so`). Bypasses the default search order (vendored next to executable → extracted from embedded). |
| `GOLDY_FFI_PATH` | File path | *(not set)* | Full path to the `goldy_ffi` shared library (`goldy_ffi.dll` / `libgoldy_ffi.so` / `libgoldy_ffi.dylib`). Used by `goldy-ffi-client` for runtime library loading. |

## Validation

| Variable | Values | Default | Description |
|----------|--------|---------|-------------|
| `GOLDY_VALIDATION` | Comma/semicolon/whitespace-separated list: `api`, `layout`, `layouts`, `host_access`, `scheme`, `graph`, `readback`, `timeline`, `all`; or `1` / `true` / `yes` | *(not set)* | Enable validation categories. `api` enables GPU API validation (Vulkan validation layers + debug messenger, Metal shader validation, CUDA Driver diagnostics: PTX JIT logs, stream sync after every op with graph capture off, launch-limit checks; WebGPU/wgpu validation error scopes on shader/PSO create and bind groups). `layout` enables Rust/Slang struct layout and buffer stride checks. `host_access` page-protects CPU-visible GPU copies (CPU backend parcels; slower, not complete). `scheme` / `graph` / `readback` enable retained host-read staging checks **and** strict graph lifetime checks (Accel must be built in the same scheme before RayQuery / TraceRays). Cycle detection, mesh vs draw mix-ups, BLAS/TLAS misuse, and missing `BufferFlags::ACCEL_INPUT` **always** run on submit with `GoldyError::Validation` messages that include a `hint:`. `all` enables layout, api, timeline, scheme, and host_access (static shader checks are separate: `GOLDY_SHADER_VALIDATION`). Like `GOLDY_VALIDATION_FATAL` and `GOLDY_VALIDATE_LAYOUTS`, this only sets the default `goldy::Validation`; `Instance::with_validation` overrides it per instance. The shorthand `1` / `true` / `yes` enables **GPU API only** (layout stays opt-in). Deep CUDA memory/race checking is **not** covered — use external `compute-sanitizer`. |
| `GOLDY_VALIDATION_FATAL` | `1`, `true`, `yes` | *(not set)* | Separate from `GOLDY_VALIDATION`. When GPU API validation is on, treat Vulkan Khronos **ERROR** messages as hard failures (`Err` on later Goldy `Result` calls; panic on backend drop so `cargo test` fails). Without this, messages are logged (`goldy::validation`) and successful `vk*` calls still succeed. WebGPU validation scopes already return `Err` without this flag. |
| `GOLDY_VALIDATE_LAYOUTS` | `1`, `true`, `yes` | *(not set)* | Legacy toggle for layout validation only. Equivalent to `GOLDY_VALIDATION=layout`. |
| `GOLDY_SHADER_VALIDATION` | List of check names processed left to right: `all`, `bounds`, `-bounds` (exclude), `none`; or `1` / `true` / `yes` for `all` | *(not set)* | Static checks over Slang's front-end IR at shader compile time. Independent of `GOLDY_VALIDATION` and **not** implied by `GOLDY_VALIDATION=all`: each shader is compiled a second time to IR and analyzed whole-program, and findings mean "not proven" rather than "wrong". `bounds` is the [static bounds analysis](../design/shader-bounds-analysis.md): every dynamic array / vector / matrix index it cannot prove inside `0 <= index < length` is logged as a `warn` with its Slang source location and call path. Never fails a compile. |

### Validation Examples

```bash
# GPU API validation (Vulkan layers, Metal shader validation, CUDA Driver diagnostics)
GOLDY_VALIDATION=api cargo run --example triangle

# Layout + stride checks only
GOLDY_VALIDATION=layout cargo run --example triangle

# Everything (runtime validation)
GOLDY_VALIDATION=all cargo run --example triangle

# Static shader checks are a separate switch (warn on unproven dynamic array indices)
GOLDY_SHADER_VALIDATION=bounds cargo run --example triangle

# Fail Goldy calls / tests when Vulkan records an ERROR
GOLDY_VALIDATION_FATAL=1 GOLDY_VALIDATION=all cargo test --features vulkan
GOLDY_VALIDATION_FATAL=1 GOLDY_VALIDATION=api cargo test --features vulkan

# Shorthand for GPU API only
GOLDY_VALIDATION=1 cargo run --example triangle

# CUDA with API validation (JIT logs, eager sync, launch limits)
GOLDY_BACKEND=cuda GOLDY_VALIDATION=api cargo test --features cuda
```

## DX12-Specific

| Variable | Values | Default | Description |
|----------|--------|---------|-------------|
| `GOLDY_DX12_DEBUG` | `1`, `true` | On in debug builds | Enable the D3D12 debug layer. On by default in debug builds; set explicitly for release builds. |
| `GOLDY_DX12_NO_DEBUG` | `1`, `true` | *(not set)* | Force-disable the D3D12 debug layer even in debug builds. Useful to avoid debug-layer crashes in parallel test threads. |
| `GOLDY_DX12_GBV` | `1`, `true` | *(not set)* | Enable D3D12 GPU-Based Validation. Catches UAV/SRV descriptor mismatches, resource state errors, and out-of-bounds access on the GPU timeline. Very slow — use for targeted debugging only. |
| `GOLDY_DX12_FORCE_WARP` | `1`, `true` | *(not set)* | Force the DX12 backend to use the WARP software rasterizer, even when hardware GPUs are present. Use for headless CI or reproducing WARP-specific rendering bugs. |
| `GOLDY_DX12_ALLOW_WARP` | `1`, `true` | *(not set)* | Allow the WARP adapter to appear in device enumeration. Without this or `GOLDY_DX12_FORCE_WARP`, WARP is hidden. |

## Debugging

| Variable | Values | Default | Description |
|----------|--------|---------|-------------|
| `GOLDY_DUMP_SHADERS` | Directory path | *(not set)* | Dump compiled shaders to the specified directory at compile time. Vulkan: `{entry}_h{handle}_vulkan.spv`. DX12: `{entry}_h{handle}_dx12.dxil`. Metal: `{idx}_{entry}.metal`. CUDA: `{entry}_h{handle}_{spec}_cuda.cu` (Slang CUDA C++) and `.ptx` (NVRTC/Slang PTX loaded by the CUDA driver), plus `goldy_apply_dispatch_shape.{cu,ptx}` for the graph updater. |
| `GOLDY_DUMP_RUST_KERNELS` | `1` / `true` / directory path | *(not set)* | Dump canonical `[goldy_compute]` Slang and structured ABI metadata produced by `#[goldy::compute]` during `Kernel::prepare`. `1`/`true` writes under the process temp dir (`goldy_rust_kernels/`). |
| `GOLDY_CPU_SHADERS` | `1`, `true`, `yes` | *(not set)* | Documented gate for the standalone `goldy::cpu_shaders` APIs. GPU backends ignore this. Scheme submit uses `GOLDY_BACKEND=cpu` instead. |
| `GOLDY_GPU_PROFILE` | Any non-empty value; optional `chrome[=path]` | *(not set)* | Enable GPU timestamp profiling logs. On Vulkan/DX12, records per-dispatch GPU durations. On Metal, records command-buffer GPU duration. `chrome` / `chrome=/path.json` also writes a Perfetto Chrome-trace JSON file. Disables retained CB reuse while active. |
| `GOLDY_DISABLE_CB_REUSE` | `1`, `true`, `yes` | *(not set)* | Disable retained command-list reuse for schemes: every submit re-records through ordinary graph submission. Useful to isolate a bug to the retention path. |
| `GOLDY_SPECIALIZATION` | `0`, `false`, `no`, `off` to disable | On | Retained-scheme shader specialization prediction. When on, a compute dispatch whose `with_param` scalars are unchanged since recording, or have held still for ten submits since they last changed, is moved to a variant of its shader with those words baked in (a full recompile on a worker thread, swapped in as a params-only re-record, demoted the moment a baked word changes). Output is identical either way; `ReplayStats::specialization_*` and `Scheme::node_is_specialized` show what happened. Pays off when the baked word gates real work, not when it only feeds arithmetic. Has no effect on WebGPU or the CPU backend, which decline via a backend capability. See [What baking actually compiles](../design/shader-specialization.md#what-baking-actually-compiles). |
| `GOLDY_SHADER_TIMING` | `1` / any value other than `0` | *(not set)* | Print stderr wall-clock breakdown of Slang cache lookup, search-path hashing, and PSO create during shader compile |
| `GOLDY_METAL_CAPTURE` | `1` / path / `path,skip=N,frames=M` | *(not set)* | **Metal only.** Opt-in programmatic `MTLCaptureManager` GPU capture for Xcode Metal Debugger. `1`/`true`/`yes` captures to Developer Tools; a path writes a `.gputrace`. Optional `skip=N` (default 60) skips warm-up submits; `frames=M` (default 1) captures M submits. Automatically sets `METAL_CAPTURE_ENABLED=1` if unset. Open the `.gputrace` in Xcode → Performance to inspect register pressure, occupancy, and per-line shader costs. |
| `GOLDY_API_LOG` | File path | *(not set)* | **Metal only.** Append NDJSON Metal API call traces (dispatches, encoder open/close, commits) to the given file. |
| `GOLDY_API_LOG_SYNC` | `1` | *(not set)* | Force synchronous `GOLDY_API_LOG` writes (for tests). |

### Metal capture example

```bash
# Warm up 120 submits, then write one .gputrace for Xcode Metal Debugger
GOLDY_METAL_CAPTURE=/tmp/capture-tiger.gputrace,skip=120,frames=1 \
  target/release/with_winit_bin --timeout-secs 12 --no-vsync

# Open /tmp/capture-tiger.gputrace in Xcode → click Performance → select fine_area
```

## Interop with System Variables

Goldy also respects these non-Goldy environment variables:

| Variable | Backend | Description |
|----------|---------|-------------|
| `VK_INSTANCE_LAYERS` | Vulkan | If set to include `VK_LAYER_KHRONOS_validation`, Goldy enables Vulkan validation regardless of `GOLDY_VALIDATION`. |
| `VK_LAYER_PATH` | Vulkan | Standard Vulkan loader variable for locating validation layer manifests. |
| `MTL_SHADER_VALIDATION` | Metal | When the first Metal backend is created with GPU API validation on and this variable is unset, Goldy sets it to `1` before creating the first Metal device. The setting is process-wide, so later instances cannot turn it off. If you set it yourself, Goldy does not override it. |
| `METAL_CAPTURE_ENABLED` | Metal | Required for programmatic GPU capture outside Xcode. Goldy sets this to `1` automatically when `GOLDY_METAL_CAPTURE` is set (if unset). |
| `CUDA_LAUNCH_BLOCKING` | CUDA | Goldy never sets it. If you set it to `1`, the driver launches kernels synchronously and Goldy stops capturing CUDA graphs in every backend of the process. GPU API validation gets the same per-launch error reporting without it: a validated backend skips capture and synchronizes after every op. |
| `WGPU_BACKEND` | WebGPU | wgpu instance backend mask (`vulkan`, `metal`, `dx12`, `gl`, …). Goldy passes this through `wgpu::InstanceDescriptor::from_env_or_default()`. CI uses `vulkan` on Linux, `metal` on macOS, and `dx12` on Windows. |
| `WGPU_FORCE_FALLBACK_ADAPTER` | WebGPU | When set (`1`/`true`), wgpu prefers a software adapter (WARP on Windows). Used in Windows CI because hosted runners have no discrete GPU. |
