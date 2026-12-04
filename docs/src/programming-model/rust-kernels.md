# Rust Compute Kernels

Goldy can lower a **restricted Rust GPU dialect** into canonical `[goldy_compute]`
Slang at compile time, then prepare and record through the normal Scheme path.

This is the initial design for issue #78. It is **not** arbitrary Rust, a second
runtime compiler, or CUDA `<<<>>>` syntax. Slang remains the runtime backend
compiler; the proc-macro is an AOT frontend that produces structured
`KernelDef` metadata, a retained structured definition, and typed `record` helpers.

To **step the same kernel on the CPU** without a handwritten Rust twin, see
[CPU host-callable shaders](../debugging/cpu-host-callable.md) (issue #292).

## Quick example

```rust
use goldy::gpu;

#[goldy::compute(workgroup_size = [256, 1, 1])]
fn saxpy(x: &[f32], y: &mut [f32], a: f32) {
    let i = gpu::global_id().x;
    if i < y.len() {
        y[i] = a * x[i] + y[i];
    }
}

// Host:
let kernel = saxpy::Kernel::prepare(&device)?;
kernel
    .record(&mut scheme, "saxpy", &x, &y, a)
    .over_1d(n);
// or exact grid counts:
kernel
    .record(&mut scheme, "saxpy", &x, &y, a)
    .groups([n.div_ceil(256), 1, 1]);
```

`prepare` compiles (or hits the shader cache) once. `record` only appends Scheme
topology — it does not launch into a stream. Use `use goldy::gpu;` (or
`goldy::gpu::global_id()`) for builtins.

## Arithmetic policy

Generated kernels have conservative and relaxed pipeline variants. A scheme selects
between them for recorded dispatches, stdlib matrix fallbacks, and automatic or explicit
fused replacements:

```rust
scheme.set_arithmetic_policy(goldy::ArithmeticPolicy::Relaxed);
```

`MatchRecorded` is the default and keeps fusion byte-equivalent to its recorded
dispatches. `Relaxed` permits reassociation, contraction, and reciprocal transforms
within generated kernels and across boundaries fusion removes. It is suitable when the
application accepts ordinary floating-point noise, as inference commonly does. This is
not a determinism switch: either policy can be repeatable, and numerically sensitive
decisions such as near-tied selections can still amplify small differences.
Hand-authored compute and graphics shaders keep their existing backend defaults.

Shader compilers may contract a multiply into the add that reads it, rounding once
where the source rounds twice, and a fused kernel need not contract the same pairs as
the kernels it replaces. `RuntimeCapabilities::fp_contraction` says how far the
device's compilers go, and under `MatchRecorded` automatic fusion declines what that
exposes:

| `FpContraction` | Devices | Exact fusion declines |
|---|---|---|
| `Never` | Vulkan and DX12 software rasterizers (lavapipe, WARP); WebGPU on lavapipe | nothing |
| `Expression` | Metal; the CPU backend | a product added unrounded, such as a window dot's taps |
| `Unmarked` | CUDA; hardware Vulkan and DX12 | that, and a float one composed stage reads from another |
| `Anywhere` | other WebGPU adapters | every region |

Goldy marks the roundings a fused kernel must keep (`NoContraction`, `precise`,
`__fadd_rn`), but WGSL has no such marking and wgpu builds Metal libraries with fast
math. `Relaxed` fuses on every device.

Byte equivalence stops at the sign of a zero result and the bits of a NaN. Kernels do
not declare SPIR-V's `SignedZeroInfNanPreserve`, so a Vulkan compiler may fold `0.0 + x`
into `x` or `|a| / |b|` into `|a / b|`, and fusion exposes such folds where separate
kernels hide them. On lavapipe, the mean of a one-element `-0.0` row is `0.0` recorded
and `-0.0` fused, a loop of constant trip count having dropped its first add, and `0/0`
of two absolute values is `-NaN` recorded and `NaN` fused.

## Signature mapping

Rust GPU-dialect types use the same names as `shaders/goldy_exp/access.slang`
(`BufRO`, `Scattered`, `DirectSpatial`, `ThreadId`, …).

| Rust parameter | Slang / Scheme |
|---|---|
| `&[T]` / `gpu::BufRO<T>` | `BufRO<T>`, `NodeAccess::Read` |
| `&mut [T]` | `Scattered<T>`, `NodeAccess::ReadWrite` |
| `gpu::Scattered<T>` | `Scattered<T>`, `NodeAccess::Write` |
| `gpu::Tensor<T>` | parent `BufRO<T>` + packed layout, `NodeAccess::Read` |
| `gpu::TensorMut<T>` | parent `Scattered<T>` + packed layout, `NodeAccess::ReadWrite` |
| `gpu::TensorWrite<T>` | parent `Scattered<T>` + packed layout, `NodeAccess::Write` |
| `gpu::Uniform<T>` | broadcast resource, `NodeAccess::Read` |
| `gpu::DirectSpatial<gpu::Float4>` | `DirectSpatial<float4>`, `NodeAccess::Write` (swapchain lease or texture) |
| `u32` / `i32` / `f32` / `bool` | typed scalar push words (no manual `to_bits`) |

A scalar the caller never changes with `set_node_param` after recording, such as an op
code or an axis, is baked into the node's program at its first submit (see
[shader specialization](../design/shader-specialization.md)). Nothing marks it; the
runtime sees that no change was made.

Hidden builtins (appended to the Slang signature when used):

| Rust | Slang |
|---|---|
| `gpu::global_id()` | `ThreadId` |
| `gpu::local_id()` | `GroupThreadId` |
| `gpu::workgroup_id()` | `GroupId` |
| `gpu::workgroup_barrier()` | `GroupMemoryBarrierWithGroupSync` |
| `let mut s = gpu::workgroup_array::<T, N>()` | file-scope `groupshared T s[N]` |
| `gpu::workgroup_sum::<N>(val, scratch)` | tree-reduce sum; every lane gets the total |
| `gpu::workgroup_max::<N>(val, scratch)` | tree-reduce max; every lane gets the max |
| `gpu::workgroup_softmax_in_place::<N>(buf, base, count, scratch)` | in-place softmax over `buf[base .. base+count)` |

`workgroup_size` is fixed on the attribute / `KernelDef`. `.groups` / `.over_*`
only control the grid. A different workgroup size is a different pipeline.

Workgroup arrays are a **fixed** size known at compile time (not dynamic shared
memory). Declare them at the kernel top level, then index them like a buffer.

`workgroup_sum` / `workgroup_max` / `workgroup_softmax_in_place` are 1D
collectives. `N` must be a power of two and the workgroup `[N, 1, 1]`. They
return the reduced value to **every** lane and include a trailing barrier, so
the result is immediately usable. Reductions combine lane `l` with lane
`l + 2^s` for `s = 0, 1, …`, a pairwise tree over adjacent local ids, so the
result is bit-identical on every device. When the device reports a fixed
`RuntimeCapabilities::subgroup_width`, the steps within a subgroup use subgroup
reads, and the subgroup partials meet through `scratch` with two barriers in
total. Softmax writes `buf[base + t]` for
`t < count`; unused lanes contribute identity (`-1e30` / `0`). All threads in
the workgroup must execute the call (no divergent branches around it).
`workgroup_sum`/`workgroup_max` must be a `let` or simple assignment, not nested
in a larger expression. Omit `::<N>` to use `workgroup_size.x`. When `buf` is a
tensor parameter, softmax indexes through the view (logical `base + t`).

## Logical tensors vs physical buffers

`gpu::Tensor<T>` / `TensorMut<T>` / `TensorWrite<T>` bind a [`TensorView`](../compute/tensor.md):
the shader receives the **parent** parcel plus a scheme-owned packed metadata
parcel (`GoldyTensorLayout` per tensor, one buffer for the dispatch). Indexing
is logical-view-relative:

- `view[i]` delinearizes `i` through rank/shape, then applies offset and strides
- `view.len()` is the logical `numel`
- `view.dim(axis)` and `view.rank()` read checked layout facts

Ordinary `&[T]` / `&mut [T]` / `gpu::Scattered<T>` stay the physical-index escape
hatch: `buf[i]` is an element index in the parent buffer, and `.len()` is the
buffer length. Tensor `record` methods take `TensorView` arguments, validate
dtype, writeability, and optional shape contracts, and return `Result` because
packing the layout (or a contract miss) can fail.

### Shape contracts

Annotate tensor parameters with `#[tensor(shape = [...])]` to fix rank and to
require equal extents at record time. Dimensions may be `_` (any extent), an
integer literal (exact), or an identifier (symbolic equality within one `record`
call):

```rust
#[goldy::compute(workgroup_size = [256, 1, 1])]
fn rmsnorm(
    #[tensor(shape = [dim])] x: gpu::Tensor<f32>,
    #[tensor(shape = [dim])] weight: gpu::Tensor<f32>,
    #[tensor(shape = [dim])] out: gpu::TensorWrite<f32>,
) { /* ... */ }
```

Unannotated tensor parameters keep today's any-shape behavior. The generated
`record` method checks every tensor argument against the contract **before**
binding parcels or appending GraphIR. Failures name the kernel, parameter, axis,
expected spec, and actual shape. Shader parameter order, the 48-byte
`GoldyTensorLayout` ABI, and `KERNEL_ABI_VERSION` are unchanged.

Because `record` enforces the rank, a contract of rank 1, 2 or 3 also selects that
rank's indexing helper. Rank 1 lowers `view[i]` to `offset + i * stride`, which serves
contiguous, strided and broadcast views alike. Ranks 2 and 3 keep the contiguous fast
path and otherwise delinearize only their own axes. Unannotated parameters and rank 4
use the general four-axis helper.

Relationships that are not dimension equality — for example query-head /
KV-head divisibility — stay explicit kernel or domain checks, not part of this
DSL.

The metadata parcel is interned on the scheme, read-only in GraphIR, and does
not need an external `TensorKernels` keepalive. It is the universal program's
source of layouts. Each tensor's element offset also travels as a launch word
beyond the eight user scalars and three frame-table routing words on DX12, Vulkan and Metal,
or a trailing kernel argument on CUDA, for the first 13 tensors. The shape facts
(rank, extents, strides, contiguity) are certain specialization facts. A node's
first submit warms a variant with them baked, and the promoted program loads no
layout at all. Sites that differ only in offsets share that variant.

## Architecture

```text
Rust kernel
    │
    ▼
goldy_derive::compute
    ├── syn AST validation (GPU dialect)
    ├── goldy_shader_ir ShaderKernel (retained as definition())
    ├── canonical [goldy_compute] Slang
    └── KernelDef / KernelParam ABI
    │
    ▼
Kernel::prepare(device)
    └── existing ShaderModule + ComputePipeline + cache
    │
    ▼
typed record() → SchemeNodeBuilder bindings in declaration order
```

### Retained definitions

Each generated module exposes `definition()`, the structured `ShaderKernel` the
canonical source was lowered from, and a prepared kernel keeps it in
`KernelDef::definition`. Hand-authored Slang has no definition and is opaque to
composition.

`goldy::kernel::ir` lowers a definition in two steps: `lower_body` turns its
statements into Slang against an entry's builtins and tensor slots, and
`assemble_virtual_entry` wraps one or more lowered bodies in a single
`[goldy_compute]` entry. The standalone source is the one-body case.
`ShaderKernel::namespaced` renames locals and workgroup arrays, and
`rename_symbols` maps formal parameters, so several definitions can share one
entry. Composition does not change the Slang generated for standalone kernels.

### Fusing invocations

`invoke(args..)` on a prepared (non-tensor) kernel returns a builder. Its grid
methods (`over_1d`, `over_2d`, `over_3d` or `groups`) produce an `Invocation`,
which holds a dispatch as a value. `Invocation::record` records it alone.
`FusedKernel::prepare` composes a sequence of invocations into one compute
pipeline, and `FusedKernel::record` records that sequence as one dispatch node:

```rust
let stages = [
    scale.invoke(&x, &t, n, 2.0).over_1d(n),
    bias.invoke(&t, &y, n, 1.0).over_1d(n),
];
let fused = goldy::FusedKernel::prepare(&device, &stages)?;
fused.record(&mut scheme, "scale+bias", &stages)?;
```

Each constituent becomes a helper function that the fused entry calls in order,
so `return` and locals stay per stage. Every constituent still stores its
parcels, so `t` above ends in the same state as after the unfused pair.
Arguments that are the same parcel share one binding. This keeps a parcel that
one stage writes and a later stage reads coherent within the dispatch.

Scalar buffer elements that cross stages at the thread's own index, like `t[i]`
above, are forwarded. The fused entry keeps the element in a register, so
`bias` reads the value that `scale` stored instead of reloading it.
`FusedDefinition::forwarded` lists these parameters.
`FusedKernel::prepare_conservative` builds the same composition with every load
kept, which is useful for comparing results.

Composition is conservative. `prepare` returns `FusionError::Rejected` with a
`FusionRejection` reason when any of these hold:

- a stage has no retained definition;
- a stage binds tensors;
- stages differ in workgroup size or grid;
- two different arguments overlap in memory and one of them is written;
- a parcel written by one stage is read or written by another at anything other
  than the stage's own thread index;
- the fused entry exceeds the portable binding or workgroup-memory limits.

Record the invocations unfused in that case. The fused pipeline depends on which
arguments are the same parcel, not on the parcels themselves, so one
`FusedKernel` can record any invocation sequence with the same shape.

A fused dispatch is an ordinary
[specialization](../design/shader-specialization.md) site. Scalars that stay
stable are baked into the fused program. If a baked scalar changes, the node
goes back to the universal fused pipeline; it is never split back into its
constituents. The fused entry takes every constituent's scalars in order, and
`FusedKernel::scalar_slot` finds the fused slot of one constituent scalar:

```rust
let node = fused.record(&mut scheme, "scale+bias", &stages)?.node();
let bias = fused.scalar_slot(1, "bias").unwrap();
scheme.set_node_param(node, bias, 3.0f32.to_bits())?;
```

`FusedKernel::id` is a stable identity derived from the constituent kernels,
the argument map and the workgroup size. Two `FusedKernel`s with the same id
compile the same program, so they share specialized variants.

### Automatic fusion

A retained scheme can fuse recorded dispatches without `FusedKernel`. This is
off by default. `scheme.set_automatic_fusion(true)` turns it on for one scheme,
and `GOLDY_FUSION=1` turns it on for every scheme that never calls
`set_automatic_fusion`. A CPU-emulated device
(`RuntimeCapabilities::cpu_emulated`, Vulkan `VK_PHYSICAL_DEVICE_TYPE_CPU`)
stays unfused even after `set_automatic_fusion(true)`; `GOLDY_FUSION=1` still
forces fusion on there, and `GOLDY_FUSION=0` keeps it off. `set_automatic_fusion(false)`
wins over the environment on every device. The scheme fuses each run of adjacent generated-kernel dispatches in one
group that the rules above admit. Planning starts after the structure has
survived one submit, and the fused pipelines compile on worker threads. The
recorded dispatches keep running until the compiles finish, and the scheme then
switches over in one re-record. The recorded graph is never rewritten, so
`NodeId`s and `set_node_param` keep addressing the recorded dispatches.
Recording, `include`, or re-pipelining or re-gridding a constituent returns to
the recorded graph. The fusion then comes back from the scheme's cache.

`Scheme::fusion_report` lists each fused region with its constituent nodes and
status, and each run that stopped short with its `FusionRejection`.
`ReplayStats::fusion_promotions`, `fusion_fallbacks` and
`fusion_compile_failures` count the transitions. A region whose compile fails
stays unfused.

### Scheme-local temporaries

Fusion never drops a store to a buffer, because the caller may read that buffer
or bind it elsewhere. An intermediate that only carries data between a
scheme's own dispatches can be declared as a temporary instead:

```rust
let t = scheme.temporary_buffer::<f32>(n as usize)?;
scale.invoke(&x, &t, n, 2.0).over_1d(n).record(&mut scheme, "scale")?;
bias.invoke(&t, &y, n, 1.0).over_1d(n).record(&mut scheme, "bias")?;
```

A `Temporary` binds wherever a buffer argument does, including
`SchemeNodeBuilder::with_temporary`. Its contents are undefined when each
submission starts and cannot be observed after it ends, so the first access in
a submission must write every element that is later read. In exchange:

- the scheme allocates nothing up front. Storage comes from the context's
  transient pool at the first submit and goes back when the structure no longer
  needs it or the scheme drops;
- temporaries of the same size and element type whose lifetimes do not overlap
  share one buffer;
- when automatic fusion forwards a temporary and every dispatch that binds it
  is inside one fused region, the temporary lives only in registers. The fused
  dispatch never stores it and binds no storage for it. `FusionRegion::elided`
  counts these.

A temporary belongs to the scheme that declared it. It cannot be read back,
bound on another scheme, bound by a yielding script, or bound in a child passed
to `include`. Explicit `FusedKernel`s forward temporaries but still store them.

Raw hand-written `[goldy_compute]` shaders continue to work. Simple sources can
also be parsed into the same `KernelDef` shape via
`goldy::slang::try_kernel_def_from_source`, and wrappers can be emitted from ABI
metadata with `emit_wrapper_from_kernel_def` so both paths share frame-table /
PushLayout lowering.

## Supported dialect (MVP)

Allowed: scalar arithmetic/comparisons, `let` / `let mut`, assignment,
field/index access, `if`/`else`, `while`, `for i in 0..n`, casts, selected math
intrinsics (`abs`/`min`/`max`/`floor`/`ceil`/`sqrt`/`sin`/`cos`/`exp`/`log`/`pow`/`tanh`/`sigmoid`/`length`),
vector constructors (`gpu::float2`/`float3`/`float4`), buffer `.len()`, tensor
`.len()` / `.dim(axis)` / `.rank()`, `return`,
workgroup shared arrays + barriers, workgroup sum/max/softmax collectives, and the ID builtins above.

`#[goldy::gpu]` structs may be passed as `&[T]` uniforms; `prepare` prepends
the generated Slang struct.

Rejected with span diagnostics: allocation, iterators/closures, traits/dyn,
recursion, async, panics, arbitrary std calls, `usize`/`isize`, references
except resource parameters, and unsupported patterns.

Element types for buffer slices are currently `u32` / `i32` / `f32` / `bool`, or
a `#[goldy::gpu]` struct for read-only `&[T]`.

## Diagnostics and dumps

1. Proc-macro errors at Rust compile time for unsupported syntax.
2. Slang / pipeline errors during `Kernel::prepare`.
3. Backend errors after target compilation.

Set `GOLDY_DUMP_RUST_KERNELS=1` (or a directory path) to dump canonical Slang and
ABI metadata at prepare time.

## Out of scope (later)

Graphics stages, `GpuType` derive, CUDA scalar parity polish, dynamic shared
memory, specialization, and broad Rust compatibility belong to later phases /
the wider goldy-jit roadmap.
