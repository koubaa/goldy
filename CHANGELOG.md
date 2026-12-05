# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- **`Scheme::compiles_pending` follows the fusion phases that have work outstanding.**
  A scheme that has never been submitted is not pending, and recording more before
  that first submit leaves it so. Once a submit has run, fusion is unplanned until
  the next submit plans, then compiling until those compiles land and a later submit
  promotes them. Only those two phases report pending. A structural change after a
  submit returns to settling, which is not pending until the submit that follows has
  survived. Submits still never wait on a background compile. Each scheme has its own
  phase: submitting one does not make another pending, and does not settle another.

- **A fused sequential reduction that every element shares is computed once per workgroup**
  when fusion may reassociate. The threads split its extent, combine the partials in
  shared memory, and broadcast the result, instead of each thread repeating the whole
  reduction. Exact fusion still reduces it sequentially on each thread, so a fused
  kernel keeps the recorded association. Successive shared reductions in one kernel
  fence that scratch between the broadcast and the next partial, and the barriers a
  lowered kernel reaches are what the fusion cost model prices. On lavapipe the
  norm-plus-product kernel is still about 1.5× the unfused dispatches; that remains
  a follow-up.

### Added

- **Buffers past one storage binding** — `RuntimeCapabilities::storage_binding_range`
  reports how many bytes one storage binding addresses (Vulkan `maxStorageBufferRange`,
  128 MiB on lavapipe; unbounded elsewhere), and `Runtime::storage_binding_range` the
  value a runtime uses, which `RuntimeDescriptor::storage_binding_range` may lower. A
  larger buffer's own descriptor covers its first range, and the rest binds through
  windows of the range, each starting half a range after the last. A tensor view binds
  the window it starts in, with its offsets counted from that window, so any view of up
  to half the range binds on every device; a wider one that runs past its window is a
  record error naming the range. A matrix product binds each operand the same way, and a
  dense product whose row-major matrix spans more than one window records one product
  per run of rows that fits a window. Fused kernels bind a buffer's own descriptor, so
  views past the first window run as recorded.

- **BF16 products fuse** — a storage access in the tensor algebra names how its
  elements are encoded: one f32 per word, or two BF16 halves per word with the even
  element in the low half. A BF16 matrix-vector product, its indexed form over one slab
  index, and a BF16 matrix product without transposes lift as contractions over the
  encoded weight, so automatic fusion composes them with neighbouring algebra as it
  composes the f32 products. Each read widens its half into an f32, so a fused region
  keeps the recorded bits. A buffer holding f32 values next to BF16 ones, such as a
  slab of mixed weights, binds once as words, and its f32 reads reinterpret a word.
  Outputs are f32; a buffer stored to and read as halves in one kernel is not fused.
  The interpreter reads encoded storage the same way, and the cost model counts the
  widening and the halved bytes.

- **`max_reduce_into` / `min_reduce_into`** — the `_into` forms of the max and min
  reductions, with or without the reduced axis, so a description can reduce into its
  own scratch. Entries holding a reduction's identity (such as `-1e30` for a max next
  to zero weights) let a fixed-width reduction cover a partly filled axis.

- **Bounded stores** — `TensorRecorder::store_at` stores one value per row at slot
  `position` of a history's last axis, and nothing when the position is past the last
  slot: the non-wrapping counterpart of `cyclic_store_at`, for a history that is
  allocated once and not reused. Automatic fusion composes it with neighbouring tensor
  algebra; a position past the history rewrites a slot with what it holds, so the fused
  history keeps the recorded bits. Positions are described below 2^31, as for the
  cyclic stores.

- **Integer casts fuse as the value they read** — a `cast_into` of one `u32` or `i32` into
  f32 has a semantic site: the value is read when the kernel runs, as an index value. A
  number derived from a position, such as a log-scaled factor, can then fuse with the
  operations that use it, and one fused kernel serves every position. A `u32` is
  described below 2^31, the domain the cyclic sites already assume of a position.

- **Described dispatches** — `TensorRecorder::describe(node, exact, f)` states an
  authored dispatch as the tensor operations `f` records, without recording them.
  Automatic fusion composes the node with its neighbours as those operations, and a
  region takes all of them or none; anywhere else the authored kernel runs. Buffers
  only the description writes are not stored by a fused region. A description that
  does not round as its kernel does (`exact = false`) joins regions only under
  `ArithmeticPolicy::Relaxed` or when contractions may reassociate. The scheme binds
  every buffer the description binds, whether or not a region runs it: dropping a
  scratch buffer only the description uses makes the next submit return
  `GoldyError::StaleResource`, and a fused node does not bind scratch its kernel never
  touches. A node that loses its description (`set_node_pipeline`, a changed
  `set_node_dispatch`) stops binding that scratch.

- **Cyclic stores and window dots** — `TensorRecorder::cyclic_store_at` stores one
  value per row at `position % width` of a history's last axis, and
  `cyclic_window_dot_at` computes the causal row dot over a history that already
  holds the current value; `cyclic_dot_at` is the two in order. Histories may carry
  several row axes and any strides, so a permuted view can address a history whose
  window axis is outermost.

- **`min_scalar_into` / `max_scalar_into`** — the `_into` forms of the scalar bounds.

- **Cyclic row dots** — `TensorRecorder::cyclic_dot_at` records a position-addressed
  row history update and causal dot as generic tensor algebra. Automatic fusion can
  absorb the update, dot, and neighboring elementwise operations; transformed index
  sources provide backend-neutral cyclic addressing.

- **`tanh` and `sigmoid`** — unary tensor ops (`TensorRecorder::tanh` / `sigmoid` and
  the `_into` forms) and shader-dialect intrinsics `goldy::gpu::tanh` /
  `goldy::gpu::sigmoid`. For `|x| < 0.5` both use the odd Taylor series through
  `x^11`, which is what keeps small inputs accurate. `tanh` is ±1 in f32 for
  `|x| >= 10` (the softcaps at 25 and 30 included), so that range does not call
  `exp`. `sigmoid` evaluates `exp` only on a non-positive argument. They participate in semantic
  fusion the same way as `exp`. `goldy_shader_ir::algebra::UnaryOp` and
  `goldy::kernel::ir::BuiltinFn` gain `Tanh` and `Sigmoid`; exhaustive matches
  need a new arm. Generated Slang calls `goldy_tanh` / `goldy_sigmoid` in
  `goldy_exp`.

- **`goldy::Validation`** — the validation checks an instance runs (`layout`, `gpu_api`,
  `timeline`, `scheme`, `host_access`, `fatal`). `Instance::with_validation(v)` chooses them
  per instance and `Runtime::validation()` reports them. `Instance::new()` uses
  `Validation::from_env()`, so `GOLDY_VALIDATION`, `GOLDY_VALIDATE_LAYOUTS` and
  `GOLDY_VALIDATION_FATAL` now only set the default. Tests that need a check off (or on) no
  longer depend on the process environment.

- **Deposit `<<`** — `(&deposit << &data)?` tenders a per-submission memory-exchange occurrence (`Shl` on `&DepositTransaction`, offset 0). `write` / `write_data` remain for offsets and partial fills. Mirrored in Python (`deposit << bytes`), C++ (`deposit << vector`), C# (`deposit << byte[]`), and ffi-client (`&deposit << &[u8]`).

- **Host claims** — `(&mut submission >> &parcel).take::<T>()` (`PendingHostRead` / `HostView`) realizes a public CPU read of a parcel after the submission gate. Host-coherent media map in place; others copy through a context staging pool. `BufferFlags::CPU_READABLE` is a placement hint that backends may honor with a mapped pointer (`RuntimeCapabilities::has_zero_copy_storage_readback`).

- **Dense tensor layer** (`tensor` feature, default-on, independent of `graphics`) —
  shapes, dtypes (`F32`/`U32`/`I32`), checked views, broadcasting, and a `TensorRecorder`
  that records general tensor algebra into the existing Scheme. Semantic MatMul stays the
  native GEMM/GEMV path; remaining ops are portable `#[goldy::compute]` kernels. This is
  tensor algebra over Goldy, not an ML framework. C / C++ / Python / ffi-client expose
  acquire, add, matmul, and fill; NumPy conversion copies through memory exchanges.

- **Semantic MatMul** — `scheme.matmul(label, MatMulDesc)` records a backend-neutral
  GEMM/GEMV node. CUDA realizes GEMM with cuBLAS and GEMV with Goldy's single-pass
  `gemv_f32` (cuBLAS `sgemv` splits K into two kernels for decode-sized matrices);
  Metal uses MPS; every other backend runs Goldy's portable stdlib kernels.
  `GOLDY_MATMUL=library` forces cuBLAS / MPS and `GOLDY_MATMUL=fallback` forces the
  stdlib kernels. Realization happens on first submit and is retained.

- **Retained kernel definitions** — `#[goldy::compute]` kernels keep their structured
  `ShaderKernel` beside the canonical Slang: `KernelDef::definition` after `prepare`, and
  `<kernel>::definition()` without a device. `goldy::kernel::ir` splits lowering into
  `lower_body` and `assemble_virtual_entry` so definitions can be composed before
  physical entry-point generation, and `ShaderKernel::rename_symbols` / `namespaced`
  give composed locals and workgroup arrays collision-free names. Groundwork for kernel fusion.

- **Explicit kernel fusion** — generated kernels gain `invoke(args..)`, which returns an
  `Invocation` (a dispatch as a value) once a grid is given. `FusedKernel::prepare` composes a
  sequence of invocations into one compute pipeline, and `FusedKernel::record` records it
  as one dispatch node. Every intermediate parcel is still stored, and fused results match
  the unfused sequence byte for byte. Composition is conservative: stages
  must share workgroup size and grid, and a parcel shared between stages with a write must
  be accessed at the thread's own index. Otherwise `FusionError::Rejected` names the reason
  (`FusionRejection`). Tensor-bound kernels are not yet fusable. `goldy::kernel::ir::compose`
  exposes the device-free composition.

- **Fused specialization** — a fused dispatch is one specialization site. Its stable scalars
  are baked into the fused program, and a changed baked scalar demotes the site to the
  universal fused pipeline, never to the constituents. `FusedKernel::id` is a stable `KernelId`
  derived from the constituents' `KernelDef::id`, the argument map and the workgroup size.
  Fused kernels with one id share specialized variants within a scheme.
  `FusedKernel::scalar_slot(stage, formal)` and `FusedDefinition::scalar_origins` map fused
  scalar slots to constituent scalars, and specialization trace events name baked slots that
  way (`1:damp.enabled=0x1`). `RecordedDispatch::node` returns the recorded `NodeId`.

- **Value forwarding** — a fused dispatch keeps a parcel element that crosses stages at the
  thread's own index in a register. A consumer reads the producer's value instead of
  reloading it, and every store still reaches the parcel. This applies to scalar buffer
  elements and is on for every fused definition (`FusedDefinition::forwarded`).
  `FusedKernel::prepare_conservative` and `FusedDefinition::conservative` keep every load.

- **Automatic fusion of retained schemes** (off by default; `Scheme::set_automatic_fusion(true)`
  turns it on for one scheme, `GOLDY_FUSION=1` for every scheme that does not call it) — a retained
  scheme fuses each maximal run of adjacent generated-kernel dispatches that `FusedKernel`
  admission accepts. It derives an execution plan once its structure has survived a submit,
  and compiles the fused pipelines on worker threads while the recorded dispatches keep
  running. It then switches to the plan in one structural re-record. The recorded graph is
  never rewritten: recording, `include`, or re-pipelining or re-gridding a constituent
  returns to it. The regions then re-promote from the scheme's fused-pipeline cache, and a
  failed compile leaves its region unfused. `set_node_param` on a constituent reaches the
  fused dispatch. `Scheme::fusion_report` lists the regions (with their status) and the
  rejected runs (with their `FusionRejection`). `ReplayStats` counts `fusion_promotions`,
  `fusion_fallbacks` and `fusion_compile_failures`. `test_support` gains `FusionCompileFault`.
  A semantic region rounds the product each operation ends in
  before another reads it (`goldy_exact_mul`: SPIR-V `NoContraction`, HLSL `precise`, CUDA
  `__fmul_rn`), so no device contracts across a boundary the separate dispatches stored at.
  A fused mean divides by its length through `goldy_exact_div` (`__fdiv_rn` on CUDA), as the
  unfused kernel divides by a length it reads at run time, so the constant divisor is not
  folded into a multiply by its reciprocal.

- **`Scheme::compiles_pending`** — whether a later submit may still change what the scheme
  runs with nothing else changing: a specialized variant or fused kernel is compiling or
  compiled and not yet swapped in, or a submitted scheme's fusion plan is not made yet.
  A scheme that has never been submitted is not pending. Submits never wait
  for these compiles; a caller that wants the steady state, such as a benchmark before its
  timed loop, submits back to back until it returns `false`, with no wait or sleep.

- **Scheme-local temporaries** — `Scheme::temporary_buffer::<T>(len)` declares a `Temporary`,
  a buffer whose contents exist only within one submission of that scheme. It binds like a
  buffer (`SchemeNodeBuilder::with_temporary`, or a buffer argument of a generated kernel's
  `record` / `invoke`). At structural submits the scheme places temporaries on buffers from
  the context transient pool, and temporaries with the same shape and non-overlapping
  lifetimes share one buffer. When automatic fusion forwards a temporary that only one fused
  region binds, the temporary lives in registers and gets no storage
  (`FusedDefinition::elided`, `FusionRegion::elided`). `FUSION_ABI_VERSION` is 3.

### Removed

- **Breaking (source):** `Scheme::keep_alive`. A scheme binds parcels and registers
  their stamps; it does not own their lifetimes, and dropping a buffer a scheme still
  binds makes its next submit return `GoldyError::StaleResource`. Scratch that only a
  scheme's nodes or a described dispatch use belongs to the code that records them:
  acquire it once from the runtime (`Runtime::acquire_buffer`, or `Tensor::zeros`),
  hold it on the recording struct beside the schemes, write it with `_into` forms, and
  bind it inside `Scheme::group` / `include` as any other parcel.

- **Breaking:** `goldy::layout_validation_enabled()` (read `Runtime::validation().layout`)
  and `test_support::HostAccessOverride` (build the instance with
  `Instance::with_validation(Validation { host_access: true, .. })`).

- **Breaking:** `WithdrawTransaction`, `WithdrawClaim`, `WithdrawBytes`, `MemoryExchange::bind_withdraw` / `bind_withdraw_texture`, task-graph `WithdrawRead`, and the matching C / C++ / Python / .NET / ffi-client symbols (`goldy_memory_exchange_bind_withdraw*`, `goldy_withdraw_*`). Host reads use host claims instead.

- Deprecated `Instance::create_runtime` / `create_runtime_for_adapter`,
  `Runtime::flush_texture_uploads`, `Scheme::lease_*` / `lease_handle` /
  `lease_buffer_handle`, `Texture::write` / `write_region`, and the
  `goldy_scheme_lease_render_target` C/C++/Python/.NET forwarders. Mint leases
  from `Context`, construct runtimes with `request_adapter` → `request_runtime`,
  and upload textures with `MemoryExchange::bind_deposit` or
  `Runtime::acquire_texture(..., init)`.

### Changed

- **No waiting on background compiles** (breaking, test support) —
  `test_support::wait_for_specialization_compiles` and
  `test_support::wait_for_fusion_compiles` are removed. Submits never wait for
  specialized or fused compiles, and nothing else needs to: submit back to back until
  `Scheme::compiles_pending` returns `false`.

- **Generated-kernel push ABI 5** (breaking) — native push/root constants shrink
  from 128 to 96 bytes by removing the obsolete 32-byte bindless-index region.
  Resources already resolve through the frame table. User words now occupy bytes
  0–31 and routing/launch words bytes 32–95; `KERNEL_ABI_VERSION` is 5 so
  retained definitions and shader caches cannot mix layouts.
- **Exact fusion where compilers contract** (breaking) — a compiler that contracts a
  multiply into the add that reads it need not contract the same pairs in a fused
  kernel as in the kernels it replaces. `RuntimeCapabilities::fp_contraction` reports
  how far each device's compilers go (`FpContraction::Never`, `Expression`,
  `Unmarked`, `Anywhere`; software Vulkan and DX12 rasterizers never contract, Metal
  and the CPU backend within an expression, CUDA and hardware Vulkan and DX12 outside
  exact-marked operations, other WebGPU adapters anywhere). Under `MatchRecorded`,
  automatic fusion declines what that exposes: a product added unrounded (such as the
  taps of a cyclic window dot), an exact description whose operations add a product,
  a float carried between composed stages where unmarked operations contract, and
  every region where nothing is guaranteed. The declined run is reported as
  `FusionRejection::Contraction { stage }`, naming the node whose arithmetic is
  exposed. `Relaxed` still fuses them. Source-breaking additions:
  `RuntimeCapabilities` gains the public field `fp_contraction`;
  `goldy_shader_ir::algebra::Target` gains `contraction`
  (`FpContraction::Never` preserves the previous behavior); `FusionRejection` gains
  `Contraction` and `LowerError` gains `Contraction`, and both are now
  `#[non_exhaustive]`. `algebra::contracted_output`, `Term::adds_unrounded_product`
  and `FusedDefinition::carried_float` report the patterns.

- **Cyclic entry points validate before recording** — `cyclic_dot_at` checks every
  view, including that `state` and `out` are writeable, before it records the store,
  and the cyclic entry points name the view at fault (`src`, `out`, `weight`,
  `state`, `position`).

- `goldy_shader_ir::algebra::IndexSource` literals now specify `add` and
  `modulus` (`0` and `None` preserve the previous behavior).

- **Generated-kernel arithmetic is explicit** — `Scheme::set_arithmetic_policy` selects
  `ArithmeticPolicy::MatchRecorded` (the default) or `Relaxed`. The policy selects
  separately cached variants of recorded generated kernels, stdlib matrix kernels, and
  their composed or semantic fused replacements. On Metal, `MatchRecorded` uses safe
  arithmetic transformations with fast floating-point functions; `Relaxed` permits fast
  arithmetic within kernels and across boundaries fusion removes. Authored compute and
  graphics shaders are unchanged. Metal materializes only the initially selected variant;
  the other is compiled on first use. `prepare_kernel_for_policy`, generated kernels'
  `prepare_for_policy`, and `TensorKernels::new_for_policy` let callers select the initial
  variant. `FusionArithmetic` and the former Scheme method names remain as deprecated aliases.

- **`matmul_indexed_batch_into` reads strided F32 slabs** — an F32 weight needs only
  packed rows, so a narrowed run of rows of a `[slabs, n, k]` tensor (one half of each
  stacked slab, say) is a weight without a copy. BF16 weights stay contiguous.

- **Less host work per retained resubmit** — cross-submit planning reads each parcel's
  sync state under its lock instead of cloning it into a ledger snapshot (twice per key),
  the Vulkan bindless slot table uses Fx hashing with inline per-context entries (as DX12
  already did), and the resubmit path finds its retained command buffer by key instead of
  scanning the context's set. The plans are unchanged. With Inkling Mini's schemes
  replaying clean on lavapipe, its submitting-thread CPU drops from about 3.4 to 2.5 ms
  per token.

- **Vulkan device creation** requests surface extensions, `VK_KHR_swapchain`,
  `fragmentStoresAndAtomics`, `shaderDrawParameters`, `shaderFloat16`,
  `shaderInt8`, `shaderInt16`, and `shaderInt64` only when the loader or device
  advertises them. Devices that have them still enable them. A graphics queue
  family is still required.

- Compute partitions split — `RuntimeDescriptor::compute_partition_split`
  selects the policy for that runtime. Unset keeps the backend default: `None` on Metal, CUDA,
  and WebGPU (one submission per partition) and `BarrierCost` on Vulkan, DX12, and CPU.
  `GOLDY_PARTITION_SPLIT=none|barrier|overlap|overlap:<head>,<growth>` overrides both when it
  parses; an unrecognized value is logged and ignored. The choice is fixed when the runtime
  is created.

- **Metal commits large compute partitions in chunks** — `RuntimeCapabilities::compute_partition_split`
  (a `ComputePartitionSplit`) replaces `split_compute_partitions_on_barrier_cost`.
  `EncodeOverlap` commits a pure-compute partition in command buffers of 8, 16, 32, …
  schedule nodes, so the GPU runs each chunk while the CPU encodes the next. The chunk
  boundaries depend only on the schedule's shape. Vulkan/DX12 keep `BarrierCost`; CUDA and
  WebGPU keep one partition. Upload fusion now folds only upload-only partitions into the
  next compute partition, so it no longer undoes a split.

- **Less host time per Metal submit and wait** — a commit with no host-side wait or write
  runs on the submitting thread when the submission worker is idle, so the GPU starts without
  a thread handoff. A host wait whose length the context's last wait predicts sleeps until
  shortly before then and polls the timeline event with `wfe`, observing completion about
  50 µs after the GPU finishes instead of the 100 µs `waitUntilCompleted` takes on M1; a wait
  that outlasts its prediction falls back to `waitUntilCompleted`. Dispatch labels become
  encoder debug groups only under GPU capture or `GOLDY_METAL_DEBUG_GROUPS=1`. Encoding no
  longer clones a partition's commands, `useResources` lists each `MTLBuffer` once and leaves
  out withdraw staging, retained graphs keep their slot sets, and cross-submit sync reads only
  the stamps a partition touches. Host claims read into the returned view directly instead of
  through a second buffer. Together these cut a 15M llama decode step on an M1 from 1.80 to
  1.65 ms.

- **CUDA compiles compute pipelines off the backend lock** — Slang lowering, the PTX
  compile and the module load run before `ComputePipeline::new` takes the backend mutex, as
  the Vulkan and DX12 compiles already did. A specialization or fusion compile on a worker
  thread no longer stalls submits for the length of the compile.

- The child `Scheme::group` records onto reports its parent's `automatic_fusion`, so a
  recorder that picks a composable form for fusing schemes (such as a gated product) sees
  `set_automatic_fusion`, not only `GOLDY_FUSION`.

- CUDA GPU API validation no longer sets `CUDA_LAUNCH_BLOCKING=1` for the process. A
  validated CUDA backend skips graph capture and synchronizes after every op itself, so
  unvalidated backends in the same process still capture graphs. A `CUDA_LAUNCH_BLOCKING`
  you set yourself still disables capture.

- **Breaking:** `TensorContext` is now `TensorKernels` (C `GoldyTensorKernels` /
  `goldy_tensor_kernels_*`, C++ / Python / ffi-client same name). It is prepared portable
  tensor pipelines for a runtime, not a Goldy `Context`.

- **Breaking:** GPU-to-host reads are host claims via `(&mut submission >> &parcel).take::<T>()`, not an exchange. `MemoryExchange` is deposit-only. `BufferFlags::CPU_READABLE` is a placement hint (identical staged semantics without the flag). C ABI: `goldy_scheme_submission_take` / `take_texture` → `GoldyHostView`. C++ `SchemeSubmission::take`; Python `SchemeSubmission.take` / `>>`; .NET `SchemeSubmission.Take`; ffi-client `SchemeSubmission::take`.

- **CUDA host-claim readback** — withdraw staging is cacheable pinned host memory filled by one context-stream DtoH. `take()` no longer does a device-wide stream drain and second DtoH. Eager `CPU_READABLE` placement and streaming identities are not in this change.

- **Contiguous tensor indexing** — `GoldyTensorLayout` gains a `flags` word. Packed
  views set `FLAG_CONTIGUOUS`, and `goldy_tensor_offset` returns `offset + i`
  without per-axis div/mod.

- **Rank-specialized tensor indexing** — a tensor parameter whose shape contract fixes
  rank 1, 2 or 3 indexes through a helper for that rank. Rank 1 is `offset + i * stride`
  with no contiguity test, and ranks 2 and 3 delinearize only their own axes. On CUDA,
  Ammon's RMSNorm falls from 2.75 µs to 2.24 µs.

- **Tensor layouts as launch facts** — each tensor's element offset travels as a launch
  word (the routing/launch portion of `PushLayout` on DX12 / Vulkan / Metal, a trailing kernel argument on
  CUDA; first 13 tensors), and its shape facts bake through the specializer as certain
  words, so a tensor node warms at its first submit and its promoted variant loads no
  `GoldyTensorLayout`. Sites that differ only in offsets share a variant.
  The tensor recorder's portable kernels are now ordinary `#[tensor]` kernels over views,
  with op codes and axes as scalar params; the private `TensorOpMeta` parcel is gone.
  Identical warms in flight share one compile. `KERNEL_ABI_VERSION` is now 4. On CUDA,
  Ammon's RMSNorm falls from 2.24 µs to 1.70 µs and its residual add from 1.50 µs to
  0.86 µs; stories15M decode rises from about 1,990 to about 2,160 tokens/s, and warmup
  rises from 0.42 s to 1.45 s because variants compile at the first submit.

- **Specialization stability is per node and event-driven** — a scalar word the caller
  has not changed with `set_node_param` since the node's first submit is a constant of
  the recorded program, so it bakes at the first submit with no streak. Only words that
  have changed must hold for the warm and promote thresholds, and they count submits
  whether or not the rest of the scheme was clean; topology dirtiness no longer resets
  history. The predictor steps only sites that were just declared, had a word changed,
  have a compile in flight, or reach a threshold on this submit, so settled schemes do no
  predictor work per submit. A word that changes every frame costs one compile, dropped on
  its first change. Promotions land as their compiles do, so a scheme may re-record over
  two or three submits while it settles.

- **Breaking:** `KernelDef` gains a `definition` field and no longer implements `Eq`
  (`PartialEq` remains). Hand-authored and parsed Slang set it to `None`.

- **Breaking:** `ReplayStats` gains `fusion_promotions`, `fusion_fallbacks` and
  `fusion_compile_failures`, so struct literals need the new fields or `..Default::default()`.
  `FusedDefinition` gains `forwarded`. `FUSION_ABI_VERSION` is now 2 because forwarding is
  part of the fused identity.

### Fixed

- **A compile that panics no longer leaves its scheme pending** — a specialization or
  fusion worker that panicked never recorded an outcome, so the site or region stayed
  compiling and `Scheme::compiles_pending` stayed `true`. The panic now lands as a failed
  compile: the variant counts toward pinning the site, and the region stays unfused.

- **Specialized variants are not lost to the cache** — a compile worker filed its variant
  in the scheme's 16-entry cache and the site looked it up there when it collected the
  compile, so a scheme warming more distinct variants in one submit lost the ones
  evicted in between and warmed them again, and a site joined another site's compile
  only while it was still running. Which variants survived depended on the order the
  workers finished in, so how many submits a scheme took to settle varied from run to
  run even when every compile had finished before the next submit. A compile now hands
  its variant to the sites holding it, the scheme files it in the cache as they collect
  it, and a site joins any compile of the same variant a site still holds, finished or
  not. A scheme whose compiles finish between submits now takes the same submits to
  settle on every run.

- **Exact fusion keeps functions apart** — a semantic region under `MatchRecorded` left
  `exp`, `log`, `sqrt`, `sin` and `cos` unmarked, so the device could simplify one with
  the function reading it once fusion joined them: lavapipe compiled a fused
  `log(exp(x))` to `x`, a few ulps from the recorded pair. `Region::round_results`
  now rounds those results too, and they lower to `goldy_exact_sqrt` / `_exp` / `_log` /
  `_sin` / `_cos` in `goldy_exp` (SPIR-V `NoContraction`, HLSL `precise`).
  `goldy::kernel::ir::BuiltinFn` gains `ExactSqrt`, `ExactExp`, `ExactLog`, `ExactSin`
  and `ExactCos`; exhaustive matches need new arms. `Relaxed` kernels are unchanged.
  The arithmetic-policy docs now say that byte equivalence does not cover the sign of
  a zero or the bits of a NaN, which Vulkan leaves open.

- **Validation accepts reads behind guards it can decide** — `Region::validate` bounded
  a guarded read only when the guard compared one index with a unit coefficient, so
  substituting a concatenation such as `i < 2 ? a[2i] : b[i - 2]` into a reader at a
  constant row, a parameter or a window `i + j` failed validation and the region did
  not fuse. Constant guards now decide their branch, and other guards narrow the reads
  they cover through the affine expression they compare.

- **Vulkan storage descriptors stay within `maxStorageBufferRange`** — a storage buffer
  larger than the device's range wrote a descriptor over the whole buffer, which
  violates `VUID-VkWriteDescriptorSet-descriptorType-00333`; lavapipe happened to read
  it, and the validation layer rejects it. Descriptors now stop at the range, and the
  rest of the buffer binds through windows (see "Buffers past one storage binding").

- **A runtime that compiled a fused kernel drops** — the runtime owned the fused-kernel
  and stdlib MatMul pipeline caches, and every cached pipeline holds its runtime, so a
  runtime that ever promoted a fusion or ran a stdlib MatMul was never freed, with its
  device and every allocation on it. The caches now belong to the runtime's contexts and
  drop with the last of them; schemes on live contexts still share one compile.

- **Parallel C++ example builds no longer race on runtime libraries** — every example
  copied `goldy_ffi` and the Slang libraries into the shared examples directory after
  linking, and `cmake -E copy_if_different` unlinks and recreates its destination, so two
  examples linking at once could fail the build. One `goldy_examples_runtime` target now
  copies them once, before the examples link.

- **A gathered product past the slabs keeps its epilogue** — a fused kernel whose
  slab index was past the slab count stored zero for every output of the part, so an
  epilogue that adds a vector stored zero instead of that vector. The zero now replaces the
  value of each reduction that reads through the index, and what the kernel computes
  from that zero is stored, as the unfused kernels compute it. A read through such an
  index outside every reduction declines the region.

- **A BF16 matrix-vector product holds only what its caller binds** — the GEMV bound
  the `TensorKernels`' unit index vector as the index it does not read, so dropping the
  `TensorKernels` before replaying the scheme made the next submit return
  `GoldyError::StaleResource`. It binds the weight in that slot instead.

- **BF16 products read views at any offset** — `matmul_bf16_into` passed the weight's
  offset in `u32` words where the kernel counts BF16 elements, so a weight view past
  element 0 read the wrong rows. It also bound `x` and `out` from element 0, and the
  indexed BF16 GEMV dropped the weight view's offset and the index view's offset. Every
  operand's offset is now honoured. A weight may start in either half of a word. `x`
  and `out` must be contiguous, and a strided one is refused instead of misread. A
  BF16 operand bound through a buffer range or temporary counts its offset in BF16
  elements. The block-scaled GEMV still reads every operand from element 0, so it now
  refuses views that start later instead of misreading them. A stdlib matmul whose
  launch words cannot be formed fails at record time instead of being skipped at
  submit.

- **Fusion promotes on the same frame whether the compile cache is warm or cold** —
  fused compiles are cached per runtime, and a scheme whose regions a sibling scheme had
  already compiled used to promote on the submit that planned them, a frame earlier than
  a cold compile. The planning submit now never promotes; the plan promotes on the first
  later submit at which all its regions have compiled, whichever scheme compiled them, so
  a warm cache saves the compile but not a frame.

- **Submits no longer scan every stamp for a narrowed view** — cross-submit sync looked
  up a resource without a stamp of its own (a range of a buffer, as narrowed views
  declare) by scanning the whole stamp registry, once per such resource on every submit.
  It now scans only the stamps on the same buffer, indexed when the first lookup misses.
  The sync plan is unchanged.

- **Non-finite generated constants under relaxed arithmetic** — algebraic
  reductions emit infinity and NaN through their IEEE-754 bit patterns and
  `asfloat`, rather than division by zero that an optimizing shader compiler may
  rewrite.

- **`i32::MIN` in generated kernels** — it was emitted as `-2147483648`, which negates a
  literal no `int` holds; it is now `(-2147483647 - 1)`.

- **Specialized semantic regions match their unfused dispatches** — specialization bakes a
  fused kernel's scalars as literals, and the device then combined constants across the
  operations the region joined: a divisor of 25 into a multiply, or `(x + a) + b` into
  `x + (a + b)`. A semantic region now rounds every sum, difference, product, quotient and
  reciprocal an operation ends in (`goldy_exact_add` / `goldy_exact_sub` join
  `goldy_exact_mul` / `goldy_exact_div`; `BuiltinFn` gains `ExactAdd` and `ExactSub`), and
  `Region::round_products` is deprecated for `Region::round_results`. Metal honors these
  boundaries by compiling structured generated kernels and exact fused variants with safe
  arithmetic transformations while retaining fast floating-point functions. Authored compute
  and graphics shaders stay fully fast; `ArithmeticPolicy::Relaxed` selects fast variants of
  both recorded generated kernels and their fused replacements.
- **Gathered reads at another batch position** — a sum over the rows of a gathered batch
  inlined the contraction at each row while the thread held only its own slab index, and
  read the wrong slabs. Lowering declines that region (`LowerError::GatheredRead`).
- **Two gathered contractions in one fused part** — each clamped its index parameter to
  its own readers' extents under the same name, so the generated Slang declared it twice
  and did not compile. The name now carries the parameter.
- **`GOLDY_GPU_PROFILE` with batched dispatches** — Vulkan advanced the timestamp index
  once per dispatch inside a `DispatchBatch` while the query pool holds one pair per batch,
  so every later dispatch wrote past the pool (lavapipe segfaults on its queue thread).
  DX12 wrote no timestamps for a batch and shifted every later label. A batch now takes
  one query pair on both. The `chrome` export appends each event instead of rewriting the
  whole file per event.
- **Topology re-records between schemes sharing a tensor** — a scheme that bound one
  tensor through several views (the whole buffer and byte ranges of it) with different
  access overwrote its own cross-scheme topology edge on every record, and each overwrite
  dirtied every other scheme on that tensor. Schemes sharing such a buffer re-recorded
  each other on every submit. Registration now folds a scheme's access per parcel.

- **Intel Mac Metal heaps** — creating a device no longer aborts with
  `Shared storage mode disallowed`. Shared heaps and Shared textures require
  an Apple-family GPU. Other Metal 3 GPUs are best-effort and untested:
  Private heaps, Private textures, device-local unflagged parcels, and
  standalone Shared buffers for CPU-visible data. `GOLDY_METAL_PLACEMENT=discrete`
  forces that path. The floor is Metal 3, macOS 13, Argument Buffers Tier 2,
  and read-write texture tier 2; devices outside it return an error.
  Apple silicon behavior is unchanged unless the override is set.

- **Background compiles at exit** — dropping a `Scheme` joins its specialization and
  fusion compile threads. They were detached, so a compile still inside Slang when the
  process exited could crash in the library's static destructors.

- **CUDA strided GEMV** — native `n = 1` MatMul passes `ldb` / `ldc` as the cuBLAS
  `incx` / `incy`. It previously assumed unit strides for `x` and `y`.

- **Odd-length deposits** — deposit staging rounds its backing up to whole words. A
  deposit whose length was not a multiple of 4 tripped DX12's structured-stride
  assertion.

- **Teardown after a backend panic** — buffer, pipeline, shader, surface, host-sink,
  context, and runtime teardown skip backend cleanup when the backend lock is
  poisoned. Previously they panicked again while unwinding, which aborted the
  process and hid the original error.

## [0.3.0] - 2026-09-19

### Changed

- **Breaking: `Runtime` replaces public `Device` and `RetainedPool`.** Construction is
  `Instance → Adapter::request_runtime(&RuntimeDescriptor) → Runtime::create_context()`.
  Retained parcels are acquired on `Runtime` (`acquire_buffer`, `acquire_texture`,
  `acquire_record`). `Context` remains a submission timeline and exposes `runtime()`.
  The C ABI uses `GoldyRuntime` / `goldy_runtime_*`; Python, C++, .NET, and
  `goldy-ffi-client` follow. There are no aliases or deprecation shims. Backend
  `DeviceHandle` types stay private.

### Changed

- **Examples present through Goldy types** — windowed examples bind
  `SurfaceExchange` and consume `Transaction` claims (or
  `MemoryExchange::bind_withdraw` under `GOLDY_EXAMPLE_CAPTURE`) instead of a
  shared `FrameSink` helper. Book-clip file I/O remains `CaptureDump` in
  `examples/common.rs`.
- **Leases are minted by the lessor.** `Lease<T>` is now self-describing (`Arc`
  to its backing and context), matching `PresentLease`. Mint with
  `Context::lease_texture` / `lease_buffer` / `lease_render_target`. Schemes
  intern a clone on first use (`with_parcel`, `render_pass`, `copy_to_present`,
  …) so the backing outlives IR handles. Pool return happens when the last clone
  is dropped, epoch-gated by `parcel.last_referenced()`. A lease may be bound by
  more than one scheme on the same context. FFI adds
  `goldy_context_lease_render_target`.

### Added

- **Static shader validation** (`GOLDY_SHADER_VALIDATION`) — opt-in static
  checks over Slang's front-end IR, run at shader compile time. A separate
  variable from `GOLDY_VALIDATION` and *not* implied by `GOLDY_VALIDATION=all`:
  these cost a second compile plus a whole-program analysis per shader and
  report "not proven" rather than invariant violations. Value grammar:
  `all`, a check name (`bounds`), `-name` to exclude (`all,-bounds`). The
  reader and rule-agnostic pieces (RIFF/fossil container, instruction tree,
  linking, debug info, CFG/dominators) live in `goldy::slang::ir`; each check
  is a rule under `goldy::slang::shader_validation`. Public entry points:
  `SlangCompiler::validate_shader(.., ShaderChecks)` →
  `ShaderValidationReport`, and `shader_validation::validate` for
  `.slang-module` bytes produced elsewhere.
- **Bounds check** (`GOLDY_SHADER_VALIDATION=bounds`) — the first rule: an
  interval analysis over Slang's front-end IR that reports
  every dynamic index into a fixed-length array / vector / matrix it cannot
  prove to satisfy `0 <= index < length`, with the Slang source location, the
  call path from the entry point, and a note on what the index depends on
  (`SV_VertexID`, `WaveGetLaneCount()`, a buffer load, a float conversion,
  ...). Interprocedural: helpers, generics (per specialization, including
  `let N : int` array lengths), interface dispatch through witness tables and
  `out`/`inout` parameters are analyzed in their calling context, across
  `import`ed modules (`goldy_exp`). Understands dominating guards
  (`if (i >= 0)`, `&&` conjunctions), clamps (`max`/`min`/`&`/`%`), workgroup
  scan patterns, padded-dispatch early-outs and counted loops; flags the eager
  `select(cond, arr[i], x)` form. Runs regardless of the shader target and
  optimization level. Warnings only; never fails a compile. Report type:
  `BoundsReport` (`ShaderValidationReport::bounds`). See
  `docs/src/design/shader-bounds-analysis.md` for the integration decision
  (Slang IR vs. SPIR-V), the corpus evaluation over `shaders/`, and known
  limitations.

- **Examples in the book** — every `[[example]]` target now has a page under
  Examples in the mdBook, with its description, run command, controls, a
  recording of it running, and full Rust plus Slang source inlined from
  `examples/` and `shaders/` via mdBook includes. The gallery becomes the index
  and its two phantom entries (`headless_triangle`, `scheme_screenshot`) are
  gone.

- **`scripts/record_example_captures.sh`** — builds the examples, runs each one
  headlessly (`GOLDY_EXAMPLE_CAPTURE` packed RGBA), and stitches the frames with
  ffmpeg into `docs/src/assets/examples/*.webm`. Defaults to the crate's usual
  backend (Vulkan). No Xvfb / x11grab.

- **Yielding scripts** — a `[goldy_compute]` shader may suspend a lane with
  `$yield(continuation, payload, state)` and resume it in a `[goldy_resume]`
  function with the result of a host or GPU *handler*. Payload types are
  declared with `[goldy_petition(Result = BufRO<E>)]`; continuations receive a
  `Resolved<E>` window into a runtime-owned result arena (`is_null()` on
  rejection). On the host, `ComputePipeline::new` compiles the continuation
  entry points alongside the prologue, `SchemeNodeBuilder::yield_point(name,
  YieldPoint)` binds a handler per continuation (`YieldPoint::cpu` closure over
  `Petition` + `Promised<E>`, or `YieldPoint::node` compute dispatch),
  `Backpressure::{Stall, Drop}` picks the overflow policy, and
  `Scheme::yield_stats(node)` reports per-submission counters. The dispatch is
  recorded as a single host-driven node that runs the yield/service/resume
  rounds as sub-schemes on the same context (double-buffered mailboxes, so a
  continuation may yield to itself). See
  [Yielding Scripts](docs/src/programming-model/yielding-scripts.md).

- **`Interlocked*` on the CPU backend** — `goldy_exp`'s `InterlockedAdd` /
  `Or` / `Xor` / `Min` / `Max` / `Exchange` compile for the host-callable
  target as plain read-modify-write (the CPU backend runs lanes serially).

- **Params-only scheme dirtiness** — `Scheme::set_node_pipeline`,
  `set_node_dispatch`, and `set_node_param` mark a scheme params-dirty instead
  of structurally dirty. The next submit recomputes partition fingerprints and
  re-records only partitions whose baked payload changed; other retained
  partitions resubmit. The schedule cache keys on bindings only; emitted
  command lists key on a separate emission fingerprint so a pipeline swap
  cannot reuse a stale `SetPipeline`. Structural mutations (new nodes,
  bindings) still drop all retained command lists.

- **`NodeId`** — finalizing a dispatch (`dispatch`, `dispatch_shape_parcel`)
  returns the recorded node's identity, which is what `set_node_pipeline`,
  `set_node_dispatch`, and `set_node_param` now take instead of a raw index.
  Ids carry their originating scheme, so a node id from another scheme is
  rejected rather than silently addressing an unrelated node. Nodes are only
  appended, so an id keeps pointing at the same dispatch site for the life of
  the scheme and can key per-site history across frames.

- **`ReplayStats::clean_submits`** — submissions that found the scheme clean
  (no structural, params, or topology dirtiness). Unlike `resubmit_hits`, it
  reflects scheme state rather than backend command-list retention, so it is
  present and meaningful on every backend including Metal and WebGPU.

- **`ShaderModule::variant`** — frontend-retained source, search paths, and
  preprocessor defines. `variant(extra_defines)` merges/overrides defines and
  allocates a new backend shader handle without a per-backend trait method.
  Post-virtual-main source is cached once per module (`OnceLock`).

- **Bakeable scalar params** — every generated compute wrapper reads each scalar
  `with_param` slot through a macro that defaults to that backend's own read
  expression (`_GOLDY_SPEC_<ENTRY>_UW<slot>`, named by
  `slang::virtual_main::scalar_specialization_macro`; the push-constant word on
  Vulkan/DX12/Metal, the user-params uniform field on WebGPU, the kernel
  argument on CUDA). Defining it to a `u32` wire-word literal bakes the value
  into the compiled program, so the shader compiler sees a constant instead of a
  load, with no change to the shader source and no change to the parameter
  layout — unbaked slots keep their positions and the recorded command list is
  untouched, so a baked pipeline can be swapped onto an already-recorded
  dispatch node. Note that baking must not change the pipeline's *binding*
  layout: WebGPU derives bind group layouts from compiled WGSL usage, so baking
  every scalar of an entry point leaves the user-params uniform unreferenced and
  drops the binding. This is the primitive behind
  [shader specialization prediction](docs/src/design/shader-specialization.md).

- **Shader specialization prediction** — retained schemes now specialize their
  own compute dispatches. Every dispatch node with `with_param` scalars gets a
  per-site predictor that counts, per slot, the clean submits during which the
  wire word held its value. After 2 such submits a variant with the stable slots
  baked (via the macros above) is compiled on a worker thread; after 10 it is
  bound on the node as a params-only re-record. `set_node_param` on a baked slot
  puts the node back on the caller's pipeline in the same call, so no submit
  ever runs a program whose baked value disagrees with the frame. A slot that
  invalidates a compile or a promotion needs a longer streak before it is baked
  again, so facts that flip every few frames stay dynamic while their neighbours
  specialize; three failed compiles pin a site to its universal pipeline.
  Variants live in a bounded per-scheme LRU and are reused across demotions.
  Output is byte-identical either way; the visible effects are
  `ReplayStats::specialization_warms` / `specialization_promotions` /
  `specialization_demotions` (new fields — exhaustive struct literals must add
  them), `Scheme::node_is_specialized`, and one extra record per promotion or
  demotion. On by default; `GOLDY_SPECIALIZATION=0` turns it off
  (`test_support::SpecializationOverride` pins it for tests). Backends whose
  compute pipeline layouts do not follow the shader signature decline through a
  new internal `GpuBackend::compute_pipeline_layout_follows_signature`: WebGPU
  (wgpu auto layouts drop bindings a baked variant stops reading) and CPU (no
  bake macros) return `false` and never see the predictor run. Design:
  [shader specialization prediction](docs/src/design/shader-specialization.md).

- **Shader provenance** — `ShaderModule` keeps its compile inputs (source,
  search paths, defines, optimization level, layout checks) in a shared
  `ShaderProvenance` with a process-unique id, and every `ComputePipeline`
  carries an `Arc` to its module's provenance, so the runtime can compile a
  variant of the program a dispatch runs after the caller has dropped the
  module. `ShaderModule::variant` is now a thin wrapper over it.

- **Unlocked compute Slang compile** — `ComputePipeline::new` runs Slang
  outside `device.inner.backend.lock()` on Vulkan and DX12, then seeds the
  stage cache before PSO create (still under the lock). Mock/CPU/Metal/WebGPU/CUDA
  keep in-lock compile until they implement `seed_compute_stage`. No
  `PipelineFactory` yet.

- **`MeshPipeline` / `dispatch_mesh`** — mesh (+ optional amplification) graphics
  pipelines on Vulkan (`VK_EXT_mesh_shader`), DX12 (mesh tier 1), and Metal
  (`MTLMeshRenderPipelineDescriptor` / `drawMeshThreadgroups`). Record with
  `SchemeRenderPassBuilder::set_mesh_pipeline` and `dispatch_mesh`. Skip when
  `RuntimeCapabilities::mesh_shaders` is false. WebGPU / CUDA are not wired.

- **`RuntimeCapabilities` RT / mesh bits** — `ray_query`, `ray_tracing_pipelines`,
  `mesh_shaders`, and `amplification_shaders` report adapter hardware (Vulkan
  extensions + features, DXR / mesh tiers, Metal `supportsRaytracing` / GPU
  family). Slang compile plumbing accepts RT and mesh stages (`rgen_main`,
  `mesh_main`, …); reflection maps `RaytracingAccelerationStructure` to
  `ResourceKind::AccelerationStructure`.

- **`RayTracingPipeline` / `Scheme::trace_rays`** — one raygen, miss, and triangle
  closest-hit group with a backend-owned shader-binding table. Vulkan
  `vkCmdTraceRaysKHR` and DX12 `DispatchRays` (DIRECT queue). Bind raygen
  resources like compute (`Accel`, `Scattered`, `DispatchRaysIndex`). Skip when
  `RuntimeCapabilities::ray_tracing_pipelines` is false. Metal exposes
  `ray_query` only (no SBT / `TraceRays`).

- **Graph validation (`GoldyError::Validation`)** — `Scheme::submit` always checks
  dependency cycles, mesh vs vertex command mix-ups, BLAS/TLAS misuse, and
  `BufferFlags::ACCEL_INPUT` on BLAS geometry, with `hint:` text. `GOLDY_VALIDATION=scheme`
  (alias `graph`) also requires Accel builds in the same scheme before RayQuery / TraceRays.
  Examples: `mesh_triangle`, `ray_query`.

- **CPU dispatches in `Scheme`** — `Scheme::cpu_node(label)` records a serial,
  stateless host function as a scheme node. The function's parameter list is
  its virtual main: one `&[T]` / `&mut [T]` (`T: bytemuck::Pod`) per parcel
  bound with `with_parcel` / `with_lease`, followed by `u32` / `i32` / `f32` /
  `bool` scalars from `with_param`. Host visibility is a property of the node:
  every binding is staged through a device→host readback copy before the call
  and a host→device upload copy after it (`Overwrite` skips the download and
  arrives zeroed), so parcels keep their device-resident allocation on every
  backend. A CPU dispatch is a full pipeline drain and never retains; GPU
  partitions around it retain as before. New `goldy::cpu_dispatch` module
  (`CpuArg`, `CpuMain`), `SchemeCpuNodeBuilder`, and
  `NodeKind::CpuDispatch`. Textures are not accepted as CPU parameters yet.

- **`GOLDY_VALIDATION=host_access`** — page-protect CPU-backend parcel storage
  (page-aligned, unshared mapping + guard page). Stray host pointers fault
  outside legal CPU windows (upload, dispatch, withdraw). Included in `all`.
  First slice; native mapped staging can use the same allocator later.
- **`GOLDY_VALIDATION_FATAL=1`** — Vulkan Khronos ERROR messages captured by a
  debug-utils messenger fail Goldy `Result` calls and panic on backend drop.
  Independent of `GOLDY_VALIDATION` (`all` does not imply it). Vulkan lavapipe
  CI jobs set `GOLDY_VALIDATION=all` and `GOLDY_VALIDATION_FATAL=1` (and restore
  `VK_LAYER_PATH`) so a Khronos ERROR fails the suite. Metal and DX12 jobs do
  not set `GOLDY_VALIDATION_FATAL` (it is Vulkan-only).

### Changed

- **Docs: what baking compiles** — the shader-specialization design note now
  states that predicted variants are a full Slang + driver recompile (not a
  constant patch), that Slang's default opt level leaves dead blocks in SPIR-V
  while the driver DCE's them, and when that is worth expecting. Scalar params,
  Slang defines, "no permutation systems", compute pipelines, and
  `GOLDY_SPECIALIZATION` point at the same distinction.

### Fixed

- **Slang diagnostics pointed one or two lines early in virtual-main shaders.**
  Stripping `[goldy_*]` / `[numthreads]` / `[outputtopology]` from the user
  function dropped their newlines, shifting every line after them relative to
  the `#line 1` directive. The removed spans now keep their newlines.

- **`mandelbrot` ignored the run limit** — the example sets
  `ControlFlow::Wait`, so with no input it idled past `GOLDY_EXAMPLE_TIMEOUT` /
  `EXAMPLE_TIMEOUT` forever and hung `run_all_examples.sh`. It now polls when a
  run limit is set.
- WebGPU bind-group cache keys include the exclusive pipeline identity so
  structurally identical layouts from different PSOs are not reused.
- Tight (`src_row_pitch == 0`) `copy_buffer_to_texture_parcel` resubmits are
  not asserted as retention hits on WebGPU; they are standalone partitions.

- Game of Life render shader no longer uses `fwidth` (Slang Metal fragment target
  rejects derivative builtins). Restores screenshot tests and the Python headless example.
- Python Game of Life examples pass `VertexBufferLayout.empty()` for the
  `VertexId` fullscreen pass. The Python `RenderPipelineDesc` default is still
  Vertex2D, which made `draw_fullscreen()` hit Khronos
  `VUID-vkCmdDraw-None-04007` under `GOLDY_VALIDATION_FATAL=1`.

- **Rust compute kernels (issue #78, initial design)** — `#[goldy::compute]` proc-macro
  lowers a restricted GPU dialect to canonical `[goldy_compute]` Slang plus structured
  `KernelDef` / `KernelParam` ABI metadata (`goldy_shader_ir`). Host API:
  `Kernel::prepare` (lazy compile/cache) and typed `record(...).over_1d` / `.groups`.
- **CPU host-callable shaders (issue #292, initial debug path)** — `ShaderTarget::HostCallable`
  compiles the same Slang compute kernels via `getEntryPointHostCallable` and runs them
  on host buffers (`goldy::cpu_shaders`). Opt-in; not a production backend. See
  [CPU host-callable shaders](docs/src/debugging/cpu-host-callable.md).
- **CPU compute backend (`GOLDY_BACKEND=cpu`)** — compute-only device that JITs
  `[goldy_compute]` kernels and executes scheme submits on host parcels. Textures,
  samplers, and vertex/fragment shaders are rejected. Never a platform default.
- Shared `KernelAbi` bridge for virtual-main: `try_kernel_def_from_source`,
  `emit_wrapper_from_kernel_def` so Rust and raw Slang paths share frame-table wrappers.
- `goldy_buf_len` helper for portable buffer `.len()` lowering on SPIR-V/DX12.
- Docs: [Rust Compute Kernels](docs/src/programming-model/rust-kernels.md);
  `GOLDY_DUMP_RUST_KERNELS` dump env var.
- CUDA+DX12 present scratch is a depth-3 ring independent of the DXGI image, with
  separate ready (CUDA-produced) and recycle (DX12-produced) fences so compute N+1
  does not wait present-copy N. Documented as an interop staging tradeoff until
  CUDA/DX12 sync APIs improve.

## [0.2.0] - 2026-07-23

Fondaco Machine rewrite. This is a **breaking** release relative to 0.1.0 — the
imperative command-encoder API is gone. Schemes, parcels, and exchanges are the
public programming model.

### Added

- **Scheme-first API** — retained dependency graphs with ownership-derived ordering
- **Exchanges** — `SurfaceExchange` (present), `MemoryExchange` (withdraw/deposit)
- **Parcels** — stable handles for buffers, textures, and related GPU data
- **Contexts, retained/transient pools, VRAM allocator** — shared device-scoped pools
- **Compute-to-surface** — compute shaders write swapchain drawables directly
- **Growable buffers** — `Buffer::resize_to` with stable handles
- **Virtual entry points** — `[goldy_compute]`, `[goldy_vertex]`, `[goldy_fragment]` with `goldy_exp`
- **Metal backend** (macOS) — native Metal Tier 2+, not MoltenVK
- **DX12 Enhanced Barriers** baseline; Vulkan raised to **1.4+**
- **Language bindings** — Python (PyPI), .NET (NuGet), C++ (FFI)
- **21 Rust examples** — triangle through multi-window and headless workflows
- **`goldy_derive`** — `LayoutCheckable`, `StructuredBufferElement`

### Changed

- Submission settlement uses claim/`consume`/`discard` and `wait_until_settled`
- Imperative CPU readback paths replaced by `MemoryExchange` withdraw/deposit
- Slang compiler remains embedded at build time (override with `GOLDY_SLANG_PATH`)

### Experimental

- CUDA and WebGPU backends (feature-gated prototypes; not production-ready)

### Platforms

- Windows x86_64 (DX12 default, Vulkan optional)
- Linux x86_64 (Vulkan; Wayland surfaces)
- macOS aarch64 (Metal)

### Packaging

- crates.io packages exclude binding trees (`python/`, `ffi/`, `dotnet/`, `cpp/`, …)
- Publish order: `goldy_shader_ir`, then `goldy_derive`, then `goldy`

## [0.1.0] - 2026-01-11

Initial release of Goldy, a modern GPU library for Rust.

### Added

- **Vulkan 1.3+ backend** — dynamic rendering and related modern features
- **DX12 backend** (Windows)
- **Slang shader compilation** — compile Slang to SPIR-V at runtime
- **Shader library system** — reusable modules with `import` support
- **Built-in `goldy_exp` library** — experimental shader utilities
- **Surface rendering** — window/swapchain via `raw-window-handle`
- **Render targets** — off-screen rendering with CPU readback
- **Compute pipelines**
- **Bind groups** — descriptor-set abstraction for uniforms and textures
- **18 examples** — triangle through compute particles and Game of Life

### Platforms

- Windows x86_64 (Vulkan, DX12)
- Linux x86_64 (Vulkan)
- macOS aarch64 (Vulkan via MoltenVK)

### Dependencies

- Slang compiler (auto-downloaded during build, or via Vulkan SDK)
- Vulkan 1.3+ capable GPU (2018+ recommended)
