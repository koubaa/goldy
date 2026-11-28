# Pipelined Frames

Goldy's `FrameOrchestrator` manages CPU/GPU frame pacing: an in-flight ring,
a depth cap, and present-path settlement patching. It does **not** own GPU
bytes or run cleanup callbacks — recycle lives in [`TransientPool`](../resources/transient-allocation.md)
and [`Runtime`](../resources/pooling.md).

## The problem it solves

Every pipelined renderer needs the same bookkeeping:

1. A ring of in-flight frame receipts.
2. A pipeline-depth cap — block the CPU when the ring is full to prevent unbounded memory growth.
3. Deferred retirement of slots when their submissions settle.
4. Present-path patching — stamp the most recent slot after [`Claim::consume`](https://docs.rs/goldy/latest/goldy/struct.Claim.html) via `note_presented`.

Without shared infrastructure, every consumer reimplements this independently. `FrameOrchestrator` centralizes the pacing half of it.

## Core API

```rust
use goldy::{FrameOrchestrator, FrameHandle};

// max_depth: how many frames may be in-flight before begin_frame blocks
let mut orch = FrameOrchestrator::new(&ctx, 3);
```

### Standalone (headless / render-to-texture) path

```rust
loop {
    // 1. Open a new frame slot; drains completed older slots.
    //    Blocks if max_depth frames are already in flight.
    let handle = orch.begin_frame()?;

    // 2. Submit retained scheme work (recorded earlier or this frame).
    let submission = scheme.submit()?;

    // 3. Register the slot from the submission.
    orch.end_frame_standalone(handle, &submission)?;
}
```

### Present-on-scheme (swapchain) path

```rust
loop {
    let handle = orch.begin_frame()?;

    let mut submission = scheme.submit()?;
    (&mut submission >> &present).take()?;

    orch.end_frame_for_present(handle, &submission)?;
    orch.note_presented(&submission);
}
```

### Externally ordered path

When scheme submit sidecars / present easement already enforce cross-frame
ordering, close with `end_frame_externally_ordered` so no ring slot is created
and the next `begin_frame` does not wait on a coarse frame timeline.

## Mid-frame submit boundaries

Split a frame into multiple scheme submissions so the GPU can begin earlier phases while the CPU records later ones:

```rust
let handle = orch.begin_frame()?;

// Coarse phase
let _coarse = coarse_scheme.submit()?;

// Fine phase — GPU executes coarse while CPU records/submits this
let fine = fine_scheme.submit()?;

orch.end_frame_standalone(handle, &fine)?;
```

Each `Scheme::submit` creates a real command-buffer boundary on all backends. Because Metal (and Vulkan/DX12) execute command buffers on the same queue in submission order, the fine submission automatically waits for the coarse one — no explicit fence is required.

## CPU/GPU overlap

`FrameOrchestrator` enables two distinct layers of CPU/GPU overlap:

**Frame-level** — `begin_frame` drains completed slots without blocking when under the depth cap, so the CPU can start recording frame N+1 while the GPU executes frame N. The depth cap (`max_depth`) prevents the CPU from running too far ahead.

**Intra-frame** — multiple `scheme.submit()` calls in one frame split the command stream into multiple GPU submissions. The GPU starts executing the first submission before the CPU finishes the last one.

## Inspecting orchestrator state

```rust
orch.pending_frames();   // slots currently in the ring
orch.max_depth();        // cap configured at construction
orch.has_open_frame();   // true between begin_frame and end_frame_*
```

Under allocation pressure, `orch.wait_for_progress()` blocks on the oldest ring
slot (or flushes deferred deletions when the ring is empty).

## Uploads and readbacks in pipelined loops

Goldy's existing [`MemoryExchange`](https://docs.rs/goldy/latest/goldy/struct.MemoryExchange.html)
and [`Submission`](https://docs.rs/goldy/latest/goldy/struct.Submission.html) primitives compose
with `FrameOrchestrator` without client-side staging rings or non-blocking claim types:

### Pipelined uploads (`bind_deposit`)

Bind **one** [`DepositTransaction`](https://docs.rs/goldy/latest/goldy/struct.DepositTransaction.html)
on the retained scheme and tender new bytes before each `submit()`:

```rust
let exchange = MemoryExchange::new(&ctx);
let deposit = exchange.bind_deposit(&mut scheme, DepositTarget::buffer_elements::<StepInput>(&input, 1))?;
let mut orch = FrameOrchestrator::new(&ctx, 3);

for step in steps {
    let frame = orch.begin_frame()?;
    (&deposit << &step)?;
    let submission = scheme.submit()?;
    orch.end_frame_standalone(frame, &submission)?;
}
orch.drain_all()?;
```

`DepositTransaction::write` (`<<`) never stalls: when earlier submissions are still in flight,
the context's `DepositExchangePool` checks out another settled backing (allocating up to
`max_depth` backings total), and the scheme retains a command-list slot per backing handle so
steady-state replay records zero times once warmed.

### Non-blocking lagged readback (`is_settled` before `>>`)

Hold the `Submission` receipt across iterations and only select `>>` once
`submission.is_settled()` returns `true`, dropping the [`HostView`](https://docs.rs/goldy/latest/goldy/struct.HostView.html)
before the next submission writes that parcel:

```rust
if let Some(mut prev) = pending_feedback.take() {
    if prev.is_settled() {
        let view = (&mut prev >> &counters).take::<u32>()?;
        let count = view[0];
        drop(view);
        update_estimates(count);
    } else {
        pending_feedback = Some(prev);
    }
}
```

### Data-dependent sequential readback (`bind_host_sink`)

When step `N + 1`'s deposit depends on step `N`'s GPU output, multi-frame overlap across the
dependency is impossible and a single-slot [`HostSink`](https://docs.rs/goldy/latest/goldy/struct.HostSink.html)
is exact: `bind_host_sink` records the device-to-host copy inside the retained scheme, and
`(&mut submission >> &sink).take::<f32>()?` waits once and borrows the mapped staging directly.
Drop the `HostView` before calling `submit()` for step `N + 1`.

## Design notes

### Present path settlement is always deferred

On the swapchain path the final scanout settlement may arrive only after `Claim::consume`. The orchestrator holds the slot unset until `note_presented` arrives.

### Relationship to resource recycling

`FrameOrchestrator` owns the frame-slot ring only. Transient buffer/texture recycling lives in the per-context [`TransientPool`](../resources/transient-allocation.md) (leases via `acquire_transient_*` / `return_transient_*`). They are independent: the orchestrator does not call into the pool, and clients must not hang byte reclaim on orchestrator callbacks (there are none).
