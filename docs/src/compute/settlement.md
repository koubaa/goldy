# Settlement

Goldy makes GPU completion observable as **settlement** of concrete objects — submissions,
parcels, and exchange claims — not as raw timeline numbers.

Internal clearing still uses a monotonic device clock. That clock is crate-private.
Clients wait for *work* or *resources* to settle.

## Submission settlement

Every successful [`Scheme::submit`](https://docs.rs/goldy/latest/goldy/struct.Scheme.html)
returns a [`Submission`](https://docs.rs/goldy/latest/goldy/struct.Submission.html):

```rust
let submission = scheme.submit()?;

if !submission.is_settled() {
    submission.wait_until_settled()?;
}
```

Bounded wait:

```rust
let done = submission.wait_until_settled_timeout(1000)?; // milliseconds
if !done {
    // GPU has not finished yet
}
```

The submission owns the context it was submitted on; callers do not pass a `Context` to wait.

## Parcel and resource settlement

Before reusing or dropping a resource that may still be referenced by in-flight GPU work:

```rust
if !parcel.is_settled() {
    parcel.wait_until_settled()?;
}
```

The same methods exist on [`Buffer`](https://docs.rs/goldy/latest/goldy/struct.Buffer.html)
and [`Texture`](https://docs.rs/goldy/latest/goldy/struct.Texture.html).

Direct host writes on CPU-writable buffers require the buffer to be settled (or never
GPU-referenced). Prefer [`MemoryExchange`](https://docs.rs/goldy/latest/goldy/struct.MemoryExchange.html) deposits for uploads.

## Exchange claims (unchanged)

Surface and memory exchanges still settle occurrences via consume/discard.
Rust surface present sugar is `(&mut submission >> &transaction).take()?`; the
`&mut` borrow is required by operator semantics and leaves other claims
untouched.

```rust
let mut submission = scheme.submit()?;

// Present
(&mut submission >> &transaction).take()?;

// On-demand parcel read — wait + mapped pointer or staged copy.
let view = (&mut submission >> &parcel).take::<u32>()?;

// Scheme-recorded host sink (`MemoryExchange::bind_host_sink`) — copy was
// already recorded in `scheme`; `take` only waits and borrows the sink staging.
let sink_view = (&mut submission >> &sink).take::<f32>()?;
```

A live linear claim is unsettled until `consume` or `discard`. Dropping an unsettled claim
discards it. While a [`HostView`](https://docs.rs/goldy/latest/goldy/struct.HostView.html) (or
selected [`PendingHostSinkRead`](https://docs.rs/goldy/latest/goldy/struct.PendingHostSinkRead.html))
is alive, a later submission that writes the underlying parcel or sink fails validation rather
than racing or blocking; drop the view before the next write.

### Non-blocking deferred readback

Host read claims intentionally expose blocking `take()` rather than a separate `try_take()`
poller. To overlap CPU work with readback (for example one-frame-behind counter feedback),
hold the [`Submission`](https://docs.rs/goldy/latest/goldy/struct.Submission.html) receipt across
frames and check `submission.is_settled()` *before* selecting `>>`:

```rust
if let Some(mut prev) = pending_submission.take() {
    if prev.is_settled() {
        let counters = (&mut prev >> &counter_buf).take::<u32>()?;
        let observed = counters[0];
        drop(counters); // release host claim before submitting the next write
        apply_feedback(observed);
    } else {
        pending_submission = Some(prev);
    }
}
```

Memory deposits follow the same grammar internally (`Transaction` → claim at submit →
consume at the copy dispatch) but the program never authors the claim. `bind_deposit`
records copy topology; `(&deposit << &data)?` (or [`DepositTransaction::write`](https://docs.rs/goldy/latest/goldy/struct.DepositTransaction.html))
prepares the occurrence for this submission; submit claims it; graph execution consumes it.
Exchange staging is retired locally in the context's `DepositExchangePool` (allocating
additional staging backings automatically when earlier submissions are still in flight) and
is not a parcel-ledger entry. Destination RAW/WAR ordering remains enforced.

## Multi-frame pipelining

For production renderers, use [`FrameOrchestrator`](./pipelined-frames.md). It bounds
CPU/GPU depth using submissions — not raw epochs:

```rust
let mut orch = FrameOrchestrator::new(&ctx, 3);

loop {
    let handle = orch.begin_frame()?;
    let submission = scheme.submit()?;
    orch.end_frame_standalone(handle, &submission)?;
}

orch.drain_all()?;
```

## How this differs from fence-based APIs

Traditional GPU APIs expose fence objects or timeline counters to the application.
Goldy keeps those as runtime clearing instruments (finance analogy: sequence numbers in
a clearinghouse). Application code holds **receipts** (`Submission`) and **parcels**
(`Parcel`) and asks when those are settled.

| | Fence / timeline counter | Settlement |
|---|---|---|
| Query | Poll a fence or compare `u64` | `obj.is_settled()` |
| Wait | Wait on fence / `wait_until(tv)` | `obj.wait_until_settled()` |
| Identity | Opaque fence or epoch number | Concrete submission or parcel |
| Portability | Tied to native timeline primitives | Backend may use fences, events, or `onSubmittedWorkDone` |

## Resource lifetime

Dropping a `Buffer` or `Texture` may be deferred internally until GPU work that referenced
it has retired. Prefer settling before dropping when you need deterministic reclaim timing
(for example Metal heap-sensitive resize paths).
