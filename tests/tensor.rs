//! GPU tests for the dense tensor layer.

#![cfg(all(feature = "gpu", feature = "tensor"))]

#[path = "common/submission.rs"]
mod submission;

use goldy::{
    BufferKind, FpContraction, RequestAdapterOptions, Runtime, RuntimeDescriptor, ScatterMode, Scheme, Tensor,
    TensorDType, TensorKernels, TensorLayout, TensorScalar, TensorShape, TensorView,
};
use std::sync::Mutex;

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn double_u32(buf: &mut [u32], n: u32) {
    let i = goldy::gpu::global_id().x;
    if i < n {
        buf[i] = buf[i] * 2u32;
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn copy_view(src: goldy::gpu::Tensor<f32>, dst: goldy::gpu::TensorWrite<f32>) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn scale_view(src: goldy::gpu::Tensor<f32>, dst: goldy::gpu::TensorWrite<f32>, a: f32) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = a * src[i];
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn copy_eq(
    #[tensor(shape = [n])] src: goldy::gpu::Tensor<f32>,
    #[tensor(shape = [n])] dst: goldy::gpu::TensorWrite<f32>,
) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn copy_exact4(
    #[tensor(shape = [4])] src: goldy::gpu::Tensor<f32>,
    #[tensor(shape = [4])] dst: goldy::gpu::TensorWrite<f32>,
) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn copy_wildcard_cols(
    #[tensor(shape = [_, n])] src: goldy::gpu::Tensor<f32>,
    #[tensor(shape = [_, n])] dst: goldy::gpu::TensorWrite<f32>,
) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn copy_rank3(
    #[tensor(shape = [a, b, c])] src: goldy::gpu::Tensor<f32>,
    #[tensor(shape = [a, b, c])] dst: goldy::gpu::TensorWrite<f32>,
) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = src[i];
    }
}

static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn expect_record_err<T>(r: Result<T, goldy::GoldyError>) -> goldy::GoldyError {
    match r {
        Err(e) => e,
        Ok(_) => panic!("expected tensor shape contract error"),
    }
}

fn runtime() -> Runtime {
    goldy::Instance::new()
        .expect("instance")
        .request_adapter(&RequestAdapterOptions::default())
        .expect("adapter")
        .request_runtime(&RuntimeDescriptor::default())
        .expect("runtime")
}

fn read_f32(scheme: &mut Scheme, buf: &goldy::Buffer) -> Vec<f32> {
    let mut sub = scheme.submit().expect("submit");
    let bytes = (&mut sub >> buf).take::<u8>().expect("host take");
    bytemuck::cast_slice(&bytes).to_vec()
}

/// Submit until fusion has planned (after a clean submit) and every compile settled.
fn settle_fusion(scheme: &mut Scheme) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        drop(scheme.submit().expect("submit"));
        let compiling = scheme
            .fusion_report()
            .regions
            .iter()
            .any(|region| matches!(region.status, goldy::FusionRegionStatus::Compiling));
        let planned = scheme.replay_stats().clean_submits > 0;
        if planned && !scheme.compiles_pending() && !compiling {
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "fusion did not settle: {:?}",
            scheme.fusion_report()
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Whether fusion declined a run because the device could contract the arithmetic of
/// the node labelled `label`.
fn declined_for_contraction(report: &goldy::FusionReport, label: &str) -> bool {
    report.rejected.iter().any(|rejection| {
        matches!(rejection.reason, goldy::FusionRejection::Contraction { stage }
            if rejection.labels.get(stage).is_some_and(|l| *l == label))
    })
}

/// The labels of each promoted region, in recorded order.
fn promoted_regions(report: &goldy::FusionReport) -> Vec<Vec<String>> {
    report
        .regions
        .iter()
        .filter(|region| matches!(region.status, goldy::FusionRegionStatus::Promoted))
        .map(|region| region.labels.iter().map(|l| l.to_string()).collect())
        .collect()
}

#[test]
fn add_and_broadcast_and_replay() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).expect("tensor ctx");
    let a = Tensor::from_f32(&device, TensorShape::vector(2), &[1.0, 2.0]).unwrap();
    let b = Tensor::from_f32(&device, TensorShape::vector(1), &[10.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let out = kernels.recorder(&mut scheme).add("add", a.view(), b.view()).unwrap();
    drop(kernels);
    let got = read_f32(&mut scheme, out.buffer());
    assert_eq!(got, vec![11.0, 12.0]);
    let _ = scheme.submit().unwrap();
    assert!(
        scheme.replay_stats().records <= 2,
        "tensor add should retain, stats={:?}",
        scheme.replay_stats()
    );
}

#[test]
fn unary_neg_exp_and_fill() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[1.0, -4.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let mut rec = kernels.recorder(&mut scheme);
    let n = rec.neg("neg", x.view()).unwrap();
    rec.fill("fill", n.view(), TensorScalar::F32(3.0)).unwrap();
    drop(rec);
    assert_eq!(read_f32(&mut scheme, n.buffer()), vec![3.0, 3.0]);
}

#[test]
fn matmul_gemv_matches_semantic_node() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let w = Tensor::from_f32(&device, TensorShape::matrix(2, 2), &[1.0, 0.0, 0.0, 1.0]).unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let y = kernels
        .recorder(&mut scheme)
        .matmul("gemv", w.view(), x.view())
        .unwrap();
    assert_eq!(read_f32(&mut scheme, y.buffer()), vec![3.0, 4.0]);
}

#[test]
fn matmul_indexed_reads_a_device_slab_index_and_replays() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // slab 0 is identity, slab 1 scales the two rows by 2 and 3.
    let weight = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[2, 2, 2]).unwrap(),
        &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0],
    )
    .unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let ids = Tensor::from_u32(&device, TensorShape::vector(2), &[1, 0]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let _slab = kernels
        .recorder(&mut scheme)
        .matmul_indexed_into("gather", weight.view(), x.view(), ids.view(), 0, out.view())
        .unwrap();
    assert_eq!(read_f32(&mut scheme, out.buffer()), vec![6.0, 12.0]);

    ids.buffer().write(0, bytemuck::cast_slice(&[0u32, 1u32])).unwrap();
    assert_eq!(read_f32(&mut scheme, out.buffer()), vec![3.0, 4.0]);

    ids.buffer().write(0, bytemuck::cast_slice(&[9u32, 0u32])).unwrap();
    assert_eq!(read_f32(&mut scheme, out.buffer()), vec![0.0, 0.0]);
}

#[test]
fn matmul_indexed_batch_runs_a_row_of_ids() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // slabs: identity, scale 2/3, scale 4/5.
    let weight = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[3, 2, 2]).unwrap(),
        &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0],
    )
    .unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let ids = Tensor::from_u32(&device, TensorShape::vector(3), &[2, 0, 9]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(6), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_indexed_batch_into("gather", weight.view(), x.view(), ids.view(), 0, 3, 0, out.view())
        .unwrap();
    // slab 2, slab 0, and an index past the table.
    assert_eq!(
        read_f32(&mut scheme, out.buffer()),
        vec![12.0, 20.0, 3.0, 4.0, 0.0, 0.0]
    );

    let xs = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 1.0, 3.0, 4.0]).unwrap();
    let pair = Tensor::from_u32(&device, TensorShape::vector(2), &[0, 1]).unwrap();
    let down = Tensor::zeros(&device, TensorShape::vector(4), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_indexed_batch_into("strided-x", weight.view(), xs.view(), pair.view(), 0, 2, 2, down.view())
        .unwrap();
    // index 0 with [1, 1] is [1, 1]; index 1 with [3, 4] is [6, 12].
    assert_eq!(read_f32(&mut scheme, down.buffer()), vec![1.0, 1.0, 6.0, 12.0]);
}

#[test]
fn matmul_indexed_batch_matches_single_dispatches_and_honors_views() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let rows = 5u32;
    let k = 80u32;
    let n_slabs = 3u32;
    let mut weight_data = vec![0.0; (n_slabs * rows * k) as usize];
    for s in 0..n_slabs {
        for r in 0..rows {
            weight_data[((s * rows + r) * k) as usize] = (s + 1) as f32;
            weight_data[((s * rows + r) * k + 70) as usize] = 0.5;
        }
    }
    let weight = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[n_slabs, rows, k]).unwrap(),
        &weight_data,
    )
    .unwrap();
    let mut x_data = vec![0.0; k as usize];
    x_data[0] = 2.0;
    x_data[70] = 4.0;
    let x = Tensor::from_f32(&device, TensorShape::vector(k), &x_data).unwrap();
    let indices = Tensor::from_u32(&device, TensorShape::vector(4), &[2, 0, 1, 9]).unwrap();
    let batched = Tensor::zeros(&device, TensorShape::vector(rows * 2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_indexed_batch_into(
            "gather",
            weight.view(),
            x.view(),
            indices.view(),
            1,
            2,
            0,
            batched.view(),
        )
        .unwrap();
    let got = read_f32(&mut scheme, batched.buffer());
    // first = 1 selects slabs 0 then 1. Row value = (slab + 1) * x[0] + 0.5 * x[70].
    let row = |slab: u32| (slab as f32 + 1.0) * 2.0 + 0.5 * 4.0;
    let mut expect = Vec::new();
    for slab in [0u32, 1] {
        expect.extend(std::iter::repeat(row(slab)).take(rows as usize));
    }
    assert_eq!(got, expect);

    let left = Tensor::zeros(&device, TensorShape::vector(rows), TensorDType::F32).unwrap();
    let right = Tensor::zeros(&device, TensorShape::vector(rows), TensorDType::F32).unwrap();
    let mut singles = Scheme::new(&ctx);
    kernels
        .recorder(&mut singles)
        .matmul_indexed_into("gather", weight.view(), x.view(), indices.view(), 1, left.view())
        .unwrap();
    kernels
        .recorder(&mut singles)
        .matmul_indexed_into("gather", weight.view(), x.view(), indices.view(), 2, right.view())
        .unwrap();
    let mut byte = read_f32(&mut singles, left.buffer());
    byte.extend(read_f32(&mut singles, right.buffer()));
    assert_eq!(byte, got);

    indices
        .buffer()
        .write(0, bytemuck::cast_slice(&[2u32, 1, 0, 9]))
        .unwrap();
    assert_eq!(read_f32(&mut scheme, batched.buffer()), {
        let mut next = Vec::new();
        for slab in [1u32, 0] {
            next.extend(std::iter::repeat(row(slab)).take(rows as usize));
        }
        next
    });

    // A narrowed output must be written at the view, not at element 0 of the parent.
    let parent = Tensor::from_f32(&device, TensorShape::vector(8), &[-1.0; 8]).unwrap();
    let window = parent.view().narrow(0, 2, 4).unwrap();
    let small_w = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[2, 2, 2]).unwrap(),
        &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0],
    )
    .unwrap();
    let small_x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let small_i = Tensor::from_u32(&device, TensorShape::vector(2), &[0, 1]).unwrap();
    let mut narrow = Scheme::new(&ctx);
    kernels
        .recorder(&mut narrow)
        .matmul_indexed_batch_into(
            "gather",
            small_w.view(),
            small_x.view(),
            small_i.view(),
            0,
            2,
            0,
            window,
        )
        .unwrap();
    assert_eq!(
        read_f32(&mut narrow, parent.buffer()),
        vec![-1.0, -1.0, 3.0, 4.0, 6.0, 12.0, -1.0, -1.0]
    );

    // x shorter than (batch - 1) * x_stride + k is rejected.
    let short = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let err = kernels.recorder(&mut narrow).matmul_indexed_batch_into(
        "gather",
        small_w.view(),
        short.view(),
        small_i.view(),
        0,
        2,
        1,
        Tensor::zeros(&device, TensorShape::vector(4), TensorDType::F32)
            .unwrap()
            .view(),
    );
    assert!(err.is_err());
}

/// Either half of the rows of a stacked `[slabs, 2 * rows, k]` weight is a weight
/// whose slabs lie `2 * rows * k` apart; each matches a packed copy of that half.
#[test]
fn matmul_indexed_batch_reads_strided_slabs() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let (slabs, rows, k) = (3u32, 3u32, 40u32);
    let stacked: Vec<f32> = (0..slabs * 2 * rows * k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 64.0)
        .collect();
    let weight = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[slabs, 2 * rows, k]).unwrap(),
        &stacked,
    )
    .unwrap();
    let x_data: Vec<f32> = (0..k).map(|i| ((i * 13 % 29) as f32 - 14.0) / 16.0).collect();
    let x = Tensor::from_f32(&device, TensorShape::vector(k), &x_data).unwrap();
    let ids = Tensor::from_u32(&device, TensorShape::vector(3), &[2, 0, 9]).unwrap();
    for half in 0..2u32 {
        let packed_data: Vec<f32> = (0..slabs)
            .flat_map(|s| {
                let start = ((s * 2 + half) * rows * k) as usize;
                stacked[start..start + (rows * k) as usize].to_vec()
            })
            .collect();
        let packed = Tensor::from_f32(
            &device,
            TensorShape::from_dims(&[slabs, rows, k]).unwrap(),
            &packed_data,
        )
        .unwrap();
        let strided_out = Tensor::zeros(&device, TensorShape::vector(3 * rows), TensorDType::F32).unwrap();
        let packed_out = Tensor::zeros(&device, TensorShape::vector(3 * rows), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        let mut rec = kernels.recorder(&mut scheme);
        let view = weight.view().narrow(1, half * rows, rows).unwrap();
        rec.matmul_indexed_batch_into("half", view, x.view(), ids.view(), 0, 3, 0, strided_out.view())
            .unwrap();
        rec.matmul_indexed_batch_into(
            "packed",
            packed.view(),
            x.view(),
            ids.view(),
            0,
            3,
            0,
            packed_out.view(),
        )
        .unwrap();
        let got = read_f32(&mut scheme, strided_out.buffer());
        let want = read_f32(&mut scheme, packed_out.buffer());
        assert!(
            got.iter().map(|v| v.to_bits()).eq(want.iter().map(|v| v.to_bits())),
            "half {half}: {got:?} != {want:?}"
        );
        assert!(got[..(2 * rows) as usize].iter().any(|v| *v != 0.0), "{got:?}");
        assert!(got[(2 * rows) as usize..].iter().all(|v| *v == 0.0), "{got:?}");
    }

    // Rows that are not packed are rejected.
    let columns = weight.view().narrow(2, 0, k / 2).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(3 * 2 * rows), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = kernels.recorder(&mut scheme).matmul_indexed_batch_into(
        "columns",
        columns,
        x.view().narrow(0, 0, k / 2).unwrap(),
        ids.view(),
        0,
        3,
        0,
        out.view(),
    );
    assert!(err.is_err());
}

#[test]
fn strided_narrow_views_alias_parent() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let parent = Tensor::from_f32(&device, TensorShape::matrix(2, 3), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let row1 = parent.view().narrow(0, 1, 1).unwrap().reshape(&[3]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let out = kernels.recorder(&mut scheme).mul_scalar("id", row1, 1.0).unwrap();
    assert_eq!(read_f32(&mut scheme, out.buffer()), vec![4.0, 5.0, 6.0]);
}

#[test]
fn reduce_sum_and_softmax() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let x = Tensor::from_f32(&device, TensorShape::matrix(2, 2), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let mut rec = kernels.recorder(&mut scheme);
    let s = rec.sum("sum", x.view(), 1).unwrap();
    drop(rec);
    assert_eq!(read_f32(&mut scheme, s.buffer()), vec![3.0, 7.0]);
}

#[test]
fn max_and_min_reduce_into_a_kept_or_dropped_axis() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let x = Tensor::from_f32(&device, TensorShape::matrix(2, 3), &[1.0, -5.0, 4.0, -2.0, -7.0, -3.0]).unwrap();
    let kept = Tensor::zeros(&device, TensorShape::matrix(2, 1), TensorDType::F32).unwrap();
    let dropped = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let mut rec = kernels.recorder(&mut scheme);
    rec.max_reduce_into("max", x.view(), 1, kept.view()).unwrap();
    rec.min_reduce_into("min", x.view(), 0, dropped.view()).unwrap();
    let wrong = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let err = expect_record_err(rec.max_reduce_into("max", x.view(), 1, wrong.view()));
    assert!(err.to_string().contains("numel"), "{err}");
    drop(rec);
    assert_eq!(scheme.ir_node_count(), 2, "a rejected reduction records nothing");
    assert_eq!(read_f32(&mut scheme, kept.buffer()), vec![4.0, -2.0]);
    assert_eq!(read_f32(&mut scheme, dropped.buffer()), vec![-2.0, -7.0, -3.0]);
}

#[test]
fn gather_1d() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let src = Tensor::from_f32(&device, TensorShape::vector(4), &[10.0, 20.0, 30.0, 40.0]).unwrap();
    let idx = Tensor::from_i32(&device, TensorShape::vector(3), &[0, 2, 2]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let g = kernels
        .recorder(&mut scheme)
        .gather("gather", src.view(), idx.view(), 0)
        .unwrap();
    assert_eq!(read_f32(&mut scheme, g.buffer()), vec![10.0, 30.0, 30.0]);
}

#[test]
fn scatter_add_unique_and_colliding() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let src = Tensor::from_f32(&device, TensorShape::vector(3), &[10.0, 30.0, 30.0]).unwrap();
    let idx = Tensor::from_i32(&device, TensorShape::vector(3), &[0, 2, 2]).unwrap();
    let dst = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 1.0, 1.0, 1.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .scatter("scatter", src.view(), idx.view(), dst.view(), 0, ScatterMode::Add)
        .unwrap();
    let got = read_f32(&mut scheme, dst.buffer());
    assert_eq!(got[0], 11.0);
    assert_eq!(got[2], 61.0);
}

#[test]
fn overlapping_writes_are_ordered() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let parent = Tensor::from_f32(&device, TensorShape::vector(4), &[0.0, 0.0, 0.0, 0.0]).unwrap();
    let left = parent.view().narrow(0, 0, 3).unwrap();
    let right = parent.view().narrow(0, 1, 3).unwrap();
    let ones = Tensor::from_f32(&device, TensorShape::vector(3), &[1.0, 1.0, 1.0]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let mut rec = kernels.recorder(&mut scheme);
    rec.add_into("left", left, ones.view(), left).unwrap();
    rec.add_into("right", right, ones.view(), right).unwrap();
    drop(rec);
    let got = read_f32(&mut scheme, parent.buffer());
    assert_eq!(got, vec![1.0, 2.0, 2.0, 1.0]);
}

#[test]
fn cast_f32_i32() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[1.9, -2.1]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let y = kernels
        .recorder(&mut scheme)
        .cast("cast", x.view(), TensorDType::I32)
        .unwrap();

    let mut sub = scheme.submit().unwrap();
    let bytes = (&mut sub >> y.buffer()).take::<u8>().expect("host take");
    let got: &[i32] = bytemuck::cast_slice(&bytes);
    assert_eq!(got, &[1, -2]);
}

#[test]
fn kernel_bindable_view_and_over_tensor() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let data = Tensor::from_u32(&device, TensorShape::vector(4), &[1, 2, 3, 4]).unwrap();
    let k = double_u32::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    k.record(&mut scheme, "dbl", &data.view(), data.view().numel_u32())
        .over_tensor(&data.view());
    drop(k);

    let mut sub = scheme.submit().unwrap();
    let bytes = (&mut sub >> data.buffer()).take::<u8>().expect("host take");
    let got: &[u32] = bytemuck::cast_slice(&bytes);
    assert_eq!(got, &[2, 4, 6, 8]);
}

#[test]
fn batched_matmul_rank3() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let a = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[2, 2, 2]).unwrap(),
        &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0],
    )
    .unwrap();
    let b = Tensor::from_f32(
        &device,
        TensorShape::from_dims(&[2, 2, 1]).unwrap(),
        &[3.0, 4.0, 5.0, 6.0],
    )
    .unwrap();
    let mut scheme = Scheme::new(&ctx);
    let y = kernels.recorder(&mut scheme).matmul("bmm", a.view(), b.view()).unwrap();
    assert_eq!(read_f32(&mut scheme, y.buffer()), vec![3.0, 4.0, 10.0, 12.0]);
}

#[test]
fn tensor_kernel_canonical_source_and_abi() {
    let slang = copy_view::CANONICAL_SOURCE;
    assert!(slang.contains("struct GoldyTensorLayout"));
    assert!(slang.contains("BufRO<GoldyTensorLayout> _goldy_tensor_meta"));
    // Offsets and facts come from per-slot macros that default to the metadata parcel.
    assert!(slang.contains("#define _GOLDY_TENSOR_OFF0 _goldy_tensor_meta[0u].off"));
    assert!(slang.contains("_goldy_tensor_meta[1u].numel"));
    assert!(slang.contains("goldy_tensor_offset(_goldy_t0,"));
    assert!(slang.contains("goldy_tensor_offset(_goldy_t1,"));
    assert!(slang.contains("_goldy_t1.numel"));
    assert!(scale_view::CANONICAL_SOURCE.contains("float a"));
}

#[test]
fn tensor_kernel_nonzero_offset_narrow() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let k = copy_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    k.record(&mut scheme, "narrow", src.view().narrow(0, 2, 2).unwrap(), dst.view())
        .unwrap()
        .over_1d(2);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![3.0, 4.0]);
}

#[test]
fn tensor_kernel_permuted_read() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::matrix(2, 2), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::matrix(2, 2), TensorDType::F32).unwrap();
    let k = copy_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    k.record(&mut scheme, "perm", src.view().transpose().unwrap(), dst.view())
        .unwrap()
        .over_1d(4);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn tensor_kernel_broadcast_read() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::vector(1), &[7.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let k = copy_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    k.record(
        &mut scheme,
        "bcast",
        src.view().broadcast_to(TensorShape::vector(3)).unwrap(),
        dst.view(),
    )
    .unwrap()
    .over_1d(3);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![7.0, 7.0, 7.0]);
}

#[test]
fn tensor_kernel_strided_write() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::matrix(2, 2), TensorDType::F32).unwrap();
    let k = copy_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    k.record(&mut scheme, "stride_w", src.view(), dst.view().transpose().unwrap())
        .unwrap()
        .over_1d(4);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn tensor_kernel_rejects_broadcast_write() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::vector(2), &[1.0, 2.0]).unwrap();
    let dst = Tensor::from_f32(&device, TensorShape::vector(1), &[0.0]).unwrap();
    let dest = dst.view().broadcast_to(TensorShape::vector(2)).unwrap();
    assert!(!dest.is_writeable());
    let k = copy_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    assert!(k.record(&mut scheme, "bcast_w", src.view(), dest).is_err());
}

#[test]
fn tensor_kernel_alias_and_retained_replay() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let buf = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let k = scale_view::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let left = buf.view().narrow(0, 0, 2).unwrap();
    let right = buf.view().narrow(0, 2, 2).unwrap();
    k.record(&mut scheme, "alias", right, left, 10.0).unwrap().over_1d(2);
    let got = read_f32(&mut scheme, buf.buffer());
    assert_eq!(got, vec![30.0, 40.0, 3.0, 4.0]);
    let _ = scheme.submit().unwrap();
    assert!(
        scheme.replay_stats().records <= 2,
        "tensor kernel metadata should retain, stats={:?}",
        scheme.replay_stats()
    );
}

#[test]
fn tensor_shape_contract_accepts_matching_and_strided_views() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let parent = Tensor::from_f32(&device, TensorShape::matrix(2, 3), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    let src = parent.view().narrow(0, 1, 1).unwrap().reshape(&[3]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let k = copy_eq::Kernel::prepare(&device).unwrap();
    assert!(k
        .def()
        .params
        .iter()
        .any(|p| p.shape_spec.as_ref().is_some_and(|s| s.rank() == 1)));
    let mut scheme = Scheme::new(&ctx);
    k.record(&mut scheme, "eq", src, dst.view()).unwrap().over_1d(3);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![4.0, 5.0, 6.0]);
    let _ = scheme.submit().unwrap();
    assert!(
        scheme.replay_stats().records <= 2,
        "contracted tensor kernel should retain, stats={:?}",
        scheme.replay_stats()
    );
}

#[test]
fn tensor_shape_contract_lowers_each_rank() {
    assert!(copy_eq::CANONICAL_SOURCE.contains("goldy_tensor_offset1(_goldy_t0,"));
    assert!(copy_wildcard_cols::CANONICAL_SOURCE.contains("goldy_tensor_offset2(_goldy_t0,"));
    assert!(copy_rank3::CANONICAL_SOURCE.contains("goldy_tensor_offset3(_goldy_t0,"));
    assert!(copy_view::CANONICAL_SOURCE.contains("goldy_tensor_offset(_goldy_t0,"));
}

/// Each contracted rank reads non-contiguous views: a strided column and a broadcast at
/// rank 1, a transpose at rank 2, and a permutation at rank 3.
#[test]
fn tensor_shape_contract_reads_strided_views_at_each_rank() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let values: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let parent = Tensor::from_f32(&device, TensorShape::from_dims(&[2, 3, 4]).unwrap(), &values).unwrap();

    let rank1 = copy_eq::Kernel::prepare(&device).unwrap();
    let column = TensorLayout::strided(TensorDType::F32, TensorShape::vector(3), 1, &[4]).unwrap();
    let column = TensorView::new(parent.buffer(), column).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    rank1
        .record(&mut scheme, "column", column, dst.view())
        .unwrap()
        .over_1d(3);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![1.0, 5.0, 9.0]);

    let one = TensorLayout::packed(TensorDType::F32, TensorShape::vector(1), 15).unwrap();
    let bcast = TensorView::new(parent.buffer(), one)
        .unwrap()
        .broadcast_to(TensorShape::vector(3))
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    rank1
        .record(&mut scheme, "bcast", bcast, dst.view())
        .unwrap()
        .over_1d(3);
    assert_eq!(read_f32(&mut scheme, dst.buffer()), vec![15.0, 15.0, 15.0]);

    let rank2 = copy_wildcard_cols::Kernel::prepare(&device).unwrap();
    let plane = parent
        .view()
        .narrow(0, 1, 1)
        .unwrap()
        .reshape(&[3, 4])
        .unwrap()
        .transpose()
        .unwrap();
    let dst = Tensor::zeros(&device, TensorShape::matrix(4, 3), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    rank2
        .record(&mut scheme, "transpose", plane, dst.view())
        .unwrap()
        .over_1d(12);
    let expected: Vec<f32> = (0..4)
        .flat_map(|c| (0..3).map(move |r| (12 + r * 4 + c) as f32))
        .collect();
    assert_eq!(read_f32(&mut scheme, dst.buffer()), expected);

    let rank3 = copy_rank3::Kernel::prepare(&device).unwrap();
    let permuted = parent.view().permute(&[2, 0, 1]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::from_dims(&[4, 2, 3]).unwrap(), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    rank3
        .record(&mut scheme, "permute", permuted, dst.view())
        .unwrap()
        .over_1d(24);
    let expected: Vec<f32> = (0..4)
        .flat_map(|k| (0..2).flat_map(move |i| (0..3).map(move |j| (i * 12 + j * 4 + k) as f32)))
        .collect();
    assert_eq!(read_f32(&mut scheme, dst.buffer()), expected);
}

/// Strided views compute the same on the universal program (layouts from the metadata
/// parcel) and on the promoted variants (offsets as launch words, shape facts baked).
/// Views that differ only in offset share one variant.
#[test]
fn strided_views_survive_layout_promotion() {
    let _gpu = gpu_lock();
    let _spec = goldy::test_support::SpecializationOverride::force_enabled();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let predicts = !matches!(
        device.backend_type(),
        goldy::BackendType::WebGpu | goldy::BackendType::Cpu
    );
    let values: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let parent = Tensor::from_f32(&device, TensorShape::from_dims(&[2, 3, 4]).unwrap(), &values).unwrap();
    let column = |offset| {
        let layout = TensorLayout::strided(TensorDType::F32, TensorShape::vector(3), offset, &[4]).unwrap();
        TensorView::new(parent.buffer(), layout).unwrap()
    };
    let rank1 = copy_eq::Kernel::prepare(&device).unwrap();
    let rank2 = copy_wildcard_cols::Kernel::prepare(&device).unwrap();
    let rank3 = copy_rank3::Kernel::prepare(&device).unwrap();
    let col1 = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let col2 = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let plane = Tensor::zeros(&device, TensorShape::matrix(4, 3), TensorDType::F32).unwrap();
    let cube = Tensor::zeros(&device, TensorShape::from_dims(&[4, 2, 3]).unwrap(), TensorDType::F32).unwrap();

    let mut scheme = Scheme::new(&ctx);
    let nodes = [
        rank1
            .record(&mut scheme, "col1", column(1), col1.view())
            .unwrap()
            .over_1d(3)
            .node(),
        rank1
            .record(&mut scheme, "col2", column(2), col2.view())
            .unwrap()
            .over_1d(3)
            .node(),
        rank2
            .record(
                &mut scheme,
                "transpose",
                parent
                    .view()
                    .narrow(0, 1, 1)
                    .unwrap()
                    .reshape(&[3, 4])
                    .unwrap()
                    .transpose()
                    .unwrap(),
                plane.view(),
            )
            .unwrap()
            .over_1d(12)
            .node(),
        rank3
            .record(
                &mut scheme,
                "permute",
                parent.view().permute(&[2, 0, 1]).unwrap(),
                cube.view(),
            )
            .unwrap()
            .over_1d(24)
            .node(),
    ];

    let transposed: Vec<f32> = (0..4)
        .flat_map(|c| (0..3).map(move |r| (12 + r * 4 + c) as f32))
        .collect();
    let permuted: Vec<f32> = (0..4)
        .flat_map(|k| (0..2).flat_map(move |i| (0..3).map(move |j| (i * 12 + j * 4 + k) as f32)))
        .collect();
    let frame_and_check = |scheme: &mut Scheme, what: &str| {
        let mut sub = scheme.submit().expect(what);
        let mut take = |buf: &goldy::Buffer| -> Vec<f32> {
            let bytes = (&mut sub >> buf).take::<u8>().expect("host take");
            bytemuck::cast_slice(&bytes).to_vec()
        };
        assert_eq!(take(col1.buffer()), vec![1.0, 5.0, 9.0], "{what}: col1");
        assert_eq!(take(col2.buffer()), vec![2.0, 6.0, 10.0], "{what}: col2");
        assert_eq!(take(plane.buffer()), transposed, "{what}: transpose");
        assert_eq!(take(cube.buffer()), permuted, "{what}: permute");
        drop(sub);
        goldy::test_support::wait_for_specialization_compiles(scheme);
    };

    // Shape facts are certain, so the first submit already warms every variant and the
    // second swaps them in.
    frame_and_check(&mut scheme, "universal");
    frame_and_check(&mut scheme, "promoted");
    let stats = scheme.replay_stats();
    if predicts {
        assert_eq!(stats.specialization_warms, 3, "col1 and col2 share one compile");
        assert_eq!(stats.specialization_promotions, 4);
        assert!(nodes.iter().all(|&n| scheme.node_is_specialized(n)));
    } else {
        assert_eq!(stats.specialization_warms, 0);
    }
    frame_and_check(&mut scheme, "steady state");
}

#[test]
fn tensor_shape_contract_rejects_before_graphir() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::vector(2), &[1.0, 2.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::vector(3), TensorDType::F32).unwrap();
    let k = copy_eq::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let before = scheme.ir_node_count();
    let err = expect_record_err(k.record(&mut scheme, "mismatch", src.view(), dst.view()));
    assert!(err.to_string().contains("parameter `dst`"), "{err}");
    assert!(err.to_string().contains("`n`"), "{err}");
    assert_eq!(scheme.ir_node_count(), before);
    let dst_ok = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    k.record(&mut scheme, "ok", src.view(), dst_ok.view())
        .unwrap()
        .over_1d(2);
    assert!(scheme.ir_node_count() > before);
}

#[test]
fn tensor_shape_contract_exact_and_wildcard() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src4 = Tensor::from_f32(&device, TensorShape::vector(4), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let dst4 = Tensor::zeros(&device, TensorShape::vector(4), TensorDType::F32).unwrap();
    let exact = copy_exact4::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    exact
        .record(&mut scheme, "exact", src4.view(), dst4.view())
        .unwrap()
        .over_1d(4);
    assert_eq!(read_f32(&mut scheme, dst4.buffer()), vec![1.0, 2.0, 3.0, 4.0]);

    let src2 = Tensor::from_f32(&device, TensorShape::vector(2), &[1.0, 2.0]).unwrap();
    let dst2 = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = expect_record_err(exact.record(&mut scheme, "exact_bad", src2.view(), dst2.view()));
    assert!(err.to_string().contains("expected 4, got 2"), "{err}");

    let a = Tensor::from_f32(&device, TensorShape::matrix(2, 3), &[1.0; 6]).unwrap();
    let b = Tensor::zeros(&device, TensorShape::matrix(2, 3), TensorDType::F32).unwrap();
    let wild = copy_wildcard_cols::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    wild.record(&mut scheme, "wild", a.view(), b.view()).unwrap().over_1d(6);
    assert_eq!(read_f32(&mut scheme, b.buffer()), vec![1.0; 6]);

    let taller = Tensor::zeros(&device, TensorShape::matrix(5, 3), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    assert!(wild.record(&mut scheme, "wild_rows", a.view(), taller.view()).is_ok());
    assert_eq!(scheme.ir_node_count(), 0);

    let c = Tensor::zeros(&device, TensorShape::matrix(2, 4), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = expect_record_err(wild.record(&mut scheme, "wild_bad", a.view(), c.view()));
    assert!(err.to_string().contains("parameter `dst`"), "{err}");
}

#[test]
fn tensor_shape_contract_wrong_rank() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let src = Tensor::from_f32(&device, TensorShape::matrix(2, 2), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let dst = Tensor::zeros(&device, TensorShape::matrix(2, 2), TensorDType::F32).unwrap();
    let k = copy_eq::Kernel::prepare(&device).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = expect_record_err(k.record(&mut scheme, "rank", src.view(), dst.view()));
    assert!(err.to_string().contains("expected rank 1"), "{err}");
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for v in values {
        let bits = ((*v).to_bits() >> 16) as u16;
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

fn e2m1(nib: u8) -> f32 {
    let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(nib & 7) as usize];
    if nib & 8 == 0 {
        mag
    } else {
        -mag
    }
}

fn f8_e4m3(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0xF;
    let mant = b & 7;
    let val = if exp == 0 {
        mant as f32 * 2f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        (1.0 + mant as f32 / 8.0) * 2f32.powi(exp as i32 - 7)
    };
    if sign == 0 {
        val
    } else {
        -val
    }
}

#[test]
fn bf16_matvec_promotes_inside_the_dot() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // [[1, 0], [0, 2]] @ [3, 4] = [3, 8]
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(2, 2),
        TensorDType::BF16,
        &bf16_bytes(&[1.0, 0.0, 0.0, 2.0]),
    )
    .unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_bf16_into("bf16", weight.view(), x.view(), out.view())
        .unwrap();
    let got = read_f32(&mut scheme, out.buffer());
    assert_eq!(got, vec![3.0, 8.0], "{got:?}");
}

/// The recording binds only what its caller holds: the kernels may go first.
#[test]
fn bf16_matvec_outlives_its_kernels() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(2, 2),
        TensorDType::BF16,
        &bf16_bytes(&[1.0, 0.0, 0.0, 2.0]),
    )
    .unwrap();
    let x = Tensor::from_f32(&device, TensorShape::vector(2), &[3.0, 4.0]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    {
        let kernels = TensorKernels::new(&device).unwrap();
        kernels
            .recorder(&mut scheme)
            .matmul_bf16_into("bf16", weight.view(), x.view(), out.view())
            .unwrap();
    }
    let got = read_f32(&mut scheme, out.buffer());
    assert_eq!(got, vec![3.0, 8.0], "{got:?}");
}

/// What an output holds outside the view a product writes.
const UNTOUCHED: f32 = 0.5;

/// Small integers, so every BF16 product and sum below is exact.
fn grid(rows: usize, cols: usize, salt: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| ((i / cols * 7 + i % cols * 3 + salt) % 9) as f32 - 4.0)
        .collect()
}

/// `a[rows, k] @ b[k, n]`, row-major.
fn host_matmul(a: &[f32], b: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    (0..rows * n)
        .map(|o| (0..k).map(|p| a[o / n * k + p] * b[p * n + o % n]).sum())
        .collect()
}

#[test]
fn bf16_matvec_reads_views_at_any_offset() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // k = 37 runs both accumulators and the tail; odd k starts odd rows in a word's high half.
    let (total, k) = (6usize, 37usize);
    let w = grid(total, k, 0);
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(total as u32, k as u32),
        TensorDType::BF16,
        &bf16_bytes(&w),
    )
    .unwrap();
    let xs = grid(1, k + 5, 1);
    let x_all = Tensor::from_f32(&device, TensorShape::vector((k + 5) as u32), &xs).unwrap();
    for (first, rows, x_at, y_at) in [
        (1usize, 3usize, 2usize, 1usize),
        (2, 4, 5, 0),
        (0, 6, 0, 3),
        (5, 1, 4, 2),
    ] {
        let out = Tensor::from_f32(&device, TensorShape::vector(9), &[UNTOUCHED; 9]).unwrap();
        let mut scheme = Scheme::new(&ctx);
        let view = weight.view().narrow(0, first as u32, rows as u32).unwrap();
        let x = x_all.view().narrow(0, x_at as u32, k as u32).unwrap();
        let y = out.view().narrow(0, y_at as u32, rows as u32).unwrap();
        kernels
            .recorder(&mut scheme)
            .matmul_bf16_into("bf16", view, x, y)
            .unwrap();
        let mut want = vec![UNTOUCHED; 9];
        want[y_at..y_at + rows].copy_from_slice(&host_matmul(
            &w[first * k..(first + rows) * k],
            &xs[x_at..x_at + k],
            rows,
            k,
            1,
        ));
        assert_eq!(
            read_f32(&mut scheme, out.buffer()),
            want,
            "rows {first}..{} x@{x_at} y@{y_at}",
            first + rows
        );
    }
}

#[test]
fn bf16_matmul_reads_views_at_any_offset() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let (total, k, n) = (5usize, 7usize, 3usize);
    let w = grid(total, k, 2);
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(total as u32, k as u32),
        TensorDType::BF16,
        &bf16_bytes(&w),
    )
    .unwrap();
    let bs = grid(k + 2, n, 4);
    let b_all = Tensor::from_f32(&device, TensorShape::matrix((k + 2) as u32, n as u32), &bs).unwrap();
    let (first, rows, b_row, c_row) = (1usize, 3usize, 2usize, 1usize);
    let out = Tensor::from_f32(&device, TensorShape::matrix(5, n as u32), &vec![UNTOUCHED; 5 * n]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let view = weight.view().narrow(0, first as u32, rows as u32).unwrap();
    let b = b_all.view().narrow(0, b_row as u32, k as u32).unwrap();
    let c = out.view().narrow(0, c_row as u32, rows as u32).unwrap();
    kernels
        .recorder(&mut scheme)
        .matmul_bf16_into("bf16_gemm", view, b, c)
        .unwrap();
    let mut want = vec![UNTOUCHED; 5 * n];
    want[c_row * n..(c_row + rows) * n].copy_from_slice(&host_matmul(
        &w[first * k..(first + rows) * k],
        &bs[b_row * n..(b_row + k) * n],
        rows,
        k,
        n,
    ));
    assert_eq!(read_f32(&mut scheme, out.buffer()), want);
}

#[test]
fn bf16_indexed_matvec_reads_views_at_any_offset() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // Four slabs of [3, 5]; the view is slabs 1..4, so it starts at element 15, a high half.
    let (slabs, rows, k) = (4usize, 3usize, 5usize);
    let w = grid(slabs * rows, k, 3);
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::from_dims(&[slabs as u32, rows as u32, k as u32]).unwrap(),
        TensorDType::BF16,
        &bf16_bytes(&w),
    )
    .unwrap();
    let view = weight.view().narrow(0, 1, 3).unwrap();
    let xs = grid(1, k + 3, 5);
    let x_all = Tensor::from_f32(&device, TensorShape::vector((k + 3) as u32), &xs).unwrap();
    let x = x_all.view().narrow(0, 3, k as u32).unwrap();
    // The index view starts at element 1, and slot 1 reads its element 1: ids[2].
    let ids = Tensor::from_u32(&device, TensorShape::vector(4), &[7, 7, 2, 7]).unwrap();
    let ids_view = ids.view().narrow(0, 1, 3).unwrap();
    let out = Tensor::from_f32(&device, TensorShape::vector(6), &[UNTOUCHED; 6]).unwrap();
    let y = out.view().narrow(0, 2, rows as u32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_indexed_into("bf16_gather", view, x, ids_view, 1, y)
        .unwrap();
    // View slab 2 is stored slab 3.
    let slab = &w[3 * rows * k..4 * rows * k];
    let mut want = vec![UNTOUCHED; 6];
    want[2..2 + rows].copy_from_slice(&host_matmul(slab, &xs[3..3 + k], rows, k, 1));
    assert_eq!(read_f32(&mut scheme, out.buffer()), want);

    // An index past the view's three slabs reads zeros.
    ids.buffer().write(0, bytemuck::cast_slice(&[7u32, 7, 3, 7])).unwrap();
    want[2..2 + rows].fill(0.0);
    assert_eq!(read_f32(&mut scheme, out.buffer()), want);
}

#[test]
fn bf16_products_reject_strided_vectors() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(2, 2),
        TensorDType::BF16,
        &bf16_bytes(&[1.0; 4]),
    )
    .unwrap();
    let pairs = Tensor::from_f32(&device, TensorShape::matrix(2, 2), &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let column = TensorLayout::strided(TensorDType::F32, TensorShape::vector(2), 0, &[2]).unwrap();
    let column = TensorView::new(pairs.buffer(), column).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(2), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = expect_record_err(kernels.recorder(&mut scheme).matmul_bf16_into(
        "bf16",
        weight.view(),
        column,
        out.view(),
    ));
    assert!(err.to_string().contains("contiguous"), "{err}");

    let slabs = Tensor::from_bytes(
        &device,
        TensorShape::from_dims(&[1, 2, 2]).unwrap(),
        TensorDType::BF16,
        &bf16_bytes(&[1.0; 4]),
    )
    .unwrap();
    let ids = Tensor::from_u32(&device, TensorShape::vector(1), &[0]).unwrap();
    let err = expect_record_err(kernels.recorder(&mut scheme).matmul_indexed_into(
        "bf16_gather",
        slabs.view(),
        column,
        ids.view(),
        0,
        out.view(),
    ));
    assert!(err.to_string().contains("packed x"), "{err}");
}

#[test]
fn block_scaled_products_reject_offset_views() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let codes = Tensor::from_bytes(&device, TensorShape::matrix(1, 8), TensorDType::U8, &[0x22; 8]).unwrap();
    let scales = Tensor::from_bytes(&device, TensorShape::matrix(1, 1), TensorDType::F8E4M3, &[0x38]).unwrap();
    let xs = Tensor::from_f32(&device, TensorShape::vector(17), &[1.0; 17]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(1), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = expect_record_err(kernels.recorder(&mut scheme).matmul_block_scaled_into(
        "block",
        goldy::BlockScaled {
            codes: codes.view(),
            scales: scales.view(),
            elems: goldy::ops::PackedElem::E2M1,
            scale: goldy::ops::PackedScale::E4M3,
            block: [1, 16],
            global: None,
        },
        xs.view().narrow(0, 1, 16).unwrap(),
        None,
        out.view(),
    ));
    assert!(err.to_string().contains("element 0"), "{err}");
}

const TORCH_E4M3_BITS: [u32; 256] = [
    0x00000000, 0x3b000000, 0x3b800000, 0x3bc00000, 0x3c000000, 0x3c200000, 0x3c400000, 0x3c600000, 0x3c800000,
    0x3c900000, 0x3ca00000, 0x3cb00000, 0x3cc00000, 0x3cd00000, 0x3ce00000, 0x3cf00000, 0x3d000000, 0x3d100000,
    0x3d200000, 0x3d300000, 0x3d400000, 0x3d500000, 0x3d600000, 0x3d700000, 0x3d800000, 0x3d900000, 0x3da00000,
    0x3db00000, 0x3dc00000, 0x3dd00000, 0x3de00000, 0x3df00000, 0x3e000000, 0x3e100000, 0x3e200000, 0x3e300000,
    0x3e400000, 0x3e500000, 0x3e600000, 0x3e700000, 0x3e800000, 0x3e900000, 0x3ea00000, 0x3eb00000, 0x3ec00000,
    0x3ed00000, 0x3ee00000, 0x3ef00000, 0x3f000000, 0x3f100000, 0x3f200000, 0x3f300000, 0x3f400000, 0x3f500000,
    0x3f600000, 0x3f700000, 0x3f800000, 0x3f900000, 0x3fa00000, 0x3fb00000, 0x3fc00000, 0x3fd00000, 0x3fe00000,
    0x3ff00000, 0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000,
    0x40800000, 0x40900000, 0x40a00000, 0x40b00000, 0x40c00000, 0x40d00000, 0x40e00000, 0x40f00000, 0x41000000,
    0x41100000, 0x41200000, 0x41300000, 0x41400000, 0x41500000, 0x41600000, 0x41700000, 0x41800000, 0x41900000,
    0x41a00000, 0x41b00000, 0x41c00000, 0x41d00000, 0x41e00000, 0x41f00000, 0x42000000, 0x42100000, 0x42200000,
    0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000, 0x42800000, 0x42900000, 0x42a00000, 0x42b00000,
    0x42c00000, 0x42d00000, 0x42e00000, 0x42f00000, 0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000,
    0x43500000, 0x43600000, 0x43700000, 0x43800000, 0x43900000, 0x43a00000, 0x43b00000, 0x43c00000, 0x43d00000,
    0x43e00000, 0x7fc00000, 0x80000000, 0xbb000000, 0xbb800000, 0xbbc00000, 0xbc000000, 0xbc200000, 0xbc400000,
    0xbc600000, 0xbc800000, 0xbc900000, 0xbca00000, 0xbcb00000, 0xbcc00000, 0xbcd00000, 0xbce00000, 0xbcf00000,
    0xbd000000, 0xbd100000, 0xbd200000, 0xbd300000, 0xbd400000, 0xbd500000, 0xbd600000, 0xbd700000, 0xbd800000,
    0xbd900000, 0xbda00000, 0xbdb00000, 0xbdc00000, 0xbdd00000, 0xbde00000, 0xbdf00000, 0xbe000000, 0xbe100000,
    0xbe200000, 0xbe300000, 0xbe400000, 0xbe500000, 0xbe600000, 0xbe700000, 0xbe800000, 0xbe900000, 0xbea00000,
    0xbeb00000, 0xbec00000, 0xbed00000, 0xbee00000, 0xbef00000, 0xbf000000, 0xbf100000, 0xbf200000, 0xbf300000,
    0xbf400000, 0xbf500000, 0xbf600000, 0xbf700000, 0xbf800000, 0xbf900000, 0xbfa00000, 0xbfb00000, 0xbfc00000,
    0xbfd00000, 0xbfe00000, 0xbff00000, 0xc0000000, 0xc0100000, 0xc0200000, 0xc0300000, 0xc0400000, 0xc0500000,
    0xc0600000, 0xc0700000, 0xc0800000, 0xc0900000, 0xc0a00000, 0xc0b00000, 0xc0c00000, 0xc0d00000, 0xc0e00000,
    0xc0f00000, 0xc1000000, 0xc1100000, 0xc1200000, 0xc1300000, 0xc1400000, 0xc1500000, 0xc1600000, 0xc1700000,
    0xc1800000, 0xc1900000, 0xc1a00000, 0xc1b00000, 0xc1c00000, 0xc1d00000, 0xc1e00000, 0xc1f00000, 0xc2000000,
    0xc2100000, 0xc2200000, 0xc2300000, 0xc2400000, 0xc2500000, 0xc2600000, 0xc2700000, 0xc2800000, 0xc2900000,
    0xc2a00000, 0xc2b00000, 0xc2c00000, 0xc2d00000, 0xc2e00000, 0xc2f00000, 0xc3000000, 0xc3100000, 0xc3200000,
    0xc3300000, 0xc3400000, 0xc3500000, 0xc3600000, 0xc3700000, 0xc3800000, 0xc3900000, 0xc3a00000, 0xc3b00000,
    0xc3c00000, 0xc3d00000, 0xc3e00000, 0x7fc00000,
];

#[test]
fn e4m3_matches_the_torch_table_and_e2m1_is_complete() {
    for b in 0..256u16 {
        let got = f8_e4m3(b as u8);
        let bits = TORCH_E4M3_BITS[b as usize];
        if b == 127 || b == 255 {
            assert!(got.is_nan(), "{b}");
            continue;
        }
        let expect = f32::from_bits(bits);
        assert_eq!(got.to_bits(), expect.to_bits(), "byte {b}");
    }
    let mags = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for nib in 0..16u8 {
        let expect = if nib < 8 {
            mags[nib as usize]
        } else {
            -mags[(nib & 7) as usize]
        };
        assert_eq!(e2m1(nib).to_bits(), expect.to_bits());
    }
}

#[test]
fn block_scaled_matvec_distinguishes_nibble_order() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // Slab 0, one row, k = 16. First byte is nibbles (1.0, 2.0). Scale is 2.0.
    // A swapped nibble order changes the dot because x[0] != x[1].
    let mut codes = vec![0u8; 2 * 8];
    codes[0] = 2 | (4 << 4);
    for b in 8..16 {
        codes[b] = 0xAA;
    }
    let mut scales = vec![0u8; 2];
    scales[0] = 0x40;
    scales[1] = 0x38;
    let codes_t = Tensor::from_bytes(
        &device,
        TensorShape::from_dims(&[2, 1, 8]).unwrap(),
        TensorDType::U8,
        &codes,
    )
    .unwrap();
    let scales_t = Tensor::from_bytes(
        &device,
        TensorShape::from_dims(&[2, 1, 1]).unwrap(),
        TensorDType::F8E4M3,
        &scales,
    )
    .unwrap();
    let factors = Tensor::from_f32(&device, TensorShape::vector(2), &[1.5, -2.0]).unwrap();
    let mut x_vals = [0.0f32; 16];
    for i in 0..16 {
        x_vals[i] = ((i % 17) as f32 - 8.0) / 8.0;
    }
    let x = Tensor::from_f32(&device, TensorShape::vector(16), &x_vals).unwrap();
    let ids = Tensor::from_u32(&device, TensorShape::vector(1), &[0]).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(1), TensorDType::F32).unwrap();
    let run = |scheme: &mut Scheme, id: u32| {
        ids.buffer().write(0, bytemuck::cast_slice(&[id])).unwrap();
        kernels
            .recorder(scheme)
            .matmul_block_scaled_into(
                "block",
                goldy::BlockScaled {
                    codes: codes_t.view(),
                    scales: scales_t.view(),
                    elems: goldy::ops::PackedElem::E2M1,
                    scale: goldy::ops::PackedScale::E4M3,
                    block: [1, 16],
                    global: Some(factors.view()),
                },
                x.view(),
                Some((ids.view(), 0)),
                out.view(),
            )
            .unwrap();
        read_f32(scheme, out.buffer())[0]
    };
    let mut scheme = Scheme::new(&ctx);
    let got = run(&mut scheme, 0);
    let mut expect = 0.0f32;
    for col in 0..16 {
        let byte = codes[col / 2];
        let nib = if col % 2 == 0 { byte & 0xF } else { byte >> 4 };
        expect += e2m1(nib) * f8_e4m3(scales[0]) * 1.5 * x_vals[col];
    }
    assert!((got - expect).abs() < 1e-5, "slab 0 {got} want {expect}");
    let swapped = e2m1(4) * f8_e4m3(scales[0]) * 1.5 * x_vals[0] + e2m1(2) * f8_e4m3(scales[0]) * 1.5 * x_vals[1];
    assert!((swapped - expect).abs() > 1e-3, "nibble swap must change the reference");

    let mut scheme = Scheme::new(&ctx);
    let got = run(&mut scheme, 1);
    let mut expect = 0.0f32;
    for col in 0..16 {
        expect += e2m1(0xA) * f8_e4m3(scales[1]) * -2.0 * x_vals[col];
    }
    assert!((got - expect).abs() < 1e-4, "slab 1 {got} want {expect}");

    let mut scheme = Scheme::new(&ctx);
    let got = run(&mut scheme, 9);
    assert_eq!(got, 0.0);
}

#[test]
fn cyclic_dot_and_neighboring_algebra_fuse_exactly() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let rows = 2u32;
    let width = 4u32;
    let source_data = [2.0f32, -3.0];
    let weight_data = [0.5, 1.0, 1.5, 2.0, -1.0, -0.5, 0.25, 0.75];
    let position = Tensor::from_u32(&device, TensorShape::vector(1), &[0]).unwrap();

    let record = |automatic: bool| {
        let source = Tensor::from_f32(&device, TensorShape::vector(rows), &source_data).unwrap();
        let weight = Tensor::from_f32(&device, TensorShape::matrix(rows, width), &weight_data).unwrap();
        let state = Tensor::zeros(&device, TensorShape::matrix(rows, width), TensorDType::F32).unwrap();
        let dot = Tensor::zeros(&device, TensorShape::vector(rows), TensorDType::F32).unwrap();
        let skipped = Tensor::zeros(&device, TensorShape::vector(rows), TensorDType::F32).unwrap();
        let out = Tensor::zeros(&device, TensorShape::vector(rows), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(automatic);
        let mut rec = kernels.recorder(&mut scheme);
        rec.cyclic_dot_at(
            "window",
            source.view(),
            weight.view(),
            state.view(),
            position.view(),
            dot.view(),
        )
        .unwrap();
        rec.add_into("skip", dot.view(), source.view(), skipped.view()).unwrap();
        rec.div_scalar_into("scale", skipped.view(), 5.0f32.sqrt(), out.view())
            .unwrap();
        (scheme, source, weight, state, dot, skipped, out)
    };

    let (mut fused, _fused_source, _fused_weight, fused_state, _fused_dot, _fused_skipped, fused_out) = record(true);
    let (mut plain, _plain_source, _plain_weight, plain_state, _plain_dot, _plain_skipped, plain_out) = record(false);
    settle_fusion(&mut fused);
    settle_fusion(&mut plain);

    let report = fused.fusion_report();
    // The store stays apart: the dot reads history rows it only partly writes. A
    // device that may contract the dot's multiply-adds runs it as recorded, and one
    // that may rewrite any arithmetic fuses nothing exactly.
    let level = device.capabilities().fp_contraction;
    let (regions, executed): (&[&[&str]], usize) = match level {
        FpContraction::Never => (&[&["window_dot", "skip", "scale"]], 2),
        FpContraction::Expression | FpContraction::Unmarked => (&[&["skip", "scale"]], 3),
        _ => (&[], 4),
    };
    assert_eq!(promoted_regions(&report), regions, "{report:?}");
    assert_eq!(
        declined_for_contraction(&report, "window_dot"),
        level != FpContraction::Never,
        "{report:?}"
    );
    assert_eq!(fused.executed_node_count(), executed, "{report:?}");
    assert_eq!(plain.executed_node_count(), 4);

    let fused_bits = read_f32(&mut fused, fused_out.buffer())
        .into_iter()
        .map(f32::to_bits)
        .collect::<Vec<_>>();
    let plain_bits = read_f32(&mut plain, plain_out.buffer())
        .into_iter()
        .map(f32::to_bits)
        .collect::<Vec<_>>();
    assert_eq!(fused_bits, plain_bits);
    let got = fused_bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
    let expected = [6.0 / 5.0f32.sqrt(), -5.25 / 5.0f32.sqrt()];
    assert!(
        got.iter()
            .zip(expected)
            .all(|(&actual, expected)| (actual - expected).abs() < 1e-6),
        "{got:?}"
    );
    assert_eq!(
        read_f32(&mut fused, fused_state.buffer()),
        read_f32(&mut plain, plain_state.buffer())
    );
    assert_eq!(
        read_f32(&mut fused, fused_state.buffer()),
        vec![2.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0]
    );
}

/// A cyclic history may carry several row axes and live in any strides: here the
/// window axis is outermost, as in a cache of whole rows. Per-tap weight sums recorded
/// between the store and the dot fuse with the store; the dot reads history rows the
/// store only partly writes, so it starts a second region with the clamps.
///
/// Matching the recorded arithmetic, the fused scheme stores the unfused bits on every
/// device; one that may contract the dot's multiply-adds runs it as recorded. Relaxed
/// arithmetic fuses the dot everywhere and stays within rounding of the reference.
#[test]
fn cyclic_history_with_row_axes_fuses_exactly() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let (groups, per, width) = (2u32, 3u32, 4u32);
    let rows = [groups, per];
    let n = (groups * per) as usize;
    let base: Vec<f32> = (0..width as usize * n).map(|i| (i as f32 * 0.37).sin()).collect();
    let bias: Vec<f32> = (0..(groups * width) as usize).map(|i| 0.25 * i as f32 - 1.0).collect();
    let source_at = |position: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32 + 7 * position) as f32 * 0.61).cos())
            .collect()
    };

    let record = |automatic: bool, arithmetic: goldy::ArithmeticPolicy| {
        let source = Tensor::zeros(&device, TensorShape::from_dims(&rows).unwrap(), TensorDType::F32).unwrap();
        let position = Tensor::from_u32(&device, TensorShape::vector(1), &[0]).unwrap();
        let taps = TensorShape::from_dims(&[width, groups, per]).unwrap();
        let base = Tensor::from_f32(&device, taps, &base).unwrap();
        let bias = Tensor::from_f32(&device, TensorShape::matrix(groups, width), &bias).unwrap();
        let weight = Tensor::zeros(&device, taps, TensorDType::F32).unwrap();
        let state = Tensor::zeros(&device, taps, TensorDType::F32).unwrap();
        let dot = Tensor::zeros(&device, TensorShape::from_dims(&rows).unwrap(), TensorDType::F32).unwrap();
        let floored = Tensor::zeros(&device, TensorShape::from_dims(&rows).unwrap(), TensorDType::F32).unwrap();
        let out = Tensor::zeros(&device, TensorShape::from_dims(&rows).unwrap(), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(automatic);
        scheme.set_arithmetic_policy(arithmetic);
        let mut rec = kernels.recorder(&mut scheme);
        let history = state.view().permute(&[1, 2, 0]).unwrap();
        rec.cyclic_store_at("store", source.view(), history, position.view())
            .unwrap();
        for tap in 0..width {
            let column = weight.view().narrow(0, tap, 1).unwrap().reshape(&rows).unwrap();
            let fixed = base.view().narrow(0, tap, 1).unwrap().reshape(&rows).unwrap();
            let shift = bias.view().narrow(1, tap, 1).unwrap();
            rec.add_into("weight", fixed, shift, column).unwrap();
        }
        let window = weight.view().permute(&[1, 2, 0]).unwrap();
        rec.cyclic_window_dot_at("dot", window, history, position.view(), dot.view())
            .unwrap();
        rec.max_scalar_into("floor", dot.view(), -0.75, floored.view()).unwrap();
        rec.min_scalar_into("ceiling", floored.view(), 0.75, out.view())
            .unwrap();
        (
            scheme,
            source,
            position,
            state,
            out,
            vec![base, bias, weight, dot, floored],
        )
    };

    let mut runs = [
        record(true, goldy::ArithmeticPolicy::MatchRecorded),
        record(false, goldy::ArithmeticPolicy::MatchRecorded),
        record(true, goldy::ArithmeticPolicy::Relaxed),
    ];
    let mut history = vec![0.0f32; width as usize * n];
    for position in 0..2 * width + 1 {
        let input = source_at(position);
        let slot = (position % width) as usize;
        history[slot * n..(slot + 1) * n].copy_from_slice(&input);
        let mut bits = Vec::new();
        for (scheme, source, at, state, out, _) in &mut runs {
            source.buffer().write(0, bytemuck::cast_slice(&input)).unwrap();
            at.buffer().write(0, bytemuck::bytes_of(&position)).unwrap();
            if position == 0 && scheme.automatic_fusion() {
                while scheme.replay_stats().clean_submits == 0 {
                    drop(scheme.submit().expect("submit"));
                }
                settle_fusion(scheme);
            }
            let got = read_f32(scheme, out.buffer());
            assert_eq!(read_f32(scheme, state.buffer()), history, "position {position}");
            bits.push(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            for (i, &got) in got.iter().enumerate() {
                let (g, r) = (i / per as usize, i % per as usize);
                let mut want = 0.0f32;
                for lag in 0..width.min(position + 1) {
                    let tap = (width - 1 - lag) as usize;
                    let w = base[tap * n + i] + bias[g * width as usize + tap];
                    let slot = ((position - lag) % width) as usize;
                    want += w * history[slot * n + g * per as usize + r];
                }
                let want = want.clamp(-0.75, 0.75);
                assert!(
                    (got - want).abs() < 1e-5,
                    "position {position} row {i}: {got} != {want}"
                );
            }
        }
        assert_eq!(bits[0], bits[1], "position {position}");
    }
    let [(exact, ..), (plain, ..), (relaxed, ..)] = &runs;
    let stored = ["store", "weight", "weight", "weight", "weight"];
    let level = device.capabilities().fp_contraction;
    let (regions, executed): (&[&[&str]], usize) = match level {
        FpContraction::Never => (&[&stored, &["dot", "floor", "ceiling"]], 2),
        FpContraction::Expression | FpContraction::Unmarked => (&[&stored, &["floor", "ceiling"]], 3),
        _ => (&[], 4 + width as usize),
    };
    let report = exact.fusion_report();
    assert_eq!(promoted_regions(&report), regions, "{report:?}");
    assert_eq!(
        declined_for_contraction(&report, "dot"),
        level != FpContraction::Never,
        "{report:?}"
    );
    assert_eq!(exact.executed_node_count(), executed, "{report:?}");
    assert_eq!(plain.executed_node_count(), 4 + width as usize);
    let report = relaxed.fusion_report();
    assert_eq!(
        promoted_regions(&report),
        [&stored[..], &["dot", "floor", "ceiling"][..]],
        "{report:?}"
    );
    assert_eq!(relaxed.executed_node_count(), 2, "{report:?}");
}

/// A bounded store writes its rows at a position inside the history and nothing past
/// it. Fused with the add that produces the rows, into a history whose slot axis is
/// outermost, it leaves the unfused bits at every position, past the history included.
#[test]
fn bounded_store_fuses_and_stores_nothing_past_the_history() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let (groups, per, width) = (2u32, 3u32, 4u32);
    let rows = TensorShape::from_dims(&[groups, per]).unwrap();
    let n = (groups * per) as usize;
    let initial: Vec<f32> = (0..width as usize * n).map(|i| (i as f32 * 0.37).sin()).collect();
    let bias: Vec<f32> = (0..n).map(|i| 0.5 * i as f32 - 1.0).collect();
    let source_at = |position: u32| -> Vec<f32> {
        (0..n)
            .map(|i| ((i as u32).wrapping_add(position.wrapping_mul(7)) as f32 * 0.61).cos())
            .collect()
    };

    let record = |automatic: bool| {
        let source = Tensor::zeros(&device, rows, TensorDType::F32).unwrap();
        let bias = Tensor::from_f32(&device, rows, &bias).unwrap();
        let row = Tensor::zeros(&device, rows, TensorDType::F32).unwrap();
        let position = Tensor::from_u32(&device, TensorShape::vector(1), &[0]).unwrap();
        let slots = TensorShape::from_dims(&[width, groups, per]).unwrap();
        let state = Tensor::from_f32(&device, slots, &initial).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(automatic);
        let mut rec = kernels.recorder(&mut scheme);
        rec.add_into("shift", source.view(), bias.view(), row.view()).unwrap();
        let history = state.view().permute(&[1, 2, 0]).unwrap();
        rec.store_at("store", row.view(), history, position.view()).unwrap();
        drop(rec);
        (scheme, source, position, state, [bias, row])
    };

    let mut runs = [record(true), record(false)];
    let mut history = initial.clone();
    for position in [0, 2, width - 1, width, width + 3, i32::MAX as u32, 1] {
        let input = source_at(position);
        if position < width {
            let slot = &mut history[position as usize * n..][..n];
            for ((h, x), b) in slot.iter_mut().zip(&input).zip(&bias) {
                *h = x + b;
            }
        }
        let mut bits = Vec::new();
        for (scheme, source, at, state, _) in &mut runs {
            source.buffer().write(0, bytemuck::cast_slice(&input)).unwrap();
            at.buffer().write(0, bytemuck::bytes_of(&position)).unwrap();
            if position == 0 && scheme.automatic_fusion() {
                settle_fusion(scheme);
            }
            let got = read_f32(scheme, state.buffer());
            assert_eq!(got, history, "position {position}");
            bits.push(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        assert_eq!(bits[0], bits[1], "position {position}");
    }
    let [(fused, ..), (plain, ..)] = &runs;
    let report = fused.fusion_report();
    // A compiler that may rewrite any arithmetic fuses nothing exactly.
    let (regions, executed): (&[&[&str]], usize) = match device.capabilities().fp_contraction {
        FpContraction::Anywhere => (&[], 2),
        _ => (&[&["shift", "store"]], 1),
    };
    assert_eq!(promoted_regions(&report), regions, "{report:?}");
    assert_eq!(fused.executed_node_count(), executed, "{report:?}");
    assert_eq!(plain.executed_node_count(), 2);
}

/// The cyclic entry points check every view before recording, and name the view at fault.
#[test]
fn cyclic_entry_points_validate_before_recording() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let zeros = |dims: &[u32], dtype| Tensor::zeros(&device, TensorShape::from_dims(dims).unwrap(), dtype).unwrap();
    let f32s = |dims: &[u32]| zeros(dims, TensorDType::F32);
    let (rows, width) = (2u32, 4u32);
    let src = f32s(&[rows]);
    let out = f32s(&[rows]);
    let state = f32s(&[rows, width]);
    let weight = f32s(&[rows, width]);
    let position = zeros(&[1], TensorDType::U32);
    let narrow_out = f32s(&[1]);
    let narrow_state = f32s(&[1, width]);
    let flat_state = f32s(&[width]);
    let short = f32s(&[rows + 1]);
    let wide_weight = f32s(&[rows, width + 1]);
    let empty_state = f32s(&[rows, 0]);
    let float_position = f32s(&[1]);
    let two_positions = zeros(&[2], TensorDType::U32);
    let broadcast_out = narrow_out.view().broadcast_to(out.shape()).unwrap();
    let broadcast_state = narrow_state.view().broadcast_to(state.shape()).unwrap();

    let mut scheme = Scheme::new(&ctx);
    let mut rec = kernels.recorder(&mut scheme);
    let rejects = |name: &str, result: Result<(), goldy::GoldyError>| match result {
        Err(goldy::GoldyError::Validation(message)) => {
            assert!(message.contains(name), "{message:?} names {name}")
        }
        other => panic!("expected a validation error naming {name}, got {other:?}"),
    };
    let (s, w, h, p, o) = (src.view(), weight.view(), state.view(), position.view(), out.view());
    rejects("out", rec.cyclic_dot_at("window", s, w, h, p, broadcast_out));
    rejects("state", rec.cyclic_dot_at("window", s, w, broadcast_state, p, o));
    rejects("src", rec.cyclic_dot_at("window", short.view(), w, h, p, o));
    rejects("out", rec.cyclic_dot_at("window", s, w, h, p, short.view()));
    rejects("weight", rec.cyclic_dot_at("window", s, wide_weight.view(), h, p, o));
    rejects("row axis", rec.cyclic_dot_at("window", s, w, flat_state.view(), p, o));
    rejects(
        "zero width",
        rec.cyclic_dot_at("window", s, f32s(&[rows, 0]).view(), empty_state.view(), p, o),
    );
    rejects(
        "position",
        rec.cyclic_dot_at("window", s, w, h, float_position.view(), o),
    );
    rejects(
        "position",
        rec.cyclic_dot_at("window", s, w, h, two_positions.view(), o),
    );

    rejects("state", rec.cyclic_store_at("store", s, broadcast_state, p));
    rejects("src", rec.cyclic_store_at("store", short.view(), h, p));
    rejects(
        "row axis",
        rec.cyclic_store_at("store", narrow_out.view(), flat_state.view(), p),
    );
    rejects("position", rec.cyclic_store_at("store", s, h, two_positions.view()));

    rejects("state", rec.store_at("store", s, broadcast_state, p));
    rejects("src", rec.store_at("store", short.view(), h, p));
    rejects(
        "row axis",
        rec.store_at("store", narrow_out.view(), flat_state.view(), p),
    );
    rejects("zero width", rec.store_at("store", s, empty_state.view(), p));
    rejects("position", rec.store_at("store", s, h, float_position.view()));

    rejects("out", rec.cyclic_window_dot_at("dot", w, h, p, broadcast_out));
    rejects("weight", rec.cyclic_window_dot_at("dot", wide_weight.view(), h, p, o));
    rejects(
        "zero width",
        rec.cyclic_window_dot_at("dot", w, empty_state.view(), p, o),
    );
    drop(rec);
    assert_eq!(scheme.ir_node_count(), 0, "a rejected call records nothing");
}

#[test]
fn temporary_tensor_elides_in_fusion_and_packs_across_groups() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let n = 32u32;
    let init_state: Vec<f32> = (0..n).map(|i| ((i as f32) - 15.5) * 0.05).collect();
    let weight_host: Vec<f32> = (0..(n * n))
        .map(|i| (((i * 17 + 5) % 29) as f32 - 14.0) * 0.01)
        .collect();

    let scale_kernel = scale_view::Kernel::prepare(&device).unwrap();
    let weight = Tensor::from_f32(&device, TensorShape::matrix(n, n), &weight_host).unwrap();

    // CPU reference across 3 sequential layer visits.
    let mut expected = init_state.clone();
    for _ in 0..3 {
        let normed: Vec<f32> = expected.iter().map(|v| v * 0.5).collect();
        for r in 0..n as usize {
            let mut acc = 0.0f32;
            for c in 0..n as usize {
                acc += weight_host[r * (n as usize) + c] * normed[c];
            }
            expected[r] += acc.tanh();
        }
    }

    let record_layers = |scheme: &mut Scheme, state: &Tensor| {
        let mut rec = kernels.recorder(scheme);
        for visit in 0..3 {
            rec.group(format!("layer_{visit}"), |r| {
                let normed = r.temporary(TensorShape::vector(n), TensorDType::F32)?;
                let node = scale_kernel
                    .record(r.scheme(), "scale", state.view(), normed, 0.5)?
                    .over_1d(n);
                r.describe(node.node(), true, |d| {
                    let mid = d.temporary(TensorShape::vector(n), TensorDType::F32)?;
                    d.mul_scalar_into("quarter", state.view(), 0.25, mid)?;
                    d.add_into("double_quarter", mid, mid, normed)
                })?;
                let proj = r.temporary(TensorShape::vector(n), TensorDType::F32)?;
                let act = r.temporary(TensorShape::vector(n), TensorDType::F32)?;
                r.matmul_into("proj", weight.view(), normed, proj)?;
                r.tanh_into("tanh", proj, act)?;
                r.add_into("res", state.view(), act, state.view())
            })
            .unwrap();
        }
    };

    // Unfused run: private `describe` temporaries never materialize, and surviving
    // temporaries pack across the 3 sequential groups onto <=3 transient buffers.
    let state_unfused = Tensor::from_f32(&device, TensorShape::vector(n), &init_state).unwrap();
    let mut unfused = Scheme::new(&ctx);
    unfused.set_automatic_fusion(false);
    record_layers(&mut unfused, &state_unfused);
    let got_unfused = read_f32(&mut unfused, state_unfused.buffer());
    assert!(
        unfused.temporary_storage_count() <= 3,
        "expected sequential layer temporaries to pack onto <=3 transient buffers, got {}",
        unfused.temporary_storage_count()
    );
    for (i, (&g, &e)) in got_unfused.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() < 1e-4, "unfused[{i}]: got {g}, expected {e}");
    }

    // Relaxed fused run: `act` (`silu -> res`) elides into registers and sequential groups
    // pack `normed` + `proj` onto <=2 transient buffers across all 3 layers.
    let state_fused = Tensor::from_f32(&device, TensorShape::vector(n), &init_state).unwrap();
    let reset = Tensor::from_f32(&device, TensorShape::vector(n), &init_state).unwrap();
    let mut fused = Scheme::new(&ctx);
    fused.set_arithmetic_policy(goldy::ArithmeticPolicy::Relaxed);
    fused.set_automatic_fusion(true);
    kernels
        .recorder(&mut fused)
        .copy("reset", reset.view(), state_fused.view())
        .unwrap();
    record_layers(&mut fused, &state_fused);
    settle_fusion(&mut fused);
    let report = fused.fusion_report();
    let total_elided: usize = report.regions.iter().map(|r| r.elided).sum();
    assert!(
        total_elided >= 3,
        "expected intra-region temporary `act` to elide in each layer: {report:?}"
    );
    assert!(
        fused.temporary_storage_count() <= 2,
        "expected fused 3-layer graph to need <=2 transient buffers, got {}",
        fused.temporary_storage_count()
    );
    let got_fused = read_f32(&mut fused, state_fused.buffer());
    for (i, (&g, &e)) in got_fused.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() < 1e-4, "fused[{i}]: got {g}, expected {e}");
    }
}

#[test]
fn temporary_tensor_narrow_slice_works_with_tensor_ops_and_matmul() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();

    let x_host: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let w_right_host: Vec<f32> = (0..(32 * 16))
        .map(|i| (((i * 11 + 3) % 19) as f32 - 9.0) * 0.02)
        .collect();
    let w_out_host: Vec<f32> = (0..(8 * 48))
        .map(|i| (((i * 7 + 1) % 23) as f32 - 11.0) * 0.03)
        .collect();

    let x = Tensor::from_f32(&device, TensorShape::vector(16), &x_host).unwrap();
    let w_right = Tensor::from_f32(&device, TensorShape::matrix(32, 16), &w_right_host).unwrap();
    let w_out = Tensor::from_f32(&device, TensorShape::matrix(8, 48), &w_out_host).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(8), TensorDType::F32).unwrap();

    let mut cat_expected = vec![0.0f32; 48];
    for i in 0..16 {
        cat_expected[i] = x_host[i] + 0.5;
    }
    for r in 0..32 {
        let mut acc = 0.0f32;
        for c in 0..16 {
            acc += w_right_host[r * 16 + c] * x_host[c];
        }
        cat_expected[16 + r] = acc;
    }
    let mut expected = vec![0.0f32; 8];
    for r in 0..8 {
        let mut acc = 0.0f32;
        for c in 0..48 {
            acc += w_out_host[r * 48 + c] * cat_expected[c];
        }
        expected[r] = acc;
    }

    let mut scheme = Scheme::new(&ctx);
    scheme.set_arithmetic_policy(goldy::ArithmeticPolicy::Relaxed);
    scheme.set_automatic_fusion(true);
    {
        let mut rec = kernels.recorder(&mut scheme);
        let cat = rec.temporary(TensorShape::vector(48), TensorDType::F32).unwrap();
        let left = cat.narrow(0, 0, 16).unwrap();
        let right = cat.narrow(0, 16, 32).unwrap();
        rec.add_scalar_into("left", x.view(), 0.5, left).unwrap();
        rec.matmul_into("right", w_right.view(), x.view(), right).unwrap();
        rec.matmul_into("out", w_out.view(), cat, out.view()).unwrap();
    }
    settle_fusion(&mut scheme);
    assert_eq!(scheme.temporary_storage_count(), 1);
    let got = read_f32(&mut scheme, out.buffer());
    for (i, (&g, &e)) in got.iter().zip(&expected).enumerate() {
        assert!((g - e).abs() < 1e-4, "out[{i}]: got {g}, expected {e}");
    }
}
