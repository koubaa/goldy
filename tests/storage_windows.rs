//! Buffers larger than one storage binding: views and products bind through windows.

#![cfg(all(feature = "gpu", feature = "tensor"))]

#[path = "common/submission.rs"]
mod submission;

use goldy::{
    ArithmeticPolicy, RequestAdapterOptions, Runtime, RuntimeDescriptor, Scheme, Tensor, TensorDType, TensorKernels,
    TensorShape,
};
use std::sync::Mutex;

/// Small enough that a few hundred KiB need several windows on every backend.
const RANGE: u64 = 64 << 10;

static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

fn runtime(range: Option<u64>) -> Runtime {
    goldy::Instance::new()
        .expect("instance")
        .request_adapter(&RequestAdapterOptions::default())
        .expect("adapter")
        .request_runtime(&RuntimeDescriptor {
            storage_binding_range: range,
            ..Default::default()
        })
        .expect("runtime")
}

fn read_f32(scheme: &mut Scheme, buf: &goldy::Buffer) -> Vec<f32> {
    let mut sub = scheme.submit().expect("submit");
    let bytes = (&mut sub >> buf).take::<u8>().expect("host take");
    bytemuck::cast_slice(&bytes).to_vec()
}

fn settle_fusion(scheme: &mut Scheme) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
    loop {
        drop(scheme.submit().expect("submit"));
        let compiling = scheme
            .fusion_report()
            .regions
            .iter()
            .any(|region| matches!(region.status, goldy::FusionRegionStatus::Compiling));
        if scheme.replay_stats().clean_submits > 0 && !scheme.compiles_pending() && !compiling {
            return;
        }
        assert!(std::time::Instant::now() < deadline, "fusion did not settle");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

fn values(n: usize, salt: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7 + salt) % 13) as f32 - 6.0).collect()
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// `a[rows, k] @ b[k, n]`, row-major.
fn host_matmul(a: &[f32], b: &[f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    (0..rows * n)
        .map(|o| (0..k).map(|p| a[o / n * k + p] * b[p * n + o % n]).sum())
        .collect()
}

#[goldy::compute(workgroup_size = [64, 1, 1])]
fn scale_view(src: goldy::gpu::Tensor<f32>, dst: goldy::gpu::TensorWrite<f32>, a: f32) {
    let i = goldy::gpu::global_id().x;
    if i < dst.len() {
        dst[i] = a * src[i];
    }
}

#[test]
fn the_range_is_the_smaller_of_the_adapter_and_the_descriptor() {
    let _gpu = gpu_lock();
    let device = runtime(None);
    let adapter = device.adapter().capabilities().storage_binding_range;
    assert_eq!(device.storage_binding_range(), adapter);
    assert_eq!(device.capabilities().storage_binding_range, adapter);
    assert_eq!(runtime(Some(RANGE)).storage_binding_range(), RANGE.min(adapter));
    assert!(goldy::Instance::new()
        .unwrap()
        .request_adapter(&RequestAdapterOptions::default())
        .unwrap()
        .request_runtime(&RuntimeDescriptor {
            storage_binding_range: Some(1024),
            ..Default::default()
        })
        .is_err());
}

#[test]
fn a_kernel_reads_and_writes_views_in_every_window() {
    let _gpu = gpu_lock();
    let device = runtime(Some(RANGE));
    let ctx = submission::submission_context(&device);
    let kernel = scale_view::Kernel::prepare(&device).unwrap();
    // 256 KiB: windows start every 32 KiB.
    let n = 64 << 10;
    let host = values(n, 0);
    let big = Tensor::from_f32(&device, TensorShape::vector(n as u32), &host).unwrap();
    let mut want = host.clone();
    // Each view lies in a different window, the last runs to the end of the buffer, and
    // one straddles a window start.
    for (first, len) in [(5usize, 300usize), (9000, 4000), (40_000, 777), (n - 1000, 1000)] {
        let out = Tensor::zeros(&device, TensorShape::vector(len as u32), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        kernel
            .record(
                &mut scheme,
                "read",
                big.view().narrow(0, first as u32, len as u32).unwrap(),
                out.view(),
                3.0,
            )
            .unwrap()
            .over_1d(len as u32);
        let expect: Vec<f32> = host[first..first + len].iter().map(|v| 3.0 * v).collect();
        assert_eq!(
            read_f32(&mut scheme, out.buffer()),
            expect,
            "read [{first}, {})",
            first + len
        );

        let src = Tensor::from_f32(&device, TensorShape::vector(len as u32), &values(len, first)).unwrap();
        let mut scheme = Scheme::new(&ctx);
        kernel
            .record(
                &mut scheme,
                "write",
                src.view(),
                big.view().narrow(0, first as u32, len as u32).unwrap(),
                -1.0,
            )
            .unwrap()
            .over_1d(len as u32);
        for (w, v) in want[first..first + len].iter_mut().zip(values(len, first)) {
            *w = -v;
        }
        assert_eq!(
            read_f32(&mut scheme, big.buffer()),
            want,
            "write [{first}, {})",
            first + len
        );
    }
}

#[test]
fn a_view_wider_than_one_window_is_refused() {
    let _gpu = gpu_lock();
    let device = runtime(Some(RANGE));
    if device.storage_binding_range() != RANGE {
        return;
    }
    let ctx = submission::submission_context(&device);
    let kernel = scale_view::Kernel::prepare(&device).unwrap();
    let n = 64 << 10;
    let big = Tensor::zeros(&device, TensorShape::vector(n), TensorDType::F32).unwrap();
    let out = Tensor::zeros(&device, TensorShape::vector(n), TensorDType::F32).unwrap();
    let mut scheme = Scheme::new(&ctx);
    let err = kernel
        .record(&mut scheme, "wide", big.view(), out.view(), 1.0)
        .err()
        .expect("a view over four windows binds no descriptor");
    assert!(err.to_string().contains("storage binding"), "{err}");
}

#[test]
fn products_over_many_windows_split_by_rows() {
    let _gpu = gpu_lock();
    let device = runtime(Some(RANGE));
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    // k = 37 starts odd BF16 rows in a word's high half; 900 rows of either dtype span
    // several windows.
    let (rows, k, n) = (900usize, 37usize, 3usize);
    let w = values(rows * k, 1);
    let x = values(k * n, 2);
    let f32_weight = Tensor::from_f32(&device, TensorShape::matrix(rows as u32, k as u32), &w).unwrap();
    let bf16_weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(rows as u32, k as u32),
        TensorDType::BF16,
        &bf16_bytes(&w),
    )
    .unwrap();
    let xv = Tensor::from_f32(&device, TensorShape::vector(k as u32), &x[..k]).unwrap();
    let xm = Tensor::from_f32(&device, TensorShape::matrix(k as u32, n as u32), &x).unwrap();
    let vec_want = host_matmul(&w, &x[..k], rows, k, 1);
    let mat_want = host_matmul(&w, &x, rows, k, n);
    for (name, bf16, matrix) in [
        ("f32 gemv", false, false),
        ("f32 gemm", false, true),
        ("bf16 gemv", true, false),
        ("bf16 gemm", true, true),
    ] {
        let (x, cols, want) = if matrix {
            (xm.view(), n, &mat_want)
        } else {
            (xv.view(), 1, &vec_want)
        };
        let shape = if matrix {
            TensorShape::matrix(rows as u32, n as u32)
        } else {
            TensorShape::vector(rows as u32)
        };
        let out = Tensor::from_f32(&device, shape, &vec![0.5; rows * cols]).unwrap();
        let mut scheme = Scheme::new(&ctx);
        let mut recorder = kernels.recorder(&mut scheme);
        if bf16 {
            recorder
                .matmul_bf16_into(name, bf16_weight.view(), x, out.view())
                .unwrap();
        } else {
            recorder.matmul_into(name, f32_weight.view(), x, out.view()).unwrap();
        }
        assert_eq!(&read_f32(&mut scheme, out.buffer()), want, "{name}");
    }
}

/// Semantic regions of a settled scheme, as the node count of each.
fn regions(scheme: &Scheme) -> Vec<usize> {
    let report = scheme.fusion_report();
    assert!(
        report
            .regions
            .iter()
            .all(|r| r.status == goldy::FusionRegionStatus::Promoted),
        "{report:?}"
    );
    report.regions.iter().map(|r| r.nodes.len()).collect()
}

/// Fused kernels bind a buffer's own descriptors, which cover its first window. A chain
/// there fuses; past it the nodes run as recorded, each through its window.
#[test]
fn chains_fuse_in_the_first_window_only() {
    let _gpu = gpu_lock();
    let device = runtime(Some(RANGE));
    let windowed = device.storage_binding_range() == RANGE;
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let n = 64 << 10;
    let host = values(n, 5);
    let big = Tensor::from_f32(&device, TensorShape::vector(n as u32), &host).unwrap();
    let gain = values(512, 6);
    let gains = Tensor::from_f32(&device, TensorShape::vector(512), &gain).unwrap();
    for (first, fuses) in [(100usize, true), (n - 600, !windowed)] {
        let mid = Tensor::zeros(&device, TensorShape::vector(512), TensorDType::F32).unwrap();
        let out = Tensor::zeros(&device, TensorShape::vector(512), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(true);
        scheme.set_arithmetic_policy(ArithmeticPolicy::Relaxed);
        let slice = big.view().narrow(0, first as u32, 512).unwrap();
        let mut recorder = kernels.recorder(&mut scheme);
        recorder.add_into("add", slice, gains.view(), mid.view()).unwrap();
        recorder.mul_into("mul", mid.view(), slice, out.view()).unwrap();
        settle_fusion(&mut scheme);
        let want: Vec<f32> = (0..512)
            .map(|i| (host[first + i] + gain[i]) * host[first + i])
            .collect();
        assert_eq!(read_f32(&mut scheme, out.buffer()), want, "chain at {first}");
        let expect: Vec<usize> = if fuses { vec![2] } else { Vec::new() };
        assert_eq!(regions(&scheme), expect, "chain at {first}");
    }
}

/// A product and its epilogue over rows in each window. Integer data keeps every sum
/// exact in any order.
#[test]
fn a_product_past_the_first_window_runs_unfused() {
    let _gpu = gpu_lock();
    let device = runtime(Some(RANGE));
    let windowed = device.storage_binding_range() == RANGE;
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let (rows, k, len) = (2000usize, 64usize, 40usize);
    let w = values(rows * k, 3);
    let x = values(k, 4);
    let bias = values(len, 8);
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(rows as u32, k as u32),
        TensorDType::BF16,
        &bf16_bytes(&w),
    )
    .unwrap();
    let xv = Tensor::from_f32(&device, TensorShape::vector(k as u32), &x).unwrap();
    let biases = Tensor::from_f32(&device, TensorShape::vector(len as u32), &bias).unwrap();
    for (first, fuses) in [(10usize, true), (1500, !windowed)] {
        let mid = Tensor::zeros(&device, TensorShape::vector(len as u32), TensorDType::F32).unwrap();
        let out = Tensor::zeros(&device, TensorShape::vector(len as u32), TensorDType::F32).unwrap();
        let mut scheme = Scheme::new(&ctx);
        scheme.set_automatic_fusion(true);
        scheme.set_arithmetic_policy(ArithmeticPolicy::Relaxed);
        let mut recorder = kernels.recorder(&mut scheme);
        recorder
            .matmul_bf16_into(
                "project",
                weight.view().narrow(0, first as u32, len as u32).unwrap(),
                xv.view(),
                mid.view(),
            )
            .unwrap();
        recorder
            .add_into("bias", mid.view(), biases.view(), out.view())
            .unwrap();
        settle_fusion(&mut scheme);
        let want: Vec<f32> = host_matmul(&w[first * k..(first + len) * k], &x, len, k, 1)
            .iter()
            .zip(&bias)
            .map(|(p, b)| p + b)
            .collect();
        assert_eq!(read_f32(&mut scheme, out.buffer()), want, "rows from {first}");
        if device.backend_type() != goldy::types::BackendType::Metal {
            let expect: Vec<usize> = if fuses { vec![2] } else { Vec::new() };
            assert_eq!(regions(&scheme), expect, "rows from {first}");
        }
    }
}

/// A buffer past the adapter's own range, where it has one: every descriptor stays
/// within the range, which the validation layer checks.
#[test]
fn a_buffer_past_the_adapter_range_binds_through_windows() {
    let _gpu = gpu_lock();
    let device = runtime(None);
    let range = device.storage_binding_range();
    if range > 256 << 20 {
        return;
    }
    let ctx = submission::submission_context(&device);
    let kernels = TensorKernels::new(&device).unwrap();
    let k = 1024usize;
    let rows = (range as usize + (8 << 20)) / (2 * k);
    let row = |r: usize| -> Vec<f32> { (0..k).map(|c| ((r * 5 + c * 3) % 11) as f32 - 5.0).collect() };
    let mut bytes = Vec::with_capacity(rows * k * 2);
    for r in 0..rows {
        bytes.extend(bf16_bytes(&row(r)));
    }
    let weight = Tensor::from_bytes(
        &device,
        TensorShape::matrix(rows as u32, k as u32),
        TensorDType::BF16,
        &bytes,
    )
    .unwrap();
    drop(bytes);
    let x = values(k, 7);
    let xv = Tensor::from_f32(&device, TensorShape::vector(k as u32), &x).unwrap();
    let out = Tensor::from_f32(&device, TensorShape::vector(rows as u32), &vec![0.5; rows]).unwrap();
    let mut scheme = Scheme::new(&ctx);
    kernels
        .recorder(&mut scheme)
        .matmul_bf16_into("all", weight.view(), xv.view(), out.view())
        .unwrap();
    let got = read_f32(&mut scheme, out.buffer());
    for r in [0, rows / 2, rows - 1] {
        assert_eq!(got[r], host_matmul(&row(r), &x, 1, k, 1)[0], "row {r} of {rows}");
    }
}
