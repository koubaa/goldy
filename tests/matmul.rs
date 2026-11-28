//! Semantic `scheme.matmul` — native (cuBLAS/MPS) or Goldy stdlib fallback.

#![cfg(feature = "gpu")]

#[path = "common/submission.rs"]
mod submission;

use goldy::{BufferKind, MatMulDesc, MatMulView, RequestAdapterOptions, Runtime, RuntimeDescriptor, Scheme};
use std::sync::Mutex;

static GPU: Mutex<()> = Mutex::new(());

fn gpu_lock() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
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

#[test]
fn gemv_identity() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let x = device
        .acquire_buffer_with_data(&[1.0f32, 2.0], BufferKind::Scattered)
        .unwrap();
    let w = device
        .acquire_buffer_with_data(&[1.0f32, 0.0, 0.0, 1.0], BufferKind::Scattered)
        .unwrap();
    let out = device
        .acquire_buffer_with_data(&[0.0f32, 0.0], BufferKind::Scattered)
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("gemv", MatMulDesc::gemv(2, 2))
        .a(&w, MatMulView::packed())
        .b(&x, MatMulView::packed())
        .out(&out, MatMulView::packed())
        .record();
    let got = read_f32(&mut scheme, &out);
    assert_eq!(got, vec![1.0, 2.0]);
    let _ = scheme.submit().unwrap();
    assert!(
        scheme.replay_stats().records <= 2,
        "matmul should retain after first submit, stats={:?}",
        scheme.replay_stats()
    );
}

#[test]
fn gemm_2x3_times_3x2() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    // A = [[1, 2, 3], [4, 5, 6]]
    let a = device
        .acquire_buffer_with_data(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], BufferKind::Scattered)
        .unwrap();
    // B = [[7, 8], [9, 10], [11, 12]]
    let b = device
        .acquire_buffer_with_data(&[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0], BufferKind::Scattered)
        .unwrap();
    let c = device
        .acquire_buffer_with_data(&[0.0f32; 4], BufferKind::Scattered)
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("gemm", MatMulDesc::gemm(2, 2, 3))
        .a(&a, MatMulView::packed())
        .b(&b, MatMulView::packed())
        .out(&c, MatMulView::packed())
        .record();
    let got = read_f32(&mut scheme, &c);
    // [1*7+2*9+3*11, 1*8+2*10+3*12; 4*7+5*9+6*11, 4*8+5*10+6*12]
    assert_eq!(got, vec![58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn gemv_reads_weighted_offset() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    // blob = [junk, junk, 1, 0, 0, 1]
    let w = device
        .acquire_buffer_with_data(&[9.0f32, 8.0, 1.0, 0.0, 0.0, 1.0], BufferKind::Scattered)
        .unwrap();
    let x = device
        .acquire_buffer_with_data(&[3.0f32, 4.0], BufferKind::Scattered)
        .unwrap();
    let out = device
        .acquire_buffer_with_data(&[0.0f32, 0.0], BufferKind::Scattered)
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("offset", MatMulDesc::gemv(2, 2))
        .a(&w, MatMulView::offset(2))
        .b(&x, MatMulView::packed())
        .out(&out, MatMulView::packed())
        .record();
    assert_eq!(read_f32(&mut scheme, &out), vec![3.0, 4.0]);
}

/// Large enough that Apple GPUs hand it to `MPSMatrixMultiplication`, which runs only
/// on devices MPS supports.
#[test]
fn gemm_above_the_library_threshold_matches_reference() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let (m, n, k) = (143usize, 33usize, 33usize);
    let a = pseudo_random(m * k, 7);
    let b = pseudo_random(k * n, 11);
    let a_buf = device.acquire_buffer_with_data(&a, BufferKind::Scattered).unwrap();
    let b_buf = device.acquire_buffer_with_data(&b, BufferKind::Scattered).unwrap();
    let c_buf = device
        .acquire_buffer_with_data(&vec![0.0f32; m * n], BufferKind::Scattered)
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("gemm", MatMulDesc::gemm(m as u32, n as u32, k as u32))
        .a(&a_buf, MatMulView::packed())
        .b(&b_buf, MatMulView::packed())
        .out(&c_buf, MatMulView::packed())
        .record();
    let got = read_f32(&mut scheme, &c_buf);
    for (i, &g) in got.iter().enumerate() {
        let (r, c) = (i / n, i % n);
        let want: f64 = (0..k).map(|j| f64::from(a[r * k + j]) * f64::from(b[j * n + c])).sum();
        assert!((f64::from(g) - want).abs() <= 1e-4, "c[{r}][{c}] = {g}, want {want}");
    }
}

fn pseudo_random(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

struct GemvCase {
    m: usize,
    k: usize,
    lda: usize,
    a_off: usize,
    x_stride: usize,
    x_off: usize,
    y_stride: usize,
    y_off: usize,
}

fn assert_gemv_matches_reference(case: GemvCase) {
    let GemvCase {
        m,
        k,
        lda,
        a_off,
        x_stride,
        x_off,
        y_stride,
        y_off,
    } = case;
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let a_host = pseudo_random(a_off + m * lda, 1);
    let x_host = pseudo_random(x_off + k * x_stride, 2);
    let sentinel = 7.5f32;
    let y_len = y_off + m * y_stride;
    let a = device.acquire_buffer_with_data(&a_host, BufferKind::Scattered).unwrap();
    let x = device.acquire_buffer_with_data(&x_host, BufferKind::Scattered).unwrap();
    let y = device
        .acquire_buffer_with_data(&vec![sentinel; y_len], BufferKind::Scattered)
        .unwrap();
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("gemv", MatMulDesc::gemv(m as u32, k as u32))
        .a(&a, MatMulView::strided(a_off as u64, lda as u32))
        .b(&x, MatMulView::strided(x_off as u64, x_stride as u32))
        .out(&y, MatMulView::strided(y_off as u64, y_stride as u32))
        .record();
    let got = read_f32(&mut scheme, &y);
    for (i, value) in got.iter().enumerate() {
        let written = i >= y_off && (i - y_off) % y_stride == 0 && (i - y_off) / y_stride < m;
        if !written {
            assert_eq!(*value, sentinel, "gemv wrote outside y at element {i}");
            continue;
        }
        let row = (i - y_off) / y_stride;
        let expected: f64 = (0..k)
            .map(|j| f64::from(a_host[a_off + row * lda + j]) * f64::from(x_host[x_off + j * x_stride]))
            .sum();
        let tolerance = 1e-5 * k as f64;
        assert!(
            (f64::from(*value) - expected).abs() <= tolerance,
            "row {row}: got {value}, expected {expected} (m={m}, k={k})"
        );
    }
}

#[test]
fn gemv_strided_operands_match_reference() {
    assert_gemv_matches_reference(GemvCase {
        m: 37,
        k: 301,
        lda: 305,
        a_off: 3,
        x_stride: 2,
        x_off: 1,
        y_stride: 3,
        y_off: 2,
    });
}

/// `out += Aᵀ x` with `A` stored row-major as `[k, m]`.
#[test]
fn transposed_gemv_adds_onto_out() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    // Rows are the inner index of the product: [[1, 2, 3], [4, 5, 6]].
    let a = device
        .acquire_buffer_with_data(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], BufferKind::Scattered)
        .unwrap();
    let x = device
        .acquire_buffer_with_data(&[10.0f32, 20.0], BufferKind::Scattered)
        .unwrap();
    let out = device
        .acquire_buffer_with_data(&[1.0f32, 2.0, 3.0], BufferKind::Scattered)
        .unwrap();
    let mut desc = MatMulDesc::gemm(3, 1, 2);
    desc.transpose_a = true;
    desc.beta = 1.0;
    let mut scheme = Scheme::new(&ctx);
    scheme
        .matmul("accum", desc)
        .a(&a, MatMulView::packed())
        .b(&x, MatMulView::packed())
        .out(&out, MatMulView::packed())
        .record();
    assert_eq!(read_f32(&mut scheme, &out), vec![91.0, 122.0, 153.0]);
}

/// A gathered product recorded inside `Scheme::group` still owns its parameter buffer
/// after the child scheme is dropped.
#[test]
fn grouped_gathered_gemv_keeps_its_parameter_buffer() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);
    let a = device
        .acquire_buffer_with_data(&[1.0f32, 0.0, 0.0, 1.0], BufferKind::Scattered)
        .unwrap();
    let x = device
        .acquire_buffer_with_data(&[3.0f32, 4.0], BufferKind::Scattered)
        .unwrap();
    let ids = device.acquire_buffer_with_data(&[0u32], BufferKind::Scattered).unwrap();
    let out = device
        .acquire_buffer_with_data(&[0.0f32, 0.0], BufferKind::Scattered)
        .unwrap();
    let mut desc = MatMulDesc::gemv(2, 2);
    desc.index = Some(goldy::ops::MatMulIndex::single(0, 1, 4));
    let mut scheme = Scheme::new(&ctx);
    scheme
        .group("group", |child| {
            child
                .matmul("gather", desc)
                .a(&a, MatMulView::packed())
                .b(&x, MatMulView::packed())
                .out(&out, MatMulView::packed())
                .extra(&ids, MatMulView::packed())
                .record();
            Ok(())
        })
        .unwrap();
    assert_eq!(read_f32(&mut scheme, &out), vec![3.0, 4.0]);
}

#[test]
fn gemv_model_shapes_match_reference() {
    for (m, k) in [(288, 288), (768, 288), (288, 768), (4099, 1031), (1, 5)] {
        assert_gemv_matches_reference(GemvCase {
            m,
            k,
            lda: k,
            a_off: 0,
            x_stride: 1,
            x_off: 0,
            y_stride: 1,
            y_off: 0,
        });
    }
}

#[test]
fn narrow_panel_m_and_n_1_to_4_match_reference() {
    let _gpu = gpu_lock();
    let device = runtime();
    let ctx = submission::submission_context(&device);

    for profile in [goldy::ArithmeticPolicy::Relaxed, goldy::ArithmeticPolicy::MatchRecorded] {
        for panel in 1u32..=4 {
            // Case 1: Row panel C[panel, n] = A[panel, k] @ B[n, k]^T + beta * C (GemvPanel).
            let (m, n, k) = (panel, 99u32, 263u32);
            let a_host: Vec<f32> = (0..(m * k) as usize)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.03125)
                .collect();
            let b_host: Vec<f32> = (0..(n * k) as usize)
                .map(|i| (((i * 17 + 13) % 89) as f32 - 44.0) * 0.03125)
                .collect();
            let init_host: Vec<f32> = (0..(m * n) as usize).map(|i| ((i % 23) as f32 - 11.0) * 0.25).collect();

            for beta in [0.0f32, 1.0f32] {
                let a = device.acquire_buffer_with_data(&a_host, BufferKind::Scattered).unwrap();
                let b = device.acquire_buffer_with_data(&b_host, BufferKind::Scattered).unwrap();
                let out = device
                    .acquire_buffer_with_data(&init_host, BufferKind::Scattered)
                    .unwrap();
                let mut desc = MatMulDesc::gemm(m, n, k);
                desc.transpose_b = true;
                desc.beta = beta;
                let mut scheme = Scheme::new(&ctx);
                scheme.set_arithmetic_policy(profile);
                scheme
                    .matmul("row_panel_tb", desc)
                    .a(&a, MatMulView::packed())
                    .b(&b, MatMulView::packed())
                    .out(&out, MatMulView::packed())
                    .record();
                let got = read_f32(&mut scheme, &out);
                for r in 0..m as usize {
                    for col in 0..n as usize {
                        let mut acc = 0.0f64;
                        for kk in 0..k as usize {
                            acc += f64::from(a_host[r * k as usize + kk]) * f64::from(b_host[col * k as usize + kk]);
                        }
                        if beta != 0.0 {
                            acc += f64::from(beta) * f64::from(init_host[r * n as usize + col]);
                        }
                        let actual = got[r * n as usize + col];
                        assert!(
                            (f64::from(actual) - acc).abs() <= 1e-3,
                            "row_panel_tb profile={profile:?} m={m} beta={beta} ({r},{col}): got {actual}, expected {acc}"
                        );
                    }
                }
            }

            // Case 2: Row panel C[panel, n] = A[panel, k] @ B[k, n] + beta * C (GemmRowPanel).
            let (m2, n2, k2) = (panel, 301u32, 131u32);
            let a2_host: Vec<f32> = (0..(m2 * k2) as usize)
                .map(|i| (((i * 23 + 5) % 97) as f32 - 48.0) * 0.03125)
                .collect();
            let b2_host: Vec<f32> = (0..(k2 * n2) as usize)
                .map(|i| (((i * 31 + 3) % 83) as f32 - 41.0) * 0.03125)
                .collect();
            let init2_host: Vec<f32> = (0..(m2 * n2) as usize)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.25)
                .collect();

            for beta in [0.0f32, 1.0f32] {
                let a2 = device
                    .acquire_buffer_with_data(&a2_host, BufferKind::Scattered)
                    .unwrap();
                let b2 = device
                    .acquire_buffer_with_data(&b2_host, BufferKind::Scattered)
                    .unwrap();
                let out2 = device
                    .acquire_buffer_with_data(&init2_host, BufferKind::Scattered)
                    .unwrap();
                let mut desc = MatMulDesc::gemm(m2, n2, k2);
                desc.beta = beta;
                let mut scheme = Scheme::new(&ctx);
                scheme.set_arithmetic_policy(profile);
                scheme
                    .matmul("row_panel_nt", desc)
                    .a(&a2, MatMulView::packed())
                    .b(&b2, MatMulView::packed())
                    .out(&out2, MatMulView::packed())
                    .record();
                let got = read_f32(&mut scheme, &out2);
                for r in 0..m2 as usize {
                    for col in 0..n2 as usize {
                        let mut acc = 0.0f64;
                        for kk in 0..k2 as usize {
                            acc +=
                                f64::from(a2_host[r * k2 as usize + kk]) * f64::from(b2_host[kk * n2 as usize + col]);
                        }
                        if beta != 0.0 {
                            acc += f64::from(beta) * f64::from(init2_host[r * n2 as usize + col]);
                        }
                        let actual = got[r * n2 as usize + col];
                        assert!(
                            (f64::from(actual) - acc).abs() <= 1e-3,
                            "row_panel_nt profile={profile:?} m={m2} beta={beta} ({r},{col}): got {actual}, expected {acc}"
                        );
                    }
                }
            }

            // Case 3: Column panel C[m, panel] = A[m, k] @ B[k, panel] + beta * C (Gemv / GemvPanel).
            let (m3, n3, k3) = (91u32, panel, 259u32);
            let a3_host: Vec<f32> = (0..(m3 * k3) as usize)
                .map(|i| (((i * 19 + 11) % 103) as f32 - 51.0) * 0.03125)
                .collect();
            let b3_host: Vec<f32> = (0..(k3 * n3) as usize)
                .map(|i| (((i * 37 + 9) % 79) as f32 - 39.0) * 0.03125)
                .collect();
            let init3_host: Vec<f32> = (0..(m3 * n3) as usize)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.25)
                .collect();

            for beta in [0.0f32, 1.0f32] {
                let a3 = device
                    .acquire_buffer_with_data(&a3_host, BufferKind::Scattered)
                    .unwrap();
                let b3 = device
                    .acquire_buffer_with_data(&b3_host, BufferKind::Scattered)
                    .unwrap();
                let out3 = device
                    .acquire_buffer_with_data(&init3_host, BufferKind::Scattered)
                    .unwrap();
                let mut desc = MatMulDesc::gemm(m3, n3, k3);
                desc.beta = beta;
                let mut scheme = Scheme::new(&ctx);
                scheme.set_arithmetic_policy(profile);
                scheme
                    .matmul("col_panel", desc)
                    .a(&a3, MatMulView::packed())
                    .b(&b3, MatMulView::packed())
                    .out(&out3, MatMulView::packed())
                    .record();
                let got = read_f32(&mut scheme, &out3);
                for r in 0..m3 as usize {
                    for col in 0..n3 as usize {
                        let mut acc = 0.0f64;
                        for kk in 0..k3 as usize {
                            acc +=
                                f64::from(a3_host[r * k3 as usize + kk]) * f64::from(b3_host[kk * n3 as usize + col]);
                        }
                        if beta != 0.0 {
                            acc += f64::from(beta) * f64::from(init3_host[r * n3 as usize + col]);
                        }
                        let actual = got[r * n3 as usize + col];
                        assert!(
                            (f64::from(actual) - acc).abs() <= 1e-3,
                            "col_panel profile={profile:?} n={n3} beta={beta} ({r},{col}): got {actual}, expected {acc}"
                        );
                    }
                }
            }
        }
    }
}
