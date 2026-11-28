//! Portable FP32 GEMM/GEMV fallback (`C = op(A) @ op(B)`, alpha = 1, beta = 0).

#![allow(clippy::too_many_arguments)]

/// Packed flags: bit 0 = transpose A, bit 1 = transpose B, bit 2 = add the product
/// onto the existing `C` (`beta = 1`).
pub const FLAG_TRANSPOSE_A: u32 = 1;
pub const FLAG_TRANSPOSE_B: u32 = 2;
pub const FLAG_ACCUMULATE: u32 = 4;

/// Row-major `C[m, n] = op(A)[m, k] @ op(B)[k, n]` with optional static element offsets.
///
/// Leading dimensions are packed: `lda = k` (or `m` if A is transposed), `ldb = n`
/// (or `k` if B is transposed), `ldc = n`. Custom leading dims are native-only.
#[goldy::compute(workgroup_size = [256, 1, 1])]
fn matmul_f32(
    a: &[f32],
    b: &[f32],
    c: goldy::gpu::Scattered<f32>,
    m: u32,
    n: u32,
    k: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
    flags: u32,
) {
    let idx = goldy::gpu::global_id().x;
    let total = m * n;
    if idx < total {
        let i = idx / n;
        let j = idx - i * n;
        let mut acc = 0.0;
        for p in 0..k {
            let mut av = 0.0;
            if (flags & 1) == 1 {
                av = a[a_off + p * m + i];
            } else {
                av = a[a_off + i * k + p];
            }
            let mut bv = 0.0;
            if (flags & 2) == 2 {
                bv = b[b_off + j * k + p];
            } else {
                bv = b[b_off + p * n + j];
            }
            acc = acc + av * bv;
        }
        if (flags & 4) == 4 {
            acc = acc + c[c_off + i * n + j];
        }
        c[c_off + i * n + j] = acc;
    }
}

/// Rows reduced by one [`gemv_f32`] workgroup: 128 threads, 32 lanes per row.
pub const GEMV_ROWS_PER_GROUP: u32 = 4;

/// The association in which [`gemv_f32`] sums a row: 32 lanes with two strided
/// accumulators each, then a tree over the lanes.
pub(crate) const GEMV_ORDER: goldy_shader_ir::algebra::ReduceOrder = goldy_shader_ir::algebra::ReduceOrder::Lanes {
    lanes: 32,
    accumulators: 2,
};

/// Row-major `y[i] = sum_j A[i, j] * x[j]` with explicit leading dimension and strides.
///
/// Each row is reduced by 32 lanes reading consecutive columns, so loads coalesce and
/// there is no split-K pass. Four rows share a workgroup.
#[goldy::compute(workgroup_size = [128, 1, 1])]
fn gemv_f32(
    a: &[f32],
    x: &[f32],
    y: goldy::gpu::Scattered<f32>,
    m: u32,
    k: u32,
    lda: u32,
    x_stride: u32,
    y_stride: u32,
    a_off: u32,
    x_off: u32,
    y_off: u32,
) {
    let mut partial = goldy::gpu::workgroup_array::<f32, 128>();
    let local = goldy::gpu::local_id().x;
    let lane = local % 32;
    let row = goldy::gpu::workgroup_id().x * 4 + local / 32;
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    if row < m {
        let a_row = a_off + row * lda;
        let mut j = lane;
        while j + 32 < k {
            acc0 = acc0 + a[a_row + j] * x[x_off + j * x_stride];
            acc1 = acc1 + a[a_row + j + 32] * x[x_off + (j + 32) * x_stride];
            j = j + 64;
        }
        if j < k {
            acc0 = acc0 + a[a_row + j] * x[x_off + j * x_stride];
        }
    }
    let total = goldy::gpu::lane_group_sum::<32, 128>(acc0 + acc1, &mut partial);
    if lane == 0 {
        if row < m {
            y[y_off + row * y_stride] = total;
        }
    }
}

/// Gather `batch` slabs and multiply each by its right-hand side.
///
/// Sizes and bases live in `params` so the push block stays eight user words:
/// `m, k, lda, slab_stride, slabs, first, batch, x_stride, a_base, x_base, y_base, index_base, x_elem, y_elem`.
/// A slab index `>= slabs` writes a zero row and does not read `a` (masked gather).
/// `x_stride == 0` reuses one vector. Every thread takes the same barriers as [`gemv_f32`].
#[goldy::compute(workgroup_size = [128, 1, 1])]
fn gemv_f32_indexed(a: &[f32], x: &[f32], y: goldy::gpu::Scattered<f32>, indices: &[u32], params: &[u32]) {
    let m = params[0];
    let k = params[1];
    let lda = params[2];
    let slab_stride = params[3];
    let slabs = params[4];
    let first = params[5];
    let batch_n = params[6];
    let x_stride = params[7];
    let a_base = params[8];
    let x_base = params[9];
    let y_base = params[10];
    let index_base = params[11];
    let x_elem = params[12];
    let y_elem = params[13];
    let mut partial = goldy::gpu::workgroup_array::<f32, 128>();
    let local = goldy::gpu::local_id().x;
    let lane = local % 32;
    let row = goldy::gpu::workgroup_id().x * 4 + local / 32;
    let batch = goldy::gpu::workgroup_id().y;
    let mut in_batch = 1u32;
    if batch >= batch_n {
        in_batch = 0u32;
    }
    let slab = indices[index_base + first + batch];
    let mut ok = 1u32;
    if in_batch == 0u32 || slab >= slabs {
        ok = 0u32;
    }
    let a_off = slab * slab_stride + a_base;
    let mut x_off = x_base;
    if x_stride != 0u32 {
        x_off = x_base + batch * x_stride;
    }
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    if ok != 0u32 && row < m {
        let a_row = a_off + row * lda;
        let mut j = lane;
        while j + 32 < k {
            acc0 = acc0 + a[a_row + j] * x[x_off + j * x_elem];
            acc1 = acc1 + a[a_row + j + 32] * x[x_off + (j + 32) * x_elem];
            j = j + 64;
        }
        if j < k {
            acc0 = acc0 + a[a_row + j] * x[x_off + j * x_elem];
        }
    }
    let total = goldy::gpu::lane_group_sum::<32, 128>(acc0 + acc1, &mut partial);
    if lane == 0 && row < m && in_batch != 0u32 {
        let mut value = total;
        if ok == 0u32 {
            value = 0.0;
        }
        y[y_base + (batch * m + row) * y_elem] = value;
    }
}

/// Row-major BF16 matrix times an f32 vector. Same 32-lane reduction as [`gemv_f32`].
///
/// `a_off` counts BF16 elements, so a matrix may start in either half of a word.
/// `slabs != 0` adds `indices[first] * stride` to it. `x` and `y` are packed from
/// `x_off` and `y_off`.
#[goldy::compute(workgroup_size = [128, 1, 1])]
fn gemv_bf16(
    bits: &[u32],
    x: &[f32],
    y: goldy::gpu::Scattered<f32>,
    indices: &[u32],
    m: u32,
    k: u32,
    a_off: u32,
    stride: u32,
    slabs: u32,
    first: u32,
    x_off: u32,
    y_off: u32,
) {
    let mut partial = goldy::gpu::workgroup_array::<f32, 128>();
    let local = goldy::gpu::local_id().x;
    let lane = local % 32;
    let row = goldy::gpu::workgroup_id().x * 4 + local / 32;
    let mut ok = 1u32;
    let mut base = a_off;
    if slabs != 0u32 {
        let slab_index = indices[first];
        if slab_index >= slabs {
            ok = 0u32;
        }
        base = a_off + slab_index * stride;
    }
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    if ok != 0u32 && row < m {
        let a_row = base + row * k;
        let mut j = lane;
        while j + 32 < k {
            let e0 = a_row + j;
            let w0 = bits[e0 >> 1];
            let mut h0 = w0 & 65535u32;
            if (e0 & 1u32) != 0u32 {
                h0 = w0 >> 16;
            }
            let e1 = a_row + j + 32;
            let w1 = bits[e1 >> 1];
            let mut h1 = w1 & 65535u32;
            if (e1 & 1u32) != 0u32 {
                h1 = w1 >> 16;
            }
            acc0 = acc0 + goldy::gpu::as_f32(h0 << 16) * x[x_off + j];
            acc1 = acc1 + goldy::gpu::as_f32(h1 << 16) * x[x_off + j + 32];
            j = j + 64;
        }
        if j < k {
            let e0 = a_row + j;
            let w0 = bits[e0 >> 1];
            let mut h0 = w0 & 65535u32;
            if (e0 & 1u32) != 0u32 {
                h0 = w0 >> 16;
            }
            acc0 = acc0 + goldy::gpu::as_f32(h0 << 16) * x[x_off + j];
        }
    }
    let total = goldy::gpu::lane_group_sum::<32, 128>(acc0 + acc1, &mut partial);
    if lane == 0 && row < m {
        let mut value = total;
        if ok == 0u32 {
            value = 0.0;
        }
        y[y_off + row] = value;
    }
}

/// One thread per output. BF16 `A` is promoted inside the product. `a_off` counts
/// BF16 elements; `B` and `C` are packed from `b_off` and `c_off`.
#[goldy::compute(workgroup_size = [256, 1, 1])]
fn gemm_bf16(
    bits: &[u32],
    b: &[f32],
    c: goldy::gpu::Scattered<f32>,
    m: u32,
    n: u32,
    k: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
) {
    let idx = goldy::gpu::global_id().x;
    let total = m * n;
    if idx >= total {
        return;
    }
    let i = idx / n;
    let j = idx - i * n;
    let mut acc = 0.0;
    let mut p = 0u32;
    while p < k {
        let elem = a_off + i * k + p;
        let word = bits[elem >> 1];
        let mut half = word & 65535u32;
        if (elem & 1u32) != 0u32 {
            half = word >> 16;
        }
        acc = acc + goldy::gpu::as_f32(half << 16) * b[b_off + p * n + j];
        p = p + 1;
    }
    c[c_off + i * n + j] = acc;
}

/// Block-scaled GEMV. `elem_kind` 0 is E2M1 (even column in the low nibble),
/// 1 is one E4M3 byte per column. `scale_kind` 0 is E4M3, 1 is E8M0.
/// `slabs == 0` reads slab 0 at the start of `codes`.
#[goldy::compute(workgroup_size = [128, 1, 1])]
fn gemv_block(
    codes: &[u32],
    x: &[f32],
    y: goldy::gpu::Scattered<f32>,
    scales: &[u32],
    global: &[f32],
    indices: &[u32],
    m: u32,
    k: u32,
    kind: u32,
    block_cols: u32,
    slabs: u32,
    first: u32,
    rows: u32,
    global_per_slab: u32,
) {
    let mut partial = goldy::gpu::workgroup_array::<f32, 128>();
    let mut e2m1 = goldy::gpu::workgroup_array::<f32, 16>();
    let mut scale_s = goldy::gpu::workgroup_array::<f32, 8>();
    let local = goldy::gpu::local_id().x;
    let lane = local % 32;
    let row_in_group = local / 32;
    let row = goldy::gpu::workgroup_id().x * 4 + row_in_group;
    if local < 16u32 {
        let mut mag = 0.0;
        if local == 1u32 || local == 9u32 {
            mag = 0.5;
        } else if local == 2u32 || local == 10u32 {
            mag = 1.0;
        } else if local == 3u32 || local == 11u32 {
            mag = 1.5;
        } else if local == 4u32 || local == 12u32 {
            mag = 2.0;
        } else if local == 5u32 || local == 13u32 {
            mag = 3.0;
        } else if local == 6u32 || local == 14u32 {
            mag = 4.0;
        } else if local == 7u32 || local == 15u32 {
            mag = 6.0;
        }
        if local >= 8u32 {
            mag = -mag;
        }
        e2m1[local] = mag;
    }
    goldy::gpu::workgroup_barrier();
    let mut ok = 1u32;
    let mut slab = 0u32;
    if slabs != 0u32 {
        let slab_index = indices[first];
        if slab_index >= slabs {
            ok = 0u32;
        } else {
            slab = slab_index;
        }
    }
    let mut factor = global[0];
    if global_per_slab != 0u32 && ok != 0u32 {
        factor = global[slab];
    }
    let mut acc = 0.0;
    let mut base = 0u32;
    while base < k {
        if lane == 0u32 || lane == 16u32 {
            let mut col = base;
            if lane == 16u32 {
                col = base + 16u32;
            }
            let mut decoded = 0.0;
            if ok != 0u32 && row < m && col < k {
                let scale_cols = k / block_cols;
                let mut srow = row;
                let mut scale_rows = rows;
                if block_cols == 32u32 {
                    srow = row / 32u32;
                    scale_rows = rows / 32u32;
                }
                let scol = col / block_cols;
                let scale_index = (slab * scale_rows + srow) * scale_cols + scol;
                let sword = scales[scale_index >> 2];
                let sshift = (scale_index & 3u32) * 8u32;
                let sb = (sword >> sshift) & 255u32;
                let scale_kind = kind >> 1;
                if scale_kind == 1u32 {
                    decoded = goldy::gpu::as_f32(sb << 23);
                } else {
                    let sign = sb >> 7;
                    let exp = (sb >> 3) & 15u32;
                    let mant = sb & 7u32;
                    let mut bits = 0u32;
                    if exp == 0u32 {
                        if mant == 1u32 {
                            bits = 989855744u32;
                        } else if mant == 2u32 {
                            bits = 998244352u32;
                        } else if mant == 3u32 {
                            bits = 1002438656u32;
                        } else if mant == 4u32 {
                            bits = 1006632960u32;
                        } else if mant == 5u32 {
                            bits = 1008730112u32;
                        } else if mant == 6u32 {
                            bits = 1010827264u32;
                        } else if mant == 7u32 {
                            bits = 1012924416u32;
                        }
                    } else if exp == 15u32 && mant == 7u32 {
                        bits = 2143289344u32;
                    } else {
                        bits = ((exp + 120u32) << 23) | (mant << 20);
                    }
                    decoded = goldy::gpu::as_f32(bits);
                    if sign != 0u32 {
                        decoded = -decoded;
                    }
                }
            }
            if lane == 0u32 {
                scale_s[row_in_group * 2] = decoded;
            }
            if lane == 16u32 {
                scale_s[row_in_group * 2 + 1] = decoded;
            }
        }
        goldy::gpu::workgroup_barrier();
        let col = base + lane;
        if ok != 0u32 && row < m && col < k {
            let mut which = 0u32;
            if lane >= 16u32 {
                which = 1u32;
            }
            let scale = scale_s[row_in_group * 2 + which] * factor;
            let mut value = 0.0;
            if (kind & 1u32) == 0u32 {
                let byte_index = (slab * rows + row) * (k >> 1) + (col >> 1);
                let word = codes[byte_index >> 2];
                let shift = (byte_index & 3u32) * 8u32;
                let byte = (word >> shift) & 255u32;
                let mut nib = byte & 15u32;
                if (col & 1u32) != 0u32 {
                    nib = byte >> 4;
                }
                value = e2m1[nib];
            } else {
                let byte_index = (slab * rows + row) * k + col;
                let word = codes[byte_index >> 2];
                let shift = (byte_index & 3u32) * 8u32;
                let sb = (word >> shift) & 255u32;
                let sign = sb >> 7;
                let exp = (sb >> 3) & 15u32;
                let mant = sb & 7u32;
                let mut bits = 0u32;
                if exp == 0u32 {
                    if mant == 1u32 {
                        bits = 989855744u32;
                    } else if mant == 2u32 {
                        bits = 998244352u32;
                    } else if mant == 3u32 {
                        bits = 1002438656u32;
                    } else if mant == 4u32 {
                        bits = 1006632960u32;
                    } else if mant == 5u32 {
                        bits = 1008730112u32;
                    } else if mant == 6u32 {
                        bits = 1010827264u32;
                    } else if mant == 7u32 {
                        bits = 1012924416u32;
                    }
                } else if exp == 15u32 && mant == 7u32 {
                    bits = 2143289344u32;
                } else {
                    bits = ((exp + 120u32) << 23) | (mant << 20);
                }
                value = goldy::gpu::as_f32(bits);
                if sign != 0u32 {
                    value = -value;
                }
            }
            acc = acc + value * scale * x[col];
        }
        goldy::gpu::workgroup_barrier();
        base = base + 32u32;
    }
    let total = goldy::gpu::lane_group_sum::<32, 128>(acc, &mut partial);
    if lane == 0u32 && row < m {
        let mut value = total;
        if ok == 0u32 {
            value = 0.0;
        }
        y[row] = value;
    }
}

/// Maximum `rows` (`27` bits) packed alongside the 5-bit mode header in [`gemv_panel_f32`].
pub const PANEL_MAX_PACKED_EXTENT: u32 = 0x07FF_FFFF;

/// Cooperative 32-lane narrow-panel product for `1..=4` right-hand vectors (or `1..=4`
/// left-hand rows when `B` is stored `[n, k]` transposed).
///
/// Four rows share a 128-thread workgroup; each 32-lane slice reads consecutive inner-axis
/// elements from the unit-stride matrix operand once and accumulates all `1..=4` vectors in
/// registers before reducing each vector with [`goldy::gpu::lane_group_sum`].
///
/// `rows_and_mode` packs `rows` in bits `0..27` and `mode` in bits `27..32`:
/// - bits `0..2`: `vecs - 1` (`0..=3` for `1..=4`)
/// - bit `2` (`4`): `swap_ab` (`0`: matrix is `a`, vectors are `b`, output is `[rows, vecs]`;
///   `1`: matrix is `b`, vectors are `a`, output is `[vecs, rows]`)
/// - bit `3` (`8`): `vec_transposed` (`0`: `vec[p * vec_ld + v]`; `1`: `vec[v * vec_ld + p]`)
/// - bit `4` (`16`): `accumulate` (`beta = 1`)
#[goldy::compute(workgroup_size = [128, 1, 1])]
fn gemv_panel_f32(
    a: &[f32],
    b: &[f32],
    c: goldy::gpu::Scattered<f32>,
    rows_and_mode: u32,
    k: u32,
    mat_ld: u32,
    vec_ld: u32,
    out_ld: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
) {
    let mut partial = goldy::gpu::workgroup_array::<f32, 128>();
    let rows = rows_and_mode & 134217727u32;
    let mode = rows_and_mode >> 27u32;
    let vecs = (mode & 3u32) + 1u32;
    let swap_ab = (mode & 4u32) != 0u32;
    let vec_transposed = (mode & 8u32) != 0u32;
    let accumulate = (mode & 16u32) != 0u32;

    let local = goldy::gpu::local_id().x;
    let lane = local % 32u32;
    let row = goldy::gpu::workgroup_id().x * 4u32 + local / 32u32;

    let mut vec_step = 1u32;
    let mut elem_step = vec_ld;
    if vec_transposed {
        vec_step = vec_ld;
        elem_step = 1u32;
    }

    let mut a0_0 = 0.0;
    let mut a1_0 = 0.0;
    let mut a0_1 = 0.0;
    let mut a1_1 = 0.0;
    let mut a0_2 = 0.0;
    let mut a1_2 = 0.0;
    let mut a0_3 = 0.0;
    let mut a1_3 = 0.0;

    if row < rows {
        if !swap_ab {
            let m_base = a_off + row * mat_ld;
            let mut j = lane;
            while j + 32u32 < k {
                let m0 = a[m_base + j];
                let m1 = a[m_base + j + 32u32];
                let v0 = b_off + j * elem_step;
                let v1 = b_off + (j + 32u32) * elem_step;
                a0_0 = a0_0 + m0 * b[v0];
                a1_0 = a1_0 + m1 * b[v1];
                if vecs >= 2u32 {
                    a0_1 = a0_1 + m0 * b[v0 + vec_step];
                    a1_1 = a1_1 + m1 * b[v1 + vec_step];
                }
                if vecs >= 3u32 {
                    a0_2 = a0_2 + m0 * b[v0 + 2u32 * vec_step];
                    a1_2 = a1_2 + m1 * b[v1 + 2u32 * vec_step];
                }
                if vecs >= 4u32 {
                    a0_3 = a0_3 + m0 * b[v0 + 3u32 * vec_step];
                    a1_3 = a1_3 + m1 * b[v1 + 3u32 * vec_step];
                }
                j = j + 64u32;
            }
            if j < k {
                let m0 = a[m_base + j];
                let v0 = b_off + j * elem_step;
                a0_0 = a0_0 + m0 * b[v0];
                if vecs >= 2u32 {
                    a0_1 = a0_1 + m0 * b[v0 + vec_step];
                }
                if vecs >= 3u32 {
                    a0_2 = a0_2 + m0 * b[v0 + 2u32 * vec_step];
                }
                if vecs >= 4u32 {
                    a0_3 = a0_3 + m0 * b[v0 + 3u32 * vec_step];
                }
            }
        } else {
            let m_base = b_off + row * mat_ld;
            let mut j = lane;
            while j + 32u32 < k {
                let m0 = b[m_base + j];
                let m1 = b[m_base + j + 32u32];
                let v0 = a_off + j * elem_step;
                let v1 = a_off + (j + 32u32) * elem_step;
                a0_0 = a0_0 + a[v0] * m0;
                a1_0 = a1_0 + a[v1] * m1;
                if vecs >= 2u32 {
                    a0_1 = a0_1 + a[v0 + vec_step] * m0;
                    a1_1 = a1_1 + a[v1 + vec_step] * m1;
                }
                if vecs >= 3u32 {
                    a0_2 = a0_2 + a[v0 + 2u32 * vec_step] * m0;
                    a1_2 = a1_2 + a[v1 + 2u32 * vec_step] * m1;
                }
                if vecs >= 4u32 {
                    a0_3 = a0_3 + a[v0 + 3u32 * vec_step] * m0;
                    a1_3 = a1_3 + a[v1 + 3u32 * vec_step] * m1;
                }
                j = j + 64u32;
            }
            if j < k {
                let m0 = b[m_base + j];
                let v0 = a_off + j * elem_step;
                a0_0 = a0_0 + a[v0] * m0;
                if vecs >= 2u32 {
                    a0_1 = a0_1 + a[v0 + vec_step] * m0;
                }
                if vecs >= 3u32 {
                    a0_2 = a0_2 + a[v0 + 2u32 * vec_step] * m0;
                }
                if vecs >= 4u32 {
                    a0_3 = a0_3 + a[v0 + 3u32 * vec_step] * m0;
                }
            }
        }
    }

    let mut s0 = goldy::gpu::lane_group_sum::<32, 128>(a0_0 + a1_0, &mut partial);
    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    if vecs >= 2u32 {
        s1 = goldy::gpu::lane_group_sum::<32, 128>(a0_1 + a1_1, &mut partial);
    }
    if vecs >= 3u32 {
        s2 = goldy::gpu::lane_group_sum::<32, 128>(a0_2 + a1_2, &mut partial);
    }
    if vecs >= 4u32 {
        s3 = goldy::gpu::lane_group_sum::<32, 128>(a0_3 + a1_3, &mut partial);
    }

    if lane == 0u32 && row < rows {
        let mut r_step = out_ld;
        let mut v_step = 1u32;
        if swap_ab {
            r_step = 1u32;
            v_step = out_ld;
        }
        let base = c_off + row * r_step;
        if accumulate {
            s0 = s0 + c[base];
        }
        c[base] = s0;
        if vecs >= 2u32 {
            let idx1 = base + v_step;
            if accumulate {
                s1 = s1 + c[idx1];
            }
            c[idx1] = s1;
        }
        if vecs >= 3u32 {
            let idx2 = base + 2u32 * v_step;
            if accumulate {
                s2 = s2 + c[idx2];
            }
            c[idx2] = s2;
        }
        if vecs >= 4u32 {
            let idx3 = base + 3u32 * v_step;
            if accumulate {
                s3 = s3 + c[idx3];
            }
            c[idx3] = s3;
        }
    }
}

/// Coalesced row-panel product `C[1..=4, n] = op(A)[1..=4, k] @ B[k, n]` when `B` is stored
/// row-major (`!transpose_b`).
///
/// Threads tile across `n` so `B[p, col]` loads coalesce across consecutive threads while each
/// load of `B[p, col]` is reused across all `1..=4` rows in registers.
///
/// `n_and_mode` packs `n` in bits `0..27` and `mode` in bits `27..31`:
/// - bits `0..2`: `m - 1` (`0..=3` for `1..=4`)
/// - bit `2` (`4`): `transpose_a`
/// - bit `3` (`8`): `accumulate` (`beta = 1`)
#[goldy::compute(workgroup_size = [256, 1, 1])]
fn gemm_row_panel_f32(
    a: &[f32],
    b: &[f32],
    c: goldy::gpu::Scattered<f32>,
    n_and_mode: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    a_off: u32,
    b_off: u32,
    c_off: u32,
) {
    let col = goldy::gpu::global_id().x;
    let n = n_and_mode & 134217727u32;
    if col >= n {
        return;
    }
    let mode = n_and_mode >> 27u32;
    let m = (mode & 3u32) + 1u32;
    let transpose_a = (mode & 4u32) != 0u32;
    let accumulate = (mode & 8u32) != 0u32;

    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    let mut acc2 = 0.0;
    let mut acc3 = 0.0;

    if !transpose_a {
        let mut p = 0u32;
        while p < k {
            let bv = b[b_off + p * ldb + col];
            acc0 = acc0 + a[a_off + p] * bv;
            if m >= 2u32 {
                acc1 = acc1 + a[a_off + lda + p] * bv;
            }
            if m >= 3u32 {
                acc2 = acc2 + a[a_off + 2u32 * lda + p] * bv;
            }
            if m >= 4u32 {
                acc3 = acc3 + a[a_off + 3u32 * lda + p] * bv;
            }
            p = p + 1u32;
        }
    } else {
        let mut p = 0u32;
        while p < k {
            let bv = b[b_off + p * ldb + col];
            let a_row = a_off + p * lda;
            acc0 = acc0 + a[a_row] * bv;
            if m >= 2u32 {
                acc1 = acc1 + a[a_row + 1u32] * bv;
            }
            if m >= 3u32 {
                acc2 = acc2 + a[a_row + 2u32] * bv;
            }
            if m >= 4u32 {
                acc3 = acc3 + a[a_row + 3u32] * bv;
            }
            p = p + 1u32;
        }
    }

    if accumulate {
        acc0 = acc0 + c[c_off + col];
    }
    c[c_off + col] = acc0;
    if m >= 2u32 {
        let i1 = c_off + ldc + col;
        if accumulate {
            acc1 = acc1 + c[i1];
        }
        c[i1] = acc1;
    }
    if m >= 3u32 {
        let i2 = c_off + 2u32 * ldc + col;
        if accumulate {
            acc2 = acc2 + c[i2];
        }
        c[i2] = acc2;
    }
    if m >= 4u32 {
        let i3 = c_off + 3u32 * ldc + col;
        if accumulate {
            acc3 = acc3 + c[i3];
        }
        c[i3] = acc3;
    }
}

#[cfg(test)]
pub(crate) fn stdlib_metal_smoke_shaders() -> Vec<(&'static str, String)> {
    fn full_source(def: goldy_shader_ir::ShaderKernel, canonical: &str) -> String {
        let mut out = String::new();
        for decl in &def.type_decls {
            out.push_str(decl);
            out.push('\n');
        }
        out.push_str(canonical);
        out
    }
    vec![
        (
            "gemv_f32",
            full_source(gemv_f32::definition().unwrap(), gemv_f32::CANONICAL_SOURCE),
        ),
        (
            "gemv_f32_indexed",
            full_source(
                gemv_f32_indexed::definition().unwrap(),
                gemv_f32_indexed::CANONICAL_SOURCE,
            ),
        ),
        (
            "gemv_bf16",
            full_source(gemv_bf16::definition().unwrap(), gemv_bf16::CANONICAL_SOURCE),
        ),
        (
            "gemv_block",
            full_source(gemv_block::definition().unwrap(), gemv_block::CANONICAL_SOURCE),
        ),
        (
            "gemv_panel_f32",
            full_source(gemv_panel_f32::definition().unwrap(), gemv_panel_f32::CANONICAL_SOURCE),
        ),
        (
            "gemm_row_panel_f32",
            full_source(
                gemm_row_panel_f32::definition().unwrap(),
                gemm_row_panel_f32::CANONICAL_SOURCE,
            ),
        ),
    ]
}

pub use gemm_bf16::Kernel as GemmBf16Kernel;
pub use gemm_row_panel_f32::Kernel as GemmRowPanelF32Kernel;
pub use gemv_bf16::Kernel as GemvBf16Kernel;
pub use gemv_block::Kernel as GemvBlockKernel;
pub use gemv_f32::Kernel as GemvF32Kernel;
pub use gemv_f32_indexed::Kernel as GemvF32IndexedKernel;
pub use gemv_panel_f32::Kernel as GemvPanelF32Kernel;
pub use matmul_f32::Kernel as MatMulF32Kernel;
