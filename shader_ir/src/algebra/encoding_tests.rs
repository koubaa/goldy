//! Storage held in an [`Encoding`] other than f32: reads decode, hazards compare words,
//! and the lowered kernel reads what the interpreter reads.

use super::tests::{bits, data, run};
use super::*;

const GEMV_LANES: ReduceOrder = ReduceOrder::Lanes {
    lanes: 32,
    accumulators: 2,
};

/// Round to the nearest bfloat16, ties to even.
fn half(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// `values` as bfloat16 halves from element `offset` of a parcel of words, and the
/// f32 each element reads as.
fn packed(offset: usize, values: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut halves = vec![0x7fc1u16; offset];
    halves.extend(values.iter().map(|&v| half(v)));
    halves.push(0xffff);
    if halves.len() % 2 == 1 {
        halves.push(0xffff);
    }
    let words = halves
        .chunks(2)
        .map(|w| f32::from_bits(u32::from(w[0]) | (u32::from(w[1]) << 16)))
        .collect();
    let widened = values
        .iter()
        .map(|&v| f32::from_bits(u32::from(half(v)) << 16))
        .collect();
    (words, widened)
}

fn source(lowered: &Lowered) -> String {
    crate::emit_canonical_compute_source(&lowered.kernel)
        .source
        .canonical_slang
}

fn op(kind: OpKind) -> Op {
    Op::new(Params::default(), kind)
}

/// `y[i] = sum{s}(A[i, s] * x[s])` with `A` on parcel 0 as `a`, `x` on 1, `y` on 2.
fn gemv(a: Storage, m: u32, k: u32) -> Op {
    op(OpKind::Contraction(Contraction {
        extents: vec![m, k],
        lhs: Operand::new("A", &[m, k], a),
        rhs: Operand::new("x", &[k], Storage::packed(ParcelId(1), &[k])),
        out: Operand::new("y", &[m], Storage::packed(ParcelId(2), &[m])),
        labels: [vec![0, 1], vec![1], vec![0]],
        order: GEMV_LANES,
    }))
}

#[test]
fn a_bf16_element_reads_either_half_of_its_word() {
    let lo = 0x3fc0u16; // 1.5
    let hi = 0xc020u16; // -2.5
    let word = f32::from_bits(u32::from(lo) | (u32::from(hi) << 16));
    assert_eq!(Encoding::Bf16.decode(&[word], 0), Some(1.5));
    assert_eq!(Encoding::Bf16.decode(&[word], 1), Some(-2.5));
    assert_eq!(Encoding::Bf16.decode(&[word], 2), None);
    assert_eq!(Encoding::F32.decode(&[word], 0).map(f32::to_bits), Some(word.to_bits()));

    let n = 5;
    let mut r = Region::new();
    let i = r.index("i");
    let x = r.input(
        "x",
        &[n],
        Storage::strided(ParcelId(0), 3, &[1]).encoded(Encoding::Bf16),
    );
    r.output(
        "y",
        &[n],
        &[i],
        Term::read(x, vec![Affine::from(i)]),
        Storage::packed(ParcelId(1), &[n]),
    );
    let values = [1.0, -0.0, f32::INFINITY, 3.0e-39, -7.25];
    let (words, widened) = packed(3, &values);
    let env = Environment::new()
        .with_parcel(ParcelId(0), words.clone())
        .with_parcel(ParcelId(1), vec![0.0; n as usize]);
    let out = run(&r, &env);
    let got: Vec<u32> = out.parcels[&ParcelId(1)].iter().map(|v| v.to_bits()).collect();
    let want: Vec<u32> = widened.iter().map(|v| v.to_bits()).collect();
    assert_eq!(got, want);
    let word_bits = |w: &[f32]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        word_bits(&out.parcels[&ParcelId(0)]),
        word_bits(&words),
        "an encoded input is not written"
    );

    let past = Environment::new()
        .with_parcel(ParcelId(0), words[..2].to_vec())
        .with_parcel(ParcelId(1), vec![0.0; n as usize]);
    assert!(matches!(
        r.evaluate(&mut past.clone()),
        Err(EvalError::StorageOutOfBounds { len: 4, .. })
    ));
}

/// A product over a BF16 factor is the product over its widened values, bit for bit,
/// and the lowered kernel declares the factor's parcel as words it decodes.
#[test]
fn a_bf16_gemv_is_the_gemv_of_its_widened_factor() {
    let (m, k, offset) = (6u32, 37u32, 5usize);
    let (words, widened) = packed(offset, &data(1, m * k));
    let x = data(2, k);
    let encoded = gemv(
        Storage::strided(ParcelId(0), offset as i64, &[i64::from(k), 1]).encoded(Encoding::Bf16),
        m,
        k,
    );
    let plain = gemv(Storage::packed(ParcelId(0), &[m, k]), m, k);
    let env = |a: Vec<f32>| {
        Environment::new()
            .with_parcel(ParcelId(0), a)
            .with_parcel(ParcelId(1), x.clone())
            .with_parcel(ParcelId(2), vec![0.0; m as usize])
    };
    let region = encoded.expand().unwrap().region;
    let y = |env: &Environment| bits(env).into_iter().find(|(p, _)| *p == ParcelId(2)).unwrap().1;
    assert_eq!(
        y(&run(&region, &env(words))),
        y(&run(&plain.expand().unwrap().region, &env(widened)))
    );

    let lowered = lower(&region, &[]).unwrap();
    assert!(matches!(lowered.schedule, Schedule::Lanes { lanes: 32, .. }));
    let p0 = &lowered.kernel.params[0];
    assert_eq!((p0.name.as_str(), p0.slang_type.as_str()), ("p0", "uint"));
    let slang = source(&lowered);
    assert!(slang.contains("asfloat(((p0[("), "{slang}");
    assert!(slang.contains(">> 1u)] >> ((("), "{slang}");
    assert_eq!(
        lowered.estimate.bytes,
        2 * u64::from(m * k) + 4 * u64::from(k) + 4 * u64::from(m)
    );
    let f32_estimate = lower(&plain.expand().unwrap().region, &[]).unwrap().estimate;
    assert!(lowered.estimate.work > f32_estimate.work, "decoding is work");
}

#[test]
fn an_output_is_stored_as_f32() {
    let n = 4;
    let mut r = Region::new();
    let i = r.index("i");
    let x = r.input("x", &[n], Storage::packed(ParcelId(0), &[n]));
    r.output(
        "y",
        &[n],
        &[i],
        Term::read(x, vec![Affine::from(i)]),
        Storage::packed(ParcelId(1), &[n]).encoded(Encoding::Bf16),
    );
    assert_eq!(r.validate(), Err(RegionError::EncodedOutput { value: "y".into() }));
}

/// An output holds f32 words; a later read of them as halves is not its value.
#[test]
fn an_encoded_read_of_written_storage_is_not_forwarded() {
    let (m, k) = (4u32, 8u32);
    let mut graph = Graph::new();
    graph
        .push(op(OpKind::Map(Map {
            shape: vec![m * k / 2],
            inputs: vec![Operand::new(
                "s",
                &[m * k / 2],
                Storage::packed(ParcelId(3), &[m * k / 2]),
            )],
            outputs: vec![(
                Operand::new("w", &[m * k / 2], Storage::packed(ParcelId(0), &[m * k / 2])),
                Term::arg(0),
            )],
        })))
        .unwrap();
    let encoded = Storage::packed(ParcelId(0), &[m, k]).encoded(Encoding::Bf16);
    assert!(matches!(
        graph.push(gemv(encoded, m, k)),
        Err(GraphError::Compose(ComposeError::Unforwardable { .. }))
    ));
    // Past the words the map writes, the halves are untouched storage.
    let beyond = Storage::strided(ParcelId(0), i64::from(m * k), &[i64::from(k), 1]).encoded(Encoding::Bf16);
    graph.push(gemv(beyond, m, k)).unwrap();
}

#[test]
fn words_bound_what_an_encoded_access_touches() {
    let range = |_: IndexParam| (0, 0);
    let s = Storage::strided(ParcelId(0), 1, &[1]).encoded(Encoding::Bf16);
    assert_eq!(s.interval(&[4], &range), Some((1, 4)));
    assert_eq!(s.words(&[4], &range), Some((0, 2)));
    let f = Storage::strided(ParcelId(0), 1, &[1]);
    assert_eq!(f.words(&[4], &range), Some((1, 4)));
}

/// One parcel read as f32 words and as halves binds as words; its f32 reads
/// reinterpret a word.
#[test]
fn a_parcel_read_in_both_encodings_binds_as_words() {
    let n = 4;
    let mut r = Region::new();
    let i = r.index("i");
    let a = r.input("a", &[n], Storage::packed(ParcelId(0), &[n]));
    let b = r.input(
        "b",
        &[n],
        Storage::strided(ParcelId(0), 8, &[1]).encoded(Encoding::Bf16),
    );
    r.output(
        "y",
        &[n],
        &[i],
        Term::read(a, vec![Affine::from(i)]) + Term::read(b, vec![Affine::from(i)]),
        Storage::packed(ParcelId(1), &[n]),
    );
    let lowered = lower(&r, &[]).unwrap();
    let p0 = &lowered.kernel.params[0];
    assert_eq!((p0.name.as_str(), p0.slang_type.as_str()), ("p0", "uint"));
    assert!(source(&lowered).contains("asfloat(p0["), "{}", source(&lowered));

    let a_values = [1.5, -0.0, f32::NAN, 6.0];
    let (halves, widened) = packed(0, &[0.25, -3.0, 1.0e-39, f32::INFINITY]);
    let mut words = a_values.to_vec();
    words.extend(halves);
    let env = Environment::new()
        .with_parcel(ParcelId(0), words)
        .with_parcel(ParcelId(1), vec![0.0; n as usize]);
    let got: Vec<u32> = run(&r, &env).parcels[&ParcelId(1)]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let want: Vec<u32> = a_values.iter().zip(&widened).map(|(a, b)| (a + b).to_bits()).collect();
    assert_eq!(got, want);
}

/// A kernel that writes words of a parcel it reads as halves would race; lowering
/// declines it whichever check sees it first.
#[test]
fn a_kernel_does_not_write_what_it_reads_as_halves() {
    let n = 4;
    let mut r = Region::new();
    let i = r.index("i");
    let b = r.input("b", &[n], Storage::packed(ParcelId(0), &[n]).encoded(Encoding::Bf16));
    r.output(
        "y",
        &[n],
        &[i],
        Term::read(b, vec![Affine::from(i)]),
        Storage::packed(ParcelId(0), &[n]),
    );
    assert!(matches!(
        lower(&r, &[]),
        Err(LowerError::Race { .. } | LowerError::Encoding { .. })
    ));
}
