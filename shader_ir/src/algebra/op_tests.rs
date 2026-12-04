//! Named operations, their expansion, and graphs of them, checked against sequential
//! evaluation.

use super::tests::{bits, data, run};
use super::*;

const GEMV_LANES: ReduceOrder = ReduceOrder::Lanes {
    lanes: 32,
    accumulators: 2,
};

fn operand(name: &str, parcel: u32, shape: &[u32]) -> Operand {
    Operand::new(name, shape, Storage::packed(ParcelId(parcel), shape))
}

/// Packed operands on `parcels`, shaped by their labels.
fn contraction(
    names: [&str; 3],
    parcels: [u32; 3],
    extents: &[u32],
    labels: [&[usize]; 3],
    order: ReduceOrder,
) -> Contraction {
    let shape = |labels: &[usize]| labels.iter().map(|&l| extents[l]).collect::<Vec<_>>();
    Contraction {
        extents: extents.to_vec(),
        lhs: operand(names[0], parcels[0], &shape(labels[0])),
        rhs: operand(names[1], parcels[1], &shape(labels[1])),
        out: operand(names[2], parcels[2], &shape(labels[2])),
        labels: labels.map(<[usize]>::to_vec),
        order,
    }
}

fn op(kind: OpKind) -> Op {
    Op::new(Params::default(), kind)
}

/// `names[2][i] = sum{s}(names[0][i, s] * names[1][s])`.
fn gemv(names: [&str; 3], parcels: [u32; 3], m: u32, k: u32) -> Op {
    op(OpKind::Contraction(contraction(
        names,
        parcels,
        &[m, k],
        [&[0, 1], &[1], &[0]],
        GEMV_LANES,
    )))
}

/// `out = f(inputs..)` element-wise over `[n]`, from and into packed parcels.
fn map(inputs: &[(&str, u32)], out: (&str, u32), n: u32, body: Term) -> Op {
    op(OpKind::Map(Map {
        shape: vec![n],
        inputs: inputs.iter().map(|&(name, p)| operand(name, p, &[n])).collect(),
        outputs: vec![(operand(out.0, out.1, &[n]), body)],
    }))
}

fn env(parcels: &[(u32, Vec<f32>)]) -> Environment {
    parcels.iter().fold(Environment::new(), |env, (p, d)| {
        env.with_parcel(ParcelId(*p), d.clone())
    })
}

/// The graph's region stores what its operations store, one after another.
fn assert_sequential(graph: &Graph, env: &Environment) {
    let sequential = graph
        .ops()
        .iter()
        .fold(env.clone(), |env, op| run(&op.expand().unwrap().region, &env));
    assert_eq!(bits(&run(graph.region(), env)), bits(&sequential));
}

#[test]
fn contraction_labels_classify_axes() {
    // C[b, i, j] = sum{s}(A[b, i, s] * B[b, s, j]), labels b, i, j, s.
    let batched = contraction(
        ["A", "B", "C"],
        [0, 1, 2],
        &[2, 3, 4, 5],
        [&[0, 1, 3], &[0, 3, 2], &[0, 1, 2]],
        ReduceOrder::Sequential,
    );
    assert_eq!(batched.batch(), [0]);
    assert_eq!(batched.free(Factor::Lhs), [1]);
    assert_eq!(batched.free(Factor::Rhs), [2]);
    assert_eq!(batched.summed(), [3]);
    op(OpKind::Contraction(batched.clone())).expand().unwrap();

    let expand = |c: Contraction| op(OpKind::Contraction(c)).expand().map(drop);
    // A label only one factor carries must index the result.
    let dangling = contraction(
        ["A", "B", "C"],
        [0, 1, 2],
        &[3, 4, 5],
        [&[0, 2], &[1], &[0, 1]],
        ReduceOrder::Sequential,
    );
    assert_eq!(expand(dangling), Err(OpError::Labels));
    // An outer product sums nothing.
    let outer = contraction(
        ["a", "b", "C"],
        [0, 1, 2],
        &[3, 4],
        [&[0], &[1], &[0, 1]],
        ReduceOrder::Sequential,
    );
    assert_eq!(expand(outer), Err(OpError::Labels));
    // A lane order names one sum.
    let two_sums = contraction(
        ["A", "B", "c"],
        [0, 1, 2],
        &[3, 4, 5],
        [&[0, 1, 2], &[1, 2], &[0]],
        GEMV_LANES,
    );
    assert_eq!(expand(two_sums), Err(OpError::Order));
    let mut short = batched;
    short.out.shape[2] = 9;
    assert!(matches!(expand(short), Err(OpError::Shape { .. })));
}

#[test]
fn contraction_expands_to_its_sum_of_products() {
    let (m, k) = (3, 100);
    let expanded = gemv(["A", "x", "y"], [0, 1, 2], m, k).expand().unwrap();
    assert_eq!(
        expanded.region.show_definition(expanded.outputs[0]).unwrap(),
        "y[i0] = sum{s1<100 by 32x2}(A[i0, s1] * x[s1])"
    );

    // A transposed GEMM is strides: A is stored k by m.
    let (m, n, k) = (4, 3, 5);
    let mut gemm = contraction(
        ["A", "B", "C"],
        [0, 1, 2],
        &[m, n, k],
        [&[0, 2], &[2, 1], &[0, 1]],
        ReduceOrder::Sequential,
    );
    gemm.lhs.storage = Storage::strided(ParcelId(0), 0, &[1, i64::from(m)]);
    let (a, b) = (data(1, m * k), data(2, k * n));
    let got = run(
        &op(OpKind::Contraction(gemm)).expand().unwrap().region,
        &env(&[(0, a.clone()), (1, b.clone()), (2, vec![0.0; (m * n) as usize])]),
    );
    for i in 0..m as usize {
        for j in 0..n as usize {
            let mut acc = 0.0f32;
            for p in 0..k as usize {
                acc += a[p * m as usize + i] * b[p * n as usize + j];
            }
            let at = i * n as usize + j;
            assert_eq!(got.parcels[&ParcelId(2)][at].to_bits(), acc.to_bits(), "C[{i}, {j}]");
        }
    }
}

#[test]
fn maps_and_reductions_expand_element_wise() {
    let mut params = Params::default();
    let k = params.scalar("k");
    let fma = Op::new(
        params,
        OpKind::Map(Map {
            shape: vec![4],
            inputs: vec![operand("a", 0, &[4]), operand("b", 1, &[4])],
            outputs: vec![(operand("out", 2, &[4]), Term::arg(0) * Term::scalar(k) + Term::arg(1))],
        }),
    );
    let expanded = fma.expand().unwrap();
    assert_eq!(
        expanded.region.show_definition(expanded.outputs[0]).unwrap(),
        "out[i0] = a[i0] * k + b[i0]"
    );

    let mean = op(OpKind::Reduction(Reduction {
        op: ReduceOp::Sum,
        order: ReduceOrder::Sequential,
        axis: 1,
        input: operand("x", 0, &[2, 4]),
        out: operand("m", 1, &[2, 1]),
        finish: Term::arg(0) / Term::lit(4.0),
    }));
    let expanded = mean.expand().unwrap();
    assert_eq!(
        expanded.region.show_definition(expanded.outputs[0]).unwrap(),
        "m[i0, i1] = sum{s<4}(x[i0, s]) / 4.0"
    );

    let out_of_range = map(&[("a", 0)], ("out", 1), 4, Term::arg(1));
    assert_eq!(out_of_range.expand().map(drop), Err(OpError::Body));
    let unnamed_scalar = map(&[("a", 0)], ("out", 1), 4, Term::arg(0) * Term::scalar(k));
    assert_eq!(unnamed_scalar.expand().map(drop), Err(OpError::Body));
}

#[test]
fn non_finite_reduction_identities_are_bit_pattern_constants() {
    for (reduce_op, bits) in [
        (ReduceOp::Max, f32::NEG_INFINITY.to_bits()),
        (ReduceOp::Min, f32::INFINITY.to_bits()),
    ] {
        let mut graph = Graph::new();
        graph
            .push(op(OpKind::Reduction(Reduction {
                op: reduce_op,
                order: ReduceOrder::Sequential,
                axis: 0,
                input: operand("x", 0, &[4]),
                out: operand("out", 1, &[1]),
                finish: Term::arg(0),
            })))
            .unwrap();
        let slang = source(&lower(graph.region(), &[]).unwrap());
        assert!(slang.contains(&format!("asfloat({bits}u)")), "{slang}");
        assert!(!slang.contains("/ 0.0"), "{slang}");
    }
}

#[test]
fn a_graph_forwards_between_operations() {
    let m = 9;
    let mut graph = Graph::new();
    graph.push(gemv(["W", "h", "y"], [0, 1, 2], m, 40)).unwrap();
    // The residual reads `y` and updates `x` in place.
    graph
        .push(map(&[("x", 3), ("y", 2)], ("x", 3), m, Term::arg(0) + Term::arg(1)))
        .unwrap();
    assert_eq!(
        graph.edges(),
        [Edge {
            from: (0, 0),
            to: (1, 1)
        }]
    );
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, m * 40)),
            (1, data(2, 40)),
            (2, vec![0.0; m as usize]),
            (3, data(3, m)),
        ]),
    );

    let structure = graph.structure();
    assert_eq!(
        structure.to_string(),
        "contraction y[i0] = sum{s1<40 by 32x2}(W[i0, s1] * h[s1])\noutput x[i0] = x[i0] + y[i0]\n"
    );
    assert_eq!(structure.readers(0), [graph.values(1).1[0]]);

    // An operation that does not compose leaves the graph as it was.
    let before = graph.clone();
    let overlapping = map(&[("y", 2)], ("z", 2), m - 1, Term::arg(0));
    assert!(matches!(
        graph.push(overlapping),
        Err(GraphError::Compose(ComposeError::OverlappingOutputs { .. }))
    ));
    assert_eq!(graph, before);
}

#[test]
fn a_demoted_parcel_is_no_longer_stored() {
    let m = 7;
    let mut graph = Graph::new();
    graph
        .push(map(&[("x", 0)], ("t", 1), m, Term::arg(0) + Term::lit(1.0)))
        .unwrap();
    graph
        .push(map(&[("t", 1), ("w", 2)], ("y", 3), m, Term::arg(0) * Term::arg(1)))
        .unwrap();
    assert_eq!(graph.demote(ParcelId(1)), 1);
    assert_eq!(graph.demote(ParcelId(1)), 0);
    let stored: Vec<u32> = graph
        .region()
        .values()
        .filter(|(_, v)| v.role == Role::Output)
        .map(|(_, v)| v.storage.as_ref().unwrap().parcel.0)
        .collect();
    assert_eq!(stored, [3]);
    let lowered = lower(graph.region(), &[]).unwrap();
    assert!(lowered.parcels.iter().all(|&(p, _)| p != ParcelId(1)));
}

#[test]
fn sibling_contractions_share_their_input() {
    let (m, k) = (6, 50);
    let mut graph = Graph::new();
    graph.push(gemv(["W1", "x", "gate"], [0, 2, 3], m, k)).unwrap();
    graph.push(gemv(["W3", "x", "up"], [1, 2, 4], m, k)).unwrap();
    // silu(gate) * up.
    let g = Term::arg(0);
    let silu = g.clone() / ((-g).exp() + Term::lit(1.0));
    graph
        .push(map(&[("gate", 3), ("up", 4)], ("out", 5), m, silu * Term::arg(1)))
        .unwrap();
    assert_eq!(graph.edges().len(), 2);
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, m * k)),
            (1, data(2, m * k)),
            (2, data(3, k)),
            (3, vec![0.0; m as usize]),
            (4, vec![0.0; m as usize]),
            (5, vec![0.0; m as usize]),
        ]),
    );

    let structure = graph.structure();
    assert_eq!(structure.contractions.len(), 2);
    assert_eq!(
        structure.shared_factors(),
        [SharedFactor {
            first: (0, Factor::Rhs),
            second: (1, Factor::Rhs),
        }]
    );
    assert!(structure.to_string().ends_with("shared rhs of gate and rhs of up\n"));

    // The same weights against different inputs share the weights, row for row.
    let mut rows = Graph::new();
    rows.push(gemv(["W", "a", "ya"], [0, 1, 2], m, k)).unwrap();
    rows.push(gemv(["W", "b", "yb"], [0, 3, 4], m, k)).unwrap();
    assert_eq!(
        rows.structure().shared_factors(),
        [SharedFactor {
            first: (0, Factor::Lhs),
            second: (1, Factor::Lhs),
        }]
    );

    // Both lane-ordered sums run in one strided loop that loads `x` once per step, and
    // in one tree.
    let lowered = lower(graph.region(), &[]).unwrap();
    assert!(matches!(
        lowered.schedule,
        Schedule::Lanes {
            lanes: 32,
            exchange: Exchange::Workgroup,
            ..
        }
    ));
    assert_eq!(lowered.workgroup_bytes, 2 * LANE_WORKGROUP_THREADS * 4);
    let slang = source(&lowered);
    assert_eq!(slang.matches("while (").count(), 2, "{slang}");
    // Two accumulator steps in the loop and one in the tail.
    assert_eq!(slang.matches("p2[").count(), 3, "{slang}");
    assert_eq!(slang.matches("p0[").count(), 3, "{slang}");

    // A subgroup that holds whole lane groups exchanges without workgroup memory.
    let subgroup = Target {
        subgroup: Some(32),
        matrix: false,
        contraction: FpContraction::Never,
    };
    let shuffled = lower_on(graph.region(), &[], &subgroup).unwrap();
    assert!(matches!(
        shuffled.schedule,
        Schedule::Lanes {
            exchange: Exchange::Subgroup,
            ..
        }
    ));
    assert_eq!(shuffled.workgroup_bytes, 0);
    let slang = source(&shuffled);
    assert!(
        slang.contains("WaveReadLaneAt(") && !slang.contains("groupshared"),
        "{slang}"
    );
    // A subgroup narrower than a lane group cannot.
    let narrow = Target {
        subgroup: Some(16),
        matrix: false,
        contraction: FpContraction::Never,
    };
    assert!(matches!(
        lower_on(graph.region(), &[], &narrow).unwrap().schedule,
        Schedule::Lanes {
            exchange: Exchange::Workgroup,
            ..
        }
    ));
}

fn source(lowered: &Lowered) -> String {
    crate::emit_canonical_compute_source(&lowered.kernel)
        .source
        .canonical_slang
}

#[test]
fn an_operation_ending_in_a_product_rounds_it_for_its_readers() {
    let m = 9;
    let mut graph = Graph::new();
    graph
        .push(map(&[("x", 0)], ("sq", 1), m, Term::arg(0) * Term::arg(0)))
        .unwrap();
    graph
        .push(map(&[("sq", 1), ("x", 0)], ("out", 2), m, Term::arg(0) + Term::arg(1)))
        .unwrap();
    graph.push(gemv(["W", "h", "y"], [3, 4, 5], m, 40)).unwrap();
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, m)),
            (1, vec![0.0; m as usize]),
            (2, vec![0.0; m as usize]),
            (3, data(2, m * 40)),
            (4, data(3, 40)),
            (5, vec![0.0; m as usize]),
        ]),
    );
    let slang = source(&lower(graph.region(), &[]).unwrap());
    // The square the residual reads is rounded, as is the residual; the products
    // inside the contraction are its own and may contract as they do unfused.
    assert!(
        slang.contains("goldy_exact_add(goldy_exact_mul(p0[((uint)c5)], p0[((uint)c5)]), p0[((uint)c5)])"),
        "{slang}"
    );
    assert!(slang.contains("a1 = (a1 + (x5 * x6));"), "{slang}");
    let relaxed = source(&lower_graph_relaxed(&graph, &[], &Target::default(), ContractionPrecision::Exact).unwrap());
    assert!(!relaxed.contains("goldy_exact_"), "{relaxed}");
    assert!(
        relaxed.contains("((p0[((uint)c5)] * p0[((uint)c5)]) + p0[((uint)c5)])"),
        "{relaxed}"
    );
}

#[test]
fn a_contracting_target_declines_what_its_compiler_may_fuse() {
    let m = 9;
    let at = |contraction| Target {
        contraction,
        ..Target::default()
    };
    let lowers = |graph: &Graph, target: &Target| lower_graph(graph, &[], target, ContractionPrecision::Exact);
    let relaxed =
        |graph: &Graph, target: &Target| lower_graph_relaxed(graph, &[], target, ContractionPrecision::Exact).is_ok();
    let contracting = [FpContraction::Expression, FpContraction::Unmarked];

    // Products rounded as operations' results, and those a contraction sums, contract
    // alike fused and unfused.
    let mut rounded = Graph::new();
    rounded
        .push(map(&[("x", 0)], ("sq", 1), m, Term::arg(0) * Term::arg(0)))
        .unwrap();
    rounded
        .push(map(&[("sq", 1), ("x", 0)], ("out", 2), m, Term::arg(0) + Term::arg(1)))
        .unwrap();
    rounded.push(gemv(["W", "h", "y"], [3, 4, 5], m, 40)).unwrap();
    for c in contracting {
        assert!(lowers(&rounded, &at(c)).is_ok(), "{c:?}");
    }
    // One kernel computing both maps as written adds the square unrounded.
    assert_eq!(contracted_output(rounded.region(), FpContraction::Never, false), None);
    assert_eq!(
        contracted_output(rounded.region(), FpContraction::Expression, true),
        None
    );
    assert_eq!(
        contracted_output(rounded.region(), FpContraction::Expression, false).as_deref(),
        Some("out")
    );

    // A multiply-add inside one operation, as a recorded kernel would contract it.
    let mut inner = Graph::new();
    inner
        .push(map(&[("x", 0)], ("sq", 1), m, Term::arg(0) + Term::lit(1.0)))
        .unwrap();
    inner
        .push(map(
            &[("sq", 1), ("x", 0)],
            ("out", 2),
            m,
            Term::arg(0) * Term::arg(1) + Term::arg(1),
        ))
        .unwrap();
    assert!(lowers(&inner, &Target::default()).is_ok());
    for c in contracting {
        assert_eq!(
            lowers(&inner, &at(c)).unwrap_err(),
            LowerError::Contraction { output: "out".into() },
            "{c:?}"
        );
        assert!(relaxed(&inner, &at(c)), "{c:?}");
    }

    // A negated product is not rounded as a result, so it reaches its reader's sum.
    let mut negated = Graph::new();
    negated
        .push(map(&[("x", 0)], ("neg", 1), m, -(Term::arg(0) * Term::arg(0))))
        .unwrap();
    negated
        .push(map(&[("neg", 1), ("x", 0)], ("out", 2), m, Term::arg(0) + Term::arg(1)))
        .unwrap();
    assert!(lowers(&negated, &Target::default()).is_ok());
    for c in contracting {
        assert_eq!(
            lowers(&negated, &at(c)).unwrap_err(),
            LowerError::Contraction { output: "out".into() },
            "{c:?}"
        );
    }

    // A compiler free to rewrite marked operations too leaves exact lowering nothing.
    let anywhere = at(FpContraction::Anywhere);
    for graph in [&rounded, &inner, &negated] {
        assert!(matches!(lowers(graph, &anywhere), Err(LowerError::Contraction { .. })));
        assert!(relaxed(graph, &anywhere));
    }
}

#[test]
fn a_rounded_quotient_stays_a_division() {
    let m = 9;
    let mut graph = Graph::new();
    graph
        .push(map(
            &[("x", 0)],
            ("mean", 1),
            m,
            Term::unary(UnaryOp::Round, Term::arg(0) / Term::lit(3.0)),
        ))
        .unwrap();
    graph
        .push(map(&[("mean", 1)], ("out", 2), m, Term::arg(0) / Term::lit(7.0)))
        .unwrap();
    assert_sequential(
        &graph,
        &env(&[(0, data(1, m)), (1, vec![0.0; m as usize]), (2, vec![0.0; m as usize])]),
    );
    let slang = source(&lower(graph.region(), &[]).unwrap());
    // Each operation's quotient is rounded on its own, so the two constant divisors
    // never combine into one multiply.
    assert!(
        slang.contains("goldy_exact_div(goldy_exact_div(p0[((uint)c3)], 3.0), 7.0)"),
        "{slang}"
    );
}

#[test]
fn a_function_of_a_function_stays_two_functions() {
    let m = 9;
    let mut graph = Graph::new();
    graph
        .push(map(&[("x", 0)], ("e", 1), m, Term::unary(UnaryOp::Exp, Term::arg(0))))
        .unwrap();
    graph
        .push(map(&[("e", 1)], ("out", 2), m, Term::unary(UnaryOp::Log, Term::arg(0))))
        .unwrap();
    assert_sequential(
        &graph,
        &env(&[(0, data(1, m)), (1, vec![0.0; m as usize]), (2, vec![0.0; m as usize])]),
    );
    let slang = source(&lower(graph.region(), &[]).unwrap());
    // Each function is computed on its own, so the device cannot cancel the pair.
    assert!(
        slang.contains("goldy_exact_log(goldy_exact_exp(p0[((uint)c3)]))"),
        "{slang}"
    );
    let relaxed = source(&lower_graph_relaxed(&graph, &[], &Target::default(), ContractionPrecision::Exact).unwrap());
    assert!(relaxed.contains("log(exp(p0[((uint)c3)]))"), "{relaxed}");
    assert!(!relaxed.contains("goldy_exact"), "{relaxed}");
}

#[test]
fn sequential_siblings_share_a_loop() {
    let (m, k) = (6, 50);
    let sequential = |names, parcels| {
        op(OpKind::Contraction(contraction(
            names,
            parcels,
            &[m, k],
            [&[0, 1], &[1], &[0]],
            ReduceOrder::Sequential,
        )))
    };
    let mut graph = Graph::new();
    graph.push(sequential(["W1", "x", "gate"], [0, 2, 3])).unwrap();
    graph.push(sequential(["W3", "x", "up"], [1, 2, 4])).unwrap();
    graph
        .push(map(
            &[("gate", 3), ("up", 4)],
            ("out", 5),
            m,
            Term::arg(0) * Term::arg(1),
        ))
        .unwrap();
    let lowered = lower(graph.region(), &[]).unwrap();
    assert_eq!(
        lowered.schedule,
        Schedule::Threads {
            workgroup: WORKGROUP_THREADS
        }
    );
    let slang = source(&lowered);
    assert_eq!(slang.matches("while (").count(), 1, "{slang}");
    assert_eq!(slang.matches("p2[").count(), 1, "{slang}");
}

#[test]
fn a_reduction_then_updates_in_place() {
    let n = 16;
    let mut graph = Graph::new();
    graph
        .push(op(OpKind::Reduction(Reduction {
            op: ReduceOp::Sum,
            order: ReduceOrder::Sequential,
            axis: 0,
            input: operand("x", 0, &[n]),
            out: operand("s", 1, &[1]),
            finish: Term::arg(0) / Term::lit(n as f32),
        })))
        .unwrap();
    graph
        .push(map(&[("s", 1)], ("s", 1), 1, Term::arg(0) + Term::lit(1e-5)))
        .unwrap();
    graph.push(map(&[("s", 1)], ("s", 1), 1, Term::arg(0).sqrt())).unwrap();
    assert_sequential(&graph, &env(&[(0, data(1, n)), (1, vec![0.0])]));
}

#[test]
fn products_of_different_rows_run_side_by_side() {
    // Query, key and value projections of one input into disjoint ranges of one
    // buffer: the key and value share a grid, the query runs beside them.
    let (k, rows) = (40, [12, 4, 4]);
    let mut graph = Graph::new();
    let mut offset = 0;
    for (w, m) in rows.into_iter().enumerate() {
        let mut product = contraction(
            ["W", "x", "y"],
            [w as u32, 3, 4],
            &[m, k],
            [&[0, 1], &[1], &[0]],
            GEMV_LANES,
        );
        product.lhs.name = format!("W{w}");
        product.out = Operand::new(&format!("y{w}"), &[m], Storage::strided(ParcelId(4), offset, &[1]));
        graph.push(op(OpKind::Contraction(product))).unwrap();
        offset += m as i64;
    }
    let lowered = lower(graph.region(), &[]).unwrap();
    assert_eq!(lowered.parts, 2);
    // Four rows a workgroup: three workgroups of query rows, then one of key and
    // value rows side by side.
    assert_eq!(lowered.groups, [4, 1, 1]);
    let slang = source(&lowered);
    assert_eq!(slang.matches("p4[").count(), 3, "{slang}");
    assert_eq!(slang.matches("GroupMemoryBarrierWithGroupSync").count(), 4, "{slang}");
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, 12 * k)),
            (1, data(2, 4 * k)),
            (2, data(3, 4 * k)),
            (3, data(4, k)),
            (4, vec![0.0; 20]),
        ]),
    );
}

/// `C[i, j] = sum{s}(A[i, s] * B[s, j])`, then `D = max(C, 0)`.
fn gemm_relu(m: u32, n: u32, k: u32, order: ReduceOrder) -> Graph {
    let mut graph = Graph::new();
    graph
        .push(op(OpKind::Contraction(contraction(
            ["A", "B", "C"],
            [0, 1, 2],
            &[m, n, k],
            [&[0, 2], &[2, 1], &[0, 1]],
            order,
        ))))
        .unwrap();
    graph
        .push(op(OpKind::Map(Map {
            shape: vec![m, n],
            inputs: vec![operand("C", 2, &[m, n])],
            outputs: vec![(operand("D", 3, &[m, n]), Term::arg(0).max(Term::lit(0.0)))],
        })))
        .unwrap();
    graph
}

#[test]
fn matrix_units_take_contractions_only_when_rounding_is_admitted() {
    let (m, n, k) = (20, 24, 40);
    let graph = gemm_relu(m, n, k, ReduceOrder::Sequential);
    let device = Target {
        subgroup: Some(32),
        matrix: true,
        contraction: FpContraction::Never,
    };
    let lowered = lower_graph(&graph, &[], &device, ContractionPrecision::F16Factors).unwrap();
    assert_eq!(lowered.schedule, Schedule::Matrix { subgroup: 32 });
    assert_eq!(lowered.groups, [4, 1, 1]);
    assert_eq!(lowered.kernel.workgroup_size, [32, 1, 1]);
    let slang = source(&lowered);
    assert_eq!(slang.matches("linalg.coopMatMulAdd").count(), 1, "{slang}");
    assert_eq!(slang.matches("groupshared half").count(), 2, "{slang}");
    // The epilogue reads the tile, and both results are stored.
    assert!(slang.contains("max("), "{slang}");
    assert_eq!(slang.matches("p2[").count(), 1, "{slang}");
    assert_eq!(slang.matches("p3[").count(), 1, "{slang}");

    // Exact contractions, or a device without matrix units, keep the exact schedule.
    let exact = lower_graph(&graph, &[], &device, ContractionPrecision::Exact).unwrap();
    assert_eq!(
        exact.schedule,
        Schedule::Threads {
            workgroup: WORKGROUP_THREADS
        }
    );
    let portable = lower_graph(&graph, &[], &Target::default(), ContractionPrecision::F16Factors).unwrap();
    assert_eq!(portable.schedule, exact.schedule);
    assert_eq!(source(&portable), source(&exact));
    // So does a contraction that is not two-dimensional.
    let mut gemv_graph = Graph::new();
    gemv_graph.push(gemv(["W", "x", "y"], [0, 1, 2], m, k)).unwrap();
    assert!(matches!(
        lower_graph(&gemv_graph, &[], &device, ContractionPrecision::F16Factors)
            .unwrap()
            .schedule,
        Schedule::Lanes {
            exchange: Exchange::Subgroup,
            ..
        }
    ));
}

#[test]
fn a_reduction_prologue_stays_inside_a_factor() {
    let (m, n) = (5, 16);
    let mut graph = Graph::new();
    graph
        .push(map(&[("x", 0)], ("sq", 1), n, Term::arg(0) * Term::arg(0)))
        .unwrap();
    graph
        .push(op(OpKind::Reduction(Reduction {
            op: ReduceOp::Sum,
            order: ReduceOrder::Sequential,
            axis: 0,
            input: operand("sq", 1, &[n]),
            out: operand("ms", 2, &[1]),
            finish: Term::arg(0) / Term::lit(n as f32),
        })))
        .unwrap();
    // The mean broadcast over `x`: a zero stride.
    let broadcast = Operand::new("ms", &[n], Storage::strided(ParcelId(2), 0, &[0]));
    graph
        .push(op(OpKind::Map(Map {
            shape: vec![n],
            inputs: vec![operand("x", 0, &[n]), broadcast],
            outputs: vec![(
                operand("xn", 3, &[n]),
                Term::arg(0) * (Term::arg(1) + Term::lit(1e-5)).sqrt().recip(),
            )],
        })))
        .unwrap();
    graph.push(gemv(["W", "xn", "y"], [4, 3, 5], m, n)).unwrap();
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, n)),
            (1, vec![0.0; n as usize]),
            (2, vec![0.0]),
            (3, vec![0.0; n as usize]),
            (4, data(2, m * n)),
            (5, vec![0.0; m as usize]),
        ]),
    );

    let structure = graph.structure();
    let [c] = &structure.contractions[..] else {
        panic!("one contraction: {structure}");
    };
    assert!(matches!(c.lhs, Term::Read { .. }));
    assert_eq!(c.rhs.reductions().len(), 1, "the norm is the rhs prologue");
    // The normalized input does not vary with the output row, and its scale does not
    // vary with the summed index either.
    let rows = c.rhs.invariants(&c.domain);
    assert!(rows.len() == 1 && rows[0].term.alpha_eq(&c.rhs), "{rows:?}");
    let scale = c.rhs.invariants(&[c.summed[0].0]);
    assert!(scale.len() == 1 && scale[0].free.is_empty(), "{scale:?}");
    // The square and normalized input, the scalar mean, and the product's lanes over
    // its five rows run side by side: three parts of one kernel.
    let lowered = lower(graph.region(), &[]).unwrap();
    assert_eq!(lowered.parts, 3);
    // The scale depends on no index, so each thread of the product computes it once
    // before its loop, rather than once per term: besides the product's own loop and
    // its lane exchange, one loop over `x` in each part.
    let slang = source(&lowered);
    assert_eq!(slang.matches("while (").count(), 5, "{slang}");
    assert_eq!(slang.matches("sqrt(").count(), 2, "{slang}");

    // Reassociation may compute the scale's reduction once per workgroup. Exact
    // lowering above keeps a sequential loop on every thread.
    let relaxed = source(&lower_graph_relaxed(&graph, &[], &Target::default(), ContractionPrecision::Exact).unwrap());
    assert!(relaxed.contains("GroupMemoryBarrierWithGroupSync"), "{relaxed}");
    assert!(
        relaxed.contains("+ 128)"),
        "the partials stride by the workgroup: {relaxed}"
    );
    assert!(
        !slang.contains("+ 128)"),
        "exact lowering keeps the sequential step: {slang}"
    );
}

#[test]
fn tanh_and_sigmoid_lower_to_stable_helpers() {
    let n = 4;
    let mut graph = Graph::new();
    graph
        .push(map(&[("x", 0)], ("y", 1), n, Term::unary(UnaryOp::Tanh, Term::arg(0))))
        .unwrap();
    graph
        .push(map(
            &[("y", 1)],
            ("z", 2),
            n,
            Term::unary(UnaryOp::Sigmoid, Term::arg(0)),
        ))
        .unwrap();
    let inputs = vec![0.0, 0.5, -4.0, 30.0];
    assert_sequential(
        &graph,
        &env(&[
            (0, inputs.clone()),
            (1, vec![0.0; n as usize]),
            (2, vec![0.0; n as usize]),
        ]),
    );
    let slang = source(&lower(graph.region(), &[]).unwrap());
    assert!(slang.contains("goldy_tanh("), "{slang}");
    assert!(slang.contains("goldy_sigmoid("), "{slang}");
    let y = run(
        &graph.ops()[0].expand().unwrap().region,
        &env(&[(0, inputs.clone()), (1, vec![0.0; n as usize])]),
    );
    let got = y.parcels.get(&ParcelId(1)).unwrap();
    assert_eq!(got[0], 0.0);
    assert!(got[1] > 0.4 && got[1] < 0.5, "{}", got[1]);
    assert_eq!(got[3], 1.0, "tanh(30) saturates");
}

#[test]
fn a_short_gemv_feeds_the_next_with_both_lane_orders() {
    let (m, r, k) = (8u32, 4u32, 40u32);
    let mut graph = Graph::new();
    graph.push(gemv(["A", "x", "y"], [0, 1, 2], r, k)).unwrap();
    graph.push(gemv(["B", "y", "z"], [3, 2, 4], m, r)).unwrap();
    let lowered = lower(graph.region(), &[]).unwrap();
    assert!(matches!(lowered.schedule, Schedule::Lanes { lanes: 32, .. }));
    let slang = source(&lowered);
    assert!(slang.contains("groupshared"), "{slang}");
    assert!(slang.matches("GroupMemoryBarrierWithGroupSync").count() >= 2, "{slang}");
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, r * k)),
            (1, data(2, k)),
            (2, vec![0.0; r as usize]),
            (3, data(3, m * r)),
            (4, vec![0.0; m as usize]),
        ]),
    );
}

#[test]
fn two_chains_share_one_kernel() {
    let (m, r, k) = (8u32, 4u32, 16u32);
    let mut graph = Graph::new();
    graph.push(gemv(["A", "x", "p"], [0, 1, 2], r, k)).unwrap();
    graph.push(gemv(["D", "x", "q"], [3, 1, 4], r, k)).unwrap();
    graph.push(gemv(["B", "p", "u"], [5, 2, 6], m, r)).unwrap();
    graph.push(gemv(["C", "q", "v"], [7, 4, 8], m, r)).unwrap();
    graph
        .push(map(&[("u", 6), ("v", 8)], ("z", 9), m, Term::arg(0) + Term::arg(1)))
        .unwrap();
    let lowered = lower(graph.region(), &[]).unwrap();
    let slang = source(&lowered);
    assert!(slang.matches("groupshared float").count() >= 2, "{slang}");
    assert_sequential(
        &graph,
        &env(&[
            (0, data(1, r * k)),
            (1, data(2, k)),
            (2, vec![0.0; r as usize]),
            (3, data(3, r * k)),
            (4, vec![0.0; r as usize]),
            (5, data(4, m * r)),
            (6, vec![0.0; m as usize]),
            (7, data(5, m * r)),
            (8, vec![0.0; m as usize]),
            (9, vec![0.0; m as usize]),
        ]),
    );
}

#[test]
fn a_chain_of_256_lowers_and_257_does_not() {
    let mut ok = Graph::new();
    ok.push(gemv(["A", "x", "y"], [0, 1, 2], 256, 4)).unwrap();
    ok.push(gemv(["B", "y", "z"], [3, 2, 4], 4, 256)).unwrap();
    assert!(lower(ok.region(), &[]).is_ok());
    let mut graph = Graph::new();
    graph.push(gemv(["A", "x", "y"], [0, 1, 2], 257, 4)).unwrap();
    graph.push(gemv(["B", "y", "z"], [3, 2, 4], 4, 257)).unwrap();
    assert!(lower(graph.region(), &[]).is_err());
}

#[test]
fn a_long_vector_between_gemvs_is_not_one_kernel() {
    let (m, r, k) = (4u32, 257u32, 4u32);
    let mut graph = Graph::new();
    graph.push(gemv(["A", "x", "y"], [0, 1, 2], r, k)).unwrap();
    graph.push(gemv(["B", "y", "z"], [3, 2, 4], m, r)).unwrap();
    assert!(lower(graph.region(), &[]).is_err());
}
