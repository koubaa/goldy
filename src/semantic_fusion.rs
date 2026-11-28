//! Semantic fusion: recorded operations described as tensor algebra, and runs of them
//! synthesized as one kernel.
//!
//! An operation whose meaning Goldy knows records a [`SemanticSite`] beside its node: a
//! named [`Op`] over the parcels it binds, in which tensor views are storage maps. A
//! matrix product is a [`Contraction`] whose axes carry their roles, so its structure
//! survives composition. Automatic fusion (`fusion_plan.rs`) composes adjacent sites in
//! a [`Graph`], which forwards what one site stores to the later sites that read it, and
//! lowers the composition to one kernel with [`algebra::lower_graph`], choosing among
//! the schedules the device's [`Target`] offers. Each lifted reduction names the
//! association its recorded kernel uses and lowering reproduces it, so the synthesized
//! kernel stores what the recorded sequence stores, bit for bit, unless the scheme
//! admits [`ContractionPrecision::F16Factors`] and a contraction runs on matrix units,
//! or selects [`crate::ArithmeticPolicy::Relaxed`]. Where the device's compiler may
//! fuse operations the recorded kernels round apart ([`Target::contraction`], from
//! [`crate::RuntimeCapabilities::fp_contraction`]), a composition it exposes has no
//! such kernel, and its run stays unfused.
//!
//! Sites name whole buffers. A view's offset and strides are relative to its buffer, and
//! the kernel binds the buffer's own descriptor, as the recorded kernels do. Nothing
//! lifted binds a scheme temporary, so every value a site stores stays an output.
//!
//! An authored dispatch can be stated as the operations that compute what it stores (a
//! [`Description`]). A region takes every one of its sites or none, and does not store
//! the buffers only the description writes. A description that reassociates what the
//! dispatch computes joins a region under [`crate::ArithmeticPolicy::Relaxed`] or a
//! reassociating [`ContractionPrecision`]. One that the device may compute with fewer
//! roundings than its operations state ([`description_contracts`]) joins none under
//! [`crate::ArithmeticPolicy::MatchRecorded`].

use crate::backend::BufferHandle;
use crate::fusion_plan::{KernelSite, SiteArg};
use crate::kernel::LIMITS;
use crate::ops::matmul::{MatMulDType, MatMulFallback, MatMulOperand};
use crate::ops::matmul_kernel::GEMV_ORDER;
use crate::ops::MatMulDesc;
use crate::parcel::Parcel;
use crate::task_graph::{DispatchDim, NodeKind, ResourceBinding, ResourceId, TaskNode, TransientId};
use crate::types::ResourceAccess;
use goldy_shader_ir::algebra::{
    self, Affine, BinaryOp, Contraction, ContractionPrecision, Encoding, Graph, IndexSource, IndexVar, Lowered, Map,
    Op, OpKind, Operand, Params, ParcelId, ReduceOrder, Role, Storage, Sym, Target, Term, UnaryOp,
};
use goldy_shader_ir::{
    BinOp, BuiltinFn, ElementType, Expr, FusionRejection, KernelDef, KernelId, ParamCategory, ScalarType, Stmt,
    UnaryOp as IrUnaryOp,
};
use std::collections::{HashMap, HashSet};

/// Storage identity of a parcel a semantic site reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SiteResource {
    Buffer(BufferHandle),
    Temporary(u32),
}

/// A buffer or scheme-local temporary a semantic site reads or writes, with its
/// whole-buffer descriptors when backed by a retained buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SiteParcel {
    pub(crate) resource: SiteResource,
    pub(crate) srv: Option<u32>,
    pub(crate) uav: Option<u32>,
}

impl SiteParcel {
    /// `parcel`, if it is a whole buffer.
    pub(crate) fn of(parcel: &Parcel) -> Option<Self> {
        let ResourceId::Buffer(buffer) = parcel.resource_id() else {
            return None;
        };
        Some(Self {
            resource: SiteResource::Buffer(buffer),
            srv: parcel.resource_index(ResourceAccess::Read),
            uav: parcel.resource_index(ResourceAccess::Write),
        })
    }

    /// Scheme-local temporary `id`.
    pub(crate) fn temporary(id: u32) -> Self {
        Self {
            resource: SiteResource::Temporary(id),
            srv: None,
            uav: None,
        }
    }
}

/// What a recorded node computes, as a named tensor operation.
#[derive(Debug, Clone)]
pub(crate) struct SemanticSite {
    /// The `ParcelId(i)` of its operands is `parcels[i]`.
    pub(crate) op: Op,
    pub(crate) parcels: Vec<SiteParcel>,
    /// Where each index parameter's value is read, by parameter.
    pub(crate) sources: Vec<IndexSource>,
    /// What each scalar parameter binds, by parameter.
    pub(crate) scalars: Vec<SiteScalar>,
    /// Whether `op` sums in the association the recorded node does. A library product
    /// sums in its own, so its site joins a region only under a
    /// [`ContractionPrecision`] that lets contractions reassociate.
    pub(crate) exact: bool,
    /// Storage whose stores nothing outside the region observes: a fused region does
    /// not store them.
    pub(crate) private: Vec<SiteResource>,
}

/// What a scalar parameter of a [`SemanticSite`] binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SiteScalar {
    /// The value the node's user slot holds when the region is built.
    Slot(usize),
    /// A value fixed when the site was recorded, as f32 bits.
    #[cfg_attr(not(feature = "tensor"), allow(dead_code))]
    Bits(u32),
}

/// An authored dispatch stated as the tensor operations that compute what it stores.
///
/// A region takes either every site or none; outside a region the dispatch runs as
/// recorded. Scalars are fixed at the values the operations were recorded with.
#[derive(Debug, Clone)]
pub(crate) struct Description {
    pub(crate) sites: Vec<SemanticSite>,
    /// What the operations' dispatches bind on the sites' parcels, so a fused node also
    /// declares the buffers only the description uses.
    pub(crate) bindings: Vec<ResourceBinding>,
    /// Whether the dispatch computes the operations bit for bit; a site's own
    /// exactness is separate.
    pub(crate) exact: bool,
}

#[cfg(feature = "tensor")]
impl Description {
    /// The operations `ir` records, each with its site in `semantic`, describing
    /// `described`. `Err` names the first node without a site. Buffers `described` does
    /// not bind are private to the description. Without `exact`, the sites join a region
    /// only under [`crate::ArithmeticPolicy::Relaxed`] or a [`ContractionPrecision`] that
    /// lets contractions reassociate.
    ///
    /// With `exact`, the dispatch must also round where the operations store, so a
    /// compiler that may contract a product into a sum ([`Target::contraction`]) must
    /// not see one written in it: a description whose operations, composed, add a
    /// product joins no region on such a device under
    /// [`crate::ArithmeticPolicy::MatchRecorded`] ([`description_contracts`]).
    pub(crate) fn of(
        described: &TaskNode,
        ir: &crate::task_graph::GraphIR,
        semantic: &HashMap<u32, SemanticSite>,
        exact: bool,
    ) -> Result<Self, String> {
        let bound = |resource: SiteResource| {
            match resource {
            SiteResource::Buffer(buffer) => described.bindings.iter().any(|b| {
                matches!(b.resource, ResourceId::Buffer(h) | ResourceId::BufferRange { parent: h, .. } if h == buffer)
            }),
            SiteResource::Temporary(temp) => described
                .bindings
                .iter()
                .any(|b| b.resource == ResourceId::TransientBuffer(TransientId(temp))),
        }
        };
        let mut sites = Vec::with_capacity(ir.nodes.len());
        let mut bindings: Vec<ResourceBinding> = Vec::new();
        for (i, node) in ir.nodes.iter().enumerate() {
            let (Some(site), NodeKind::Dispatch { user_slots, .. }) = (semantic.get(&(i as u32)), &node.kind) else {
                return Err(node.label.to_string());
            };
            let mut site = site.clone();
            for scalar in &mut site.scalars {
                if let SiteScalar::Slot(slot) = *scalar {
                    *scalar = SiteScalar::Bits(*user_slots.get(slot).ok_or_else(|| node.label.to_string())?);
                }
            }
            site.private = site.parcels.iter().map(|p| p.resource).filter(|&r| !bound(r)).collect();
            for binding in &node.bindings {
                let parent = match binding.resource {
                    ResourceId::Buffer(buffer) | ResourceId::BufferRange { parent: buffer, .. } => {
                        SiteResource::Buffer(buffer)
                    }
                    ResourceId::TransientBuffer(TransientId(temp)) => SiteResource::Temporary(temp),
                    _ => continue,
                };
                if site.parcels.iter().any(|p| p.resource == parent) && !bindings.contains(binding) {
                    bindings.push(binding.clone());
                }
            }
            sites.push(site);
        }
        Ok(Self { sites, bindings, exact })
    }
}

/// A [`SemanticSite`] under construction.
#[derive(Default)]
pub(crate) struct SiteBuilder {
    params: Params,
    parcels: Vec<SiteParcel>,
    sources: Vec<IndexSource>,
    scalars: Vec<SiteScalar>,
}

impl SiteBuilder {
    pub(crate) fn parcel(&mut self, parcel: SiteParcel) -> ParcelId {
        let at = match self.parcels.iter().position(|p| p.resource == parcel.resource) {
            Some(at) => at,
            None => {
                self.parcels.push(parcel);
                self.parcels.len() - 1
            }
        };
        ParcelId(at as u32)
    }

    /// A scalar parameter bound by user slot `slot`.
    pub(crate) fn scalar(&mut self, name: &str, slot: usize) -> algebra::ScalarParam {
        self.scalars.push(SiteScalar::Slot(slot));
        self.params.scalar(name)
    }

    /// An index parameter in `range`, read from `source`.
    pub(crate) fn index_param(
        &mut self,
        name: &str,
        range: std::ops::Range<i64>,
        source: IndexSource,
    ) -> algebra::IndexParam {
        self.sources.push(source);
        self.params.index_param(name, range)
    }

    /// The site computing `kind`, if it is well formed.
    pub(crate) fn finish(self, kind: OpKind) -> Option<SemanticSite> {
        let op = Op::new(self.params, kind);
        op.expand().ok()?;
        Some(SemanticSite {
            op,
            parcels: self.parcels,
            sources: self.sources,
            scalars: self.scalars,
            exact: true,
            private: Vec::new(),
        })
    }
}

/// `C = op(A) @ op(B)` on the backend library, as a sequential contraction: a site that
/// states what the product is but not how the library sums it.
pub(crate) fn library_matmul(
    desc: &MatMulDesc,
    fallback: MatMulFallback,
    operands: [(&MatMulOperand, SiteParcel); 3],
) -> Option<SemanticSite> {
    use crate::ops::matmul::{packed_leading_dim, OperandKind};
    let kinds = [OperandKind::A, OperandKind::B, OperandKind::C];
    let packed = operands
        .iter()
        .zip(kinds)
        .all(|((o, _), kind)| o.leading_dim == packed_leading_dim(desc, kind));
    if !matches!(
        fallback,
        MatMulFallback::Gemm | MatMulFallback::GemvPanel | MatMulFallback::GemmRowPanel
    ) || !packed
    {
        return None;
    }
    let site = matmul(desc, MatMulFallback::Gemm, operands, None)?;
    Some(SemanticSite { exact: false, ..site })
}

/// `C = op(A) @ op(B)` as the stdlib kernel `fallback` computes it.
pub(crate) fn matmul(
    desc: &MatMulDesc,
    fallback: MatMulFallback,
    [(a, pa), (b, pb), (c, pc)]: [(&MatMulOperand, SiteParcel); 3],
    ids: Option<(&MatMulOperand, SiteParcel)>,
) -> Option<SemanticSite> {
    if !desc.requires_stdlib_identity_epilogue() {
        return None;
    }
    let (m, n, k) = (desc.m, desc.n, desc.k);
    let mut s = SiteBuilder::default();
    let (pa, pb, pc) = (s.parcel(pa), s.parcel(pb), s.parcel(pc));
    let operand = |name: &str, shape: &[u32], parcel, o: &MatMulOperand, strides: &[i64]| {
        let offset = i64::try_from(o.offset_elements).ok()?;
        Some(Operand::new(name, shape, Storage::strided(parcel, offset, strides)))
    };
    let contraction = match fallback {
        // y[i] = sum{s}(A[i, s] * x[s]), labels i and s.
        MatMulFallback::Gemv => {
            let ld = |o: &MatMulOperand| i64::from(o.leading_dim);
            Contraction {
                extents: vec![m, k],
                lhs: operand("A", &[m, k], pa, a, &[ld(a), 1])?,
                rhs: operand("x", &[k], pb, b, &[ld(b)])?,
                out: operand("y", &[m], pc, c, &[ld(c)])?,
                labels: [vec![0, 1], vec![1], vec![0]],
                order: GEMV_ORDER,
            }
        }
        // y[i] = sum{s}(A[i, s] * x[s]) over a packed BF16 `A`, summed as `gemv_bf16`
        // sums it: the same lanes as `gemv_f32`, each element widened as it is read.
        MatMulFallback::GemvBf16 if desc.index.is_none() => {
            let a_off = i64::try_from(a.offset_elements).ok()?;
            Contraction {
                extents: vec![m, k],
                lhs: Operand::new(
                    "A",
                    &[m, k],
                    Storage::strided(pa, a_off, &[i64::from(k), 1]).encoded(Encoding::Bf16),
                ),
                rhs: operand("x", &[k], pb, b, &[1])?,
                out: operand("y", &[m], pc, c, &[1])?,
                labels: [vec![0, 1], vec![1], vec![0]],
                order: GEMV_ORDER,
            }
        }
        // y[b, i] = sum{s}(A[idx(b), i, s] * x[b, s]), with idx(b) = indices[first + b].
        // `x_stride == 0` broadcasts one right-hand side. An index past `slabs` yields
        // a zero row, the same masked gather as `gemv_f32_indexed`, and as `gemv_bf16`
        // over one BF16 slab. Label 0 is the batch axis, which a fresh expansion binds
        // as `IndexVar::of_label(0)`.
        MatMulFallback::GemvIndexed | MatMulFallback::GemvBf16 if desc.n == 1 => {
            let index = desc.index?;
            let encoding = match desc.dtype {
                MatMulDType::F32 => Encoding::F32,
                MatMulDType::BF16 if index.batch == 1 => Encoding::Bf16,
                _ => return None,
            };
            if index.slabs == 0 || index.batch == 0 {
                return None;
            }
            let (index_op, indices) = ids?;
            let index_parcel = s.parcel(indices);
            let index_at = i64::try_from(index_op.offset_elements).ok()? + i64::from(index.first);
            // Label 0 of this contraction. `synthesize` shifts it into the composed region.
            let batch_axis = IndexVar::of_label(0);
            let slab = s.index_param(
                "slab",
                0..i64::from(index.slabs),
                IndexSource {
                    parcel: index_parcel,
                    element: Affine::constant(index_at) + Affine::from(batch_axis),
                    element_type: ElementType::U32,
                    add: 0,
                    modulus: None,
                    zero_if_outside: true,
                },
            );
            let row = i64::from(a.leading_dim);
            let base = Affine::sym(Sym::Param(slab)) * i64::from(index.slab_stride)
                + Affine::constant(i64::try_from(a.offset_elements).ok()?);
            let x_inner = i64::from(b.leading_dim);
            let y_inner = i64::from(c.leading_dim);
            let (x_shape, x_strides, x_labels): (Vec<u32>, Vec<i64>, Vec<usize>) = if index.x_stride == 0 {
                (vec![k], vec![x_inner], vec![2])
            } else {
                (
                    vec![index.batch, k],
                    vec![i64::from(index.x_stride), x_inner],
                    vec![0, 2],
                )
            };
            let y_off = i64::try_from(c.offset_elements).ok()?;
            let x_off = i64::try_from(b.offset_elements).ok()?;
            Contraction {
                extents: vec![index.batch, m, k],
                lhs: Operand::new(
                    "A",
                    &[index.batch, m, k],
                    Storage::strided(pa, base, &[0, row, 1]).encoded(encoding),
                ),
                rhs: Operand::new("x", &x_shape, Storage::strided(pb, x_off, &x_strides)),
                out: Operand::new(
                    "y",
                    &[index.batch, m],
                    Storage::strided(pc, y_off, &[y_inner * i64::from(m), y_inner]),
                ),
                labels: [vec![0, 1, 2], x_labels, vec![0, 1]],
                order: GEMV_ORDER,
            }
        }
        // C = A @ B over a packed BF16 `A`, one sequential sum per output as `gemm_bf16`.
        MatMulFallback::GemmBf16 if !desc.transpose_a && !desc.transpose_b && desc.index.is_none() => {
            let (n64, k64) = (i64::from(n), i64::from(k));
            let a_off = i64::try_from(a.offset_elements).ok()?;
            Contraction {
                extents: vec![m, n, k],
                lhs: Operand::new(
                    "A",
                    &[m, k],
                    Storage::strided(pa, a_off, &[k64, 1]).encoded(Encoding::Bf16),
                ),
                rhs: operand("B", &[k, n], pb, b, &[n64, 1])?,
                out: operand("C", &[m, n], pc, c, &[n64, 1])?,
                labels: [vec![0, 2], vec![2, 1], vec![0, 1]],
                order: ReduceOrder::Sequential,
            }
        }
        // Block-scaled factors decode through a shared scale the algebra cannot name.
        MatMulFallback::GemvBlock
        | MatMulFallback::GemvBf16
        | MatMulFallback::GemmBf16
        | MatMulFallback::GemvIndexed => {
            return None;
        }
        MatMulFallback::GemvPanel | MatMulFallback::GemmRowPanel => {
            let (lda, ldb, ldc) = (
                i64::from(a.leading_dim),
                i64::from(b.leading_dim),
                i64::from(c.leading_dim),
            );
            let a_strides = if desc.transpose_a { [1, lda] } else { [lda, 1] };
            let b_strides = if desc.transpose_b { [1, ldb] } else { [ldb, 1] };
            let order = match fallback {
                MatMulFallback::GemvPanel => GEMV_ORDER,
                _ => ReduceOrder::Sequential,
            };
            Contraction {
                extents: vec![m, n, k],
                lhs: operand("A", &[m, k], pa, a, &a_strides)?,
                rhs: operand("B", &[k, n], pb, b, &b_strides)?,
                out: operand("C", &[m, n], pc, c, &[ldc, 1])?,
                labels: [vec![0, 2], vec![2, 1], vec![0, 1]],
                order,
            }
        }
        MatMulFallback::Gemm => {
            let (m64, n64, k64) = (i64::from(m), i64::from(n), i64::from(k));
            let a_strides = if desc.transpose_a { [1, m64] } else { [k64, 1] };
            let b_strides = if desc.transpose_b { [1, k64] } else { [n64, 1] };
            Contraction {
                extents: vec![m, n, k],
                lhs: operand("A", &[m, k], pa, a, &a_strides)?,
                rhs: operand("B", &[k, n], pb, b, &b_strides)?,
                out: operand("C", &[m, n], pc, c, &[n64, 1])?,
                labels: [vec![0, 2], vec![2, 1], vec![0, 1]],
                order: ReduceOrder::Sequential,
            }
        }
    };
    s.finish(OpKind::Contraction(contraction))
}

/// A generated kernel whose body is a guarded pointwise store at the thread's own index,
/// `let i = global_id().x; if i < n { out[i] = f(x[i], ..); }`, dispatched in 1D.
///
/// `f` is f32 arithmetic over whole-buffer elements at `i`, f32 scalars and literals.
/// The extent is `n`, capped by the grid; an integer `n` is the value its user slot
/// holds now, which the region then depends on. A read after a store in the body sees
/// the stored value.
pub(crate) fn lift_kernel(site: &KernelSite, node: &TaskNode) -> Option<SemanticSite> {
    let NodeKind::Dispatch {
        resource_slots,
        user_slots,
        dispatch: DispatchDim::Direct { x, y: 1, z: 1 },
        ..
    } = &node.kind
    else {
        return None;
    };
    let def = site.kernel.definition.as_ref()?;
    let [wx, 1, 1] = site.kernel.workgroup_size else {
        return None;
    };
    let threads = x.checked_mul(wx)?;

    let mut s = SiteBuilder::default();
    let mut formals = HashMap::new();
    for (param, arg) in site.kernel.params.iter().zip(&site.args) {
        let formal = match (*arg, param.scalar) {
            (
                SiteArg::Resource {
                    resource: Some(ResourceId::Buffer(buffer)),
                    slot,
                    descriptor,
                },
                None,
            ) if !param.is_tensor
                && param.slang_type == ElementType::F32.slang_name()
                && matches!(
                    param.category,
                    ParamCategory::BufferRead | ParamCategory::BufferReadWrite | ParamCategory::BufferWrite
                ) =>
            {
                let bindless = *resource_slots.get(slot)?;
                let read = descriptor == ResourceAccess::Read;
                let parcel = s.parcel(SiteParcel {
                    resource: SiteResource::Buffer(buffer),
                    srv: read.then_some(bindless),
                    uav: (!read).then_some(bindless),
                });
                Formal::Buffer(parcel)
            }
            (
                SiteArg::Resource {
                    resource: Some(ResourceId::TransientBuffer(TransientId(temp))),
                    ..
                },
                None,
            ) if !param.is_tensor
                && param.slang_type == ElementType::F32.slang_name()
                && matches!(
                    param.category,
                    ParamCategory::BufferRead | ParamCategory::BufferReadWrite | ParamCategory::BufferWrite
                ) =>
            {
                Formal::Buffer(s.parcel(SiteParcel::temporary(temp)))
            }
            (SiteArg::Scalar { slot }, Some(ScalarType::F32)) => Formal::F32(slot),
            (SiteArg::Scalar { slot }, Some(ScalarType::U32 | ScalarType::I32)) => Formal::Int(*user_slots.get(slot)?),
            _ => return None,
        };
        formals.insert(param.name.as_str(), formal);
    }

    let (own, bound, body) = guarded_body(&def.body)?;
    let extent = match bound {
        Expr::Var(name) => match formals.get(name.as_str())? {
            Formal::Int(n) => *n,
            _ => return None,
        },
        Expr::LitU32(n) => *n,
        Expr::LitI32(n) => u32::try_from(*n).ok()?,
        _ => return None,
    }
    .min(threads);
    if extent == 0 {
        return None;
    }

    let mut lift = Lift {
        site: s,
        formals,
        own,
        locals: HashMap::new(),
        inputs: Vec::new(),
        stores: Vec::new(),
        scalars: HashMap::new(),
    };
    for stmt in body {
        lift.stmt(stmt)?;
    }
    let Lift {
        site: s,
        inputs,
        stores,
        ..
    } = lift;
    if stores.is_empty() {
        return None;
    }
    let operand = |prefix: &str, parcel: ParcelId| {
        Operand::new(
            &format!("{prefix}{}", parcel.0),
            &[extent],
            Storage::strided(parcel, 0, &[1]),
        )
    };
    s.finish(OpKind::Map(Map {
        shape: vec![extent],
        inputs: inputs.into_iter().map(|p| operand("x", p)).collect(),
        outputs: stores.into_iter().map(|(p, term)| (operand("p", p), term)).collect(),
    }))
}

/// `(i, n, body)` of `let i = global_id().x;` followed by `if i < n { body }` or by
/// `if i >= n { return; } body`.
fn guarded_body(stmts: &[Stmt]) -> Option<(&str, &Expr, &[Stmt])> {
    let stmts = match stmts {
        [rest @ .., Stmt::Return { value: None }] => rest,
        _ => stmts,
    };
    let [Stmt::Let {
        name,
        mutable: false,
        init,
        ..
    }, Stmt::If {
        cond: Expr::Binary { op, left, right },
        then_body,
        else_body: None,
    }, rest @ ..] = stmts
    else {
        return None;
    };
    if !is_global_x(init) || !matches!(&**left, Expr::Var(v) if v == name) {
        return None;
    }
    match (op, then_body.as_slice(), rest) {
        (BinOp::Lt, body, []) => Some((name, right, body)),
        (BinOp::Ge, [Stmt::Return { value: None }], body) => Some((name, right, body)),
        _ => None,
    }
}

fn is_global_x(expr: &Expr) -> bool {
    match expr {
        Expr::Field { base, field } => {
            field == "x"
                && matches!(
                    &**base,
                    Expr::Call {
                        func: BuiltinFn::GlobalId,
                        ..
                    }
                )
        }
        Expr::Cast { expr, ty } => ty == "uint" && is_global_x(expr),
        _ => false,
    }
}

#[derive(Clone, Copy)]
enum Formal {
    Buffer(ParcelId),
    /// An f32 scalar in this user slot.
    F32(usize),
    /// An integer scalar and the value its slot holds.
    Int(u32),
}

struct Lift<'a> {
    site: SiteBuilder,
    formals: HashMap<&'a str, Formal>,
    own: &'a str,
    locals: HashMap<&'a str, Term>,
    /// The parcels read before any store to them, by argument position.
    inputs: Vec<ParcelId>,
    /// Each stored parcel's latest value over the arguments, in first-store order.
    stores: Vec<(ParcelId, Term)>,
    scalars: HashMap<usize, algebra::ScalarParam>,
}

impl<'a> Lift<'a> {
    fn stmt(&mut self, stmt: &'a Stmt) -> Option<()> {
        match stmt {
            Stmt::Let { name, init, .. } if name != self.own => {
                let term = self.expr(init)?;
                self.locals.insert(name, term);
            }
            Stmt::Assign {
                target: Expr::Var(name),
                value,
            } if self.locals.contains_key(name.as_str()) => {
                let term = self.expr(value)?;
                self.locals.insert(name, term);
            }
            Stmt::Assign { target, value } => {
                let parcel = self.element(target)?;
                let term = self.expr(value)?;
                match self.stores.iter_mut().find(|(p, _)| *p == parcel) {
                    Some(store) => store.1 = term,
                    None => self.stores.push((parcel, term)),
                }
            }
            _ => return None,
        }
        Some(())
    }

    /// The parcel `expr` indexes at the thread's own index.
    fn element(&self, expr: &Expr) -> Option<ParcelId> {
        let Expr::Index { base, index } = expr else {
            return None;
        };
        let (Expr::Var(base), Expr::Var(index)) = (&**base, &**index) else {
            return None;
        };
        if index != self.own || self.locals.contains_key(base.as_str()) {
            return None;
        }
        match self.formals.get(base.as_str())? {
            Formal::Buffer(parcel) => Some(*parcel),
            _ => None,
        }
    }

    fn expr(&mut self, expr: &Expr) -> Option<Term> {
        Some(match expr {
            Expr::LitF32(v) => Term::lit(*v),
            Expr::Var(name) => match self.locals.get(name.as_str()) {
                Some(term) => term.clone(),
                None => match *self.formals.get(name.as_str())? {
                    Formal::F32(slot) => {
                        let site = &mut self.site;
                        let param = *self.scalars.entry(slot).or_insert_with(|| site.scalar(name, slot));
                        Term::scalar(param)
                    }
                    _ => return None,
                },
            },
            Expr::Index { .. } => {
                let parcel = self.element(expr)?;
                if let Some((_, stored)) = self.stores.iter().find(|(p, _)| *p == parcel) {
                    return Some(stored.clone());
                }
                let arg = match self.inputs.iter().position(|p| *p == parcel) {
                    Some(arg) => arg,
                    None => {
                        self.inputs.push(parcel);
                        self.inputs.len() - 1
                    }
                };
                Term::arg(arg)
            }
            Expr::Binary { op, left, right } => {
                let op = match op {
                    BinOp::Add => BinaryOp::Add,
                    BinOp::Sub => BinaryOp::Sub,
                    BinOp::Mul => BinaryOp::Mul,
                    BinOp::Div => BinaryOp::Div,
                    _ => return None,
                };
                Term::binary(op, self.expr(left)?, self.expr(right)?)
            }
            Expr::Unary {
                op: IrUnaryOp::Neg,
                expr,
            } => Term::unary(UnaryOp::Neg, self.expr(expr)?),
            Expr::Call { func, args } => match (func, args.as_slice()) {
                (BuiltinFn::Min, [a, b]) => Term::binary(BinaryOp::Min, self.expr(a)?, self.expr(b)?),
                (BuiltinFn::Max, [a, b]) => Term::binary(BinaryOp::Max, self.expr(a)?, self.expr(b)?),
                (BuiltinFn::ExactAdd, [a, b]) => Term::unary(
                    UnaryOp::Round,
                    Term::binary(BinaryOp::Add, self.expr(a)?, self.expr(b)?),
                ),
                (BuiltinFn::ExactSub, [a, b]) => Term::unary(
                    UnaryOp::Round,
                    Term::binary(BinaryOp::Sub, self.expr(a)?, self.expr(b)?),
                ),
                (BuiltinFn::ExactMul, [a, b]) => Term::unary(
                    UnaryOp::Round,
                    Term::binary(BinaryOp::Mul, self.expr(a)?, self.expr(b)?),
                ),
                (BuiltinFn::ExactDiv, [a, b]) => Term::unary(
                    UnaryOp::Round,
                    Term::binary(BinaryOp::Div, self.expr(a)?, self.expr(b)?),
                ),
                (
                    f @ (BuiltinFn::ExactSqrt
                    | BuiltinFn::ExactExp
                    | BuiltinFn::ExactLog
                    | BuiltinFn::ExactSin
                    | BuiltinFn::ExactCos),
                    [a],
                ) => {
                    let op = match f {
                        BuiltinFn::ExactSqrt => UnaryOp::Sqrt,
                        BuiltinFn::ExactExp => UnaryOp::Exp,
                        BuiltinFn::ExactLog => UnaryOp::Log,
                        BuiltinFn::ExactSin => UnaryOp::Sin,
                        _ => UnaryOp::Cos,
                    };
                    Term::unary(UnaryOp::Round, Term::unary(op, self.expr(a)?))
                }
                (f, [a]) => {
                    let op = match f {
                        BuiltinFn::Abs => UnaryOp::Abs,
                        BuiltinFn::Sqrt => UnaryOp::Sqrt,
                        BuiltinFn::Exp => UnaryOp::Exp,
                        BuiltinFn::Log => UnaryOp::Log,
                        BuiltinFn::Sin => UnaryOp::Sin,
                        BuiltinFn::Cos => UnaryOp::Cos,
                        BuiltinFn::Tanh => UnaryOp::Tanh,
                        BuiltinFn::Sigmoid => UnaryOp::Sigmoid,
                        _ => return None,
                    };
                    Term::unary(op, self.expr(a)?)
                }
                _ => return None,
            },
            _ => return None,
        })
    }
}

/// A run of semantic sites composed and lowered to one kernel.
pub(crate) struct SemanticProgram {
    pub(crate) def: KernelDef,
    pub(crate) lowered: Lowered,
    /// `ParcelId(i)` of the composed region is `parcels[i]`.
    pub(crate) parcels: Vec<SiteParcel>,
    /// Per scalar parameter of the composed region: the constituent, counted in
    /// recorded nodes from the run's first, and what it binds there.
    pub(crate) scalars: Vec<(usize, SiteScalar)>,
    /// The constituents' operations, composed; operands are named `p{parcel}`.
    pub(crate) graph: Graph,
    /// Scheme-local temporaries demoted into registers within this region.
    pub(crate) elided_temporaries: HashSet<u32>,
}

impl SemanticProgram {
    pub(crate) fn id(&self) -> KernelId {
        self.def.id()
    }

    /// Inputs that read a value an earlier constituent defines rather than storage.
    pub(crate) fn forwarded(&self) -> usize {
        self.graph.edges().len()
    }

    /// Scheme-local temporaries elided into registers.
    pub(crate) fn elided(&self) -> usize {
        self.elided_temporaries.len()
    }

    /// The composition's contractions with their prologues and epilogues, one per line.
    pub(crate) fn structure(&self) -> String {
        self.graph.structure().to_string()
    }

    /// Each synthesized scalar parameter's origin, `constituent:slot` or
    /// `constituent:bits`.
    pub(crate) fn scalar_origins(&self) -> Vec<String> {
        self.lowered
            .scalars
            .iter()
            .map(|s| match self.scalars[s.index()] {
                (k, SiteScalar::Slot(slot)) => format!("{k}:slot{slot}"),
                (k, SiteScalar::Bits(bits)) => format!("{k}:{bits:#010x}"),
            })
            .collect()
    }
}

/// What `device` offers semantic fusion.
pub(crate) fn target(device: &crate::Runtime) -> Target {
    let caps = device.capabilities();
    Target {
        subgroup: caps.subgroup_width,
        matrix: caps.matrix_multiply,
        contraction: caps.fp_contraction,
    }
}

/// `sites`, in execution order, composed into one graph.
struct Composition {
    graph: Graph,
    /// `ParcelId(i)` of the graph is `parcels[i]`.
    parcels: Vec<SiteParcel>,
    sources: Vec<IndexSource>,
    scalars: Vec<(usize, SiteScalar)>,
    /// Each site's operation on the graph's parcels.
    ops: Vec<algebra::Op>,
    /// Scheme-local temporaries eligible for speculative register elision during lowering.
    candidate_temporaries: Vec<(ParcelId, u32)>,
}

fn compose(sites: &[(usize, &SemanticSite)], local_temporaries: &HashSet<u32>) -> Result<Composition, FusionRejection> {
    let mut parcels: Vec<SiteParcel> = Vec::new();
    let mut graph = Graph::default();
    let mut sources = Vec::new();
    let mut scalars = Vec::new();
    let mut ops = Vec::with_capacity(sites.len());
    for (k, &(node, site)) in sites.iter().enumerate() {
        let map: Vec<ParcelId> = site
            .parcels
            .iter()
            .map(|p| match parcels.iter_mut().position(|q| q.resource == p.resource) {
                Some(at) => {
                    let q = &mut parcels[at];
                    q.srv = q.srv.or(p.srv);
                    q.uav = q.uav.or(p.uav);
                    ParcelId(at as u32)
                }
                None => {
                    parcels.push(*p);
                    ParcelId(parcels.len() as u32 - 1)
                }
            })
            .collect();
        let mut op = site.op.clone();
        op.map_parcels(|p| map[p.0 as usize]);
        op.rename_operands(|o| format!("p{}", o.storage.parcel.0));
        let shift = graph.region().index_count();
        sources.extend(site.sources.iter().map(|s| IndexSource {
            parcel: map[s.parcel.0 as usize],
            element: s.element.rename(&|sym| match sym {
                Sym::Index(v) => Sym::Index(IndexVar::of_label(v.index() + shift)),
                other => other,
            }),
            element_type: s.element_type,
            add: s.add,
            modulus: s.modulus,
            zero_if_outside: s.zero_if_outside,
        }));
        scalars.extend(site.scalars.iter().map(|&scalar| (node, scalar)));
        graph.push(op.clone()).map_err(|e| FusionRejection::Semantic {
            stage: k,
            reason: e.to_string(),
        })?;
        ops.push(op);
    }
    if graph.ops().is_empty() {
        return Err(FusionRejection::Empty);
    }
    let mut candidate_temporaries = Vec::new();
    for (at, parcel) in parcels.iter().enumerate() {
        let pid = ParcelId(at as u32);
        if sites.iter().any(|(_, s)| s.private.contains(&parcel.resource)) {
            graph.demote(pid);
            continue;
        }
        if let SiteResource::Temporary(temp) = parcel.resource {
            let read_from_storage = graph
                .region()
                .values()
                .any(|(_, v)| v.role == Role::Input && v.storage.as_ref().is_some_and(|s| s.parcel == pid));
            if local_temporaries.contains(&temp) && !read_from_storage {
                candidate_temporaries.push((pid, temp));
            }
        }
    }
    Ok(Composition {
        graph,
        parcels,
        sources,
        scalars,
        ops,
        candidate_temporaries,
    })
}

/// The first site whose own arithmetic `contraction` exposes when every operation
/// rounds its result; the last site when only the composition does.
fn contracted_stage(ops: &[algebra::Op], contraction: algebra::FpContraction) -> usize {
    ops.iter()
        .position(|op| {
            let mut alone = Graph::default();
            alone.push(op.clone()).is_ok() && algebra::contracted_output(alone.region(), contraction, true).is_some()
        })
        .unwrap_or(ops.len().saturating_sub(1))
}

/// Whether one kernel computing all of `description` as written may contract it on
/// `target`, unlike the composition fusion would round. Products its sites round as
/// results are kernel-internal there, so they count as unrounded.
pub(crate) fn description_contracts(description: &Description, target: &Target) -> bool {
    let sites: Vec<(usize, &SemanticSite)> = description.sites.iter().map(|s| (0, s)).collect();
    compose(&sites, &HashSet::new())
        .is_ok_and(|c| algebra::contracted_output(c.graph.region(), target.contraction, false).is_some())
}

/// Compose `sites`, in execution order, and lower the composition to one kernel for
/// `target`, rounding contractions no more than `precision` admits. Each site comes with
/// the position of the node it describes in the run.
pub(crate) fn synthesize(
    sites: &[(usize, &SemanticSite)],
    local_temporaries: &HashSet<u32>,
    target: &Target,
    precision: ContractionPrecision,
    arithmetic: crate::ArithmeticPolicy,
    resource_limit: usize,
) -> Result<SemanticProgram, FusionRejection> {
    let Composition {
        graph: base_graph,
        parcels,
        sources,
        scalars,
        ops,
        candidate_temporaries,
    } = compose(sites, local_temporaries)?;
    let lower_graph = |g: &Graph| match arithmetic {
        crate::ArithmeticPolicy::MatchRecorded => algebra::lower_graph(g, &sources, target, precision),
        crate::ArithmeticPolicy::Relaxed => algebra::lower_graph_relaxed(g, &sources, target, precision),
    };
    let map_lower_err = |e: algebra::LowerError| match e {
        algebra::LowerError::Contraction { .. } => FusionRejection::Contraction {
            stage: sites[contracted_stage(&ops, target.contraction)].0,
        },
        e => FusionRejection::Semantic {
            stage: sites.len() - 1,
            reason: e.to_string(),
        },
    };
    let (graph, lowered, elided_temporaries) = if candidate_temporaries.is_empty() {
        let lowered = lower_graph(&base_graph).map_err(map_lower_err)?;
        (base_graph, lowered, HashSet::new())
    } else {
        let mut all_graph = base_graph.clone();
        let mut all_elided = HashSet::new();
        for &(pid, temp) in &candidate_temporaries {
            if all_graph.demote(pid) > 0 {
                all_elided.insert(temp);
            }
        }
        match lower_graph(&all_graph) {
            Ok(lowered) => (all_graph, lowered, all_elided),
            Err(_) => {
                // Keep any temporary whose demotion would break schedule lowering (such as
                // an indexed-gather contraction output whose batch axis feeds an IndexSource),
                // while still eliding every other temporary in the region.
                let mut best_lowered = lower_graph(&base_graph).map_err(map_lower_err)?;
                let mut best_graph = base_graph;
                let mut elided = HashSet::new();
                for (pid, temp) in candidate_temporaries {
                    let mut trial = best_graph.clone();
                    if trial.demote(pid) > 0 {
                        if let Ok(lowered) = lower_graph(&trial) {
                            best_graph = trial;
                            best_lowered = lowered;
                            elided.insert(temp);
                        }
                    }
                }
                (best_graph, best_lowered, elided)
            }
        }
    };
    if lowered.parcels.len() > resource_limit {
        return Err(FusionRejection::ResourceLimit {
            count: lowered.parcels.len(),
            max: resource_limit,
        });
    }
    if lowered.scalars.len() > LIMITS.scalars {
        return Err(FusionRejection::ScalarLimit {
            count: lowered.scalars.len(),
            max: LIMITS.scalars,
        });
    }
    if lowered.workgroup_bytes > LIMITS.workgroup_bytes {
        return Err(FusionRejection::WorkgroupMemory {
            bytes: lowered.workgroup_bytes,
            max: LIMITS.workgroup_bytes,
        });
    }
    let def = goldy_shader_ir::emit_canonical_compute_source(&lowered.kernel);
    Ok(SemanticProgram {
        def,
        lowered,
        parcels,
        scalars,
        graph,
        elided_temporaries,
    })
}
