//! Dense tensor algebra over Goldy parcels.
//!
//! This feature owns concrete shapes, dtypes, strides, views, broadcasting, and
//! general tensor operations. It records into the existing [`crate::Scheme`] —
//! there is no second scheduler. Autograd, modules, optimizers, model formats,
//! RMSNorm, RoPE, sequence mix, and cache policy are **out of scope**.
//!
//! Views are metadata lenses: they never mint a new ownership identity. Binding a
//! view claims a conservative buffer-range envelope (or the parent buffer) so
//! aliases remain visible to Goldy, while the shader bindless slot is the parent
//! parcel's — or, for a buffer past [`crate::Runtime::storage_binding_range`], the
//! window of it the view starts in, with the view's offsets counted from that window.

pub(crate) mod bind;
mod dtype;
mod kernels;
mod layout;
mod matmul;
mod ops;
mod semantic;
mod shape;
mod view;

#[cfg(test)]
mod contract;

pub use dtype::TensorDType;
pub use layout::{GoldyTensorLayout, TensorLayout};
pub use matmul::BlockScaled;
pub use ops::{ScatterMode, TensorKernels, TensorRecorder, TensorScalar};
pub use shape::TensorShape;
pub use view::{Tensor, TensorView};

/// Maximum supported tensor rank (concrete extents only).
pub const MAX_TENSOR_RANK: usize = 4;
