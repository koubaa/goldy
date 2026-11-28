//! Runs [`chains`] where a GPU backend and tensors are built in; elsewhere there is
//! nothing to run, and the target still links its own `main`.

#[cfg(all(feature = "gpu", feature = "tensor"))]
#[path = "chains/semantic.rs"]
mod chains;

fn main() {
    #[cfg(all(feature = "gpu", feature = "tensor"))]
    chains::main();
}
