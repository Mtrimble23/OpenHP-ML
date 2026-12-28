# OpenHP-ML architecture

OpenHP-ML is a high-performance machine-learning library: neural networks, tree ensembles, linear solvers, reinforcement learning. It is fast to evaluate, small in memory, and fast to train.

It is two languages with one rule between them: **C++ does the math, Rust decides what math to do, when, and where.** The C++ kernels are small, fast, and trust their inputs completely. Everything above them is Rust: tensors, memory, errors, threads, scheduling, models, and the public API. That's where the safety checks and the concurrency live.

## Scope: ML only

This library holds the machine-learning pieces and nothing domain-specific. It is to an application what PyTorch or scikit-learn is to an ML project.

- **In:** tensors, kernels, layers, activations, losses, optimizers, autograd, solvers, tree ensembles, RL building blocks, model saving and loading. All of it is optimized for evaluation speed, memory footprint and training speed.
- **Out:** finance and every other application domain. Payoffs, price paths, pricing models and exercise rules belong in the project that *uses* this library, which is a separate repository. For example, Deep Optimal Stopping (DOS) is an MLP with a custom loss here, and the stopping problem lives in the application. Least-squares Monte Carlo (LSM) is a `Regressor` here, and the Monte Carlo and exercise logic lives in the application.

A feature belongs here if it would be just as useful to someone with no interest in finance.

## Who owns what

| Part | Language | Where |
|---|---|---|
| Compute kernels (matmul, GEMV, later conv, histograms, ...) | C++ | `src/kernels/` |
| SIMD (NEON, AVX2) | C++ | inside the kernels: `src/kernels/cpu/simd.hpp` |
| GPU backends (CUDA, Metal) | C++ / CUDA / Objective-C++ | `src/kernels/cuda/`, `src/kernels/metal/` |
| Internal C API over the kernels | C++ (plain C interface) | `include/openhp/c/`, `src/capi/` |
| Raw FFI declarations | Rust | `crates/openhp-sys/` |
| Safe kernel wrappers | Rust | `crates/openhp/src/kernels.rs` |
| Tensor, memory, errors, ops | Rust | `crates/openhp/src/` |
| Thread pool, execution runtime | Rust | `crates/openhp/src/runtime/` |
| Splitting CPU work across threads | Rust | e.g. `crates/openhp/src/ops/gemv_parallel.rs` |
| Autograd, layers, losses, optimizers, models | Rust | planned |
| Public C API, for any language | Rust (`extern "C"`) | planned: `crates/openhp-capi/` |
| Python bindings | Rust (PyO3) | planned: `crates/openhp-python/` |
| Kernel tests (also run under sanitizers) | C++ | `tests/test_kernels.cpp` |
| Kernel benchmarks (vs BLAS; Eigen later) | C++ | `benchmarks/bench_kernels.cpp` |
| End-to-end benchmark programs | Rust | `crates/openhp/examples/`, later `benches/` |
| Benchmark harness: runs ours and other libraries, compares them | Python | planned: `benchmarks/` (e.g. `benchmarks/run.py`) |

```
     Python        C / C++ / Go / Julia / ...       Rust programs
        │                    │                           │
  ┌─────▼──────┐   ┌─────────▼──────────┐                │
  │ openhp-    │   │ openhp-capi (Rust) │                │
  │ python     │   │ stable public C ABI│                │
  │ (PyO3)     │   │ + generated header │                │
  └─────┬──────┘   └─────────┬──────────┘                │
  ┌─────▼────────────────────▼───────────────────────────▼──┐
  │ openhp (Rust): the whole library                        │
  │   Tensor · ops · autograd · layers · losses · optimizers│
  │   models · trees · RL · runtime (threads)               │
  │   kernels.rs: the only calls into C++                   │
  ├─────────────────────────────────────────────────────────┤
  │ openhp-sys (Rust): extern "C" declarations              │
  ├───────────────── internal C ABI ────────────────────────┤
  │ src/capi (C++): extern "C" wrappers                     │
  │ src/kernels (C++): single-threaded math                 │
  │ src/kernels/{cuda,metal}: GPU backends                  │
  └─────────────────────────────────────────────────────────┘
```

## Usable from any language

The first application will most likely be in Python, but nothing may tie the library to Python. Any language must be able to use it.

- **The Rust crate is the library.** Every feature is written once, in `openhp`, with a Rust API. Bindings are thin layers that translate types and errors. They never hold logic of their own, so every language gets the same behavior.
- **A stable public C ABI** (`crates/openhp-capi`) is the way in for every language: C, C++, Go, Julia, C#, Java, and also Python through `ctypes` or `cffi` if wanted. A header is generated from the Rust code. Its rules:
  - Objects (tensors, models, optimizers) are **opaque handles** made and freed by the library: `openhp_model_free(handle)`.
  - Every function returns a **status code**, and the message of the last error can be read separately. No Rust panic ever crosses the boundary: each entry point catches panics and turns them into an error code.
  - Plain C types only. Arrays are passed as pointer + shape + strides + dtype, and data is borrowed without copying where the layout allows it.
  - The header is **versioned**, and changes to it are additive.
- **Python bindings** (`crates/openhp-python`, with PyO3 and maturin) give Python an idiomatic API: classes, exceptions, and NumPy arrays in and out without copies. They are built on the Rust API directly, not on the C ABI, which keeps them thin and type-checked.
- **Zero-copy exchange** with other frameworks (NumPy, PyTorch, JAX) uses the DLPack standard, so tensors move between them without copies.
- This public C ABI is a different thing from the *internal* C ABI between Rust and the C++ kernels (`include/openhp/c/`). The internal one is private and can change at any time; applications never call it.

## Reusable building blocks

The library is built from general parts that every algorithm shares. Each piece is written once and reused, so a speedup or bug fix in one place helps every model. **Algorithms are recipes made of shared parts, not separate code paths.**

| Building block | What it is | Used by |
|---|---|---|
| `Tensor<T>` | n-dimensional array, generic over `f32` and `f64` | everything |
| Ops | element-wise ops with broadcasting, reductions, matmul (with transposes), conv; each defines its forward pass and its gradient once | all neural networks, solvers |
| Autograd | a reverse-mode tape over the ops; gradients are themselves differentiable (2nd order and higher) | every trained network; PINNs need input derivatives |
| `Module` trait | anything with parameters and a `forward`: `Linear`, `Conv1d`/`Conv2d`, `LstmCell`, `GruCell`, `BatchNorm`, `Dropout`, `Sequential` | MLP, DOS, DDQN, PINN, RNNs, CNNs, randomized NNs |
| Activations | ReLU, tanh, sigmoid, softplus, SiLU, ...: functions usable in any module | every network; RNN gates use sigmoid and tanh |
| `Loss` trait | MSE, Huber, cross-entropy, logistic, quantile, and custom losses. A loss gives its value for autograd, *and* per-sample gradients and Hessians for tree boosting | neural networks and GBDTs share one definition of each loss |
| `Optimizer` trait | SGD (with momentum), Adam, AdamW, plus gradient clipping and learning-rate schedules; works on any set of parameters | every trained network |
| `Initializer`, `Rng` | weight initialization and reproducible parallel random streams (uniform, normal) | networks, random forests, randomized NNs, RL exploration |
| `Regressor` / `Classifier` traits | `fit(X, y)`, `predict(X)` | least squares, ridge, randomized NNs, GBDT, random forest, an MLP wrapper: interchangeable, e.g. as the regression inside LSM |
| Linear solvers | Cholesky, QR, least squares, ridge | linear models, LSM, randomized NNs |
| Tree engine | feature binning, histograms, split search, flattened trees for fast batched prediction | GBDT and random forests share it |
| Data utilities | batching, shuffling, sequence windows, replay buffer | training loops, RNNs, DDQN |

How the target models are put together:

| Model | Built from |
|---|---|
| MLP | `Linear` + activations in a `Sequential`, any `Loss`, any `Optimizer` |
| Deep Optimal Stopping | MLPs + a custom `Loss`; large-batch training |
| LSM (the regression part) | any `Regressor`: least squares on basis features, or a tree or network |
| Randomized neural networks | a fixed random `Linear` + activation, then a ridge solve for the output layer |
| LSTM / GRU | `LstmCell` / `GruCell` modules (`Linear` + sigmoid/tanh), unrolled through time |
| CNN | `Conv1d`/`Conv2d`, pooling, activations, `Linear` |
| PINN | an MLP with smooth activations + autograd derivatives with respect to the inputs inside the loss |
| GBDT | tree engine + a `Loss`'s gradients and Hessians |
| Random forest | tree engine + bagging and feature subsampling |
| DDQN | an MLP Q-network, a target copy, replay buffer, Huber `Loss`, any `Optimizer` |

Rules that keep it reusable:

1. **Compose first, fuse second.** A new model is first built from existing ops and modules. A fused kernel (e.g. one LSTM step in one pass, or `Linear` + bias + activation) is added only as a speedup with identical results, and it is tested against the composed version.
2. **No model-specific code in shared parts.** `Linear` doesn't know whether it is in a DDQN or a PINN.
3. **Generic over precision.** Parts are written for `f32` and `f64` alike; research code often needs `f64`.
4. **Shapes and dtypes are checked in Rust, once, with clear errors**, before any kernel runs.

## Threads belong to Rust

The CPU kernels are single-threaded. Each one can work on a range: rows `r0..r1` of `y = A x`, or columns `c0..c1` of `y = x A`. Rust decides how to cut the work into ranges, and runs them on its thread pool. Three reasons:

1. **One owner for the cores.** Running many models at once (research experiments, for one) needs a single scheduler. That scheduler can choose 8 models on 1 thread each, or 1 model on 8 threads. Two thread pools, one in each language, would fight over the same cores.
2. **Microcontrollers have no threads.** The Pico 2 W runs the same kernels. Range kernels work everywhere, and threads are added only by Rust's `std` feature.
3. **Safety.** Thread code is where data races hide. Rust's compiler checks it: `Send`/`Sync`, and disjoint `&mut` slices for each thread.

GPU backends are the exception. CUDA and Metal launch their own threads inside the backend. Rust decides *what* to run on the GPU and *when*, not how the GPU splits it.

The thread pool (`runtime::ThreadPool`) is a persistent pool of workers. It runs a loop on the calling thread instead when the pool is busy, so many callers never deadlock or oversubscribe the cores. Its size comes from `OPENHP_NUM_THREADS`, or the number of cores if that's not set.

## Rules at the internal FFI boundary (Rust ↔ C++ kernels)

1. **Only plain C crosses.** No C++ classes, templates, `std::` types or references. Just pointers, sizes and numbers. `include/openhp/c/kernels.h` and `gpu.h` are the contract.
2. **Rust owns memory.** CPU kernels never allocate; they write into buffers Rust passes in. GPU backends will offer `alloc`/`free`/`copy` functions, and a Rust type calls `free` in its `Drop`.
3. **No exceptions or panics cross.** Kernels are `noexcept` and built with `-fno-exceptions`. Fallible C functions (the GPU ones, `include/openhp/c/gpu.h`) return a status code and a static reason string, which Rust turns into `openhp::Error`.
4. **C++ trusts, Rust checks.** Kernels don't validate anything. Every call goes through a safe wrapper in `crates/openhp/src/kernels.rs`, which asserts that the slices are long enough before calling. That file holds every `unsafe` call into C, each with a `// SAFETY:` comment.
5. **Outputs never overlap inputs.** The kernels assume it (`OPENHP_RESTRICT`). Rust's borrow rules guarantee it: a `&mut [f32]` can't alias a `&[f32]`.

## Builds

- **Rust (main path):** `cargo build`. `crates/openhp-sys/build.rs` compiles the C++ kernels with the `cc` crate, always at `-O3`, so debug Rust builds still have fast math. Features: `metal` (default on Apple), `cuda`, and `openhp-sys/avx2` on x86.
- **Pico 2 W:** `cargo build -p openhp --no-default-features --target thumbv8m.main-none-eabihf`. Without `std`, the crate is `no_std` + `alloc` and has no threads.
- **C++ kernels alone:** CMake, as described in `notes.txt`. It builds one library, `openhp_kernels`, for the kernel tests (with AddressSanitizer and UBSan, which see inside the C++ where Rust's tools can't), the kernel benchmarks, and the Pico firmware example in `examples/pico/`, which calls the kernels directly until the Rust `no_std` runtime runs there. On macOS it must use Apple Clang, not Homebrew GCC.

## Benchmarks

Benchmarks answer one question: how does OpenHP-ML compare with the libraries people already use? A **Python harness in `benchmarks/`** orchestrates every comparison, because Python is where those libraries live.

- **Our side:** the C++ kernel benchmarks and the Rust benchmark programs print their results as JSON (operation, shape, dtype, threads, time). The harness runs them and collects the output. Once the Python bindings exist (roadmap phase 7), it also calls the library directly from Python. That's how an application will use it, so it gets measured that way too.
- **Their side:** the harness runs the same operation, at the same sizes, dtypes and thread counts, in NumPy (and so BLAS), PyTorch, ONNX Runtime, scikit-learn, XGBoost and LightGBM, whichever fits the operation.
- **Fair comparisons:** same data, same precision, same number of threads, warm-up runs before timing, and several repeats with the median reported. The harness records the machine (CPU, GPU, core count, library versions) with each result, so numbers from the Mac and the 4070 machine can be compared without mixing them up.
- **Output:** a table per operation and an optional chart, saved with the raw JSON, so a later run can show whether a change made things faster or slower.
- **Also correctness:** where the harness runs both libraries on the same inputs, it also checks that the outputs agree, as a second line of defense after the tests.

Python is used only to orchestrate. Nothing the library needs is written in Python, and the benchmarks' Python dependencies are never dependencies of the library.

## Testing

- **Kernels:** C++ tests (`tests/test_kernels.cpp`, through the C API) and Rust tests both compare against simple reference code in double precision. Inputs of −1, 0 and 1 give exact integer sums, so results must match exactly.
- **Rust:** `cargo test`. Each multithreaded split is tested on pools of 1–8 threads against the single-threaded kernel.
- **Gradients:** every op's gradient is checked against finite differences in `f64`.
- **Models:** compared with a trusted implementation on the same data and weights: PyTorch for networks, NumPy/LAPACK for solvers, scikit-learn, XGBoost and LightGBM for trees.
- **Fused kernels:** tested against the composed ops they replace.
- **Unsafe code:** the thread pool is checked under Miri (`cargo +nightly miri test`) and ThreadSanitizer.

## Roadmap

1. ✅ Cargo workspace, C API, Rust `Tensor`, errors, single-threaded ops.
2. ✅ Rust thread pool and multithreaded GEMV, matching the C++ threaded speed.
3. ✅ GPU backends (Metal, CUDA) through the C API, Metal without copies; the C++ `Tensor`/`ops`/thread pool deleted.
4. **Numeric foundation:** `f64` kernels alongside `f32`; element-wise ops with broadcasting; reductions; matmul with transposes; multithreaded GEMM tuned for tall, thin matrices (huge batches through small networks); reproducible parallel random numbers; the first version of the Python benchmark harness (`benchmarks/`), comparing GEMM and the element-wise ops with NumPy and PyTorch.
5. **Linear solvers:** Cholesky, QR, least squares, ridge, the `Regressor` trait → LSM regressions, randomized neural networks.
6. **Autograd and training:** reverse-mode tape with higher-order gradients; `Module`, `Linear`, activations, batch norm, dropout; `Loss`; `Optimizer` (SGD, Adam, AdamW) → MLPs, Deep Optimal Stopping.
7. **Bindings:** the public C ABI (`openhp-capi`) and Python (`openhp-python`, NumPy and DLPack), so applications can start using the library. The benchmark harness switches to calling the library through these bindings.
8. **PINN support:** input Jacobians, Hessians and Laplacians; smooth activations.
9. **Sequence models and CNNs:** RNN, LSTM, GRU (fused gate kernels, truncated backpropagation through time); `Conv1d`, `Conv2d`, pooling.
10. **Tree ensembles:** binning, histogram kernels, gradient-boosted trees, random forests, fast batched prediction. (These don't depend on autograd, so they can move earlier.)
11. **Reinforcement learning:** replay buffer, DDQN update, target networks, an `Environment` trait for applications to implement.
12. **Deployment and speed:** model save and load; tensors kept on the GPU between calls; faster GPU kernels; many models evaluated at once; `f16`/`int8` inference.
13. **Edge:** a small CNN on the Pico 2 W through the `no_std` runtime; Raspberry Pi later.
