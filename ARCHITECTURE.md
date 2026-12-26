# OpenHP-ML architecture

OpenHP-ML is two languages with one rule between them: **C++ does the math, Rust decides what math to do, when, and where.**

The C++ kernels are small, fast, and trust their inputs completely. Everything above them is Rust: tensors, memory, errors, threads, scheduling, and the public API. That's where the safety checks and the concurrency live.

## Who owns what

| Part | Language | Where |
|---|---|---|
| Matrix and vector kernels (matmul, GEMV, later conv) | C++ | `src/kernels/` |
| SIMD (NEON, AVX2) | C++ | inside the kernels: `src/kernels/cpu/simd.hpp` |
| GPU backends (CUDA, Metal) | C++ / CUDA / Objective-C++ | `src/kernels/cuda/`, `src/kernels/metal/` |
| C API over the kernels | C++ (plain C interface) | `include/openhp/c/`, `src/capi/` |
| Raw FFI declarations | Rust | `crates/openhp-sys/` |
| Safe kernel wrappers | Rust | `crates/openhp/src/kernels.rs` |
| Tensor, memory, errors, public API | Rust | `crates/openhp/src/` |
| Thread pool, execution runtime | Rust | `crates/openhp/src/runtime/` |
| Splitting CPU work across threads | Rust | e.g. `crates/openhp/src/ops/gemv_parallel.rs` |
| Computation graph, operator scheduling, model API | Rust | planned |
| Kernel benchmarks (vs Eigen, BLAS) | C++ | `benchmarks/` |
| End-to-end benchmarks (vs ONNX Runtime, BLAS) | Rust | `crates/openhp/examples/`, later `benches/` |

```
            your program / Python / ...
                       │
  ┌────────────────────▼────────────────────────┐
  │ openhp (Rust)                               │
  │   Tensor · ops · errors · runtime (threads) │
  │   kernels.rs: the only calls into C         │
  ├─────────────────────────────────────────────┤
  │ openhp-sys (Rust): extern "C" declarations  │
  ├──────────────── C ABI ──────────────────────┤
  │ src/capi (C++): extern "C" wrappers         │
  │ src/kernels (C++): single-threaded math     │
  │ src/kernels/{cuda,metal}: GPU backends      │
  └─────────────────────────────────────────────┘
```

## Threads belong to Rust

The CPU kernels are single-threaded. Each one can work on a range: rows `r0..r1` of `y = A x`, or columns `c0..c1` of `y = x A`. Rust decides how to cut the work into ranges, and runs them on its thread pool. Three reasons:

1. **One owner for the cores.** Running many models at once (option-pricing research, for one) needs a single scheduler. That scheduler can choose 8 models on 1 thread each, or 1 model on 8 threads. Two thread pools, one in each language, would fight over the same cores.
2. **Microcontrollers have no threads.** The Pico 2 W runs the same kernels. Range kernels work everywhere, and threads are added only by Rust's `std` feature.
3. **Safety.** Thread code is where data races hide. Rust's compiler checks it: `Send`/`Sync`, and disjoint `&mut` slices for each thread.

GPU backends are the exception. CUDA and Metal launch their own threads inside the backend. Rust decides *what* to run on the GPU and *when*, not how the GPU splits it.

The thread pool (`runtime::ThreadPool`) is a persistent pool of workers. It runs a loop on the calling thread instead when the pool is busy, so many callers never deadlock or oversubscribe the cores. Its size comes from `OPENHP_NUM_THREADS`, or the number of cores if that's not set.

## Rules at the FFI boundary

1. **Only plain C crosses.** No C++ classes, templates, `std::` types or references. Just pointers, sizes and numbers. `include/openhp/c/kernels.h` is the contract.
2. **Rust owns memory.** CPU kernels never allocate; they write into buffers Rust passes in. GPU backends will offer `alloc`/`free`/`copy` functions, and a Rust type calls `free` in its `Drop`.
3. **No exceptions or panics cross.** Kernels are `noexcept` and built with `-fno-exceptions`. Future fallible C functions return error codes, which Rust turns into `openhp::Error`.
4. **C++ trusts, Rust checks.** Kernels don't validate anything. Every call goes through a safe wrapper in `crates/openhp/src/kernels.rs`, which asserts that the slices are long enough before calling. That file holds every `unsafe` call into C, each with a `// SAFETY:` comment.
5. **Outputs never overlap inputs.** The kernels assume it (`OPENHP_RESTRICT`). Rust's borrow rules guarantee it: a `&mut [f32]` can't alias a `&[f32]`.

## Builds

- **Rust (main path):** `cargo build`. `crates/openhp-sys/build.rs` compiles the C++ kernels with the `cc` crate, always at `-O3`, so debug Rust builds still have fast math.
- **Pico 2 W:** `cargo build -p openhp --no-default-features --target thumbv8m.main-none-eabihf`. Without `std`, the crate is `no_std` + `alloc` and has no threads.
- **C++ (legacy, and the kernel benchmarks):** CMake, as described in `notes.txt`.

## What's legacy

The C++ `Tensor`, `ops` and `src/parallel/` (the C++ thread pool) came first. They stay until the Rust side covers everything they do, Metal included; then they're deleted. The kernels (CPU, CUDA, Metal) and the C API stay for good.

## Testing

- **Kernels:** C++ tests (`tests/`) and Rust tests both compare against simple reference code in double precision. Inputs of −1, 0 and 1 give exact integer sums, so results must match exactly.
- **Rust:** `cargo test`. Each multithreaded split is tested on pools of 1–8 threads against the single-threaded kernel.
- **Unsafe code:** the thread pool is checked under Miri (`cargo +nightly miri test`) and ThreadSanitizer.

## Roadmap

1. ✅ Cargo workspace, C API, Rust `Tensor`, errors, single-threaded ops.
2. ✅ Rust thread pool and multithreaded GEMV, matching the C++ threaded speed.
3. Metal backend through the C API; then delete the C++ `Tensor`/`ops`/`parallel`.
4. CNN layers (conv, pooling, activations) in Rust over new C++ kernels; NHWC layout.
5. Model format and export.
6. `no_std` runtime on the Pico 2 W.
7. Raspberry Pi.
8. int8 quantization; f64 kernels and autograd for research models.
