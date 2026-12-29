use std::env;
use std::path::{Path, PathBuf};

const SOURCES: &[&str] = &[
    "src/kernels/cpu/matmul_naive.cpp",
    "src/kernels/cpu/matmul_tiled.cpp",
    "src/kernels/cpu/gemm.cpp",
    "src/kernels/cpu/matvec.cpp",
    "src/kernels/cpu/vecmat.cpp",
    "src/kernels/cpu/elementwise.cpp",
    "src/kernels/cpu/reduce.cpp",
    "src/capi/kernels_c.cpp",
    "src/capi/gpu_stubs.cpp",
];

const HEADERS: &[&str] = &[
    "include/openhp/config.hpp",
    "include/openhp/c/kernels.h",
    "include/openhp/c/gpu.h",
    "src/kernels/kernels.hpp",
    "src/kernels/cpu/simd.hpp",
];

const METAL_SOURCE: &str = "src/kernels/metal/matmul_metal.mm";
const CUDA_SOURCE: &str = "src/kernels/cuda/matmul_tiled.cu";

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let metal = feature("METAL") && target_os == "macos";
    let cuda = feature("CUDA");

    let mut build = cpp_build(&root);
    if feature("AVX2") && target_arch == "x86_64" {
        build.flag_if_supported("-mavx2").flag_if_supported("-mfma");
    }
    
    if metal {
        build.define("OPENHP_WITH_METAL", "1");
    }
    if cuda {
        build.define("OPENHP_WITH_CUDA", "1");
    }
    for source in SOURCES {
        build.file(watch(&root, source));
    }
    for header in HEADERS {
        watch(&root, header);
    }
    build.compile("openhp_kernels");

    if metal {
        build_metal(&root);
    }
    if cuda {
        build_cuda(&root);
    }
}

fn cpp_build(root: &Path) -> cc::Build {
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .include(root.join("include"))
        .include(root.join("src"))
        .opt_level(3)
        .define("NDEBUG", None)
        .flag_if_supported("-fno-exceptions")
        .flag_if_supported("-fno-rtti")
        .warnings(true);
    build
}

fn build_metal(root: &Path) {
    let mut build = cpp_build(root);
    build.file(watch(root, METAL_SOURCE)).flag("-fobjc-arc");
    build.compile("openhp_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=objc");
}

fn build_cuda(root: &Path) {
    println!("cargo:rerun-if-env-changed=OPENHP_CUDA_ARCH");
    let arch = env::var("OPENHP_CUDA_ARCH").unwrap_or_else(|_| "native".into());

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .ccbin(false)
        .include(root.join("include"))
        .opt_level(3)
        .define("NDEBUG", None)
        .flag("-std=c++17")
        .flag(format!("-arch={arch}"))
        .file(watch(root, CUDA_SOURCE));
    build.compile("openhp_cuda");

    for lib in ["dl", "rt", "pthread"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}

fn feature(name: &str) -> bool {
    env::var_os(format!("CARGO_FEATURE_{name}")).is_some()
}

fn watch(root: &Path, file: &str) -> PathBuf {
    let path = root.join(file);
    println!("cargo:rerun-if-changed={}", path.display());
    path
}