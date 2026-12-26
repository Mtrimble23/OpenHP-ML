use std::path::PathBuf;

const SOURCES: &[&str] = &[
    "src/kernels/cpu/matmul_naive.cpp",
    "src/kernels/cpu/matmul_tiled.cpp",
    "src/kernels/cpu/matvec.cpp",
    "src/kernels/cpu/vecmat.cpp",
    "src/capi/kernels_c.cpp",
];

const HEADERS: &[&str] = &[
    "include/openhp/config.hpp",
    "include/openhp/c/kernels.h",
    "src/kernels/kernels.hpp",
    "src/kernels/cpu/simd.hpp",
];

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");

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

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_AVX2").is_some() && target_arch == "x86_64" {
        build.flag_if_supported("-mavx2").flag_if_supported("-mfma");
    }

    for source in SOURCES {
        build.file(root.join(source));
        println!("cargo:rerun-if-changed={}", root.join(source).display());
    }
    for header in HEADERS {
        println!("cargo:rerun-if-changed={}", root.join(header).display());
    }

    build.compile("openhp_kernels")
}