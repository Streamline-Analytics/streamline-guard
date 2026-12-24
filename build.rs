use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let sources = ["kernels", "review"];
    for source in sources {
        println!("cargo:rerun-if-changed=cuda/{source}.cu");
    }
    println!("cargo:rerun-if-changed=cuda/attention.cuh");
    println!("cargo:rerun-if-changed=cuda/quantize.cuh");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=STREAMLINE_GUARD_CUDA_ARCH");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let cpu_stub = env::var_os("CARGO_FEATURE_CPU_STUB").is_some();
    if target_os != "linux" || cpu_stub {
        // Allow `cargo check` / unit tests of prompt/config/server/audit logic without CUDA.
        if !cpu_stub {
            println!("cargo:rustc-cfg=feature=\"cpu_stub\"");
        }
        return;
    }

    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".to_string());
    let nvcc = PathBuf::from(&cuda_home).join("bin/nvcc");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let lib_path = out_dir.join("libnemotron_kernels.a");

    // The B200 cannot use compute_120 PTX. Include its native image in portable builds.
    let explicit = env::var("STREAMLINE_GUARD_CUDA_ARCH").ok();
    let arch = explicit.as_deref().unwrap_or("sm_120");
    let valid_arch = arch
        .strip_prefix("sm_")
        .or_else(|| arch.strip_prefix("compute_"))
        .is_some_and(|num| {
            let digits = num
                .strip_suffix('a')
                .or_else(|| num.strip_suffix('f'))
                .unwrap_or(num);
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
        });
    assert!(
        valid_arch,
        "Invalid STREAMLINE_GUARD_CUDA_ARCH '{}': expected sm_<digits>[a|f] or compute_<digits>[a|f]",
        arch
    );

    let gencode = if explicit.is_none() {
        vec![
            "-gencode".to_string(),
            "arch=compute_100,code=sm_100".to_string(),
            "-gencode".to_string(),
            "arch=compute_120,code=sm_120".to_string(),
            "-gencode".to_string(),
            "arch=compute_120,code=compute_120".to_string(),
        ]
    } else {
        vec![format!("-arch={arch}")]
    };

    // NOTE: Intentionally omit `--use_fast_math` so YaRN RoPE `cosf`/`sinf` keep IEEE range
    // reduction accuracy at long sequence lengths (up to 131K tokens) and softmax/RMSNorm keep
    // IEEE division/denormal semantics.
    let mut archive = Command::new("ar");
    archive.arg("crs").arg(&lib_path);
    for name in sources {
        let source = format!("cuda/{name}.cu");
        let object = out_dir.join(format!("{name}.o"));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-Xcompiler",
                "-fPIC",
                "-std=c++17",
                "-c",
                &source,
                "-o",
            ])
            .arg(&object)
            .args(&gencode)
            .status()
            .unwrap_or_else(|e| panic!("Failed to invoke nvcc at {}: {e}", nvcc.display()));
        assert!(status.success(), "nvcc failed compiling {source}");
        archive.arg(object);
    }
    let ar_status = archive.status().expect("Failed to run ar");
    assert!(
        ar_status.success(),
        "ar failed creating libnemotron_kernels.a"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=nemotron_kernels");
    println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=stdc++");
}
