use std::{env, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    assert!(
        command.status().expect("launch build tool").success(),
        "failed: {command:?}"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let deps = root.join(".runtime/src");
    assert!(
        deps.join("ace/src/cpp/src/dit.h").is_file()
            && deps.join("llama/ggml/CMakeLists.txt").is_file()
            && deps.join("yue2/src/pipeline.h").is_file(),
        "run scripts/fetch-sources.sh first to fetch the pinned native sources"
    );
    println!("cargo:rerun-if-changed=.runtime/src/ace/src/cpp/src");
    println!("cargo:rerun-if-changed=.runtime/src/yue2/src");
    println!("cargo:rerun-if-changed=.runtime/src/yue2/vendor/yyjson");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=ACE_CMAKE_BUILD_DIR");
    let build = env::var_os("ACE_CMAKE_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| out.join("native"));
    let lib = out.join("lib");
    let cuda = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let mut cmake = Command::new("cmake");
    cmake
        .args(["-S", "native", "-B"])
        .arg(&build)
        .arg(format!("-DLLAMA_DIR={}", deps.join("llama").display()))
        .arg(format!("-DACE_DIR={}", deps.join("ace").display()))
        .arg(format!("-DYUE_DIR={}", deps.join("yue2").display()))
        .arg(format!(
            "-DCMAKE_ARCHIVE_OUTPUT_DIRECTORY={}",
            lib.display()
        ))
        .args(["-DCMAKE_BUILD_TYPE=Release", "-DGGML_METAL=OFF"]);
    if cuda {
        cmake
            .args(["-DGGML_CUDA=ON", "-DGGML_CUDA_FA_ALL_QUANTS=OFF"])
            .arg(format!(
                "-DCMAKE_CUDA_ARCHITECTURES={}",
                env::var("CUDA_ARCH").unwrap_or_else(|_| "120".into())
            ));
    }
    if !cuda {
        cmake.arg("-DGGML_CUDA=OFF");
    }
    run(&mut cmake);
    run(Command::new("cmake").arg("--build").arg(&build).args([
        "--target",
        "ace_bridge",
        "--parallel",
        "4",
    ]));
    println!("cargo:rustc-link-search=native={}", lib.display());
    for name in ["ace_bridge", "ggml", "ggml-cpu", "ggml-base"] {
        println!("cargo:rustc-link-lib=static={name}");
    }
    if cuda {
        println!("cargo:rustc-link-lib=static=ggml-cuda");
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64/stubs");
        for name in ["cudart", "cublas", "cublasLt", "cuda", "nccl"] {
            println!("cargo:rustc-link-lib={name}");
        }
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-lib=c++");
        println!("cargo:rustc-link-lib=framework=Accelerate");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
    }
}
