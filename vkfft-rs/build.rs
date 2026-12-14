use std::env;
use std::path::{Path, PathBuf};

const MATH_UTILS: &str = "vkFFT/vkFFT_CodeGen/vkFFT_MathUtils/vkFFT_MathUtils.h";

/// Upstream v1.3.4 clears `type` before reading it to pick nested storage, so the
/// nested complex and double-double containers of every generated kernel leak.
const BUGGY_ORDER: &str = "\t\tcontainer->type = 0;\n\t\tif(container->type < 200){";

/// Frees nested storage first and clears the tag last; nested arrays may be null
/// when their allocation failed.
const FIXED_DEALLOCATE: &str = r#"static inline void PfDeallocateContainer(VkFFTSpecializationConstantsLayout* sc, PfContainer* container) {
	if (container->type > 0) {
		if (container->type > 100) {
			free(container->name);
			container->name = 0;
		}
		if (container->type < 200) {
			if ((((container->type % 100) / 10) == 3) && ((container->type % 10) == 2)) {
				if (container->data.dd) {
					PfDeallocateContainer(sc, &container->data.dd[0]);
					PfDeallocateContainer(sc, &container->data.dd[1]);
					free(container->data.dd);
					container->data.dd = 0;
				}
			} else if ((container->type % 10) == 3) {
				if (container->data.c) {
					PfDeallocateContainer(sc, &container->data.c[0]);
					PfDeallocateContainer(sc, &container->data.c[1]);
					free(container->data.c);
					container->data.c = 0;
				}
			}
		}
		container->size = 0;
		container->type = 0;
	}
	return;
}
"#;

fn main() {
    println!("cargo:rerun-if-changed=native");
    println!("cargo:rerun-if-changed=lib/vkfft/vkFFT");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());

    let vulkan_sdk = env::var("VULKAN_SDK")
        .expect("VULKAN_SDK environment variable not set. Install Vulkan SDK.");

    let vulkan_include = PathBuf::from(&vulkan_sdk).join("Include");
    let glslang_include = vulkan_include.join("glslang").join("Include");
    // Headers are copied so the fix below never touches the pinned submodule.
    let vkfft_include = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("vkfft");
    copy_headers(&manifest_dir.join("lib/vkfft/vkFFT"), &vkfft_include);
    fix_container_deallocation(&vkfft_include.join(MATH_UTILS));

    let mut build = cc::Build::new();
    build.cpp(true);
    build.file("native/ffi.cpp");

    build
        .include(&vulkan_include)
        .include(manifest_dir.join("native"))
        .include(&glslang_include)
        .include(&vkfft_include);

    build.std("c++17");
    // ffi_guard.hpp catches C++ exceptions before they reach Rust's C ABI.
    if build.get_compiler().is_like_msvc() {
        // glslang's C entry points call C++ allocation code that can throw.
        build.flag("/EHs");
    } else {
        build.flag("-fexceptions");
    }

    build.compile("ffi");
    println!("cargo:rustc-link-lib=static=ffi");

    println!("cargo:rustc-link-search=native={}/Lib", vulkan_sdk);

    if cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=vulkan-1");
        println!("cargo:rustc-link-lib=static=glslang");
        println!("cargo:rustc-link-lib=static=MachineIndependent");
        println!("cargo:rustc-link-lib=static=OSDependent");
        println!("cargo:rustc-link-lib=static=GenericCodeGen");
        println!("cargo:rustc-link-lib=static=SPIRV");
        println!("cargo:rustc-link-lib=static=glslang-default-resource-limits");
        println!("cargo:rustc-link-lib=static=SPIRV-Tools");
        println!("cargo:rustc-link-lib=static=SPIRV-Tools-opt");
    } else if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-lib=dylib=vulkan");
    }
}

/// Replaces upstream `PfDeallocateContainer`; panics if the pinned source changed.
fn fix_container_deallocation(path: &Path) {
    let source = std::fs::read_to_string(path).unwrap().replace("\r\n", "\n");
    let start = source
        .find("static inline void PfDeallocateContainer(")
        .expect("VkFFT PfDeallocateContainer not found");
    let end = start
        + source[start..]
            .find("\treturn;\n}\n")
            .expect("VkFFT PfDeallocateContainer end not found")
        + "\treturn;\n}\n".len();
    assert!(
        source[start..end].contains(BUGGY_ORDER),
        "VkFFT PfDeallocateContainer changed; review the container fix"
    );
    let fixed = format!("{}{}{}", &source[..start], FIXED_DEALLOCATE, &source[end..]);
    std::fs::write(path, fixed).unwrap();
}

/// Copies the VkFFT header tree so quoted includes resolve to the fixed copy.
fn copy_headers(source: &Path, destination: &Path) {
    std::fs::create_dir_all(destination).unwrap();
    for entry in std::fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        let target = destination.join(entry.file_name());
        if kind.is_dir() {
            copy_headers(&entry.path(), &target);
        } else if kind.is_file() {
            std::fs::copy(entry.path(), target).unwrap();
        } else {
            panic!("Unsupported file in VkFFT header tree: {:?}", entry.path());
        }
    }
}
