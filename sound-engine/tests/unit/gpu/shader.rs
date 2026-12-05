use super::*;

#[test]
#[ignore = "requires Vulkan; run hardware tests serially"]
fn bundled_shaders_reuse_modules_and_preserve_handles_after_appends() {
    let gpu = crate::gpu::backend::VkBackend::new().unwrap();
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/auralization/shaders/multiply.comp.glsl");
    let first = gpu
        .shaders()
        .load_glsl_file(ShaderStage::Compute, &path)
        .unwrap();
    for _ in 0..4 {
        assert_eq!(
            gpu.shaders()
                .load_glsl_file(ShaderStage::Compute, &path)
                .unwrap(),
            first
        );
    }
    assert_eq!(
        gpu.shaders()
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );

    let first_module = gpu.shaders().shader_module(first).unwrap();
    let miss_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/acoustics/shaders/visibility.rmiss.glsl");
    let bands = |count: usize| [ShaderDefine::new("TRACED_BAND_COUNT", count)];
    let miss = gpu
        .shaders()
        .load_glsl_file_with_defines(ShaderStage::RayMiss, &miss_path, &bands(8))
        .unwrap();
    assert_ne!(first, miss);
    assert_ne!(first_module, gpu.shaders().shader_module(miss).unwrap());
    assert_eq!(
        gpu.shaders().shader_stage(miss).unwrap(),
        ShaderStage::RayMiss
    );
    assert_eq!(
        gpu.shaders().shader_stage(first).unwrap(),
        ShaderStage::Compute
    );
    assert_eq!(gpu.shaders().shader_module(first).unwrap(), first_module);
    assert_eq!(
        gpu.shaders()
            .load_glsl_file(ShaderStage::Compute, &path)
            .unwrap(),
        first
    );
    assert_eq!(
        gpu.shaders()
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        2
    );
    // The same source with the same defines is reused; other defines compile
    // anew.
    assert_eq!(
        gpu.shaders()
            .load_glsl_file_with_defines(ShaderStage::RayMiss, &miss_path, &bands(8))
            .unwrap(),
        miss
    );
    assert_ne!(
        gpu.shaders()
            .load_glsl_file_with_defines(ShaderStage::RayMiss, &miss_path, &bands(4))
            .unwrap(),
        miss
    );
    assert_eq!(
        gpu.shaders()
            .compile_count
            .load(std::sync::atomic::Ordering::Relaxed),
        3
    );
    assert!(
        gpu.shaders()
            .load_glsl_file_with_defines(
                ShaderStage::RayMiss,
                &miss_path,
                &[ShaderDefine::new("TRACED_BAND_COUNT", "8 -o x")],
            )
            .is_err()
    );

    let missing = ShaderId(usize::MAX);
    for error in [
        gpu.shaders().shader_module(missing).unwrap_err(),
        gpu.shaders().shader_stage(missing).unwrap_err(),
    ] {
        assert_eq!(error.code(), crate::core::error::ErrorCode::NotFound);
    }
}

#[test]
fn bundled_manifest_covers_shared_transport_and_current_sources() {
    assert!(
        BUNDLED_SHADER_SOURCES
            .iter()
            .any(|(path, _)| path.ends_with("/transport.glsl"))
    );
    assert!(
        BUNDLED_SHADER_SOURCES
            .iter()
            .any(|(path, _)| path.ends_with("/strip.rint.glsl"))
    );
    validate_bundled_shader_sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("src/acoustics/shaders/path.rgen.glsl"),
    )
    .unwrap();
}
