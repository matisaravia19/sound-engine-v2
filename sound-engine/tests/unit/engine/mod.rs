use super::*;
use crate::core::config::*;
use crate::core::error::ErrorCode;

#[test]
fn invalid_configuration_is_rejected_before_initializing_vulkan() {
    let valid = EngineConfig {
        sound: SoundConfig {
            output_channels: OutputChannels::Stereo,
            sample_rate: 48_000,
            ir_num_samples: 1024,
        },
        acoustics: AcousticsConfig {
            listener_ray_count: 1,
            max_bounces: 0,
            minimum_throughput: 0.0,
            sampling_seed: 0,
            air_absorption: false,
            band_count: 8,
        },
        cache: IrCacheConfig::default(),
        head_model: HeadModelConfig::default(),
        auralization: AuralizationConfig {
            block_size: 64,
        },
    };
    valid.validate().unwrap();
    let invalidate: [fn(&mut EngineConfig); 11] = [
        |config| config.sound.sample_rate = 0,
        |config| config.sound.ir_num_samples = 0,
        |config| config.acoustics.listener_ray_count = 0,
        |config| config.acoustics.minimum_throughput = -1.0,
        |config| config.cache.reuse_distance_meters = -1.0,
        |config| config.cache.listener_orientation_dot_threshold = 1.1,
        |config| config.head_model.head_radius_meters = 0.0,
        |config| config.head_model.max_ild_db = f32::INFINITY,
        |config| config.auralization.block_size = 0,
        |config| config.auralization.block_size = usize::MAX,
        |config| config.sound.ir_num_samples = u32::MAX,
    ];
    for invalidate in invalidate {
        let mut config = valid;
        invalidate(&mut config);
        let error = SoundEngine::new(config)
            .err()
            .expect("Invalid settings were accepted");
        assert_eq!(
            error.code(),
            ErrorCode::InvalidArgument,
            "{config:?}: {error}"
        );
    }
}
