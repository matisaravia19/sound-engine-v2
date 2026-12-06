use super::*;
use sound_engine::scene::SceneManager;

#[test]
fn every_acoustic_case_shows_a_valid_scene_and_its_positions() {
    for case in all() {
        let traces_a_scene = !matches!(case.group, "perf" | "convolution");
        assert_eq!(case.scene.is_some(), traces_a_scene, "{}", case.name);
        if let Some(scene) = case.scene {
            assert!(!scene.pairs.is_empty(), "{}", case.name);
            SceneManager::new()
                .load(scene.description)
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        }
    }
}
