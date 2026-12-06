use super::*;
use sound_engine::scene::SceneManager;

#[test]
fn every_room_loads_and_bench_rooms_have_pairs() {
    let editable = EditableRoom::new(1.25);
    let catalog = catalog(Path::new("missing-fixtures"));
    assert!(catalog[0].is_editable());
    assert!(catalog.len() > 1);
    let mut ids = std::collections::HashSet::new();
    for entry in &catalog {
        assert!(ids.insert(entry.id.as_str()), "duplicate {}", entry.id);
        let loaded = entry.load(&editable).unwrap();
        assert_eq!(loaded.pairs.is_empty(), entry.is_editable(), "{}", entry.id);
        SceneManager::new()
            .load(loaded.description)
            .unwrap_or_else(|error| panic!("{}: {error}", entry.id));
    }
}

#[test]
fn cases_on_one_scene_share_a_room_named_after_them() {
    assert_eq!(
        shared_name(&["corner270-lit-0.90pi".into(), "corner270-walk".into()]),
        "corner270"
    );
    assert_eq!(shared_name(&["a-b".into(), "c-d".into()]), "a-b");
    assert_eq!(shared_name(&["single".into()]), "single");
}

#[test]
fn measured_setups_come_from_the_setups_table() {
    let directory = std::env::temp_dir().join(format!("sandbox-rooms-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    std::fs::write(
        directory.join("setups.csv"),
        "setup,bounces,window,advance\nRS5_default,3,0.04,130\n",
    )
    .unwrap();
    let catalog = catalog(&directory);
    let entry = catalog.last().unwrap();
    assert_eq!(entry.id, "bras/RS5_default");
    assert_eq!(entry.title, "BRAS RS5: partition");
}
