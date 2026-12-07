use super::*;

const POSITIONS: &str = "case,sx,sy,sz,rx,ry,rz\npair,1,1,3,1,1,4\n";

fn fixtures(name: &str, files: &[(&str, &str)]) -> std::path::PathBuf {
    let directory = std::env::temp_dir().join(format!("bench-bras-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for (file, text) in files {
        std::fs::write(directory.join(file), text).unwrap();
    }
    directory
}

#[test]
fn rs5_is_built_with_edges_and_bras_materials() {
    let directory = fixtures("rs5", &[("RS5_default.csv", POSITIONS)]);
    let (scene, pairs) = read_setup(&directory, "RS5_default").unwrap();
    assert_eq!(pairs.len(), 1);
    assert_eq!(scene.diffraction_edges.len(), 3);
    // Tiles and MDF, both opaque: BRAS gives no transmission.
    assert_eq!(scene.materials.len(), 2);
    for material in &scene.materials {
        assert!(material.transmission.iter().all(|t| t.norm_sqr() == 0.0));
        assert!(
            material
                .reflection
                .iter()
                .all(|r| r.re < 1.0 && r.im == 0.0)
        );
    }
}

#[test]
fn surveyed_rooms_get_inferred_edges_and_other_setups_keep_theirs() {
    // A free-standing 2 m square screen, both triangles of one face.
    let screen = "material 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n\
                  tri 1 0 0 0 2 0 0 2 2 0\n\
                  tri 1 0 0 0 2 2 0 0 2 0\n";
    let directory = fixtures(
        "rooms",
        &[
            ("CR9_room.scene", screen),
            ("CR9_room.csv", POSITIONS),
            ("RS9_default.scene", screen),
            ("RS9_default.csv", POSITIONS),
        ],
    );
    let (room, _) = read_setup(&directory, "CR9_room").unwrap();
    assert_eq!(room.diffraction_edges.len(), 4);
    let (other, _) = read_setup(&directory, "RS9_default").unwrap();
    assert!(other.diffraction_edges.is_empty());
}
