//! The rooms the sandbox offers: the editable room, every scene the bench
//! traces, and the measured BRAS setups the bench compares with.
pub(crate) mod editable;

use bench::scenes::bras;
use editable::EditableRoom;
use sound_engine::scene::SceneDescription;
use std::io;
use std::path::{Path, PathBuf};

/// A named source and listener position, in meters.
pub(crate) use bench::scenes::PositionPair as Pair;

/// One entry of the room list. Measured setups are read from disk only
/// when chosen.
pub(crate) struct Entry {
    /// Stable identifier, for `--scene`.
    pub id: String,
    /// Name shown in the room list.
    pub title: String,
    kind: Kind,
}

enum Kind {
    Editable,
    Bench {
        description: SceneDescription,
        pairs: Vec<Pair>,
    },
    Measured {
        directory: PathBuf,
        name: String,
    },
}

/// A room ready to trace: its scene and the positions it is measured or
/// checked at, none for the editable room.
pub(crate) struct Loaded {
    /// The acoustic scene.
    pub description: SceneDescription,
    /// Source and listener pairs, in the bench's order.
    pub pairs: Vec<Pair>,
}

/// The editable room, then the bench's rooms by group, then the measured
/// setups listed in `fixtures/setups.csv`, when that directory exists.
pub(crate) fn catalog(fixtures: &Path) -> Vec<Entry> {
    let mut entries = vec![Entry {
        id: "editable".into(),
        title: "Sala editable".into(),
        kind: Kind::Editable,
    }];
    entries.extend(bench_rooms());
    let setups = std::fs::read_to_string(fixtures.join("setups.csv")).unwrap_or_default();
    for line in setups.lines().skip(1) {
        let Some(name) = line
            .split(',')
            .next()
            .map(str::trim)
            .filter(|n| !n.is_empty())
        else {
            continue;
        };
        entries.push(Entry {
            id: format!("bras/{name}"),
            title: format!("BRAS {}", measured_title(name)),
            kind: Kind::Measured {
                directory: fixtures.to_owned(),
                name: name.to_owned(),
            },
        });
    }
    entries
}

/// One room per distinct scene in each bench group: cases that trace the
/// same scene become its pairs, named after their case.
fn bench_rooms() -> Vec<Entry> {
    struct Room {
        group: &'static str,
        key: String,
        names: Vec<String>,
        description: SceneDescription,
        pairs: Vec<Pair>,
    }
    let mut rooms: Vec<Room> = Vec::new();
    for case in bench::cases::all() {
        let Some(scene) = case.scene else {
            continue;
        };
        // Scenes have no equality; their full debug text stands in for it.
        let key = format!("{:?}", scene.description);
        let several = scene.pairs.len() > 1;
        let pairs: Vec<Pair> = scene
            .pairs
            .iter()
            .enumerate()
            .map(|(index, &(source, listener))| Pair {
                name: if several {
                    format!("{} #{}", case.name, index + 1)
                } else {
                    case.name.clone()
                },
                source,
                listener,
            })
            .collect();
        match rooms
            .iter_mut()
            .find(|room| room.group == case.group && room.key == key)
        {
            Some(room) => {
                room.names.push(case.name);
                room.pairs.extend(pairs);
            }
            None => rooms.push(Room {
                group: case.group,
                key,
                pairs,
                names: vec![case.name],
                description: scene.description,
            }),
        }
    }
    rooms
        .into_iter()
        .map(|room| {
            let title = shared_name(&room.names);
            Entry {
                id: format!("{}/{title}", room.group),
                title: format!("{}: {title}", room.group),
                kind: Kind::Bench {
                    description: room.description,
                    pairs: room.pairs,
                },
            }
        })
        .collect()
}

/// The longest run of whole `-`-separated words the names start with, or
/// the first name when they share none.
fn shared_name(names: &[String]) -> String {
    let first: Vec<&str> = names[0].split('-').collect();
    let shared = names.iter().skip(1).fold(first.len(), |count, name| {
        first
            .iter()
            .zip(name.split('-'))
            .take(count)
            .take_while(|&(a, b)| *a == b)
            .count()
    });
    if shared == 0 {
        names[0].clone()
    } else {
        first[..shared].join("-")
    }
}

fn measured_title(name: &str) -> &str {
    match name {
        "RS1_Absorbing" => "RS1: suelo absorbente",
        "RS1_Diffuse" => "RS1: suelo con perfiles",
        "RS1_Rigid" => "RS1: suelo rigido",
        "RS2_1mPlate_absorbing" => "RS2: placa absorbente de 1 m",
        "RS2_1mPlate_rigid" => "RS2: placa rigida de 1 m",
        "RS2_2mPlate_absorbing" => "RS2: placa absorbente de 2 m",
        "RS2_2mPlate_rigid" => "RS2: placa rigida de 2 m",
        "RS3_default" => "RS3: dos placas enfrentadas",
        "RS4_offCenter" => "RS4: paneles, fuera del centro",
        "RS4_onCenter" => "RS4: paneles, centrado",
        "RS5_default" => "RS5: tabique",
        "RS6_default" => "RS6: bloque",
        "RS7_default" => "RS7: fila de obstaculos",
        "CR1_DoorAngle1" => "CR1: recintos acoplados, puerta 1",
        "CR1_DoorAngle3" => "CR1: recintos acoplados, puerta 3",
        "CR2_room" => "CR2: sala de seminarios",
        "CR3_room" => "CR3: sala de musica de camara",
        "CR4_room" => "CR4: auditorio",
        _ => name,
    }
}

impl Entry {
    /// Whether this is the editable room.
    pub(crate) fn is_editable(&self) -> bool {
        matches!(self.kind, Kind::Editable)
    }

    /// The room's scene and pairs; the editable room is built from `editable`.
    pub(crate) fn load(&self, editable: &EditableRoom) -> io::Result<Loaded> {
        Ok(match &self.kind {
            Kind::Editable => Loaded {
                description: editable.description(),
                pairs: Vec::new(),
            },
            Kind::Bench {
                description,
                pairs,
            } => Loaded {
                description: description.clone(),
                pairs: pairs
                    .iter()
                    .map(|pair| Pair {
                        name: pair.name.clone(),
                        ..*pair
                    })
                    .collect(),
            },
            Kind::Measured {
                directory,
                name,
            } => {
                let (description, pairs) = bras::read_setup(directory, name)?;
                Loaded {
                    description,
                    pairs,
                }
            }
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/rooms/mod.rs"]
mod tests;
