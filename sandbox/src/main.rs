//! Interactive spatial-audio sandbox.
mod app;
mod rooms;

fn main() -> sound_engine::core::error::SoundResult<()> {
    app::run()
}
