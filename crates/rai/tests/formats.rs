//! Media formats beyond WAV / PNG / OBJ, decoded from small real files (tests/fixtures, made with
//! ffmpeg and by hand).

use rai::modality::{audio, mesh, midi, video};

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

#[test]
fn compressed_audio_decodes_to_the_tone() {
    for name in ["tone.mp3", "tone.flac", "tone.ogg", "tone.m4a"] {
        let (pcm, rate) = audio::decode_audio(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rate, 8000, "{name}");
        let seconds = pcm.len() as f32 / rate as f32;
        assert!((0.45..0.65).contains(&seconds), "{name}: {seconds} s");
        // 440 Hz: about 2 × 440 zero crossings per second in the steady middle part.
        let mid = &pcm[pcm.len() / 4..pcm.len() * 3 / 4];
        let crossings = mid.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count() as f32;
        let hz = crossings / 2.0 / (mid.len() as f32 / rate as f32);
        assert!((400.0..480.0).contains(&hz), "{name}: {hz} Hz");
    }
}

#[test]
fn midi_is_audio_too() {
    let notes = [midi::Note { start: 0.0, end: 0.5, pitch: 69, velocity: 100, program: 73 }];
    let (pcm, rate) = audio::decode_audio(&midi::write(&notes).unwrap()).unwrap();
    assert_eq!(rate, audio::MIDI_SAMPLE_RATE);
    assert!(pcm.len() as f32 / rate as f32 > 0.5);
}

#[test]
fn stl_and_glb_meshes_load() {
    for name in ["tetra.stl", "tetra.glb"] {
        let m = mesh::parse(&fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(m.faces.len(), 4, "{name}");
        assert!(m.vertices.iter().any(|v| v[2] == 1.0), "{name}");
    }
    assert!(audio::decode_audio(b"not audio at all").is_err());
}

#[test]
fn animated_webp_is_a_video() {
    let frames = video::decode(&fixture("clip.webp")).unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!((frames[0].width(), frames[0].height()), (16, 16));
}
