//! MIDI: Standard MIDI Files as symbolic tokens (the weightless `midi_codec`), back to `.mid`, and
//! rendered to audio by a small built-in synthesizer (so MIDI also works wherever audio is expected).
//!
//! Token layout, relative to the codec's range start (`shift_steps` = S):
//!
//! | ids | meaning |
//! |---|---|
//! | `0..128` | note on, pitch |
//! | `128..256` | note off, pitch |
//! | `256..256+S` | wait `k + 1` steps of `step_ms` |
//! | `256+S..288+S` | velocity bin (32 bins) for the next notes |
//! | `288+S..417+S` | instrument (General MIDI program 0-127, 128 = drums) for the next events |

use crate::{Error, Result};
use midly::num::{u4, u7, u15, u24, u28};
use midly::{Format, Header, MetaMessage, MidiMessage, Smf, Timing, TrackEvent, TrackEventKind};
use std::collections::BTreeMap;

pub const DRUMS: u8 = 128;
const VELOCITY_BINS: u32 = 32;
const PROGRAMS: u32 = 129;
/// Longest piece read or rendered, in seconds.
pub const MAX_SECONDS: f64 = 30.0 * 60.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Note {
    pub start: f64,
    pub end: f64,
    pub pitch: u8,
    pub velocity: u8,
    /// General MIDI program, or `DRUMS`.
    pub program: u8,
}

pub fn is_midi(bytes: &[u8]) -> bool {
    bytes.starts_with(b"MThd")
}

/// Ids in the token range for a given number of time-shift steps.
pub fn vocab_size(shift_steps: u32) -> u32 {
    256 + shift_steps + VELOCITY_BINS + PROGRAMS
}

/// Notes of a Standard MIDI File (all tracks and channels, tempo changes applied).
pub fn parse(bytes: &[u8]) -> Result<Vec<Note>> {
    let smf = Smf::parse(bytes).map_err(|e| Error::request(format!("bad MIDI file: {e}")))?;
    // Every event with its absolute tick, in time order (stable: track order breaks ties).
    let mut events: Vec<(u64, usize, TrackEventKind)> = Vec::new();
    for (t, track) in smf.tracks.iter().enumerate() {
        let mut tick = 0u64;
        for ev in track {
            tick += u64::from(ev.delta.as_int());
            events.push((tick, t, ev.kind));
        }
    }
    events.sort_by_key(|(tick, t, _)| (*tick, *t));
    let seconds_per_tick = |tempo_us: f64| -> f64 {
        match smf.header.timing {
            Timing::Metrical(tpb) => tempo_us / 1e6 / f64::from(tpb.as_int().max(1)),
            Timing::Timecode(fps, sub) => 1.0 / (f64::from(fps.as_f32()) * f64::from(sub.max(1))),
        }
    };
    let mut spt = seconds_per_tick(500_000.0);
    let (mut last_tick, mut now) = (0u64, 0.0f64);
    let mut programs = [0u8; 16];
    let mut open: BTreeMap<(u8, u8), Vec<(f64, u8)>> = BTreeMap::new(); // (channel, pitch) → starts
    let mut notes = Vec::new();
    for (tick, _, kind) in events {
        now += (tick - last_tick) as f64 * spt;
        last_tick = tick;
        if now > MAX_SECONDS {
            break;
        }
        match kind {
            TrackEventKind::Meta(MetaMessage::Tempo(us)) => spt = seconds_per_tick(f64::from(us.as_int())),
            TrackEventKind::Midi { channel, message } => {
                let ch = channel.as_int();
                match message {
                    MidiMessage::ProgramChange { program } => programs[ch as usize] = program.as_int(),
                    MidiMessage::NoteOn { key, vel } if vel.as_int() > 0 => {
                        open.entry((ch, key.as_int())).or_default().push((now, vel.as_int()));
                    }
                    MidiMessage::NoteOn { key, .. } | MidiMessage::NoteOff { key, .. } => {
                        if let Some(starts) = open.get_mut(&(ch, key.as_int())) {
                            if !starts.is_empty() {
                                let (start, velocity) = starts.remove(0);
                                let program = if ch == 9 { DRUMS } else { programs[ch as usize] };
                                notes.push(Note { start, end: now.max(start), pitch: key.as_int(), velocity, program });
                            }
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    for ((ch, pitch), starts) in open {
        for (start, velocity) in starts {
            let program = if ch == 9 { DRUMS } else { programs[ch as usize] };
            notes.push(Note { start, end: now.max(start + 0.25), pitch, velocity, program });
        }
    }
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.pitch.cmp(&b.pitch)));
    Ok(notes)
}

/// Notes → token offsets (add the range start for model ids).
pub fn encode(notes: &[Note], step_ms: u32, shift_steps: u32) -> Vec<u32> {
    let step = f64::from(step_ms.max(1)) / 1000.0;
    // (time step, off before on, program, pitch, velocity)
    let mut events: Vec<(u64, u8, u8, u8, u8)> = Vec::with_capacity(notes.len() * 2);
    for n in notes {
        let on = (n.start / step).round() as u64;
        let off = ((n.end / step).round() as u64).max(on + 1);
        events.push((on, 1, n.program, n.pitch, n.velocity));
        events.push((off, 0, n.program, n.pitch, 0));
    }
    events.sort_unstable();
    let (vel_base, prog_base) = (256 + shift_steps, 256 + shift_steps + VELOCITY_BINS);
    let mut out = Vec::with_capacity(events.len() * 2);
    let (mut now, mut program, mut velocity) = (0u64, u32::MAX, u32::MAX);
    for (at, is_on, prog, pitch, vel) in events {
        let mut wait = at - now;
        while wait > 0 {
            let k = wait.min(u64::from(shift_steps.max(1)));
            out.push(256 + k as u32 - 1);
            wait -= k;
        }
        now = at;
        if u32::from(prog) != program {
            program = u32::from(prog);
            out.push(prog_base + program);
        }
        if is_on == 1 {
            let bin = u32::from(vel) * VELOCITY_BINS / 128;
            if bin != velocity {
                velocity = bin;
                out.push(vel_base + bin);
            }
            out.push(u32::from(pitch));
        } else {
            out.push(128 + u32::from(pitch));
        }
    }
    out
}

/// Token offsets → notes (unknown ids are skipped; notes left on end with the piece).
pub fn decode(tokens: &[u32], step_ms: u32, shift_steps: u32) -> Vec<Note> {
    let step = f64::from(step_ms.max(1)) / 1000.0;
    let (vel_base, prog_base) = (256 + shift_steps, 256 + shift_steps + VELOCITY_BINS);
    let (mut now, mut program, mut velocity) = (0.0f64, 0u8, 80u8);
    let mut open: BTreeMap<(u8, u8), (f64, u8)> = BTreeMap::new();
    let mut notes = Vec::new();
    for &t in tokens {
        match t {
            0..128 => {
                if let Some((start, vel)) = open.insert((program, t as u8), (now, velocity)) {
                    notes.push(Note { start, end: now, pitch: t as u8, velocity: vel, program });
                }
            }
            128..256 => {
                if let Some((start, vel)) = open.remove(&(program, (t - 128) as u8)) {
                    notes.push(Note { start, end: now, pitch: (t - 128) as u8, velocity: vel, program });
                }
            }
            _ if t < vel_base => now += f64::from(t - 256 + 1) * step,
            _ if t < prog_base => velocity = ((t - vel_base) * 128 / VELOCITY_BINS + 2).min(127) as u8,
            _ if t < prog_base + PROGRAMS => program = (t - prog_base) as u8,
            _ => {}
        }
        if now > MAX_SECONDS {
            break;
        }
    }
    let end = now + 0.5;
    for ((prog, pitch), (start, vel)) in open {
        notes.push(Note { start, end, pitch, velocity: vel, program: prog });
    }
    notes.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.pitch.cmp(&b.pitch)));
    notes
}

/// Notes → a format-0 Standard MIDI File (120 BPM, 480 ticks per beat; one channel per
/// instrument, drums on channel 10).
pub fn write(notes: &[Note]) -> Result<Vec<u8>> {
    const TPB: u16 = 480;
    let ticks = |s: f64| (s * f64::from(TPB) * 2.0).round().max(0.0) as u64; // 120 BPM: 2 beats/s
    let mut channels: BTreeMap<u8, u8> = BTreeMap::new();
    let mut next = 0u8;
    for n in notes {
        if n.program == DRUMS || channels.contains_key(&n.program) {
            continue;
        }
        if next == 9 {
            next += 1;
        }
        channels.insert(n.program, next % 16);
        next += 1;
    }
    let channel = |p: u8| if p == DRUMS { 9 } else { channels[&p] };
    let mut timed: Vec<(u64, u8, TrackEventKind<'static>)> = Vec::new();
    timed.push((0, 0, TrackEventKind::Meta(MetaMessage::Tempo(u24::new(500_000)))));
    for (&program, &ch) in &channels {
        let message = MidiMessage::ProgramChange { program: u7::new(program.min(127)) };
        timed.push((0, 1, TrackEventKind::Midi { channel: u4::new(ch), message }));
    }
    for n in notes {
        let ch = u4::new(channel(n.program));
        let key = u7::new(n.pitch.min(127));
        let on = MidiMessage::NoteOn { key, vel: u7::new(n.velocity.clamp(1, 127)) };
        let off = MidiMessage::NoteOff { key, vel: u7::new(0) };
        let (a, b) = (ticks(n.start), ticks(n.end).max(ticks(n.start) + 1));
        timed.push((a, 3, TrackEventKind::Midi { channel: ch, message: on }));
        timed.push((b, 2, TrackEventKind::Midi { channel: ch, message: off }));
    }
    timed.sort_by_key(|(t, order, _)| (*t, *order));
    let mut track = Vec::with_capacity(timed.len() + 1);
    let mut last = 0u64;
    for (t, _, kind) in timed {
        let delta = (t - last).min(u64::from(u28::max_value().as_int())) as u32;
        track.push(TrackEvent { delta: u28::new(delta), kind });
        last = t;
    }
    track.push(TrackEvent { delta: u28::new(0), kind: TrackEventKind::Meta(MetaMessage::EndOfTrack) });
    let smf = Smf { header: Header::new(Format::SingleTrack, Timing::Metrical(u15::new(TPB))), tracks: vec![track] };
    let mut out = Vec::new();
    smf.write_std(&mut out).map_err(|e| Error::model(format!("cannot write MIDI: {e}")))?;
    Ok(out)
}

/// Mono audio of the notes: a few harmonics per instrument family with an envelope, noise for drums.
pub fn render(notes: &[Note], sample_rate: u32) -> Vec<f32> {
    let sr = f64::from(sample_rate);
    let end = notes.iter().map(|n| n.end).fold(0.0, f64::max).min(MAX_SECONDS) + 0.3;
    let mut out = vec![0.0f32; (end * sr) as usize];
    let mut noise = 0x2545_f491_4f6c_dd1du64;
    for n in notes {
        let start = (n.start * sr) as usize;
        if start >= out.len() {
            continue;
        }
        let amp = f64::from(n.velocity) / 127.0 * 0.25;
        if n.program == DRUMS {
            let len = ((0.15 + f64::from(n.pitch % 12) * 0.01) * sr) as usize;
            for i in 0..len.min(out.len() - start) {
                noise ^= noise << 13;
                noise ^= noise >> 7;
                noise ^= noise << 17;
                let white = (noise >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                let env = (-(i as f64) / sr * 25.0).exp();
                out[start + i] += (white * env * amp) as f32;
            }
            continue;
        }
        let freq = 440.0 * 2f64.powf((f64::from(n.pitch) - 69.0) / 12.0);
        if freq * 2.0 >= sr {
            continue;
        }
        // Harmonic amplitudes and decay by General MIDI family.
        let (harmonics, decay): (&[f64], f64) = match n.program {
            0..=7 => (&[1.0, 0.5, 0.25, 0.12], 2.5),       // pianos
            16..=23 => (&[1.0, 0.0, 0.33, 0.0, 0.2], 0.0), // organs
            24..=31 => (&[1.0, 0.6, 0.3, 0.2], 3.5),       // guitars
            32..=39 => (&[1.0, 0.3], 2.0),                 // basses
            56..=63 => (&[1.0, 0.8, 0.6, 0.4], 0.3),       // brass
            72..=79 => (&[1.0, 0.1], 0.2),                 // pipes / flutes
            _ => (&[1.0, 0.4, 0.2], 1.0),
        };
        let held = (n.end - n.start).max(0.05);
        let len = (((held + 0.15) * sr) as usize).min(out.len() - start);
        for i in 0..len {
            let t = i as f64 / sr;
            let attack = (t / 0.01).min(1.0);
            let release = if t > held { (1.0 - (t - held) / 0.15).max(0.0) } else { 1.0 };
            let env = attack * release * (-t * decay).exp();
            let mut v = 0.0;
            for (h, a) in harmonics.iter().enumerate() {
                let f = freq * (h + 1) as f64;
                if *a > 0.0 && f * 2.0 < sr {
                    v += a * (std::f64::consts::TAU * f * t).sin();
                }
            }
            out[start + i] += (v * env * amp) as f32;
        }
    }
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 0.99 {
        let g = 0.99 / peak;
        out.iter_mut().for_each(|v| *v *= g);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece() -> Vec<Note> {
        vec![
            Note { start: 0.0, end: 0.5, pitch: 60, velocity: 100, program: 0 },
            Note { start: 0.0, end: 1.0, pitch: 64, velocity: 100, program: 0 },
            Note { start: 0.5, end: 1.5, pitch: 48, velocity: 60, program: 32 },
            Note { start: 1.0, end: 1.1, pitch: 36, velocity: 120, program: DRUMS },
        ]
    }

    #[test]
    fn tokens_round_trip_notes_at_the_step_resolution() {
        let toks = encode(&piece(), 10, 100);
        assert!(toks.iter().all(|&t| t < vocab_size(100)));
        let back = decode(&toks, 10, 100);
        assert_eq!(back.len(), 4);
        for (a, b) in piece().iter().zip(&back) {
            assert_eq!((a.pitch, a.program), (b.pitch, b.program));
            assert!((a.start - b.start).abs() < 0.011 && (a.end - b.end).abs() < 0.011);
            assert!((i32::from(a.velocity) - i32::from(b.velocity)).abs() <= 4);
        }
    }

    #[test]
    fn midi_files_round_trip() {
        let bytes = write(&piece()).unwrap();
        assert!(is_midi(&bytes));
        let back = parse(&bytes).unwrap();
        assert_eq!(back.len(), 4);
        for (a, b) in piece().iter().zip(&back) {
            assert_eq!((a.pitch, a.program, a.velocity), (b.pitch, b.program, b.velocity));
            assert!((a.start - b.start).abs() < 1e-3 && (a.end - b.end).abs() < 1e-3);
        }
    }

    #[test]
    fn rendering_makes_bounded_sound_of_the_right_length() {
        let pcm = render(&piece(), 8000);
        assert!((pcm.len() as f64 / 8000.0 - 1.8).abs() < 0.01);
        assert!(pcm.iter().all(|v| v.abs() <= 1.0) && pcm.iter().any(|v| v.abs() > 0.05));
    }

    #[test]
    fn long_waits_split_into_several_shift_tokens() {
        let notes = [Note { start: 3.0, end: 3.2, pitch: 70, velocity: 64, program: 73 }];
        let toks = encode(&notes, 10, 100);
        assert_eq!(toks.iter().filter(|&&t| (256..356).contains(&t)).count(), 4); // 300 steps + 20 steps
        assert_eq!(decode(&toks, 10, 100)[0].start, 3.0);
    }
}
