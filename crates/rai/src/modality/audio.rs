//! Audio: decoding (WAV, MP3, FLAC, Ogg Vorbis, AAC / M4A, and MIDI rendered by the built-in synth),
//! WAV output, resampling, log-mel spectrogram (encoders) and raw frames (codecs).

use crate::tensor::Mat;
use crate::{Error, Result};
use std::f32::consts::PI;
use std::io::Cursor;

/// Longest audio decoded from compressed formats, in seconds.
pub const MAX_DECODED_SECONDS: usize = 30 * 60;
/// Sample rate of MIDI rendered to audio.
pub const MIDI_SAMPLE_RATE: u32 = 22_050;

/// Any supported audio file to mono f32 samples in [-1, 1]: WAV, MP3, FLAC, Ogg Vorbis, AAC / M4A,
/// or a MIDI file (rendered by `midi::render`). Returns (samples, rate).
pub fn decode_audio(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE".as_slice()) {
        if let Ok(decoded) = decode_wav(bytes) {
            return Ok(decoded);
        }
    }
    if super::midi::is_midi(bytes) {
        let notes = super::midi::parse(bytes)?;
        return Ok((super::midi::render(&notes, MIDI_SAMPLE_RATE), MIDI_SAMPLE_RATE));
    }
    decode_compressed(bytes)
}

fn decode_compressed(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    use symphonia::core::audio::SampleBuffer;
    use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
    use symphonia::core::errors::Error as SymError;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let unsupported = |e: SymError| {
        Error::request(format!("cannot decode audio ({e}): send WAV, MP3, FLAC, Ogg Vorbis, AAC / M4A or MIDI"))
    };
    let source = MediaSourceStream::new(Box::new(Cursor::new(bytes.to_vec())), Default::default());
    let probed = symphonia::default::get_probe()
        .format(&Hint::new(), source, &FormatOptions::default(), &MetadataOptions::default())
        .map_err(unsupported)?;
    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| Error::request("the audio file has no audio track"))?;
    let track_id = track.id;
    let mut rate = track.codec_params.sample_rate.unwrap_or(0);
    let mut decoder =
        symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default()).map_err(unsupported)?;
    let mut mono = Vec::new();
    let mut buffer: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => break,
            Err(e) => return Err(unsupported(e)),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymError::DecodeError(_)) => continue, // a damaged frame: skip it
            Err(e) => return Err(unsupported(e)),
        };
        let spec = *decoded.spec();
        rate = spec.rate;
        let channels = spec.channels.count().max(1);
        let buf = match &mut buffer {
            Some(b) if b.capacity() >= decoded.capacity() * channels => b,
            _ => buffer.insert(SampleBuffer::new(decoded.capacity() as u64, spec)),
        };
        buf.copy_interleaved_ref(decoded);
        mono.extend(buf.samples().chunks(channels).map(|c| c.iter().sum::<f32>() / channels as f32));
        if rate > 0 && mono.len() > MAX_DECODED_SECONDS * rate as usize {
            break;
        }
    }
    if mono.is_empty() || rate == 0 {
        return Err(Error::request("the audio file has no samples"));
    }
    Ok((mono, rate))
}

/// Decode a WAV file to mono f32 samples in [-1, 1]. Returns (samples, rate).
pub fn decode_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::new(Cursor::new(bytes))
        .map_err(|e| Error::request(format!("cannot decode WAV audio: {e}")))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let inter: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<std::result::Result<_, _>>(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample.max(1) - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect()
        }
    }
    .map_err(|e| Error::request(format!("corrupt WAV data: {e}")))?;
    let mono = inter.chunks(ch).map(|c| c.iter().sum::<f32>() / c.len() as f32).collect();
    Ok((mono, spec.sample_rate))
}

/// 16-bit PCM mono WAV.
pub fn encode_wav(samples: &[f32], sample_rate: u32) -> Result<Vec<u8>> {
    let spec =
        hound::WavSpec { channels: 1, sample_rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut cur = Cursor::new(Vec::new());
    {
        let mut w = hound::WavWriter::new(&mut cur, spec).map_err(|e| Error::model(e.to_string()))?;
        for s in samples {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16).map_err(|e| Error::model(e.to_string()))?;
        }
        w.finalize().map_err(|e| Error::model(e.to_string()))?;
    }
    Ok(cur.into_inner())
}

/// Linear-interpolation resampler (good enough for speech features).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = from as f64 / to as f64;
    let n = ((x.len() as f64) / ratio).floor() as usize;
    (0..n)
        .map(|i| {
            let p = i as f64 * ratio;
            let j = p.floor() as usize;
            let f = (p - j as f64) as f32;
            let a = x[j.min(x.len() - 1)];
            let b = x[(j + 1).min(x.len() - 1)];
            a + (b - a) * f
        })
        .collect()
}

fn hz_to_mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}
fn mel_to_hz(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

/// Triangular mel filterbank `[n_mels, n_fft/2 + 1]` (HTK mel scale).
pub fn mel_filters(sr: u32, n_fft: usize, n_mels: usize) -> Vec<Vec<f32>> {
    let bins = n_fft / 2 + 1;
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr as f32 / 2.0));
    let pts: Vec<f32> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f32 / (n_mels + 1) as f32)).collect();
    let bin_hz = |b: usize| b as f32 * sr as f32 / n_fft as f32;
    (0..n_mels)
        .map(|m| {
            let (l, c, r) = (pts[m], pts[m + 1], pts[m + 2]);
            (0..bins)
                .map(|b| {
                    let f = bin_hz(b);
                    if f <= l || f >= r {
                        0.0
                    } else if f <= c {
                        (f - l) / (c - l)
                    } else {
                        (r - f) / (r - c)
                    }
                })
                .collect()
        })
        .collect()
}

/// In-place radix-2 FFT on (re, im); `re.len()` must be a power of two.
fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f32;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f32).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Log-mel spectrogram `[frames, n_mels]`, Whisper-style normalization
/// (`max(log10, max - 8)`, then `(x + 4) / 4`). `n_fft` is rounded up to a
/// power of two for the FFT; the Hann window keeps length `n_fft`.
pub fn log_mel(x: &[f32], sr: u32, n_fft: usize, hop: usize, n_mels: usize) -> Mat {
    let size = n_fft.next_power_of_two();
    let window: Vec<f32> = (0..n_fft).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f32 / n_fft as f32).cos()).collect();
    let filters = mel_filters(sr, size, n_mels);
    let n_frames = x.len() / hop + 1;
    let pad = n_fft / 2;
    let sample = |i: isize| -> f32 {
        // reflect padding
        let n = x.len() as isize;
        if n == 0 {
            return 0.0;
        }
        let mut j = i;
        if j < 0 {
            j = -j;
        }
        if j >= n {
            j = 2 * (n - 1) - j;
        }
        x[j.clamp(0, n - 1) as usize]
    };
    let mut out = Mat::zeros(n_frames, n_mels);
    let mut re = vec![0f32; size];
    let mut im = vec![0f32; size];
    for f in 0..n_frames {
        re.iter_mut().for_each(|v| *v = 0.0);
        im.iter_mut().for_each(|v| *v = 0.0);
        let start = (f * hop) as isize - pad as isize;
        for i in 0..n_fft {
            re[i] = sample(start + i as isize) * window[i];
        }
        fft(&mut re, &mut im);
        let row = out.row_mut(f);
        for (m, filt) in filters.iter().enumerate() {
            let mut e = 0.0;
            for (b, w) in filt.iter().enumerate() {
                if *w > 0.0 {
                    e += w * (re[b] * re[b] + im[b] * im[b]);
                }
            }
            row[m] = e.max(1e-10).log10();
        }
    }
    let mx = out.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in out.data.iter_mut() {
        *v = ((*v).max(mx - 8.0) + 4.0) / 4.0;
    }
    out
}

/// Concatenate `stack` consecutive rows (zero-padding the tail).
pub fn stack_frames(m: &Mat, stack: usize) -> Mat {
    let stack = stack.max(1);
    let rows = m.rows.div_ceil(stack).max(1);
    let mut out = Mat::zeros(rows, m.cols * stack);
    for r in 0..m.rows {
        let (o, k) = (r / stack, r % stack);
        out.row_mut(o)[k * m.cols..(k + 1) * m.cols].copy_from_slice(m.row(r));
    }
    out
}

/// Split PCM into codec frames of `frame` samples (zero-padded).
pub fn frames(pcm: &[f32], frame: usize) -> Mat {
    let rows = pcm.len().div_ceil(frame).max(1);
    let mut data = vec![0f32; rows * frame];
    data[..pcm.len()].copy_from_slice(pcm);
    Mat::from_vec(rows, frame, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_roundtrip_and_mel() {
        let sr = 16_000;
        let tone: Vec<f32> = (0..sr).map(|i| (2.0 * PI * 440.0 * i as f32 / sr as f32).sin() * 0.5).collect();
        let wav = encode_wav(&tone, sr).unwrap();
        let (back, r) = decode_wav(&wav).unwrap();
        assert_eq!(r, sr);
        assert!((back[100] - tone[100]).abs() < 1e-3);
        let mel = log_mel(&back, sr, 400, 160, 80);
        assert_eq!(mel.cols, 80);
        assert_eq!(mel.rows, sr as usize / 160 + 1);
        // 440 Hz should be the loudest band region in the low mel bins.
        let row = mel.row(50);
        let argmax = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!(argmax < 30, "argmax {argmax}");
        assert_eq!(resample(&tone, 16_000, 8_000).len(), 8_000);
    }
}
