//! Media preprocessing and postprocessing. Training code calls the same
//! functions (through the `preprocess` task) so features always match.

pub mod audio;
pub mod codec;
pub mod image;
pub mod mesh;
pub mod midi;
pub mod video;

use crate::Result;
use crate::nn::{CodecGeometry, EncoderInput};
use crate::tensor::Mat;

/// Encoder features for one media item.
pub fn encoder_features(input: &EncoderInput, modality: &str, bytes: &[u8]) -> Result<Vec<Mat>> {
    match (input, modality) {
        (EncoderInput::Image { size, patch, channels }, "image") => {
            Ok(vec![image::patches(&image::decode(bytes)?, *size, *patch, *channels)])
        }
        (EncoderInput::Image { size, patch, channels }, "video") => {
            let frames = video::decode(bytes)?;
            Ok(frames.iter().map(|f| image::patches(f, *size, *patch, *channels)).collect())
        }
        (EncoderInput::Audio { sample_rate, n_mels, n_fft, hop, stack, max_seconds }, "audio") => {
            let (samples, sr) = audio::decode_audio(bytes)?;
            let pcm = audio::resample(&samples, sr, *sample_rate);
            let window = (*max_seconds * *sample_rate as f32) as usize;
            let mut out = Vec::new();
            for piece in pcm.chunks(window.max(1)) {
                let mel = audio::log_mel(piece, *sample_rate, *n_fft, *hop, *n_mels);
                out.push(audio::stack_frames(&mel, *stack));
            }
            if out.is_empty() {
                out.push(Mat::zeros(1, n_mels * stack));
            }
            Ok(out)
        }
        (EncoderInput::Mesh { grid, patch }, "mesh") => {
            let vox = mesh::voxelize(&mesh::parse(bytes)?, *grid);
            Ok(vec![mesh::voxel_patches(&vox, *grid, *patch)])
        }
        (inp, m) => Err(crate::Error::request(format!("encoder for '{}' cannot take '{m}' input", inp.modality()))),
    }
}

/// Codec patches (values the codec quantizes) for one media item.
pub fn codec_patches(geom: &CodecGeometry, modality: &str, bytes: &[u8], max_frames: usize) -> Result<Vec<Mat>> {
    match (geom, modality) {
        (CodecGeometry::Image { size, patch, channels }, "image") => {
            Ok(vec![image::patches(&image::decode(bytes)?, *size, *patch, *channels)])
        }
        (CodecGeometry::Image { size, patch, channels }, "video") => {
            let frames = video::decode(bytes)?;
            let frames = video::sample_frames(frames, max_frames);
            Ok(frames.iter().map(|f| image::patches(f, *size, *patch, *channels)).collect())
        }
        (CodecGeometry::Audio { sample_rate, frame }, "audio") => {
            let (samples, sr) = audio::decode_audio(bytes)?;
            let pcm = audio::resample(&samples, sr, *sample_rate);
            Ok(vec![audio::frames(&pcm, *frame)])
        }
        (CodecGeometry::Mesh { grid, patch }, "mesh") => {
            let vox = mesh::voxelize(&mesh::parse(bytes)?, *grid);
            Ok(vec![mesh::voxel_patches(&vox, *grid, *patch)])
        }
        (CodecGeometry::Midi { step_ms, shift_steps }, "midi") => {
            let tokens = midi::encode(&midi::parse(bytes)?, *step_ms, *shift_steps);
            Ok(vec![Mat { rows: tokens.len(), cols: 1, data: tokens.into_iter().map(|t| t as f32).collect() }])
        }
        (g, m) => Err(crate::Error::request(format!("codec for '{}' cannot take '{m}' input", g.modality()))),
    }
}

/// Preprocess media without a loaded model (for training pipelines).
///
/// Request: `{"modality": "image"|"video"|"audio"|"mesh"|"midi", "data": <base64>,
/// "encoder_input": <EncoderInput JSON>}` or `{..., "codec_geometry": <CodecGeometry JSON>}`.
/// Returns `{"items": [{"rows", "cols", "f32_b64"}]}` (little-endian f32).
pub fn preprocess_standalone(req: &serde_json::Value, max_bytes: usize) -> Result<serde_json::Value> {
    use serde_json::json;
    let modality = crate::json::str_field(req, "modality")?;
    let bytes =
        crate::json::decode_media(req.get("data").ok_or_else(|| crate::Error::request("missing 'data'"))?, max_bytes)?;
    let items = if let Some(e) = req.get("encoder_input") {
        let input: EncoderInput = serde_json::from_value(e.clone())?;
        encoder_features(&input, modality, &bytes)?
    } else if let Some(g) = req.get("codec_geometry") {
        let geom: CodecGeometry = serde_json::from_value(g.clone())?;
        let frames = crate::json::opt_usize(req, "frames").unwrap_or(8);
        codec_patches(&geom, modality, &bytes, frames)?
    } else {
        return Err(crate::Error::request("send 'encoder_input' or 'codec_geometry'"));
    };
    Ok(json!({ "items": items.iter().map(|m| json!({ "rows": m.rows, "cols": m.cols,
        "f32_b64": crate::json::b64_encode(bytemuck::cast_slice(&m.data)) })).collect::<Vec<_>>() }))
}
