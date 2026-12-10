//! Media generation and editing: the LM samples codec tokens (constrained to
//! the codec's id range) which the codec decodes back to pixels, samples or voxels.

use super::RunCtx;
use super::generate::{GenOptions, generate};
use super::prompt::{self, Prompt};
use super::spec::{MediaLength, TaskSpec};
use crate::json::b64_encode;
use crate::modality::{audio, image, mesh, video};
use crate::nn::CodecGeometry;
use crate::sampling::{Mask, Sampler};
use crate::{Error, Result};
use serde_json::{Value, json};

pub fn run(ctx: &RunCtx, spec: &TaskSpec, req: &Value) -> Result<Value> {
    let output = spec.output.as_deref().ok_or_else(|| Error::model("media task without 'output'"))?;
    let codec_name = spec.codecs.get(output).ok_or_else(|| Error::model(format!("no codec for {output}")))?;
    let mut p = Prompt::default();
    prompt::render(ctx, spec, &spec.template, req, &mut p)?;
    generate_media(ctx, &spec.lm, &p, output, codec_name, spec.length, spec.end_token.as_deref())
}

/// Sample codec tokens after `p` and decode them into `output` media.
pub fn generate_media(
    ctx: &RunCtx,
    lm_name: &str,
    p: &Prompt,
    output: &str,
    codec_name: &str,
    length: MediaLength,
    end_token: Option<&str>,
) -> Result<Value> {
    let model = ctx.model;
    let codec = model.codec(codec_name)?;
    let lm = model.transformer(lm_name)?;
    let range = model.tokenizer.range(&codec.range_name()).ok_or_else(|| Error::model("codec range missing"))?.clone();
    let geom = codec.geometry().clone();
    let per_item = geom.tokens_per_item();

    let frames = ctx.param_usize("frames").unwrap_or(8).clamp(1, 256);
    let (n_tokens, min_tokens) = match (output, length) {
        ("video", _) => (per_item * frames, per_item * frames),
        ("audio", MediaLength::Duration) => {
            let d = ctx.param_f32("duration").unwrap_or(10.0).clamp(0.1, 600.0);
            let n = (d * per_item as f32).ceil() as usize;
            (n, n)
        }
        ("midi", _) => (ctx.param_usize("max_tokens").unwrap_or(4096).clamp(1, 1 << 20), 1),
        ("audio", MediaLength::Variable) => {
            let m = ctx.param_f32("max_seconds").unwrap_or(30.0).clamp(0.1, 600.0);
            ((m * per_item as f32).ceil() as usize, ctx.param_usize("min_tokens").unwrap_or(1))
        }
        _ => (per_item, per_item),
    };
    if n_tokens > ctx.limits.max_new_tokens.max(per_item * frames) {
        return Err(Error::request(format!("request needs {n_tokens} tokens, over the engine limit")));
    }
    let end_id = end_token.and_then(|t| model.tokenizer.special(t));
    let mut sampling = ctx.sampling()?;
    sampling.max_tokens = n_tokens;
    let mut allow = vec![(range.start, range.end())];
    let mut stop_ids = Vec::new();
    if length == MediaLength::Variable || output == "midi" {
        if let Some(e) = end_id {
            allow.push((e, e + 1));
            stop_ids.push(e);
        }
    }
    let n = ctx.param_usize("n").unwrap_or(1).clamp(1, ctx.limits.max_media_items);
    let started = std::time::Instant::now();
    let mut items = Vec::with_capacity(n);
    let mut usage = 0;
    for i in 0..n {
        let mut s = sampling.clone();
        s.seed = sampling.seed.map(|x| x.wrapping_add(i as u64));
        let mut sampler = Sampler::new(s);
        let g = generate(
            ctx,
            lm,
            p,
            &mut sampler,
            GenOptions {
                max_new: n_tokens,
                min_new: min_tokens,
                mask: Mask::only(allow.clone()),
                stop_ids: stop_ids.clone(),
                stop_strings: &[],
                stream_text: false,
                progress_every: 32,
                hold_after: None,
                tag: None,
            },
        )?;
        if g.finish_reason == "cancelled" {
            return Err(Error::Cancelled);
        }
        usage += g.ids.len();
        let codes: Vec<u32> = g.ids.iter().filter(|&&id| range.contains(id)).map(|&id| id - range.start).collect();
        let patches = codec.decode(&codes)?;
        items.push(render_output(ctx, output, &geom, &patches, frames)?);
        if ctx.streaming() && !ctx.emit(json!({ "type": "item", "index": i })) {
            return Err(Error::Cancelled);
        }
    }
    let key = match output {
        "image" => "images",
        "video" => "videos",
        "audio" => "audios",
        "midi" => "midis",
        _ => "meshes",
    };
    let mut out = json!({ key: items, "usage": { "prompt_tokens": p.len(), "generated_tokens": usage },
        "timing": { "seconds": started.elapsed().as_secs_f64() } });
    // Convenience singular field for n == 1.
    if n == 1 {
        let single = out[key][0].clone();
        out[output] = single;
    }
    Ok(out)
}

fn render_output(
    ctx: &RunCtx,
    output: &str,
    geom: &CodecGeometry,
    patches: &crate::tensor::Mat,
    frames: usize,
) -> Result<Value> {
    match (output, geom) {
        ("image", CodecGeometry::Image { size, patch, channels }) => {
            let img = image::unpatch(patches, *size, *patch, *channels);
            Ok(
                json!({ "mime": "image/png", "width": size, "height": size, "b64": b64_encode(&image::encode_png(&img)?) }),
            )
        }
        ("video", CodecGeometry::Image { size, patch, channels }) => {
            let per = (size / patch) * (size / patch);
            let fps = ctx.param_f32("fps").unwrap_or(8.0);
            let imgs: Vec<_> = (0..frames)
                .filter(|f| (f + 1) * per <= patches.rows)
                .map(|f| image::unpatch(&patches.slice_rows(f * per, (f + 1) * per), *size, *patch, *channels))
                .collect();
            let gif = video::encode_gif(&imgs, fps)?;
            let frames_png = if ctx.param_bool("return_frames").unwrap_or(false) {
                json!(imgs.iter().map(|i| image::encode_png(i).map(|b| b64_encode(&b))).collect::<Result<Vec<_>>>()?)
            } else {
                Value::Null
            };
            Ok(json!({ "mime": "image/gif", "width": size, "height": size, "frames": imgs.len(), "fps": fps,
                "b64": b64_encode(&gif), "frames_png": frames_png }))
        }
        ("audio", CodecGeometry::Audio { sample_rate, .. }) => {
            let wav = audio::encode_wav(&patches.data, *sample_rate)?;
            Ok(json!({ "mime": "audio/wav", "sample_rate": sample_rate,
                "duration": patches.data.len() as f32 / *sample_rate as f32, "b64": b64_encode(&wav) }))
        }
        ("mesh", CodecGeometry::Mesh { grid, patch }) => {
            let vox = mesh::unpatch_voxels(patches, *grid, *patch);
            let thr = ctx.param_f32("threshold").unwrap_or(0.5);
            let (obj, faces) = mesh::voxels_to_obj(&vox, *grid, thr);
            let filled = vox.iter().filter(|&&v| v >= thr).count();
            Ok(
                json!({ "mime": "model/obj", "format": "obj", "obj": obj, "faces": faces, "grid": grid, "filled_voxels": filled }),
            )
        }
        ("midi", CodecGeometry::Midi { step_ms, shift_steps }) => {
            let tokens: Vec<u32> = patches.data.iter().map(|&v| v as u32).collect();
            let notes = crate::modality::midi::decode(&tokens, *step_ms, *shift_steps);
            let duration = notes.iter().map(|n| n.end).fold(0.0, f64::max);
            let mut out = json!({ "mime": "audio/midi", "format": "mid", "notes": notes.len(), "duration": duration,
                "b64": b64_encode(&crate::modality::midi::write(&notes)?) });
            if ctx.param_bool("render_audio").unwrap_or(false) {
                let rate = audio::MIDI_SAMPLE_RATE;
                let wav = audio::encode_wav(&crate::modality::midi::render(&notes, rate), rate)?;
                out["audio"] = json!({ "mime": "audio/wav", "sample_rate": rate, "b64": b64_encode(&wav) });
            }
            Ok(out)
        }
        (o, g) => Err(Error::model(format!("output '{o}' does not match codec modality '{}'", g.modality()))),
    }
}
