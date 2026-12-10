//! Video: GIF, animated WebP and Y4M (YUV4MPEG2, 4:2:0) input, GIF output. No ffmpeg needed;
//! convert MP4/WebM to Y4M or GIF upstream (`rodasai-train import` does it with ffmpeg).

use crate::{Error, Result};
use image::codecs::gif::{GifDecoder, GifEncoder, Repeat};
use image::{AnimationDecoder, DynamicImage, Frame, ImageBuffer, Rgb, RgbImage};
use std::io::Cursor;

pub fn decode(bytes: &[u8]) -> Result<Vec<DynamicImage>> {
    if bytes.starts_with(b"YUV4MPEG2") {
        return decode_y4m(bytes);
    }
    if bytes.starts_with(b"GIF8") {
        let dec = GifDecoder::new(Cursor::new(bytes)).map_err(|e| Error::request(format!("bad GIF: {e}")))?;
        let frames = dec.into_frames().collect_frames().map_err(|e| Error::request(format!("bad GIF: {e}")))?;
        return Ok(frames.into_iter().map(|f| DynamicImage::ImageRgba8(f.into_buffer())).collect());
    }
    if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP".as_slice()) {
        let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(bytes))
            .map_err(|e| Error::request(format!("bad WebP: {e}")))?;
        if dec.has_animation() {
            let frames = dec.into_frames().collect_frames().map_err(|e| Error::request(format!("bad WebP: {e}")))?;
            return Ok(frames.into_iter().map(|f| DynamicImage::ImageRgba8(f.into_buffer())).collect());
        }
    }
    // A single still image is a 1-frame video.
    Ok(vec![super::image::decode(bytes).map_err(|_| {
        Error::request("unsupported video format: send GIF, animated WebP or Y4M (YUV4MPEG2), or a list of frames")
    })?])
}

/// Keep at most `max` frames, evenly spaced.
pub fn sample_frames(frames: Vec<DynamicImage>, max: usize) -> Vec<DynamicImage> {
    if max == 0 || frames.len() <= max {
        return frames;
    }
    let n = frames.len();
    (0..max).map(|i| frames[i * n / max].clone()).collect()
}

fn decode_y4m(bytes: &[u8]) -> Result<Vec<DynamicImage>> {
    let nl = bytes.iter().position(|&b| b == b'\n').ok_or_else(|| Error::request("bad Y4M header"))?;
    let header = std::str::from_utf8(&bytes[..nl]).map_err(|_| Error::request("bad Y4M header"))?;
    let (mut w, mut h) = (0usize, 0usize);
    for tok in header.split_whitespace().skip(1) {
        match tok.as_bytes()[0] {
            b'W' => w = tok[1..].parse().unwrap_or(0),
            b'H' => h = tok[1..].parse().unwrap_or(0),
            b'C' if !tok.starts_with("C420") => {
                return Err(Error::request("only 4:2:0 Y4M is supported"));
            }
            _ => {}
        }
    }
    if w == 0 || h == 0 || w * h > 8192 * 8192 {
        return Err(Error::request("bad Y4M dimensions"));
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let frame_len = w * h + 2 * cw * ch;
    let mut pos = nl + 1;
    let mut out = Vec::new();
    while pos < bytes.len() {
        let fnl = bytes[pos..].iter().position(|&b| b == b'\n').ok_or_else(|| Error::request("bad Y4M frame"))?;
        if !bytes[pos..].starts_with(b"FRAME") {
            return Err(Error::request("bad Y4M frame marker"));
        }
        pos += fnl + 1;
        if pos + frame_len > bytes.len() {
            break;
        }
        let y = &bytes[pos..pos + w * h];
        let u = &bytes[pos + w * h..pos + w * h + cw * ch];
        let v = &bytes[pos + w * h + cw * ch..pos + frame_len];
        let mut img = RgbImage::new(w as u32, h as u32);
        for yy in 0..h {
            for xx in 0..w {
                let yv = y[yy * w + xx] as f32 - 16.0;
                let uv = u[(yy / 2) * cw + xx / 2] as f32 - 128.0;
                let vv = v[(yy / 2) * cw + xx / 2] as f32 - 128.0;
                let r = 1.164 * yv + 1.596 * vv;
                let g = 1.164 * yv - 0.392 * uv - 0.813 * vv;
                let b = 1.164 * yv + 2.017 * uv;
                img.put_pixel(
                    xx as u32,
                    yy as u32,
                    Rgb([r.clamp(0.0, 255.0) as u8, g.clamp(0.0, 255.0) as u8, b.clamp(0.0, 255.0) as u8]),
                );
            }
        }
        out.push(DynamicImage::ImageRgb8(img));
        pos += frame_len;
    }
    if out.is_empty() {
        return Err(Error::request("Y4M stream has no frames"));
    }
    Ok(out)
}

/// Encode frames as an endlessly looping GIF.
pub fn encode_gif(frames: &[ImageBuffer<Rgb<u8>, Vec<u8>>], fps: f32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    {
        let mut enc = GifEncoder::new_with_speed(&mut out, 10);
        enc.set_repeat(Repeat::Infinite).map_err(|e| Error::model(e.to_string()))?;
        let delay = image::Delay::from_numer_denom_ms(1000, fps.max(1.0) as u32);
        for f in frames {
            let rgba = DynamicImage::ImageRgb8(f.clone()).to_rgba8();
            enc.encode_frame(Frame::from_parts(rgba, 0, 0, delay)).map_err(|e| Error::model(e.to_string()))?;
        }
    }
    Ok(out)
}
