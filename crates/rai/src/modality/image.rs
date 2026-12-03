//! Images: decode, resize, patchify (values in [-1, 1]) and back to PNG.

use crate::tensor::Mat;
use crate::{Error, Result};
use image::{DynamicImage, ImageBuffer, ImageFormat, Rgb, imageops::FilterType};
use std::io::Cursor;

pub fn decode(bytes: &[u8]) -> Result<DynamicImage> {
    image::load_from_memory(bytes).map_err(|e| Error::request(format!("cannot decode image: {e}")))
}

/// Resize to `size × size` and split into patches. Row-major patches, each
/// patch laid out as `(py, px, channel)`. Values are mapped to [-1, 1].
pub fn patches(img: &DynamicImage, size: usize, patch: usize, channels: usize) -> Mat {
    let img = img.resize_exact(size as u32, size as u32, FilterType::Triangle);
    let g = size / patch;
    let mut m = Mat::zeros(g * g, patch * patch * channels);
    let rgb = img.to_rgb8();
    let gray = (channels == 1).then(|| img.to_luma8());
    for gy in 0..g {
        for gx in 0..g {
            let row = m.row_mut(gy * g + gx);
            let mut i = 0;
            for py in 0..patch {
                for px in 0..patch {
                    let (x, y) = ((gx * patch + px) as u32, (gy * patch + py) as u32);
                    if let Some(gray) = &gray {
                        row[i] = gray.get_pixel(x, y)[0] as f32 / 127.5 - 1.0;
                        i += 1;
                    } else {
                        let p = rgb.get_pixel(x, y);
                        for c in 0..channels.min(3) {
                            row[i] = p[c] as f32 / 127.5 - 1.0;
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    m
}

/// Inverse of [`patches`]: returns an RGB image.
pub fn unpatch(m: &Mat, size: usize, patch: usize, channels: usize) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let g = size / patch;
    let mut img = ImageBuffer::new(size as u32, size as u32);
    let to_u8 = |v: f32| ((v.clamp(-1.0, 1.0) + 1.0) * 127.5).round() as u8;
    for gy in 0..g {
        for gx in 0..g {
            let row = m.row(gy * g + gx);
            let mut i = 0;
            for py in 0..patch {
                for px in 0..patch {
                    let px_val = if channels == 1 {
                        let v = to_u8(row[i]);
                        i += 1;
                        Rgb([v, v, v])
                    } else {
                        let p = Rgb([to_u8(row[i]), to_u8(row[i + 1]), to_u8(row[i + 2])]);
                        i += channels;
                        p
                    };
                    img.put_pixel((gx * patch + px) as u32, (gy * patch + py) as u32, px_val);
                }
            }
        }
    }
    img
}

pub fn encode_png(img: &ImageBuffer<Rgb<u8>, Vec<u8>>) -> Result<Vec<u8>> {
    let mut out = Cursor::new(Vec::new());
    img.write_to(&mut out, ImageFormat::Png).map_err(|e| Error::model(format!("png encode: {e}")))?;
    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_roundtrip() {
        let mut img = ImageBuffer::new(8, 8);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgb([(x * 30) as u8, (y * 30) as u8, 128]);
        }
        let dynimg = DynamicImage::ImageRgb8(img.clone());
        let m = patches(&dynimg, 8, 4, 3);
        assert_eq!((m.rows, m.cols), (4, 48));
        let back = unpatch(&m, 8, 4, 3);
        assert_eq!(back, img);
        let png = encode_png(&back).unwrap();
        assert!(decode(&png).is_ok());
    }
}
