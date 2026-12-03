//! 3D: OBJ / ASCII PLY / JSON point clouds → voxel grid → patches, and voxel
//! grids → OBJ meshes (exposed voxel faces).

use crate::tensor::Mat;
use crate::{Error, Result};
use std::collections::HashMap;

pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[usize; 3]>,
}

pub fn parse(bytes: &[u8]) -> Result<Mesh> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| Error::request("3D input must be text (OBJ, ASCII PLY or JSON)"))?;
    let t = text.trim_start();
    if t.starts_with('{') {
        return parse_json(t);
    }
    if t.starts_with("ply") {
        return parse_ply(t);
    }
    parse_obj(t)
}

fn parse_json(t: &str) -> Result<Mesh> {
    let v: serde_json::Value = serde_json::from_str(t)?;
    let pts = v
        .get("points")
        .or_else(|| v.get("vertices"))
        .and_then(|p| p.as_array())
        .ok_or_else(|| Error::request("3D JSON needs 'points' or 'vertices'"))?;
    let vertices = pts
        .iter()
        .map(|p| {
            let a = p.as_array().filter(|a| a.len() >= 3).ok_or_else(|| Error::request("point must be [x, y, z]"))?;
            Ok([
                a[0].as_f64().unwrap_or(0.0) as f32,
                a[1].as_f64().unwrap_or(0.0) as f32,
                a[2].as_f64().unwrap_or(0.0) as f32,
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let faces = v
        .get("faces")
        .and_then(|f| f.as_array())
        .map(|fs| {
            fs.iter()
                .filter_map(|f| f.as_array().filter(|a| a.len() >= 3))
                .map(|a| {
                    [
                        a[0].as_u64().unwrap_or(0) as usize,
                        a[1].as_u64().unwrap_or(0) as usize,
                        a[2].as_u64().unwrap_or(0) as usize,
                    ]
                })
                .collect()
        })
        .unwrap_or_default();
    check(Mesh { vertices, faces })
}

fn parse_obj(t: &str) -> Result<Mesh> {
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for line in t.lines() {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("v") => {
                let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
                if c.len() == 3 {
                    vertices.push([c[0], c[1], c[2]]);
                }
            }
            Some("f") => {
                let idx: Vec<usize> = it
                    .filter_map(|s| s.split('/').next()?.parse::<i64>().ok())
                    .map(|i| if i < 0 { (vertices.len() as i64 + i) as usize } else { (i - 1) as usize })
                    .collect();
                for k in 1..idx.len().saturating_sub(1) {
                    faces.push([idx[0], idx[k], idx[k + 1]]);
                }
            }
            _ => {}
        }
    }
    check(Mesh { vertices, faces })
}

fn parse_ply(t: &str) -> Result<Mesh> {
    let mut lines = t.lines();
    let (mut nv, mut nf) = (0usize, 0usize);
    for line in lines.by_ref() {
        let l = line.trim();
        if l.starts_with("format") && !l.contains("ascii") {
            return Err(Error::request("only ASCII PLY is supported"));
        }
        if let Some(n) = l.strip_prefix("element vertex ") {
            nv = n.trim().parse().unwrap_or(0);
        }
        if let Some(n) = l.strip_prefix("element face ") {
            nf = n.trim().parse().unwrap_or(0);
        }
        if l == "end_header" {
            break;
        }
    }
    let mut vertices = Vec::with_capacity(nv);
    for _ in 0..nv {
        let c: Vec<f32> =
            lines.next().unwrap_or("").split_whitespace().take(3).filter_map(|s| s.parse().ok()).collect();
        if c.len() == 3 {
            vertices.push([c[0], c[1], c[2]]);
        }
    }
    let mut faces = Vec::new();
    for _ in 0..nf {
        let idx: Vec<usize> =
            lines.next().unwrap_or("").split_whitespace().skip(1).filter_map(|s| s.parse().ok()).collect();
        for k in 1..idx.len().saturating_sub(1) {
            faces.push([idx[0], idx[k], idx[k + 1]]);
        }
    }
    check(Mesh { vertices, faces })
}

fn check(m: Mesh) -> Result<Mesh> {
    if m.vertices.is_empty() {
        return Err(Error::request("3D input has no vertices"));
    }
    if m.faces.iter().flatten().any(|&i| i >= m.vertices.len()) {
        return Err(Error::request("3D face references a missing vertex"));
    }
    Ok(m)
}

/// Occupancy grid `grid³` (x fastest, then y, then z), values 0/1. The mesh is
/// centered and scaled to fit; faces are sampled densely so surfaces are solid.
pub fn voxelize(m: &Mesh, grid: usize) -> Vec<f32> {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in &m.vertices {
        for a in 0..3 {
            lo[a] = lo[a].min(v[a]);
            hi[a] = hi[a].max(v[a]);
        }
    }
    let ext = (0..3).map(|a| hi[a] - lo[a]).fold(1e-6f32, f32::max);
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0];
    let g = grid as f32;
    let mut vox = vec![0f32; grid * grid * grid];
    let mut mark = |p: [f32; 3]| {
        let idx: Vec<usize> = (0..3)
            .map(|a| (((p[a] - center[a]) / ext + 0.5) * (g - 1.0)).round().clamp(0.0, g - 1.0) as usize)
            .collect();
        vox[(idx[2] * grid + idx[1]) * grid + idx[0]] = 1.0;
    };
    for v in &m.vertices {
        mark(*v);
    }
    for f in &m.faces {
        let (a, b, c) = (m.vertices[f[0]], m.vertices[f[1]], m.vertices[f[2]]);
        let span =
            (0..3).map(|k| (a[k] - b[k]).abs().max((a[k] - c[k]).abs()).max((b[k] - c[k]).abs())).fold(0f32, f32::max);
        let steps = ((span / ext) * g * 2.0).ceil().clamp(1.0, 4.0 * g) as usize;
        for i in 0..=steps {
            for j in 0..=(steps - i) {
                let (u, w) = (i as f32 / steps as f32, j as f32 / steps as f32);
                let t = 1.0 - u - w;
                mark([0, 1, 2].map(|k| a[k] * t + b[k] * u + c[k] * w));
            }
        }
    }
    vox
}

/// Split a voxel grid into `patch³` blocks → `[(grid/patch)³, patch³]`.
pub fn voxel_patches(vox: &[f32], grid: usize, patch: usize) -> Mat {
    let g = grid / patch;
    let mut m = Mat::zeros(g * g * g, patch * patch * patch);
    for bz in 0..g {
        for by in 0..g {
            for bx in 0..g {
                let row = m.row_mut((bz * g + by) * g + bx);
                let mut i = 0;
                for z in 0..patch {
                    for y in 0..patch {
                        for x in 0..patch {
                            let (xx, yy, zz) = (bx * patch + x, by * patch + y, bz * patch + z);
                            row[i] = vox[(zz * grid + yy) * grid + xx];
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    m
}

pub fn unpatch_voxels(m: &Mat, grid: usize, patch: usize) -> Vec<f32> {
    let g = grid / patch;
    let mut vox = vec![0f32; grid * grid * grid];
    for bz in 0..g {
        for by in 0..g {
            for bx in 0..g {
                let row = m.row((bz * g + by) * g + bx);
                let mut i = 0;
                for z in 0..patch {
                    for y in 0..patch {
                        for x in 0..patch {
                            vox[((bz * patch + z) * grid + by * patch + y) * grid + bx * patch + x] = row[i];
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    vox
}

/// OBJ with one quad per exposed voxel face, in a unit cube centered on 0.
pub fn voxels_to_obj(vox: &[f32], grid: usize, threshold: f32) -> (String, usize) {
    let filled = |x: isize, y: isize, z: isize| -> bool {
        let g = grid as isize;
        x >= 0 && y >= 0 && z >= 0 && x < g && y < g && z < g && vox[((z * g + y) * g + x) as usize] >= threshold
    };
    let mut verts: HashMap<(usize, usize, usize), usize> = HashMap::new();
    let mut vlist = Vec::new();
    let mut faces = Vec::new();
    let mut vid = |p: (usize, usize, usize), vlist: &mut Vec<(usize, usize, usize)>| -> usize {
        *verts.entry(p).or_insert_with(|| {
            vlist.push(p);
            vlist.len()
        })
    };
    // (neighbor offset, the 4 corners of that face, counter-clockwise from outside)
    let dirs: [([isize; 3], [[usize; 3]; 4]); 6] = [
        ([1, 0, 0], [[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        ([-1, 0, 0], [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]]),
        ([0, 1, 0], [[0, 1, 0], [0, 1, 1], [1, 1, 1], [1, 1, 0]]),
        ([0, -1, 0], [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]]),
        ([0, 0, 1], [[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
        ([0, 0, -1], [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]]),
    ];
    for z in 0..grid {
        for y in 0..grid {
            for x in 0..grid {
                if !filled(x as isize, y as isize, z as isize) {
                    continue;
                }
                for (d, corners) in &dirs {
                    if filled(x as isize + d[0], y as isize + d[1], z as isize + d[2]) {
                        continue;
                    }
                    let ids: Vec<usize> =
                        corners.iter().map(|c| vid((x + c[0], y + c[1], z + c[2]), &mut vlist)).collect();
                    faces.push(ids);
                }
            }
        }
    }
    let mut obj = String::from("# generated by rai-engine\n");
    let s = 1.0 / grid as f32;
    for (x, y, z) in &vlist {
        obj.push_str(&format!("v {:.5} {:.5} {:.5}\n", *x as f32 * s - 0.5, *y as f32 * s - 0.5, *z as f32 * s - 0.5));
    }
    for f in &faces {
        obj.push_str(&format!("f {} {} {} {}\n", f[0], f[1], f[2], f[3]));
    }
    (obj, faces.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_roundtrip() {
        let obj = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nf 1 2 3 4\nf 5 6 7 8\n";
        let m = parse(obj.as_bytes()).unwrap();
        assert_eq!(m.faces.len(), 4);
        let vox = voxelize(&m, 8);
        assert!(vox.iter().sum::<f32>() >= 16.0);
        let p = voxel_patches(&vox, 8, 4);
        assert_eq!((p.rows, p.cols), (8, 64));
        assert_eq!(unpatch_voxels(&p, 8, 4), vox);
        let (out, nf) = voxels_to_obj(&vox, 8, 0.5);
        assert!(nf > 0 && out.contains("\nf "));
    }
}
