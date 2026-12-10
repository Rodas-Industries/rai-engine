//! 3D: OBJ / ASCII PLY / STL (binary or ASCII) / glTF binary (GLB) / JSON point clouds → voxel grid
//! → patches, and voxel grids → OBJ meshes (exposed voxel faces).

use crate::tensor::Mat;
use crate::{Error, Result};
use std::collections::HashMap;

pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub faces: Vec<[usize; 3]>,
}

pub fn parse(bytes: &[u8]) -> Result<Mesh> {
    if bytes.starts_with(b"glTF") {
        return parse_glb(bytes);
    }
    if is_binary_stl(bytes) {
        return parse_stl_binary(bytes);
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| Error::request("unsupported 3D format: send OBJ, PLY (ASCII), STL, GLB or JSON points"))?;
    if text.trim_start().starts_with("solid") && text.contains("facet") {
        return parse_stl_ascii(text);
    }
    let t = text.trim_start();
    if t.starts_with('{') {
        return parse_json(t);
    }
    if t.starts_with("ply") {
        return parse_ply(t);
    }
    parse_obj(t)
}

/// Binary STL: 80-byte header, triangle count, 50 bytes per triangle (normal, 3 vertices, attribute).
fn is_binary_stl(bytes: &[u8]) -> bool {
    if bytes.len() < 84 {
        return false;
    }
    let n = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    n > 0 && bytes.len() == 84 + n * 50
}

fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn parse_stl_binary(bytes: &[u8]) -> Result<Mesh> {
    let n = (bytes.len() - 84) / 50;
    let mut vertices = Vec::with_capacity(n * 3);
    let mut faces = Vec::with_capacity(n);
    for t in 0..n {
        let base = 84 + t * 50 + 12; // skip the normal
        for v in 0..3 {
            let at = base + v * 12;
            vertices.push([f32_at(bytes, at), f32_at(bytes, at + 4), f32_at(bytes, at + 8)]);
        }
        faces.push([t * 3, t * 3 + 1, t * 3 + 2]);
    }
    check(Mesh { vertices, faces })
}

fn parse_stl_ascii(t: &str) -> Result<Mesh> {
    let mut vertices = Vec::new();
    for line in t.lines() {
        let mut it = line.split_whitespace();
        if it.next() == Some("vertex") {
            let c: Vec<f32> = it.take(3).filter_map(|s| s.parse().ok()).collect();
            if c.len() == 3 {
                vertices.push([c[0], c[1], c[2]]);
            }
        }
    }
    let faces = (0..vertices.len() / 3).map(|f| [f * 3, f * 3 + 1, f * 3 + 2]).collect();
    check(Mesh { vertices, faces })
}

/// glTF 2.0 binary: the triangles of every mesh primitive (positions and indices from the BIN chunk;
/// node transforms are not applied, which voxelization does not need for a single object).
fn parse_glb(bytes: &[u8]) -> Result<Mesh> {
    let bad = |why: &str| Error::request(format!("bad GLB file: {why}"));
    let u32_at = |at: usize| -> Result<usize> {
        bytes
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
            .ok_or_else(|| bad("truncated"))
    };
    if u32_at(4)? != 2 {
        return Err(bad("only glTF 2.0 is supported"));
    }
    let (mut json, mut bin): (Option<&[u8]>, &[u8]) = (None, &[]);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let (len, kind) = (u32_at(at)?, u32_at(at + 4)?);
        let chunk = bytes.get(at + 8..at + 8 + len).ok_or_else(|| bad("truncated chunk"))?;
        match kind {
            0x4E4F_534A => json = Some(chunk), // "JSON"
            0x004E_4942 => bin = chunk,        // "BIN\0"
            _ => {}
        }
        at += 8 + len;
    }
    let doc: serde_json::Value = serde_json::from_slice(json.ok_or_else(|| bad("no JSON chunk"))?)?;
    let accessor = |index: u64| -> Result<(Vec<f64>, usize)> {
        let a = &doc["accessors"][index as usize];
        let view = &doc["bufferViews"]
            [a["bufferView"].as_u64().ok_or_else(|| bad("sparse accessors are not supported"))? as usize];
        if view["buffer"].as_u64().unwrap_or(0) != 0 {
            return Err(bad("external buffers are not supported"));
        }
        let comps = match a["type"].as_str() {
            Some("SCALAR") => 1,
            Some("VEC3") => 3,
            _ => return Err(bad("unsupported accessor type")),
        };
        let (size, kind) = match a["componentType"].as_u64() {
            Some(5126) => (4, 'f'),
            Some(5125) => (4, 'u'),
            Some(5123) => (2, 'u'),
            Some(5121) => (1, 'u'),
            _ => return Err(bad("unsupported component type")),
        };
        let count = a["count"].as_u64().unwrap_or(0) as usize;
        let start = view["byteOffset"].as_u64().unwrap_or(0) as usize + a["byteOffset"].as_u64().unwrap_or(0) as usize;
        let stride = view["byteStride"].as_u64().map_or(size * comps, |s| s as usize);
        let mut out = Vec::with_capacity(count * comps);
        for i in 0..count {
            for c in 0..comps {
                let p = start + i * stride + c * size;
                let b = bin.get(p..p + size).ok_or_else(|| bad("accessor outside the buffer"))?;
                out.push(match (kind, size) {
                    ('f', _) => f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    (_, 4) => f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                    (_, 2) => f64::from(u16::from_le_bytes([b[0], b[1]])),
                    _ => f64::from(b[0]),
                });
            }
        }
        Ok((out, count))
    };
    let (mut vertices, mut faces) = (Vec::new(), Vec::new());
    for mesh in doc["meshes"].as_array().into_iter().flatten() {
        for prim in mesh["primitives"].as_array().into_iter().flatten() {
            if prim["mode"].as_u64().unwrap_or(4) != 4 {
                continue; // points / lines
            }
            let Some(pos) = prim["attributes"]["POSITION"].as_u64() else { continue };
            let (p, n) = accessor(pos)?;
            let base = vertices.len();
            vertices.extend(p.chunks_exact(3).map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]));
            let idx: Vec<usize> = match prim["indices"].as_u64() {
                Some(i) => accessor(i)?.0.into_iter().map(|v| v as usize).collect(),
                None => (0..n).collect(),
            };
            faces.extend(idx.chunks_exact(3).map(|t| [base + t[0], base + t[1], base + t[2]]));
        }
    }
    check(Mesh { vertices, faces })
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
