//! Reads the binary PLY layout that gsplat exports.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Quat, Vec3};

const SH_C0: f32 = 0.282_094_79;
const HEADER_END: &[u8] = b"end_header\n";
const PROPERTIES: [&str; 14] = [
    "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2",
    "rot_3",
];

/// One splat as `splat.wgsl` reads it; field order keeps every `vec3` 16-byte aligned.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct Splat {
    pub(crate) position: Vec3,
    pub(crate) opacity: f32,
    pub(crate) color: Vec3,
    _color_padding: f32,
    covariance_diagonal: Vec3,
    _diagonal_padding: f32,
    /// xy, xz, yz
    covariance_off_diagonal: Vec3,
    _off_diagonal_padding: f32,
}

pub(crate) fn load(path: &Path) -> Result<Vec<Splat>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse(&bytes).with_context(|| format!("parsing {}", path.display()))
}

fn parse(bytes: &[u8]) -> Result<Vec<Splat>> {
    let header_len =
        bytes.windows(HEADER_END.len()).position(|window| window == HEADER_END).context("no PLY header")?
            + HEADER_END.len();
    let (header, body) = bytes.split_at(header_len);
    let header = std::str::from_utf8(header).context("header is not text")?;

    let mut count = None;
    let mut names = Vec::new();
    for line in header.lines() {
        match line.split_whitespace().collect::<Vec<_>>()[..] {
            ["format", format, _] => ensure!(format == "binary_little_endian", "unsupported format {format}"),
            ["element", "vertex", n] => count = Some(n.parse::<usize>().context("vertex count")?),
            ["element", other, _] => bail!("unexpected element {other}"),
            ["property", "float", name] => names.push(name),
            ["property", ..] => bail!("unsupported property: {line}"),
            _ => {}
        }
    }
    let count = count.context("no vertex element")?;
    ensure!(count > 0, "the model has no splats");

    let mut offsets = [0; PROPERTIES.len()];
    for (offset, wanted) in offsets.iter_mut().zip(PROPERTIES) {
        let index = names.iter().position(|name| *name == wanted).with_context(|| format!("no property {wanted}"))?;
        *offset = index * size_of::<f32>();
    }
    let stride = names.len() * size_of::<f32>();
    let expected = count.checked_mul(stride).context("vertex count is too large")?;
    ensure!(body.len() >= expected, "file is truncated: {} of {expected} bytes", body.len());

    Ok(body[..expected].chunks_exact(stride).map(|row| decode(offsets.map(|offset| read_f32(row, offset)))).collect())
}

fn read_f32(row: &[u8], offset: usize) -> f32 {
    f32::from_le_bytes([row[offset], row[offset + 1], row[offset + 2], row[offset + 3]])
}

fn decode([x, y, z, red, green, blue, opacity, sx, sy, sz, qw, qx, qy, qz]: [f32; 14]) -> Splat {
    let rotation = Mat3::from_quat(Quat::from_xyzw(qx, qy, qz, qw).normalize());
    let scale = Vec3::new(sx, sy, sz).exp();
    let covariance = rotation * Mat3::from_diagonal(scale * scale) * rotation.transpose();
    Splat {
        position: Vec3::new(x, y, z),
        opacity: 1.0 / (1.0 + (-opacity).exp()),
        color: Vec3::new(red, green, blue) * SH_C0 + 0.5,
        _color_padding: 0.0,
        covariance_diagonal: Vec3::new(covariance.x_axis.x, covariance.y_axis.y, covariance.z_axis.z),
        _diagonal_padding: 0.0,
        covariance_off_diagonal: Vec3::new(covariance.y_axis.x, covariance.z_axis.x, covariance.z_axis.y),
        _off_diagonal_padding: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(count: usize, rows: &[[f32; 14]]) -> Vec<u8> {
        let properties = PROPERTIES.map(|name| format!("property float {name}\n")).concat();
        let text = format!("ply\nformat binary_little_endian 1.0\nelement vertex {count}\n{properties}end_header\n");
        let mut bytes = text.into_bytes();
        bytes.extend(rows.iter().flatten().flat_map(|value| value.to_le_bytes()));
        bytes
    }

    #[test]
    fn rotation_turns_the_long_axis() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let long_x_turned_about_z = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 2.0_f32.ln(), 0.0, 0.0, half, 0.0, 0.0, half];
        let splats = parse(&file(1, &[long_x_turned_about_z])).unwrap();
        assert_eq!(splats[0].position, Vec3::new(1.0, 2.0, 3.0));
        assert!((splats[0].opacity - 0.5).abs() < 1e-6);
        assert!(splats[0].color.abs_diff_eq(Vec3::splat(0.5), 1e-6));
        assert!(splats[0].covariance_diagonal.abs_diff_eq(Vec3::new(1.0, 4.0, 1.0), 1e-5));
        assert!(splats[0].covariance_off_diagonal.abs_diff_eq(Vec3::ZERO, 1e-5));
    }

    #[test]
    fn truncated_file_is_an_error() {
        let error = parse(&file(2, &[[0.0; 14]])).unwrap_err();
        assert!(error.to_string().contains("truncated"), "{error}");
    }
}
