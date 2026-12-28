//! Back-to-front ordering by a single-pass counting sort on quantised depth.

use glam::{Mat4, Vec3};

const BUCKETS: usize = 1 << 16;

#[derive(Debug, Default)]
pub(crate) struct DepthOrder {
    depths: Vec<f32>,
    keys: Vec<u16>,
    starts: Vec<u32>,
    indices: Vec<u32>,
}

impl DepthOrder {
    pub(crate) fn sort(&mut self, positions: impl Iterator<Item = Vec3>, view: &Mat4) -> &[u32] {
        let axis = view.row(2);
        self.depths.clear();
        self.depths.extend(positions.map(|position| axis.dot(position.extend(1.0))));
        let (near, far) =
            self.depths.iter().fold((f32::MAX, f32::MIN), |(near, far), &depth| (near.min(depth), far.max(depth)));
        let scale = (BUCKETS - 1) as f32 / (far - near).max(f32::EPSILON);

        self.keys.clear();
        self.keys.extend(self.depths.iter().map(|depth| ((far - depth) * scale) as u16));
        self.starts.clear();
        self.starts.resize(BUCKETS + 1, 0);
        for &key in &self.keys {
            self.starts[usize::from(key) + 1] += 1;
        }
        for bucket in 1..=BUCKETS {
            self.starts[bucket] += self.starts[bucket - 1];
        }
        self.indices.resize(self.keys.len(), 0);
        for (index, &key) in (0_u32..).zip(&self.keys) {
            let slot = &mut self.starts[usize::from(key)];
            self.indices[*slot as usize] = index;
            *slot += 1;
        }
        &self.indices
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn farthest_splat_is_drawn_first() {
        let positions = [1.0, 5.0, -2.0, 3.0].map(|z| Vec3::Z * z);
        let mut order = DepthOrder::default();
        assert_eq!(order.sort(positions.into_iter(), &Mat4::IDENTITY), [1, 3, 0, 2]);
        assert_eq!(order.sort(positions[..2].iter().copied(), &Mat4::IDENTITY), [1, 0]);
    }
}
