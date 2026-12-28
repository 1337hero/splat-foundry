//! Orbit camera using the same convention as `pipeline/scene.py` and the review sweep.

use glam::{Mat3, Mat4, Vec2, Vec3};

const RADIUS: f32 = 7.4599;
const MAX_PITCH: f32 = 85.0;
const SPAN_RANGE: (f32, f32) = (0.08, 6.0);

/// Yaw 0 faces her; `span` is the world height that fits the window at the target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Camera {
    pub(crate) target: Vec3,
    pub(crate) yaw: f32,
    pub(crate) pitch: f32,
    pub(crate) span: f32,
}

impl Camera {
    pub(crate) const FRONT: Self = Self { target: Vec3::ZERO, yaw: 0.0, pitch: 0.0, span: 2.08 };
    pub(crate) const FACE: Self = Self { target: Vec3::new(0.0, 0.52, 0.15), yaw: 0.0, pitch: 2.9, span: 0.66 };
    pub(crate) const LEFT: Self = Self { target: Vec3::new(0.0, 0.5, 0.0), yaw: -90.0, pitch: 2.9, span: 0.9 };
    pub(crate) const RIGHT: Self = Self { yaw: 90.0, ..Self::LEFT };
    pub(crate) const BACK: Self = Self { target: Vec3::new(0.0, 0.1, -0.15), yaw: 180.0, pitch: 2.9, span: 1.7 };

    /// Rows are right, down and forward.
    fn axes(&self) -> [Vec3; 3] {
        let (yaw_sin, yaw_cos) = self.yaw.to_radians().sin_cos();
        let (pitch_sin, pitch_cos) = self.pitch.to_radians().sin_cos();
        let back = Vec3::new(yaw_sin * pitch_cos, pitch_sin, yaw_cos * pitch_cos);
        let right = Vec3::new(yaw_cos, 0.0, -yaw_sin);
        [right, right.cross(back), -back]
    }

    pub(crate) fn view(&self) -> Mat4 {
        let [right, down, forward] = self.axes();
        let rotation = Mat3::from_cols(right, down, forward).transpose();
        Mat4::from_translation(Vec3::Z * RADIUS) * Mat4::from_mat3(rotation) * Mat4::from_translation(-self.target)
    }

    pub(crate) fn focal(&self, viewport: Vec2) -> f32 {
        viewport.min_element() * RADIUS / self.span
    }

    pub(crate) fn turn(&mut self, yaw: f32, pitch: f32) {
        self.yaw = (self.yaw + yaw + 180.0).rem_euclid(360.0) - 180.0;
        self.pitch = (self.pitch + pitch).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Moves the target so the model follows a drag measured in window pixels.
    pub(crate) fn pan(&mut self, drag: Vec2, viewport: Vec2) {
        let [right, down, _] = self.axes();
        self.target -= (right * drag.x + down * drag.y) * self.span / viewport.min_element();
    }

    pub(crate) fn zoom(&mut self, factor: f32) {
        self.span = (self.span * factor).clamp(SPAN_RANGE.0, SPAN_RANGE.1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project(camera: &Camera, point: Vec3, viewport: Vec2) -> Vec2 {
        let seen = camera.view().transform_point3(point);
        seen.truncate() / seen.z * camera.focal(viewport) + viewport / 2.0
    }

    #[test]
    fn matches_the_training_cameras() {
        let viewport = Vec2::splat(720.0);
        let camera = Camera { yaw: 90.0, ..Camera::FRONT };
        assert!(project(&camera, Vec3::ZERO, viewport).abs_diff_eq(viewport / 2.0, 1e-3));
        assert!(project(&camera, Vec3::Y * 0.5, viewport).y < 360.0, "up is up");
        assert!(project(&camera, Vec3::Z * 0.5, viewport).x < 360.0, "her front points left from yaw 90");
    }

    #[test]
    fn panning_keeps_the_target_under_the_cursor() {
        let viewport = Vec2::new(1200.0, 800.0);
        let mut camera = Camera { yaw: 40.0, pitch: 20.0, ..Camera::FACE };
        let (held, drag) = (camera.target, Vec2::new(50.0, -30.0));
        camera.pan(drag, viewport);
        assert!(project(&camera, held, viewport).abs_diff_eq(viewport / 2.0 + drag, 0.01));
    }
}
