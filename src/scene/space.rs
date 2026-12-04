// A 3D scene's camera: what it sees of the nodes' (x, y, z) positions, projected onto the frame
// in perspective, as SVG and PNG draw them (the viewer projects them itself, in the same way)
use super::geometry::{py_max, py_min};

/// Half the field of view, which is fixed: the eye stands where a sphere of the layout's radius
/// about the target fills it
const HALF_FOV: f64 = std::f64::consts::PI / 12.0;

/// The nearest to the eye that a node is drawn, as a share of its distance from the target
pub const NEAR: f64 = 0.1;

/// The most that what lies behind the target fades toward the background, at the layout's radius
/// behind it
pub const FADE_MAX: f64 = 0.65;

/// The steps that the nodes' fade takes, each a color of the scene's table
pub const FADE_STEPS: u8 = 16;

/// The layout in 3D: the middle of its box, which the home camera targets, the radius of the
/// sphere about it that holds every node, and the home camera's turn (yaw and pitch, in degrees)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Space {
    pub center: [f64; 3],
    pub radius: f64,
    pub yaw: f64,
    pub pitch: f64,
}

impl Space {
    /// The space of the nodes at (`xs`, `ys`, `zs`), seen at home from the turn `yaw`, `pitch`
    pub fn new(xs: &[f64], ys: &[f64], zs: &[f64], yaw: f64, pitch: f64) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for k in 0..xs.len() {
            for (a, v) in [xs[k], ys[k], zs[k]].into_iter().enumerate() {
                lo[a] = py_min(lo[a], v);
                hi[a] = py_max(hi[a], v);
            }
        }
        let center = if xs.is_empty() {
            [0.0; 3]
        } else {
            [0, 1, 2].map(|a| (lo[a] + hi[a]) / 2.0)
        };
        let mut far: f64 = 0.0;
        for k in 0..xs.len() {
            let d = [xs[k] - center[0], ys[k] - center[1], zs[k] - center[2]];
            far = py_max(far, (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt());
        }
        Space {
            center,
            radius: py_max(far, 1.0),
            yaw,
            pitch,
        }
    }

    /// The eye's distance from the target at zoom 1
    pub fn focal(&self) -> f64 {
        self.radius / HALF_FOV.sin()
    }

    /// The home camera: at the middle, from the home turn, at zoom 1
    pub fn home(&self) -> Eye {
        self.eye(self.center, self.yaw, self.pitch, 1.0)
    }

    /// The camera that targets `target` from the turn `yaw`, `pitch` (in degrees) at `zoom`. The
    /// target is drawn where the home camera draws the middle, at the middle's (x, y)
    pub fn eye(&self, target: [f64; 3], yaw: f64, pitch: f64, zoom: f64) -> Eye {
        let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
        let focal = self.focal();
        Eye {
            target,
            at: (self.center[0], self.center[1]),
            yaw: (yaw.sin(), yaw.cos()),
            pitch: (pitch.sin(), pitch.cos()),
            zoom,
            focal,
            distance: focal / zoom,
            radius: self.radius,
        }
    }
}

/// A camera on a 3D scene: its target, drawn at `at`, the sines and cosines of its turn, its
/// zoom, and the eye's distance from the target at zoom 1 (`focal`) and at this zoom
#[derive(Clone, Copy, Debug)]
pub struct Eye {
    target: [f64; 3],
    at: (f64, f64),
    yaw: (f64, f64),
    pitch: (f64, f64),
    zoom: f64,
    focal: f64,
    distance: f64,
    radius: f64,
}

/// A point as an eye sees it: where it is drawn, how much larger than in 2D a node there is
/// drawn, and its depth toward the eye from the target. None for a point too near the eye, or
/// behind it
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub x: f64,
    pub y: f64,
    pub grow: f64,
    pub depth: f64,
}

impl Eye {
    /// The depth of `p` toward the eye from the target, and its (x, y) across the view
    fn turned(&self, p: [f64; 3]) -> (f64, f64, f64) {
        let q = [
            p[0] - self.target[0],
            p[1] - self.target[1],
            p[2] - self.target[2],
        ];
        // The yaw about the vertical, then the pitch about the horizontal; a positive pitch brings
        // the bottom of the x–y plane nearer
        let (sy, cy) = self.yaw;
        let (sp, cp) = self.pitch;
        let x = cy * q[0] - sy * q[2];
        let z = sy * q[0] + cy * q[2];
        let y = cp * q[1] - sp * z;
        let w = sp * q[1] + cp * z;
        (x, y, w)
    }

    /// `p` as the eye sees it, or None if it is within `NEAR` of the eye's distance or behind it.
    /// A node's radius grows by the square root of the zoom, as in 2D, and by its perspective
    /// against the target's
    pub fn see(&self, p: [f64; 3]) -> Option<Seen> {
        let (x, y, w) = self.turned(p);
        let ahead = self.distance - w;
        if ahead < NEAR * self.distance {
            return None;
        }
        let s = self.focal / ahead;
        Some(Seen {
            x: self.at.0 + x * s,
            y: self.at.1 + y * s,
            grow: self.zoom.sqrt() * self.distance / ahead,
            depth: w,
        })
    }

    pub fn zoom(&self) -> f64 {
        self.zoom
    }

    /// How far toward the background something at `depth` fades
    pub fn fade(&self, depth: f64) -> f64 {
        FADE_MAX * (-depth / self.radius).clamp(0.0, 1.0)
    }

    /// The fade of a node at `depth`, in steps of `FADE_STEPS`
    pub fn fade_step(&self, depth: f64) -> u8 {
        (self.fade(depth) / FADE_MAX * FADE_STEPS as f64).round() as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn the_space_is_the_box_middle_and_the_sphere_about_it() {
        let s = Space::new(&[0.0, 4.0], &[0.0, 0.0], &[-3.0, 3.0], 0.0, 0.0);
        assert_eq!(s.center, [2.0, 0.0, 0.0]);
        assert!(close(s.radius, 13f64.sqrt()));
        // A lone node has a radius of 1, so that the eye stands somewhere
        assert_eq!(Space::new(&[5.0], &[5.0], &[5.0], 0.0, 0.0).radius, 1.0);
    }

    #[test]
    fn unturned_the_eye_looks_down_on_the_plane() {
        let s = Space::new(&[-10.0, 10.0], &[-10.0, 10.0], &[0.0, 0.0], 0.0, 0.0);
        let eye = s.home();
        // On the plane through the target, a point is where 2D has it, at its size
        let p = eye.see([3.0, -4.0, 0.0]).unwrap();
        assert!(close(p.x, 3.0) && close(p.y, -4.0) && close(p.grow, 1.0));
        assert_eq!(p.depth, 0.0);
        // Nearer is larger and farther from the middle, farther smaller and nearer it
        let near = eye.see([3.0, -4.0, 5.0]).unwrap();
        let far = eye.see([3.0, -4.0, -5.0]).unwrap();
        assert!(near.grow > 1.0 && near.x > 3.0 && near.depth == 5.0);
        assert!(far.grow < 1.0 && far.x < 3.0 && far.depth == -5.0);
        assert_eq!(eye.fade(5.0), 0.0);
        assert!(close(eye.fade(-5.0), FADE_MAX * 5.0 / s.radius));
        assert_eq!(eye.fade_step(-2.0 * s.radius), FADE_STEPS);
    }

    #[test]
    fn a_pitch_brings_the_bottom_nearer_and_a_yaw_the_right() {
        let s = Space::new(&[-10.0, 10.0], &[-10.0, 10.0], &[0.0, 0.0], 0.0, 30.0);
        let eye = s.home();
        let bottom = eye.see([0.0, 10.0, 0.0]).unwrap();
        let top = eye.see([0.0, -10.0, 0.0]).unwrap();
        assert!(bottom.depth > 0.0 && top.depth < 0.0 && bottom.grow > top.grow);
        // Something above the plane is drawn higher up
        assert!(eye.see([0.0, 0.0, 5.0]).unwrap().y < 0.0);
        let eye = s.eye(s.center, 30.0, 0.0, 1.0);
        assert!(eye.see([10.0, 0.0, 0.0]).unwrap().depth > 0.0);
    }

    #[test]
    fn a_zoom_moves_the_eye_in() {
        let s = Space::new(&[-10.0, 10.0], &[-10.0, 10.0], &[-10.0, 10.0], 0.0, 0.0);
        let eye = s.eye(s.center, 0.0, 0.0, 4.0);
        // On the target's plane, the zoom scales as in 2D, and a node grows by its square root
        let p = eye.see([2.0, 1.0, 0.0]).unwrap();
        assert!(close(p.x, 8.0) && close(p.y, 4.0) && close(p.grow, 2.0));
        // What the eye has come near is drawn larger still, and past `NEAR` isn't drawn
        let d = s.focal() / 4.0;
        assert!(eye.see([0.0, 0.0, 0.5 * d]).unwrap().grow > 2.0 * 1.9);
        assert!(eye.see([0.0, 0.0, 0.95 * d]).is_none());
        assert!(eye.see([0.0, 0.0, 2.0 * d]).is_none());
    }
}
