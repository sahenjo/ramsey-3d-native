use crate::camera::{CameraState, DragMode, HoverTarget};
use crate::gpu_types::{MeshVertex, RibbonVertex, WallVertex};
use crate::physics::{coords, wilson_ci, AppState, Basis, StepBloch};
use glam::Vec3;
use std::f32::consts::{PI, TAU};

const CYAN: [f32; 3] = [0.05, 0.55, 1.0];
const AMBER: [f32; 3] = [1.0, 0.55, 0.04];
const EMERALD: [f32; 3] = [0.05, 0.9, 0.45];
const ROSE: [f32; 3] = [1.0, 0.18, 0.30];
const VIOLET: [f32; 3] = [0.5, 0.32, 1.0];
const STEEL: [f32; 3] = [0.20, 0.24, 0.32];
const WHITE: [f32; 3] = [0.9, 0.95, 1.0];

fn rgba(c: [f32; 3], a: f32) -> [f32; 4] {
    [c[0], c[1], c[2], a]
}

pub struct SceneGeometry {
    pub wall_verts: Vec<WallVertex>,
    pub wall_indices: Vec<u32>,
    pub mesh_verts: Vec<MeshVertex>,
    pub mesh_indices: Vec<u32>,
    pub ribbon_verts: Vec<RibbonVertex>,
    pub ribbon_indices: Vec<u32>,
    eye: Vec3,
    fwd: Vec3,
    ortho: f32,
}

impl Default for SceneGeometry {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneGeometry {
    pub fn new() -> Self {
        Self {
            wall_verts: Vec::with_capacity(16),
            wall_indices: Vec::with_capacity(16),
            mesh_verts: Vec::with_capacity(60_000),
            mesh_indices: Vec::with_capacity(200_000),
            ribbon_verts: Vec::with_capacity(4_000),
            ribbon_indices: Vec::with_capacity(8_000),
            eye: Vec3::ZERO,
            fwd: -Vec3::Z,
            ortho: 0.0,
        }
    }

    fn clear(&mut self) {
        self.wall_verts.clear();
        self.wall_indices.clear();
        self.mesh_verts.clear();
        self.mesh_indices.clear();
        self.ribbon_verts.clear();
        self.ribbon_indices.clear();
    }

    // ------------------------------------------------------------------ primitives
    fn add_sphere(&mut self, c: Vec3, r: f32, color: [f32; 4], params: [f32; 4], lat: u32, lon: u32) {
        let base = self.mesh_verts.len() as u32;
        for i in 0..=lat {
            let v = i as f32 / lat as f32;
            let phi = v * PI;
            for j in 0..=lon {
                let u = j as f32 / lon as f32;
                let th = u * TAU;
                let n = Vec3::new(phi.sin() * th.cos(), phi.cos(), phi.sin() * th.sin());
                self.mesh_verts.push(MeshVertex {
                    pos: (c + n * r).extend(1.0).to_array(),
                    normal: n.extend(0.0).to_array(),
                    color,
                    params,
                });
            }
        }
        for i in 0..lat {
            for j in 0..lon {
                let a = base + i * (lon + 1) + j;
                let b = a + lon + 1;
                self.mesh_indices.extend_from_slice(&[a, b, a + 1, a + 1, b, b + 1]);
            }
        }
    }

    /// Twist-free parallel-transport (Bishop frame) tube. Never NaN, even for straight / degenerate curves.
    #[allow(clippy::too_many_arguments)]
    fn add_tube(
        &mut self,
        pts_in: &[Vec3],
        taus_in: Option<&[f32]>,
        radius: f32,
        color: [f32; 4],
        emissive: f32,
        kind: f32,
        metallic: f32,
        sides: usize,
        caps: bool,
    ) {
        let mut pts: Vec<Vec3> = Vec::with_capacity(pts_in.len());
        let mut taus: Vec<f32> = Vec::with_capacity(pts_in.len());
        for (i, p) in pts_in.iter().enumerate() {
            if !p.is_finite() {
                continue;
            }
            if let Some(last) = pts.last() {
                if last.distance(*p) < 1e-5 {
                    continue;
                }
            }
            pts.push(*p);
            taus.push(taus_in.map(|t| t[i]).unwrap_or(-1.0));
        }
        let n = pts.len();
        if n < 2 {
            return;
        }
        let sides = sides.max(3);
        let tangent = |i: usize| -> Vec3 {
            let a = if i == 0 { pts[0] } else { pts[i - 1] };
            let b = if i + 1 == n { pts[n - 1] } else { pts[i + 1] };
            (b - a).try_normalize().unwrap_or(Vec3::X)
        };
        let t0 = tangent(0);
        let seed = if t0.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let mut nrm = (seed - t0 * seed.dot(t0)).normalize_or_zero();
        let base = self.mesh_verts.len() as u32;
        for i in 0..n {
            let t = tangent(i);
            nrm = (nrm - t * nrm.dot(t)).try_normalize().unwrap_or_else(|| {
                let s = if t.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
                (s - t * s.dot(t)).normalize_or_zero()
            });
            let bin = t.cross(nrm);
            for j in 0..sides {
                let a = j as f32 / sides as f32 * TAU;
                let dir = nrm * a.cos() + bin * a.sin();
                self.mesh_verts.push(MeshVertex {
                    pos: (pts[i] + dir * radius).extend(1.0).to_array(),
                    normal: dir.extend(0.0).to_array(),
                    color,
                    params: [emissive, taus[i], kind, metallic],
                });
            }
        }
        let s = sides as u32;
        for i in 0..(n as u32 - 1) {
            for j in 0..s {
                let a = base + i * s + j;
                let b = base + i * s + (j + 1) % s;
                let c = base + (i + 1) * s + j;
                let d = base + (i + 1) * s + (j + 1) % s;
                self.mesh_indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        if caps {
            let prm0 = [emissive, taus[0], kind, metallic];
            let prm1 = [emissive, taus[n - 1], kind, metallic];
            self.add_sphere(pts[0], radius, color, prm0, 4, sides as u32);
            self.add_sphere(pts[n - 1], radius, color, prm1, 4, sides as u32);
        }
    }

    fn add_cone(&mut self, base_c: Vec3, tip: Vec3, radius: f32, color: [f32; 4], params: [f32; 4]) {
        let axis = (tip - base_c).try_normalize().unwrap_or(Vec3::Y);
        let seed = if axis.y.abs() < 0.9 { Vec3::Y } else { Vec3::Z };
        let e1 = axis.cross(seed).normalize_or_zero();
        let e2 = axis.cross(e1);
        let sides = 14u32;
        let base = self.mesh_verts.len() as u32;
        for j in 0..sides {
            let a = j as f32 / sides as f32 * TAU;
            let dir = e1 * a.cos() + e2 * a.sin();
            let nrm = (dir + axis * 0.45).normalize_or_zero();
            self.mesh_verts.push(MeshVertex {
                pos: (base_c + dir * radius).extend(1.0).to_array(),
                normal: nrm.extend(0.0).to_array(),
                color,
                params,
            });
        }
        self.mesh_verts.push(MeshVertex {
            pos: tip.extend(1.0).to_array(),
            normal: axis.extend(0.0).to_array(),
            color,
            params,
        });
        let tip_i = base + sides;
        for j in 0..sides {
            self.mesh_indices
                .extend_from_slice(&[base + j, base + (j + 1) % sides, tip_i]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn add_arrow(
        &mut self,
        from: Vec3,
        to: Vec3,
        shaft_r: f32,
        color: [f32; 4],
        emissive: f32,
        kind: f32,
    ) {
        let d = to - from;
        let len = d.length();
        if len < 1e-4 {
            self.add_sphere(from, shaft_r * 1.6, color, [emissive, -1.0, kind, 0.0], 6, 10);
            return;
        }
        let dir = d / len;
        let head = (shaft_r * 4.8).min(len * 0.45);
        let neck = to - dir * head;
        self.add_tube(&[from, neck], None, shaft_r, color, emissive, kind, 0.1, 10, false);
        self.add_cone(neck, to, shaft_r * 2.4, color, [emissive, -1.0, kind, 0.1]);
    }

    fn add_ribbon(&mut self, a: Vec3, b: Vec3, half_w: f32, color: [f32; 4], glow: f32, dash: f32) {
        let d = b - a;
        let len = d.length();
        if len < 1e-5 {
            return;
        }
        let mid = 0.5 * (a + b);
        let view = if self.ortho > 0.5 {
            self.fwd
        } else {
            (mid - self.eye).normalize_or_zero()
        };
        let off = d.cross(view).try_normalize().unwrap_or(Vec3::Y) * half_w;
        let base = self.ribbon_verts.len() as u32;
        let mk = |p: Vec3, e: f32, along: f32| RibbonVertex {
            pos: p.to_array(),
            color,
            uv_params: [e, along, glow, dash],
        };
        self.ribbon_verts.push(mk(a - off, -1.0, 0.0));
        self.ribbon_verts.push(mk(a + off, 1.0, 0.0));
        self.ribbon_verts.push(mk(b - off, -1.0, len));
        self.ribbon_verts.push(mk(b + off, 1.0, len));
        self.ribbon_indices
            .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    }

    fn polyline_ribbon(&mut self, pts: &[Vec3], half_w: f32, color: [f32; 4], glow: f32, dash: f32) {
        for w in pts.windows(2) {
            self.add_ribbon(w[0], w[1], half_w, color, glow, dash);
        }
    }

    fn wall_quad(&mut self, v: [(Vec3, [f32; 2]); 4], normal: Vec3, kind: f32) {
        let base = self.wall_verts.len() as u32;
        for (p, uv) in v {
            self.wall_verts.push(WallVertex {
                pos: [p.x, p.y, p.z, kind],
                normal: [normal.x, normal.y, normal.z, 0.0],
                uv: [uv[0], uv[1], 0.0, 0.0],
            });
        }
        self.wall_indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    // ------------------------------------------------------------------ scene
    pub fn rebuild(&mut self, state: &AppState, cam: &CameraState) {
        self.clear();
        let hud_bias = if state.hud_minimized { 0.04 } else { 0.24 };
        let (_r, _u, fwd, eye) = cam.basis(hud_bias);
        self.eye = eye;
        self.fwd = fwd;
        self.ortho = cam.ortho_blend;

        let sb = state.compute_step_bloch();
        let slice_tau = if state.selected_step <= 3 { sb.tau } else { state.t };

        self.build_walls();
        self.build_tunnel(state, cam, &sb, slice_tau);
        self.build_pins(state);
        self.build_dual(state);
        if cam.globe_alpha() > 0.02 {
            self.build_globe(state, cam, &sb);
            self.build_towers(state);
        }
    }

    fn build_walls(&mut self) {
        let r = coords::HELIX_RADIUS;
        let (t0, t1) = (-0.35f32, 10.35f32);
        let span = coords::WALL_HALF_SPAN;
        let off = coords::WALL_OFFSET;
        // Cosine floor: y = off, z in [-span, +span]; uv.y = 0.5 - z / (2R)  (1.0 at back hinge z=-R)
        let uvz = |z: f32| 0.5 - z / (2.0 * r);
        let fl = |t: f32, z: f32| (Vec3::new(coords::tau_to_u(t), off, z), [t, uvz(z)]);
        self.wall_quad(
            [fl(t0, -span), fl(t1, -span), fl(t1, span), fl(t0, span)],
            Vec3::Y,
            0.0,
        );
        // Sine wall: z = off, y in [-span, +span]; uv.y = 0.5 + y / (2R)
        let uvy = |y: f32| 0.5 + y / (2.0 * r);
        let sw = |t: f32, y: f32| (Vec3::new(coords::tau_to_u(t), y, off), [t, uvy(y)]);
        self.wall_quad(
            [sw(t0, -span), sw(t1, -span), sw(t1, span), sw(t0, span)],
            Vec3::Z,
            1.0,
        );
    }

    fn build_tunnel(&mut self, state: &AppState, cam: &CameraState, sb: &StepBloch, slice_tau: f32) {
        let rh = coords::HELIX_RADIUS;
        let hide = state.hide_phase;
        let n_steps = 240usize;
        let taus: Vec<f32> = (0..=n_steps)
            .map(|i| i as f32 / n_steps as f32 * coords::T_MAX)
            .collect();

        // Centre 0.50 reference rail
        let rail: Vec<Vec3> = [0.0f32, coords::T_MAX]
            .iter()
            .map(|&t| Vec3::new(coords::tau_to_u(t), 0.0, 0.0))
            .collect();
        if state.basis == Basis::Z {
            self.add_tube(&rail, None, 0.016, rgba(ROSE, 1.0), 2.4, 1.0, 0.0, 8, true);
        } else {
            self.add_tube(&rail, None, 0.007, rgba(STEEL, 1.0), 0.6, 0.0, 0.6, 6, true);
        }

        if !hide {
            // 3D corkscrew
            let helix: Vec<Vec3> = taus
                .iter()
                .map(|&t| {
                    let v = state.visibility_at(t);
                    let th = state.phase * t;
                    coords::tunnel_bloch_to_world(t, v * th.cos(), v * th.sin())
                })
                .collect();
            let hcol = if state.basis == Basis::Z {
                [0.18, 0.55, 0.42]
            } else {
                EMERALD
            };
            self.add_tube(&helix, Some(&taus), 0.036, rgba(hcol, 1.0), 2.4, 1.0, 0.0, 12, true);

            // Cosine floor / Sine wall shadow waves
            let cos_pts: Vec<Vec3> = taus
                .iter()
                .map(|&t| coords::prob_to_cosine_floor(t, state.true_prob(Basis::Cos, t), 0.028))
                .collect();
            let sin_pts: Vec<Vec3> = taus
                .iter()
                .map(|&t| coords::prob_to_sine_wall(t, state.true_prob(Basis::Sin, t), 0.028))
                .collect();
            let (ca, ra_c) = match state.basis {
                Basis::Cos => (1.0, 0.028),
                Basis::Z => (0.25, 0.014),
                _ => (0.8, 0.016),
            };
            let (sa, ra_s) = match state.basis {
                Basis::Sin => (1.0, 0.028),
                Basis::Z => (0.25, 0.014),
                _ => (0.8, 0.016),
            };
            self.add_tube(&cos_pts, Some(&taus), ra_c, rgba(CYAN, ca), 2.6, 1.0, 0.0, 10, true);
            self.add_tube(&sin_pts, Some(&taus), ra_s, rgba(AMBER, sa), 2.6, 1.0, 0.0, 10, true);
            if state.basis == Basis::Z {
                let fl: Vec<Vec3> = taus
                    .iter()
                    .map(|&t| coords::prob_to_cosine_floor(t, state.true_prob(Basis::Z, t), 0.03))
                    .collect();
                let wl: Vec<Vec3> = taus
                    .iter()
                    .map(|&t| coords::prob_to_sine_wall(t, state.true_prob(Basis::Z, t), 0.03))
                    .collect();
                self.add_tube(&fl, Some(&taus), 0.022, rgba(ROSE, 1.0), 2.6, 1.0, 0.0, 8, true);
                self.add_tube(&wl, Some(&taus), 0.022, rgba(ROSE, 1.0), 2.6, 1.0, 0.0, 8, true);
            }
        }

        // Golden 180-deg Hahn Spin Echo Refocusing Plane Ring at tau = echo_tau
        if state.spin_echo && state.t > 0.25 {
            let te = state.echo_tau();
            let xe = coords::tau_to_u(te);
            let gold = [1.0, 0.78, 0.16];
            let ering = self.circle_yz(xe, Vec3::ZERO, 1.24, 0.0, TAU, 88);
            self.add_tube(&ering, None, 0.022, rgba(gold, 1.0), 3.1, 0.0, 0.25, 8, false);
            // Flip-axis X-spoke highlighting the 180-deg reflection across +X
            self.add_tube(
                &[Vec3::new(xe, 0.0, -rh), Vec3::new(xe, 0.0, rh)],
                None, 0.014, rgba(gold, 0.95), 2.2, 0.0, 0.2, 6, true,
            );
            // Vertical & floor gold marker ticks
            self.add_ribbon(
                Vec3::new(xe, -1.24, coords::WALL_OFFSET + 0.03),
                Vec3::new(xe, 1.24, coords::WALL_OFFSET + 0.03),
                0.016, rgba(gold, 0.9), 2.2, 0.0,
            );
        }

        // tau = 0 entrance portal with colour-locked spokes
        let u0 = coords::tau_to_u(0.0);
        let portal = self.circle_yz(u0, Vec3::ZERO, rh, 0.0, TAU, 72);
        self.add_tube(&portal, None, 0.012, rgba(WHITE, 0.9), 0.9, 0.0, 0.7, 6, false);
        self.add_tube(
            &[Vec3::new(u0, 0.0, 0.0), Vec3::new(u0, 0.0, -rh)],
            None, 0.012, rgba(CYAN, 1.0), 1.6, 0.0, 0.3, 6, true,
        );
        self.add_tube(
            &[Vec3::new(u0, 0.0, 0.0), Vec3::new(u0, rh, 0.0)],
            None, 0.012, rgba(AMBER, 1.0), 1.6, 0.0, 0.3, 6, true,
        );

        // Hinge guide arc from Globe equator to portal (bridges the 90 degree frame twist)
        let ga = cam.globe_alpha();
        if ga > 0.15 {
            let p0 = coords::bloch_to_globe_world(Vec3::new(0.0, 1.0, 0.0));
            let p2 = Vec3::new(u0, rh, 0.0);
            let ctrl = 0.5 * (p0 + p2) + Vec3::new(0.0, 1.35, 0.0);
            let pts: Vec<Vec3> = (0..=40)
                .map(|i| {
                    let s = i as f32 / 40.0;
                    (1.0 - s) * (1.0 - s) * p0 + 2.0 * (1.0 - s) * s * ctrl + s * s * p2
                })
                .collect();
            self.polyline_ribbon(&pts, 0.012, rgba(VIOLET, 0.8 * ga), 1.6, 26.0);
        }

        // Draggable time-slice frame + handle
        let hover_slice = cam.hover == HoverTarget::TimeSlice
            || matches!(cam.drag, DragMode::TimeSlice { .. });
        let x = coords::tau_to_u(slice_tau);
        let fe = if hover_slice { 3.6 } else { 1.5 };
        let frame = self.circle_yz(x, Vec3::ZERO, 1.26, 0.0, TAU, 96);
        self.add_tube(&frame, None, 0.017, rgba(CYAN, 1.0), fe, 0.0, 0.2, 8, false);
        self.add_tube(
            &[Vec3::new(x, 1.26, 0.0), Vec3::new(x, 1.34, 0.0)],
            None, 0.014, rgba(CYAN, 1.0), fe, 0.0, 0.2, 6, false,
        );
        self.add_tube(
            &[Vec3::new(x, 1.37, -0.2), Vec3::new(x, 1.37, 0.2)],
            None, 0.05, rgba(CYAN, 1.0), fe * 1.1, 0.0, 0.3, 10, true,
        );
        let v_slice = state.visibility_at(slice_tau);
        if v_slice < 0.985 && v_slice > 0.01 {
            let ring = self.circle_yz(x, Vec3::ZERO, rh * v_slice, 0.0, TAU, 72);
            self.add_tube(&ring, None, 0.006, rgba(VIOLET, 0.9), 1.4, 0.0, 0.0, 5, false);
        }

        if hide {
            return;
        }
        // Cross-section vector on the slice
        let (ax, ay) = if sb.step == 3 { (sb.pre_x, sb.pre_y) } else { (sb.bx, sb.by) };
        let tip = coords::tunnel_bloch_to_world(slice_tau, ax, ay);
        let hub = Vec3::new(x, 0.0, 0.0);

        // Violet swept phase arc
        let theta_disp = if sb.step == 1 { 0.0 } else { sb.theta };
        if theta_disp.abs() > 0.02 {
            let n = ((theta_disp.abs() * 10.0) as usize).clamp(8, 400);
            let rr = (0.32f32).min(0.7 * sb.r.max(0.2));
            let pts: Vec<Vec3> = (0..=n)
                .map(|i| {
                    let a = theta_disp * i as f32 / n as f32;
                    coords::tunnel_bloch_to_world(slice_tau, rr * a.cos(), rr * a.sin()) + Vec3::new(0.0, 0.0, 0.0)
                })
                .collect();
            let pts: Vec<Vec3> = pts.iter().map(|p| Vec3::new(x, p.y, p.z)).collect();
            self.add_tube(&pts, None, 0.011, rgba(VIOLET, 1.0), 1.8, 0.0, 0.0, 6, true);
        }
        self.add_arrow(hub, tip, 0.026, rgba(EMERALD, 1.0), 2.2, 0.0);
        self.add_sphere(tip, 0.05, rgba(EMERALD, 1.0), [3.0, -1.0, 0.0, 0.0], 8, 12);

        // Laser drop-lines to the shadow walls
        let floor_pt = Vec3::new(x, coords::WALL_OFFSET + 0.03, tip.z);
        let wall_pt = Vec3::new(x, tip.y, coords::WALL_OFFSET + 0.03);
        match state.basis {
            Basis::Z => {
                let pz = state.true_prob(Basis::Z, slice_tau);
                let pa = Vec3::new(x, 0.0, 0.0);
                let pb = coords::prob_to_sine_wall(slice_tau, pz, 0.03);
                self.add_ribbon(pa, pb, 0.022, rgba(ROSE, 1.0), 3.2, 22.0);
                self.add_sphere(pb, 0.055, rgba(ROSE, 1.0), [3.2, -1.0, 0.0, 0.0], 8, 12);
            }
            b => {
                let (gc, gs) = if b == Basis::Cos { (3.4, 1.1) } else { (1.1, 3.4) };
                self.add_ribbon(tip, floor_pt, 0.02, rgba(CYAN, 1.0), gc, 22.0);
                self.add_ribbon(tip, wall_pt, 0.02, rgba(AMBER, 1.0), gs, 22.0);
                self.add_sphere(floor_pt, 0.05, rgba(CYAN, 1.0), [gc, -1.0, 0.0, 0.0], 8, 12);
                self.add_sphere(wall_pt, 0.05, rgba(AMBER, 1.0), [gs, -1.0, 0.0, 0.0], 8, 12);
            }
        }
    }

    fn circle_yz(&self, x: f32, c: Vec3, r: f32, a0: f32, a1: f32, n: usize) -> Vec<Vec3> {
        (0..=n)
            .map(|i| {
                let a = a0 + (a1 - a0) * i as f32 / n as f32;
                Vec3::new(x, c.y + r * a.sin(), c.z - r * a.cos())
            })
            .collect()
    }

    fn build_pins(&mut self, state: &AppState) {
        let lift = 0.034;
        let recs = state.shot_records.clone();
        for rec in recs.iter().filter(|r| r.n > 0) {
            let ci = wilson_ci(rec.n0, rec.n, 1.0);
            let x = coords::tau_to_u(rec.t_snap);
            let (p, lo, hi, is_floor) = if rec.basis == Basis::Cos {
                (
                    coords::prob_to_cosine_floor(rec.t_snap, ci.phat, lift),
                    coords::prob_to_cosine_floor(rec.t_snap, ci.lo, lift),
                    coords::prob_to_cosine_floor(rec.t_snap, ci.hi, lift),
                    true,
                )
            } else {
                (
                    coords::prob_to_sine_wall(rec.t_snap, ci.phat, lift),
                    coords::prob_to_sine_wall(rec.t_snap, ci.lo, lift),
                    coords::prob_to_sine_wall(rec.t_snap, ci.hi, lift),
                    false,
                )
            };
            let col = if rec.basis == Basis::Z { rgba(ROSE, 1.0) } else { rgba(EMERALD, 1.0) };
            self.add_ribbon(lo, hi, 0.012, col, 2.2, 0.0);
            let cap = Vec3::new(0.07, 0.0, 0.0);
            self.add_ribbon(lo - cap, lo + cap, 0.012, col, 2.2, 0.0);
            self.add_ribbon(hi - cap, hi + cap, 0.012, col, 2.2, 0.0);
            self.add_sphere(p, 0.055, col, [2.8, -1.0, 0.0, 0.0], 8, 12);
            let _ = (x, is_floor);
        }
    }

    fn build_dual(&mut self, state: &AppState) {
        let Some(d) = state.dual_result else { return };
        let rh = coords::HELIX_RADIUS;
        let u = coords::tau_to_u(d.t_at_run);
        let q3 = |x: f32, y: f32| Vec3::new(u, rh * y, -rh * x);
        let r_coh = d.v_at_run.max(0.05);
        let ic = d.i_val.clamp(-1.0, 1.0);
        let qc = d.q_val.clamp(-1.0, 1.0);
        self.add_ribbon(q3(ic, -1.0), q3(ic, 1.0), 0.011, rgba(CYAN, 0.9), 1.8, 30.0);
        self.add_ribbon(q3(-1.0, qc), q3(1.0, qc), 0.011, rgba(AMBER, 0.9), 1.8, 30.0);

        let ring = |s: &mut Self, ang: f32, col: [f32; 3]| {
            let c = q3(r_coh * ang.cos(), r_coh * ang.sin());
            let pts = s.circle_yz(u, Vec3::new(0.0, c.y, c.z + 0.0), 0.075, 0.0, TAU, 28);
            let pts: Vec<Vec3> = pts
                .iter()
                .map(|p| Vec3::new(u, p.y, p.z + 0.0))
                .collect();
            // circle_yz centres at (y, z) with z offset sign handled by caller: recentre exactly
            let centred: Vec<Vec3> = pts
                .iter()
                .map(|p| Vec3::new(u, p.y, p.z + (c.z - (c.z))))
                .collect();
            s.add_tube(&centred, None, 0.008, rgba(col, 1.0), 2.2, 0.0, 0.0, 5, false);
        };
        let ca = (d.i_val / r_coh).clamp(-1.0, 1.0).acos();
        if ca < 0.03 || PI - ca < 0.03 {
            ring(self, ca, CYAN);
        } else {
            ring(self, ca, CYAN);
            ring(self, -ca, CYAN);
        }
        let sa = (d.q_val / r_coh).clamp(-1.0, 1.0).asin();
        if (sa.abs() - PI * 0.5).abs() < 0.03 {
            ring(self, sa, AMBER);
        } else {
            ring(self, sa, AMBER);
            ring(self, PI - sa, AMBER);
        }
        let scale = if d.r_hat > 1.0 { 1.0 / d.r_hat } else { 1.0 };
        let tip = q3(d.i_val * scale, d.q_val * scale);
        self.add_arrow(q3(0.0, 0.0), tip, 0.03, rgba(EMERALD, 1.0), 3.0, 0.0);
        if d.sigma_theta > 0.005 {
            let rr = d.r_hat.clamp(0.18, 1.0);
            let n = 32;
            let pts: Vec<Vec3> = (0..=n)
                .map(|i| {
                    let a = d.theta_hat - d.sigma_theta + 2.0 * d.sigma_theta * i as f32 / n as f32;
                    q3(rr * a.cos(), rr * a.sin())
                })
                .collect();
            self.add_tube(&pts, None, 0.016, rgba(EMERALD, 0.85), 1.8, 0.0, 0.0, 6, true);
        }
    }

    fn build_globe(&mut self, state: &AppState, cam: &CameraState, sb: &StepBloch) {
        let g = coords::GLOBE_CENTER;
        let rg = coords::GLOBE_RADIUS;
        let b2w = coords::bloch_to_globe_world;
        let k = 2.0f32;

        // Pedestal + gimbal
        self.add_tube(
            &[g + Vec3::new(0.0, -rg - 0.42, 0.0), g + Vec3::new(0.0, -rg - 0.30, 0.0)],
            None, 0.62, rgba([0.07, 0.09, 0.13], 1.0), 0.15, k, 0.85, 40, false,
        );
        self.add_tube(
            &[g + Vec3::new(0.0, -rg - 0.30, 0.0), g + Vec3::new(0.0, -rg - 0.02, 0.0)],
            None, 0.07, rgba([0.12, 0.15, 0.2], 1.0), 0.2, k, 0.9, 16, false,
        );
        let gimbal: Vec<Vec3> = (0..=96)
            .map(|i| {
                let a = i as f32 / 96.0 * TAU;
                g + Vec3::new(1.38 * rg * a.cos() / 1.0 * 0.0 + (rg * 1.12) * a.cos(), (rg * 1.12) * a.sin(), 0.0)
            })
            .collect();
        self.add_tube(&gimbal, None, 0.014, rgba([0.2, 0.25, 0.34], 1.0), 0.3, k, 0.9, 6, false);

        // 50/50 mix ring + axis rods
        let ring: Vec<Vec3> = (0..=96)
            .map(|i| {
                let a = i as f32 / 96.0 * TAU;
                b2w(Vec3::new(a.cos(), a.sin(), 0.0))
            })
            .collect();
        self.add_tube(&ring, None, 0.018, rgba(CYAN, 1.0), 1.7, k, 0.0, 8, false);
        for (dir, col) in [
            (Vec3::X, CYAN),
            (Vec3::Y, AMBER),
            (Vec3::Z, WHITE),
            (-Vec3::Z, [0.45, 0.5, 0.65]),
        ] {
            self.add_tube(&[g, b2w(dir * 1.3)], None, 0.011, rgba(col, 1.0), 1.0, k, 0.2, 6, true);
        }

        if state.hide_phase && sb.step != 1 {
            return;
        }
        let v0 = sb.v0;
        let hover_arrow = cam.hover == HoverTarget::GlobeArrow || matches!(cam.drag, DragMode::GlobeArrow { .. });
        let tip = b2w(sb.vec());
        let center = g;

        match sb.step {
            1 => {
                let n = 36;
                let pts: Vec<Vec3> = (0..=n)
                    .map(|i| {
                        let a = sb.alpha * i as f32 / n as f32;
                        b2w(Vec3::new(v0 * a.sin(), 0.0, v0 * a.cos()))
                    })
                    .collect();
                self.add_tube(&pts, None, 0.014, rgba(CYAN, 1.0), 1.8, k, 0.0, 6, true);
                self.add_sphere(b2w(Vec3::new(0.0, 0.0, v0)), 0.04, rgba(WHITE, 0.8), [1.0, -1.0, k, 0.0], 6, 8);
            }
            2 => {
                let n = ((sb.tau * 40.0) as usize).clamp(2, 400);
                let pts: Vec<Vec3> = (0..=n)
                    .map(|i| {
                        let t = sb.tau * i as f32 / n as f32;
                        let v = state.visibility_at(t);
                        let z = state.z_relax_at(t);
                        let th = state.phase * t;
                        b2w(Vec3::new(v * th.cos(), v * th.sin(), z))
                    })
                    .collect();
                let col = if state.use_decay || state.use_t1 { VIOLET } else { EMERALD };
                self.add_tube(&pts, None, 0.013, rgba(col, 0.9), 1.6, k, 0.0, 6, true);
                self.globe_phase_arc(sb.theta, sb.r);
            }
            3 => {
                let z_pre = state.z_relax_at(state.t);
                let ghost = b2w(Vec3::new(sb.pre_x, sb.pre_y, z_pre));
                self.add_tube(&[center, ghost], None, 0.012, rgba([0.6, 0.65, 0.75], 0.55), 0.8, k, 0.0, 6, true);
                match state.basis {
                    Basis::Z => {
                        let pulse = if state.step_anim_progress < 1.0 {
                            1.0 + 0.65 * (state.step_anim_progress * PI).sin()
                        } else {
                            1.0
                        };
                        let r: Vec<Vec3> = (0..=40)
                            .map(|i| {
                                let a = i as f32 / 40.0 * TAU;
                                b2w(Vec3::new(0.11 * pulse * a.cos(), 0.11 * pulse * a.sin(), z_pre))
                            })
                            .collect();
                        self.add_tube(&r, None, 0.014, rgba(ROSE, 1.0), 2.8 * pulse, k, 0.0, 6, false);
                    }
                    b => {
                        let (col, ex) = if b == Basis::Cos { (CYAN, true) } else { (AMBER, false) };
                        let n = 36;
                        let pts: Vec<Vec3> = (0..=n)
                            .map(|i| {
                                let a = sb.alpha * i as f32 / n as f32;
                                if ex {
                                    b2w(Vec3::new(
                                        sb.pre_x * a.cos() - z_pre * a.sin(),
                                        sb.pre_y,
                                        sb.pre_x * a.sin() + z_pre * a.cos(),
                                    ))
                                } else {
                                    b2w(Vec3::new(
                                        sb.pre_x,
                                        sb.pre_y * a.cos() - z_pre * a.sin(),
                                        sb.pre_y * a.sin() + z_pre * a.cos(),
                                    ))
                                }
                            })
                            .collect();
                        self.add_tube(&pts, None, 0.015, rgba(col, 1.0), 2.2, k, 0.0, 6, true);
                        // Animated analyzer-pulse torque ring around the rotation axis (visible even near zero-crossings!)
                        if state.step_anim_progress < 0.995 {
                            let glow = 1.6 + 2.2 * (state.step_anim_progress * PI).sin();
                            let pring: Vec<Vec3> = (0..=36)
                                .map(|i| {
                                    let a = (i as f32 / 36.0) * sb.alpha.max(0.08);
                                    if ex {
                                        b2w(Vec3::new(1.06 * a.cos(), 0.0, 1.06 * a.sin()))
                                    } else {
                                        b2w(Vec3::new(0.0, 1.06 * a.cos(), 1.06 * a.sin()))
                                    }
                                })
                                .collect();
                            self.add_tube(&pring, None, 0.013, rgba(col, 0.9), glow, k, 0.0, 6, true);
                        }
                        let zpt = b2w(Vec3::new(0.0, 0.0, sb.bz));
                        self.add_tube(&[center, zpt], None, 0.034, rgba(col, 1.0), 2.6, k, 0.0, 10, true);
                        self.add_sphere(zpt, 0.06, rgba(col, 1.0), [3.0, -1.0, k, 0.0], 8, 12);
                    }
                }
            }
            _ => {
                self.globe_phase_arc(sb.theta, sb.r);
                // Animated polar readout pulse when Step 4 is triggered
                if state.step_anim_progress < 0.995 {
                    let s = (state.step_anim_progress * PI).sin();
                    let ring_r = 0.14 + 0.34 * state.step_anim_progress;
                    for pole_z in [1.02f32, -1.02] {
                        let col = if pole_z > 0.0 { CYAN } else { ROSE };
                        let pr: Vec<Vec3> = (0..=32)
                            .map(|i| {
                                let a = i as f32 / 32.0 * TAU;
                                b2w(Vec3::new(ring_r * a.cos(), ring_r * a.sin(), pole_z))
                            })
                            .collect();
                        self.add_tube(&pr, None, 0.012, rgba(col, s), 3.4 * s, k, 0.0, 6, false);
                    }
                }
                match state.basis {
                    Basis::Cos => {
                        let p = b2w(Vec3::new(sb.bx, 0.0, 0.0));
                        self.add_ribbon(tip, p, 0.012, rgba(CYAN, 1.0), 1.6, 18.0);
                        self.add_tube(&[center, p], None, 0.03, rgba(CYAN, 1.0), 2.4, k, 0.0, 10, true);
                    }
                    Basis::Sin => {
                        let p = b2w(Vec3::new(0.0, sb.by, 0.0));
                        self.add_ribbon(tip, p, 0.012, rgba(AMBER, 1.0), 1.6, 18.0);
                        self.add_tube(&[center, p], None, 0.03, rgba(AMBER, 1.0), 2.4, k, 0.0, 10, true);
                    }
                    Basis::Z => {
                        let r: Vec<Vec3> = (0..=40)
                            .map(|i| {
                                let a = i as f32 / 40.0 * TAU;
                                b2w(Vec3::new(0.11 * a.cos(), 0.11 * a.sin(), 0.0))
                            })
                            .collect();
                        self.add_tube(&r, None, 0.012, rgba(ROSE, 1.0), 2.8, k, 0.0, 6, false);
                    }
                }
            }
        }

        // Main Bloch arrow + grab halo
        self.add_arrow(center, tip, 0.032, rgba(EMERALD, 1.0), 2.4, k);
        if sb.step == 2 || sb.step == 4 {
            let pulse = 1.0 + 0.14 * (state.app_time * 4.0).sin();
            let (hr, he) = if hover_arrow { (0.15 * pulse, 4.0) } else { (0.085 * pulse, 2.4) };
            self.add_sphere(tip, hr, rgba(EMERALD, if hover_arrow { 0.8 } else { 0.55 }), [he, -1.0, k, 0.0], 10, 16);
        } else {
            self.add_sphere(tip, 0.055, rgba(EMERALD, 1.0), [3.0, -1.0, k, 0.0], 8, 12);
        }
    }

    fn globe_phase_arc(&mut self, theta: f32, r: f32) {
        if theta.abs() < 0.02 {
            return;
        }
        let rr = (0.33f32).min(0.7 * r.max(0.2));
        let n = ((theta.abs() * 12.0) as usize).clamp(8, 500);
        let pts: Vec<Vec3> = (0..=n)
            .map(|i| {
                let a = theta * i as f32 / n as f32;
                coords::bloch_to_globe_world(Vec3::new(rr * a.cos(), rr * a.sin(), 0.0))
            })
            .collect();
        self.add_tube(&pts, None, 0.011, rgba(VIOLET, 1.0), 1.8, 2.0, 0.0, 6, true);
    }

    fn build_towers(&mut self, state: &AppState) {
        let x = coords::TOWER_CENTER_X;
        let k = 2.0;
        self.add_tube(
            &[Vec3::new(x, -1.3, 0.0), Vec3::new(x, 1.3, 0.0)],
            None, 0.016, rgba([0.2, 0.25, 0.34], 1.0), 0.4, k, 0.9, 8, true,
        );
        self.add_sphere(Vec3::new(x, 0.0, 0.0), 0.075, rgba([0.55, 0.6, 0.7], 1.0), [0.6, -1.0, k, 0.8], 8, 12);
        for y in [-1.25f32, 1.25] {
            self.add_tube(
                &[Vec3::new(x - 0.16, y, 0.0), Vec3::new(x + 0.16, y, 0.0)],
                None, 0.012, rgba([0.4, 0.45, 0.55], 1.0), 0.5, k, 0.8, 6, true,
            );
        }
        let h0 = 1.25 * state.tower_zero_frac;
        let h1 = 1.25 * state.tower_one_frac;
        if h0 > 0.006 {
            self.add_tube(
                &[Vec3::new(x, 0.03, 0.0), Vec3::new(x, 0.03 + h0, 0.0)],
                None, 0.105, rgba(CYAN, 1.0), 2.2, k, 0.1, 16, true,
            );
        }
        if h1 > 0.006 {
            self.add_tube(
                &[Vec3::new(x, -0.03, 0.0), Vec3::new(x, -0.03 - h1, 0.0)],
                None, 0.105, rgba(ROSE, 1.0), 2.2, k, 0.1, 16, true,
            );
        }
    }
}
