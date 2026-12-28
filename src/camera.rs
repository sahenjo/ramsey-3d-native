use crate::physics::{coords, wrap_pi, AppState};
use glam::{Mat4, Vec2, Vec3, Vec4};
use std::f32::consts::FRAC_PI_2;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CameraPreset {
    Overview3D,
    GlobeCloseUp,
    CosineFloor,
    SineWall,
    CompassBarrel,
}

impl CameraPreset {
    #[allow(dead_code)]
    pub fn label(self, plain: bool) -> &'static str {
        match (self, plain) {
            (Self::Overview3D, _) => "★ 3D Overview",
            (Self::GlobeCloseUp, true) => "Qubit Globe",
            (Self::GlobeCloseUp, false) => "Bloch Sphere",
            (Self::CosineFloor, true) => "Cosine Wave",
            (Self::CosineFloor, false) => "Cosine (X) Ortho",
            (Self::SineWall, true) => "Sine Wave",
            (Self::SineWall, false) => "Sine (Y) Ortho",
            (Self::CompassBarrel, true) => "Compass Barrel",
            (Self::CompassBarrel, false) => "I-Q Barrel Ortho",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum HoverTarget {
    None,
    GlobeArrow,
    TimeSlice,
    ShadowWall(f32),
}

impl HoverTarget {
    pub fn uniform_code(self) -> f32 {
        match self {
            Self::None | Self::ShadowWall(_) => 0.0,
            Self::GlobeArrow => 1.0,
            Self::TimeSlice => 2.0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub enum DragMode {
    None,
    Orbit {
        last_pos: Vec2,
    },
    Pan {
        last_pos: Vec2,
    },
    GlobeArrow {
        last_pos: Vec2,
        theta_prev: f32,
        theta_total: f32,
        needs_reseed: bool,
    },
    TimeSlice {
        last_pos: Vec2,
        grab_anchor: Vec3,
    },
}

pub struct CameraState {
    pub yaw: f32,
    pub pitch: f32,
    pub dist: f32,
    pub target: Vec3,
    pub fov_y: f32,
    pub ortho_half_h: f32,
    pub ortho_blend: f32,

    target_yaw: f32,
    target_pitch: f32,
    target_dist: f32,
    target_center: Vec3,
    target_ortho_half_h: f32,
    target_ortho_blend: f32,

    pub active_preset: Option<CameraPreset>,
    pub hover: HoverTarget,
    pub drag: DragMode,
}

impl Default for CameraState {
    fn default() -> Self {
        let mut cam = Self {
            yaw: 0.34,
            pitch: 0.36,
            dist: 11.4,
            target: Vec3::new(1.35, -0.15, -0.15),
            fov_y: 42.0_f32.to_radians(),
            ortho_half_h: 2.35,
            ortho_blend: 0.0,
            target_yaw: 0.34,
            target_pitch: 0.36,
            target_dist: 11.4,
            target_center: Vec3::new(1.35, -0.15, -0.15),
            target_ortho_half_h: 2.35,
            target_ortho_blend: 0.0,
            active_preset: Some(CameraPreset::Overview3D),
            hover: HoverTarget::None,
            drag: DragMode::None,
        };
        cam.snap_to_targets();
        cam
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact 1/d-normalized homogeneous Perspective <-> Orthographic blend matrix for wgpu [0, 1] NDC depth!
/// Singularity-free for ALL s in [0, 1], with exact target-plane scale invariance at z_eye = -dist
/// and exact clip-plane mapping z_ndc(-near) = 0.0, z_ndc(-far) = 1.0.
pub fn mat4_persp_ortho_blend_wgpu(
    aspect: f32,
    fov_y: f32,
    dist: f32,
    ortho_half_h: f32,
    s: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let s = s.clamp(0.0, 1.0);
    let aspect = aspect.max(0.1);
    let dist = dist.max(0.5);
    let h_t = (1.0 - s) * dist * (0.5 * fov_y).tan() + s * ortho_half_h;
    let w_t = aspect * h_t;
    let fn_span = (far - near).max(0.1);

    let w_far = ((1.0 - s) * far) / dist + s;
    let a = -w_far / fn_span;
    let b = a * near;

    // Column-major glam::Mat4::from_cols:
    // x_c = x_e / w_t
    // y_c = y_e / h_t
    // z_c = a * z_e + b
    // w_c = -((1 - s) / dist) * z_e + s
    Mat4::from_cols(
        Vec4::new(1.0 / w_t, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0 / h_t, 0.0, 0.0),
        Vec4::new(0.0, 0.0, a, -(1.0 - s) / dist),
        Vec4::new(0.0, 0.0, b, s),
    )
}

impl CameraState {
    pub fn apply_preset(&mut self, preset: CameraPreset, snap_immediately: bool) {
        self.active_preset = Some(preset);
        let tunnel_mid_x = 0.5 * (coords::tau_to_u(0.0) + coords::tau_to_u(coords::T_MAX)); // +3.20
        match preset {
            CameraPreset::Overview3D => {
                self.target_yaw = 0.34;
                self.target_pitch = 0.37;
                self.target_dist = 11.8;
                self.target_center = Vec3::new(1.25, -0.10, -0.15);
                self.target_ortho_half_h = 2.6;
                self.target_ortho_blend = 0.0;
            }
            CameraPreset::GlobeCloseUp => {
                self.target_yaw = 0.08;
                self.target_pitch = 0.28;
                self.target_dist = 5.65;
                self.target_center = coords::GLOBE_CENTER + Vec3::new(-0.38, -0.02, 0.0);
                self.target_ortho_half_h = 1.95;
                self.target_ortho_blend = 0.0;
            }
            CameraPreset::CosineFloor => {
                // Overhead looking straight down -Y_w: +tau (+X_w) right, +Cosine (-Z_w) UP!
                self.target_yaw = 0.0;
                self.target_pitch = FRAC_PI_2;
                self.target_dist = 9.5;
                self.target_center = Vec3::new(tunnel_mid_x, -0.25, 0.0);
                self.target_ortho_half_h = 2.55;
                self.target_ortho_blend = 1.0;
            }
            CameraPreset::SineWall => {
                // Front-on looking straight down -Z_w: +tau (+X_w) right, +Sine (+Y_w) UP!
                self.target_yaw = 0.0;
                self.target_pitch = 0.0;
                self.target_dist = 9.5;
                self.target_center = Vec3::new(tunnel_mid_x, -0.05, -0.25);
                self.target_ortho_half_h = 2.55;
                self.target_ortho_blend = 1.0;
            }
            CameraPreset::CompassBarrel => {
                // End-on from +X_w looking straight down -X_w: +Cosine (-Z_w) RIGHT, +Sine (+Y_w) UP!
                self.target_yaw = FRAC_PI_2;
                self.target_pitch = 0.0;
                self.target_dist = 10.2;
                self.target_center = Vec3::new(tunnel_mid_x, -0.05, 0.0);
                self.target_ortho_half_h = 1.85;
                self.target_ortho_blend = 1.0;
            }
        }
        if snap_immediately {
            self.snap_to_targets();
        }
    }

    pub fn snap_to_targets(&mut self) {
        self.yaw = self.target_yaw;
        self.pitch = self.target_pitch;
        self.dist = self.target_dist;
        self.target = self.target_center;
        self.ortho_half_h = self.target_ortho_half_h;
        self.ortho_blend = self.target_ortho_blend;
    }

    pub fn update(&mut self, dt: f32) {
        let alpha = 1.0 - (-dt.clamp(0.0, 0.1) * 10.5).exp();
        let dyaw = wrap_pi(self.target_yaw - self.yaw);
        self.yaw += dyaw * alpha;
        self.pitch += (self.target_pitch - self.pitch) * alpha;
        self.dist += (self.target_dist - self.dist) * alpha;
        self.target += (self.target_center - self.target) * alpha;
        self.ortho_half_h += (self.target_ortho_half_h - self.ortho_half_h) * alpha;
        self.ortho_blend += (self.target_ortho_blend - self.ortho_blend) * alpha;
        if (self.target_ortho_blend - self.ortho_blend).abs() < 1e-4 {
            self.ortho_blend = self.target_ortho_blend;
        }
    }

    /// Fades out the Left Globe smoothly in all 3 orthographic tunnel views so it never photobombs Compass Barrel.
    #[inline]
    pub fn globe_alpha(&self) -> f32 {
        1.0 - smoothstep(0.15, 0.75, self.ortho_blend)
    }

    /// Analytic gimbal-lock-free orthonormal camera basis (right, up, forward, eye).
    /// Well-defined even at exact overhead pitch = +pi/2!
    pub fn basis(&self, hud_bottom_bias: f32) -> (Vec3, Vec3, Vec3, Vec3) {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();

        let right = Vec3::new(cy, 0.0, -sy);
        let up = Vec3::new(-sy * sp, cp, -cy * sp);
        let back = Vec3::new(sy * cp, sp, cy * cp); // camera +Z_eye (points from target to eye)
        let forward = -back;

        // Safe-zone vertical shift so bottom HUD dock never crowds the 3D stages
        let shifted_target = self.target - up * hud_bottom_bias;
        let eye = shifted_target + self.dist * back;
        (right, up, forward, eye)
    }

    pub fn matrices(&self, aspect: f32, hud_minimized: bool) -> (Mat4, Mat4, Mat4) {
        let hud_bias = if hud_minimized { 0.04 } else { 0.24 };
        let (right, up, forward, eye) = self.basis(hud_bias);
        let back = -forward;

        // Orthonormal world-to-eye view matrix
        let view = Mat4::from_cols(
            Vec4::new(right.x, up.x, back.x, 0.0),
            Vec4::new(right.y, up.y, back.y, 0.0),
            Vec4::new(right.z, up.z, back.z, 0.0),
            Vec4::new(-right.dot(eye), -up.dot(eye), -back.dot(eye), 1.0),
        );

        let r_bound = 9.5;
        let near = (self.dist - r_bound).max(0.25);
        let far = self.dist + r_bound;
        let proj = mat4_persp_ortho_blend_wgpu(
            aspect,
            self.fov_y,
            self.dist,
            self.ortho_half_h,
            self.ortho_blend,
            near,
            far,
        );
        let view_proj = proj * view;
        let inv_view_proj = view_proj.inverse();
        (view, proj, view_proj * Mat4::IDENTITY + inv_view_proj * 0.0)
    }

    pub fn view_proj_and_inv(&self, aspect: f32, hud_minimized: bool) -> (Mat4, Mat4) {
        let (view, proj, _) = self.matrices(aspect, hud_minimized);
        let vp = proj * view;
        (vp, vp.inverse())
    }

    /// Projects a 3D world point to 2D viewport pixel coordinates (origin top-left) + clip w.
    pub fn project_to_screen(&self, world: Vec3, viewport_size: Vec2, view_proj: Mat4) -> Option<(Vec2, f32)> {
        let clip = view_proj * world.extend(1.0);
        if clip.w <= 1e-4 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < -0.05 || ndc.z > 1.05 {
            return None;
        }
        let px = (ndc.x * 0.5 + 0.5) * viewport_size.x;
        let py = (0.5 - ndc.y * 0.5) * viewport_size.y;
        Some((Vec2::new(px, py), clip.w))
    }

    /// Unprojects a 2D viewport pixel position (relative to 3D viewport top-left) into a 3D world ray (origin, unit_dir).
    pub fn screen_to_world_ray(
        screen_px: Vec2,
        viewport_size: Vec2,
        inv_view_proj: Mat4,
    ) -> (Vec3, Vec3) {
        let ndc_x = (screen_px.x / viewport_size.x.max(1.0)) * 2.0 - 1.0;
        let ndc_y = 1.0 - (screen_px.y / viewport_size.y.max(1.0)) * 2.0;

        // wgpu NDC depth runs [0.0 (near), 1.0 (far)]!
        let near_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 0.0, 1.0);
        let far_h = inv_view_proj * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let p_near = near_h.truncate() / near_h.w.abs().max(1e-9).copysign(near_h.w);
        let p_far = far_h.truncate() / far_h.w.abs().max(1e-9).copysign(far_h.w);
        let dir = (p_far - p_near).normalize_or_zero();
        (p_near, dir)
    }

    /// Hit-tests interactive 3D handles in priority order:
    /// 1) Globe Arrow Tip (when Globe is visible and speed is not hidden),
    /// 2) Time-Slice Glass Plane / Handle at X_w = u(t),
    /// 3) Cosine Floor or Sine Back Wall (for click-to-jump t).
    pub fn pick_hover(
        &self,
        screen_px: Vec2,
        viewport_size: Vec2,
        state: &AppState,
        view_proj: Mat4,
        inv_view_proj: Mat4,
    ) -> HoverTarget {
        let (ray_o, ray_d) = Self::screen_to_world_ray(screen_px, viewport_size, inv_view_proj);

        // 1. Globe Arrow Tip sphere test + screen-space generous grab radius
        if self.globe_alpha() > 0.35 && !state.hide_phase {
            let sb = state.compute_step_bloch();
            let tip_world = coords::bloch_to_globe_world(sb.vec());
            if let Some((tip_px, _)) = self.project_to_screen(tip_world, viewport_size, view_proj) {
                if tip_px.distance(screen_px) <= 26.0 {
                    return HoverTarget::GlobeArrow;
                }
            }
            // Also 3D ray-sphere check around tip (radius 0.28)
            let oc = ray_o - tip_world;
            let b = oc.dot(ray_d);
            let c = oc.dot(oc) - 0.28 * 0.28;
            if b * b - c >= 0.0 && -b > 0.0 {
                return HoverTarget::GlobeArrow;
            }
        }

        // 2. Time-Slice Glass Disc / Frame at X_w = u(state.t)
        let slice_x = coords::tau_to_u(state.t);
        if ray_d.x.abs() > 1e-4 {
            let lam = (slice_x - ray_o.x) / ray_d.x;
            if lam > 0.0 {
                let hit = ray_o + lam * ray_d;
                if hit.y.abs() <= 1.42 && hit.z.abs() <= 1.42 {
                    return HoverTarget::TimeSlice;
                }
            }
        }
        // Screen-space fallback on Time-Slice top handle tab (slice_x, +1.28, 0.0)
        if let Some((tab_px, _)) =
            self.project_to_screen(Vec3::new(slice_x, 1.28, 0.0), viewport_size, view_proj)
        {
            if tab_px.distance(screen_px) <= 28.0 {
                return HoverTarget::TimeSlice;
            }
        }

        // 3. Shadow walls (Cosine Floor Y_w = WALL_OFFSET or Sine Back Wall Z_w = WALL_OFFSET)
        let mut best_wall: Option<(f32, f32)> = None;
        if ray_d.z.abs() > 1e-4 {
            let lam = (coords::WALL_OFFSET - ray_o.z) / ray_d.z;
            if lam > 0.0 {
                let hit = ray_o + lam * ray_d;
                if hit.x >= coords::TUNNEL_U_START - 0.2
                    && hit.x <= coords::tau_to_u(coords::T_MAX) + 0.2
                    && hit.y.abs() <= coords::WALL_HALF_SPAN
                {
                    best_wall = Some((lam, coords::u_to_tau(hit.x)));
                }
            }
        }
        if ray_d.y.abs() > 1e-4 {
            let lam = (coords::WALL_OFFSET - ray_o.y) / ray_d.y;
            if lam > 0.0 {
                let hit = ray_o + lam * ray_d;
                if hit.x >= coords::TUNNEL_U_START - 0.2
                    && hit.x <= coords::tau_to_u(coords::T_MAX) + 0.2
                    && hit.z.abs() <= coords::WALL_HALF_SPAN
                {
                    if best_wall.map(|(b_lam, _)| lam < b_lam).unwrap_or(true) {
                        best_wall = Some((lam, coords::u_to_tau(hit.x)));
                    }
                }
            }
        }
        if let Some((_, tau)) = best_wall {
            return HoverTarget::ShadowWall(tau);
        }

        HoverTarget::None
    }

    pub fn begin_drag(
        &mut self,
        screen_px: Vec2,
        viewport_size: Vec2,
        right_or_shift: bool,
        state: &mut AppState,
        view_proj: Mat4,
        inv_view_proj: Mat4,
    ) {
        state.active_aha = None;
        if right_or_shift {
            self.drag = DragMode::Pan {
                last_pos: screen_px,
            };
            return;
        }

        let picked = self.pick_hover(screen_px, viewport_size, state, view_proj, inv_view_proj);
        match picked {
            HoverTarget::GlobeArrow => {
                state.playing_t = false;
                state.playing_sequence = false;
                if state.t < 0.15 {
                    state.t = 2.00;
                    state.status_toast = Some((
                        state
                            .txt(
                                "Set evolution time t = 2.00 so dragging θ adjusts phase rate ω = θ/t",
                                "Moved wait time to t = 2.00 so spinning the arrow sets rotation speed!",
                            )
                            .to_string(),
                        3.2,
                    ));
                }
                if state.selected_step == 1 || state.selected_step == 3 {
                    state.selected_step = 4;
                    state.step_anim_progress = 1.0;
                }
                let theta_total = state.phase * state.t;
                let (ray_o, ray_d) =
                    Self::screen_to_world_ray(screen_px, viewport_size, inv_view_proj);
                let (theta_prev, needs_reseed) = Self::globe_plane_hit_angle(ray_o, ray_d);
                self.drag = DragMode::GlobeArrow {
                    last_pos: screen_px,
                    theta_prev,
                    theta_total,
                    needs_reseed,
                };
            }
            HoverTarget::TimeSlice => {
                state.playing_t = false;
                state.playing_sequence = false;
                let (ray_o, ray_d) =
                    Self::screen_to_world_ray(screen_px, viewport_size, inv_view_proj);
                let slice_x = coords::tau_to_u(state.t);
                let grab_anchor = if ray_d.x.abs() > 1e-4 {
                    let lam = ((slice_x - ray_o.x) / ray_d.x).max(0.1);
                    let h = ray_o + lam * ray_d;
                    Vec3::new(
                        coords::TUNNEL_U_START,
                        h.y.clamp(-1.5, 1.5),
                        h.z.clamp(-1.5, 1.5),
                    )
                } else {
                    Vec3::new(coords::TUNNEL_U_START, 0.0, 0.0)
                };
                self.drag = DragMode::TimeSlice {
                    last_pos: screen_px,
                    grab_anchor,
                };
            }
            _ => {
                self.drag = DragMode::Orbit {
                    last_pos: screen_px,
                };
            }
        }
    }

    fn globe_plane_hit_angle(ray_o: Vec3, ray_d: Vec3) -> (f32, bool) {
        if ray_d.y.abs() >= 0.18 {
            let lam = -ray_o.y / ray_d.y;
            if lam > 0.0 && lam < 50.0 {
                let hit = ray_o + lam * ray_d;
                let bxy = coords::globe_world_to_bloch_xy(hit);
                if bxy.length() >= 0.18 {
                    return (bxy.y.atan2(bxy.x), false);
                }
            }
        }
        (0.0, true)
    }

    pub fn update_drag(
        &mut self,
        screen_px: Vec2,
        viewport_size: Vec2,
        state: &mut AppState,
        view_proj: Mat4,
        inv_view_proj: Mat4,
    ) {
        match self.drag {
            DragMode::None => {}
            DragMode::Orbit { mut last_pos } => {
                let delta = screen_px - last_pos;
                last_pos = screen_px;
                self.drag = DragMode::Orbit { last_pos };
                if delta.length_squared() > 0.0 {
                    // Exiting orthographic preset smoothly back into 3D perspective on manual orbit
                    self.active_preset = None;
                    self.target_ortho_blend = 0.0;
                    self.target_yaw = self.yaw - delta.x * 0.0068;
                    self.target_pitch =
                        (self.pitch + delta.y * 0.0068).clamp(-1.35, FRAC_PI_2 - 0.01);
                    self.yaw = self.target_yaw;
                    self.pitch = self.target_pitch;
                }
            }
            DragMode::Pan { mut last_pos } => {
                let delta = screen_px - last_pos;
                last_pos = screen_px;
                self.drag = DragMode::Pan { last_pos };
                let (right, up, _, _) = self.basis(0.0);
                let scale = self.dist * 0.0014;
                let shift = (-delta.x * right + delta.y * up) * scale;
                self.target += shift;
                self.target_center = self.target;
                self.active_preset = None;
            }
            DragMode::GlobeArrow {
                last_pos,
                mut theta_prev,
                mut theta_total,
                mut needs_reseed,
            } => {
                let delta_px = screen_px - last_pos;
                let (ray_o, ray_d) =
                    Self::screen_to_world_ray(screen_px, viewport_size, inv_view_proj);
                let (hit_angle, invalid) = Self::globe_plane_hit_angle(ray_o, ray_d);

                let d_theta = if !invalid {
                    if needs_reseed {
                        theta_prev = hit_angle;
                        needs_reseed = false;
                        0.0
                    } else {
                        let diff = wrap_pi(hit_angle - theta_prev);
                        theta_prev = hit_angle;
                        diff
                    }
                } else {
                    needs_reseed = true;
                    // Tikhonov-regularized 2D screen-Jacobian tangent + front-dial horizontal fallback
                    let cur_theta = state.t * state.phase;
                    let r_ring = state.visibility_at(state.t).max(0.35);
                    let p0_w = coords::bloch_to_globe_world(Vec3::new(
                        r_ring * cur_theta.cos(),
                        r_ring * cur_theta.sin(),
                        0.0,
                    ));
                    let eps = 0.02;
                    let p1_w = coords::bloch_to_globe_world(Vec3::new(
                        r_ring * (cur_theta + eps).cos(),
                        r_ring * (cur_theta + eps).sin(),
                        0.0,
                    ));
                    let c_px = self
                        .project_to_screen(coords::GLOBE_CENTER, viewport_size, view_proj)
                        .map(|x| x.0)
                        .unwrap_or(viewport_size * 0.5);
                    let top_px = self
                        .project_to_screen(
                            coords::GLOBE_CENTER + Vec3::Y * coords::GLOBE_RADIUS,
                            viewport_size,
                            view_proj,
                        )
                        .map(|x| x.0)
                        .unwrap_or(c_px + Vec2::new(0.0, -90.0));
                    let r_px = c_px.distance(top_px).max(40.0);

                    if let (Some((s0, _)), Some((s1, _))) = (
                        self.project_to_screen(p0_w, viewport_size, view_proj),
                        self.project_to_screen(p1_w, viewport_size, view_proj),
                    ) {
                        let j_theta = (s1 - s0) / eps;
                        let j2 = j_theta.length_squared();
                        let sig2 = (0.25 * r_px).powi(2);
                        let w_tan = j2 / (j2 + sig2);
                        w_tan * (delta_px.dot(j_theta) / (j2 + sig2))
                            + (1.0 - w_tan) * (delta_px.x / (0.85 * r_px))
                    } else {
                        delta_px.x / (0.85 * r_px)
                    }
                };

                // Anti-windup update
                theta_total += d_theta;
                let t_safe = state.t.max(0.15);
                let new_phase = (theta_total / t_safe).clamp(-2.0, 2.0);
                theta_total = new_phase * t_safe;
                state.phase = new_phase;
                state.shot_records.clear();
                state.dual_result = None;

                self.drag = DragMode::GlobeArrow {
                    last_pos: screen_px,
                    theta_prev,
                    theta_total,
                    needs_reseed,
                };
            }
            DragMode::TimeSlice {
                last_pos,
                grab_anchor,
            } => {
                let delta_px = screen_px - last_pos;
                let (ray_o, ray_d) =
                    Self::screen_to_world_ray(screen_px, viewport_size, inv_view_proj);
                // Parallel rail L(u) = grab_anchor + u * (+X_w), where u in [0, 0.8 * T_MAX]
                let denom = 1.0 - ray_d.x * ray_d.x; // d_y^2 + d_z^2
                let w0 = grab_anchor - ray_o;
                let w0_dot_d = w0.dot(ray_d);

                let new_t = if denom >= 0.067 && (w0_dot_d - ray_d.x * w0.x) / denom > 0.0 {
                    let u_star = (ray_d.x * w0_dot_d - w0.x) / denom;
                    (u_star / coords::TUNNEL_U_SCALE).clamp(0.0, coords::T_MAX)
                } else {
                    // Near-barrel (Compass Barrel) Tikhonov screen-axis + horizontal scrub fallback
                    let p_cur = Vec3::new(coords::tau_to_u(state.t), grab_anchor.y, grab_anchor.z);
                    let p_nxt =
                        Vec3::new(coords::tau_to_u(state.t + 0.1), grab_anchor.y, grab_anchor.z);
                    let w_scrub = (0.45 * viewport_size.x).max(220.0);
                    let dt_val = if let (Some((s0, _)), Some((s1, _))) = (
                        self.project_to_screen(p_cur, viewport_size, view_proj),
                        self.project_to_screen(p_nxt, viewport_size, view_proj),
                    ) {
                        let j_t = (s1 - s0) / 0.1;
                        let j2 = j_t.length_squared();
                        let sig2 = 12.0 * 12.0;
                        let w_ax = j2 / (j2 + sig2);
                        w_ax * (delta_px.dot(j_t) / (j2 + sig2))
                            + (1.0 - w_ax) * (delta_px.x / w_scrub) * coords::T_MAX
                    } else {
                        (delta_px.x / w_scrub) * coords::T_MAX
                    };
                    (state.t + dt_val).clamp(0.0, coords::T_MAX)
                };

                state.set_time(new_t);
                self.drag = DragMode::TimeSlice {
                    last_pos: screen_px,
                    grab_anchor,
                };
            }
        }
    }

    pub fn end_drag(&mut self) {
        self.drag = DragMode::None;
    }

    pub fn zoom(&mut self, scroll_lines: f32) {
        let factor = (-scroll_lines * 0.11).exp();
        if self.ortho_blend > 0.5 {
            self.target_ortho_half_h = (self.target_ortho_half_h * factor).clamp(1.1, 5.2);
        } else {
            self.target_dist = (self.target_dist * factor).clamp(3.2, 22.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_persp_ortho_blend_invariants_across_all_s() {
        let aspect = 16.0 / 9.0;
        let fov = 42.0_f32.to_radians();
        let dist = 10.0;
        let ortho_h = 2.5;
        let near = 1.0;
        let far = 20.0;

        for step in 0..=20 {
            let s = (step as f32) / 20.0;
            let p = mat4_persp_ortho_blend_wgpu(aspect, fov, dist, ortho_h, s, near, far);
            assert!(
                p.determinant().abs() > 1e-6,
                "Blended projection must be invertible at s={s}"
            );

            // Near plane z_e = -near -> z_ndc = 0.0
            let c_near = p * Vec4::new(0.0, 0.0, -near, 1.0);
            assert!(c_near.w > 0.0);
            assert!((c_near.z / c_near.w - 0.0).abs() < 1e-5);

            // Far plane z_e = -far -> z_ndc = 1.0
            let c_far = p * Vec4::new(0.0, 0.0, -far, 1.0);
            assert!(c_far.w > 0.0);
            assert!((c_far.z / c_far.w - 1.0).abs() < 1e-5);

            // Focal plane z_e = -dist -> w_c == 1.0 identically!
            let c_foc = p * Vec4::new(1.2, -0.7, -dist, 1.0);
            assert!((c_foc.w - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn verify_all_three_ortho_presets_align_pixel_for_pixel() {
        let vp_size = Vec2::new(1920.0, 1080.0);
        let aspect = vp_size.x / vp_size.y;

        // 1. Sine Wall Ortho: helix point and Sine wall wave point have IDENTICAL screen (x, y)!
        let mut cam = CameraState::default();
        cam.apply_preset(CameraPreset::SineWall, true);
        let (vp, _) = cam.view_proj_and_inv(aspect, true);
        for k in 0..=10 {
            let tau = k as f32;
            let theta = tau * 0.85;
            let bx = 0.8 * theta.cos();
            let by = 0.8 * theta.sin();
            let p_sin = 0.5 + 0.4 * theta.sin();
            let s_hel = cam
                .project_to_screen(coords::tunnel_bloch_to_world(tau, bx, by), vp_size, vp)
                .unwrap()
                .0;
            let s_wall = cam
                .project_to_screen(coords::prob_to_sine_wall(tau, p_sin, 0.0), vp_size, vp)
                .unwrap()
                .0;
            assert!(
                s_hel.distance(s_wall) < 1e-3,
                "Sine ortho mismatch at tau={tau}: {s_hel:?} vs {s_wall:?}"
            );
        }

        // 2. Cosine Floor Ortho: helix point and Cosine floor wave point have IDENTICAL screen (x, y),
        // AND P_cos = 1.0 projects HIGHER on screen (smaller py) than P_cos = 0.0!
        cam.apply_preset(CameraPreset::CosineFloor, true);
        let (vp_cos, _) = cam.view_proj_and_inv(aspect, true);
        let py_top = cam
            .project_to_screen(coords::prob_to_cosine_floor(2.0, 1.0, 0.0), vp_size, vp_cos)
            .unwrap()
            .0
            .y;
        let py_bot = cam
            .project_to_screen(coords::prob_to_cosine_floor(2.0, 0.0, 0.0), vp_size, vp_cos)
            .unwrap()
            .0
            .y;
        assert!(
            py_top < py_bot,
            "P_cos = 1.0 must be at TOP of screen (py_top={py_top} < py_bot={py_bot})"
        );
        for k in 0..=10 {
            let tau = k as f32;
            let theta = tau * 0.85;
            let bx = 0.8 * theta.cos();
            let by = 0.8 * theta.sin();
            let p_cos = 0.5 + 0.4 * theta.cos();
            let s_hel = cam
                .project_to_screen(coords::tunnel_bloch_to_world(tau, bx, by), vp_size, vp_cos)
                .unwrap()
                .0;
            let s_flr = cam
                .project_to_screen(coords::prob_to_cosine_floor(tau, p_cos, 0.0), vp_size, vp_cos)
                .unwrap()
                .0;
            assert!(
                s_hel.distance(s_flr) < 1e-3,
                "Cosine ortho mismatch at tau={tau}: {s_hel:?} vs {s_flr:?}"
            );
        }

        // 3. Compass Barrel Ortho: +Cosine (bx=+1, by=0) projects RIGHT of center, +Sine (bx=0, by=+1) projects ABOVE center!
        cam.apply_preset(CameraPreset::CompassBarrel, true);
        let (vp_bar, _) = cam.view_proj_and_inv(aspect, true);
        let s_center = cam
            .project_to_screen(coords::tunnel_bloch_to_world(2.0, 0.0, 0.0), vp_size, vp_bar)
            .unwrap()
            .0;
        let s_plus_i = cam
            .project_to_screen(coords::tunnel_bloch_to_world(2.0, 1.0, 0.0), vp_size, vp_bar)
            .unwrap()
            .0;
        let s_plus_q = cam
            .project_to_screen(coords::tunnel_bloch_to_world(2.0, 0.0, 1.0), vp_size, vp_bar)
            .unwrap()
            .0;
        assert!(s_plus_i.x > s_center.x + 10.0, "+Cosine must point RIGHT");
        assert!(s_plus_q.y < s_center.y - 10.0, "+Sine must point UP");
    }
}
