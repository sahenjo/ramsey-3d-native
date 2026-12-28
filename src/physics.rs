use glam::{Vec2, Vec3};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, TAU};

pub mod coords {
    use super::*;

    pub const T_MAX: f32 = 10.0;

    /// Left Stage: 3D Bloch Globe center & radius in right-handed world coords (X right, Y up, Z toward viewer).
    pub const GLOBE_CENTER: Vec3 = Vec3::new(-3.85, 0.0, 0.0);
    pub const GLOBE_RADIUS: f32 = 1.25;

    /// Right-handed Bloch basis on the Left Globe:
    /// +X_B (Cosine) = Front-Left, +Y_B (Sine) = Front-Right, +Z_B (|0> Top) = World Up (+Y_w).
    /// Cross check: GLOBE_EX x GLOBE_EY = (0, +1, 0) = GLOBE_EZ.
    pub const GLOBE_EX: Vec3 = Vec3::new(-FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2);
    pub const GLOBE_EY: Vec3 = Vec3::new(FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2);
    pub const GLOBE_EZ: Vec3 = Vec3::new(0.0, 1.0, 0.0);

    /// Calibrated 0/1 Pole Fraction Towers center X offset (beside the Left Globe).
    pub const TOWER_CENTER_X: f32 = -5.55;

    /// Right Stage: 3D Time-Helix Tunnel (tau in [0, 10]).
    pub const TUNNEL_U_START: f32 = -0.80;
    pub const TUNNEL_U_SCALE: f32 = 0.80; // u(10) = +7.20
    pub const HELIX_RADIUS: f32 = 1.05;
    pub const WALL_OFFSET: f32 = -1.48;
    pub const WALL_HALF_SPAN: f32 = 1.38;

    #[inline]
    pub fn bloch_to_globe_world(bloch: Vec3) -> Vec3 {
        GLOBE_CENTER
            + GLOBE_RADIUS * (bloch.x * GLOBE_EX + bloch.y * GLOBE_EY + bloch.z * GLOBE_EZ)
    }

    #[inline]
    pub fn globe_world_to_bloch_xy(world_pt: Vec3) -> Vec2 {
        let d = (world_pt - GLOBE_CENTER) / GLOBE_RADIUS;
        Vec2::new(d.dot(GLOBE_EX), d.dot(GLOBE_EY))
    }

    #[inline]
    pub fn tau_to_u(tau: f32) -> f32 {
        TUNNEL_U_START + TUNNEL_U_SCALE * tau
    }

    #[inline]
    pub fn u_to_tau(u: f32) -> f32 {
        ((u - TUNNEL_U_START) / TUNNEL_U_SCALE).clamp(0.0, T_MAX)
    }

    /// Maps equatorial Bloch coordinates (bx = V*cos(theta), by = V*sin(theta)) at wait time tau
    /// into right-handed Tunnel world space:
    /// +X_w = +tau (right), +Y_w = +by (+Sine up), -Z_w = +bx (+Cosine toward back hinge).
    /// Guarantees pixel-for-pixel orthographic alignment across Sine Wall, Cosine Floor, AND Compass Barrel.
    #[inline]
    pub fn tunnel_bloch_to_world(tau: f32, bx: f32, by: f32) -> Vec3 {
        Vec3::new(tau_to_u(tau), HELIX_RADIUS * by, -HELIX_RADIUS * bx)
    }

    /// Maps a Sine-channel probability P_sin(0) in [0, 1] onto the Sine Back Wall (Z_w = WALL_OFFSET + lift).
    #[inline]
    pub fn prob_to_sine_wall(tau: f32, p_sin: f32, normal_lift: f32) -> Vec3 {
        Vec3::new(
            tau_to_u(tau),
            HELIX_RADIUS * (2.0 * p_sin - 1.0),
            WALL_OFFSET + normal_lift,
        )
    }

    /// Maps a Cosine-channel probability P_cos(0) in [0, 1] onto the Cosine Floor Wall (Y_w = WALL_OFFSET + lift).
    /// P_cos = 1.00 sits at Z_w = -HELIX_RADIUS (back hinge -> TOP in overhead Cosine Floor ortho view!);
    /// P_cos = 0.00 sits at Z_w = +HELIX_RADIUS (front edge -> BOTTOM in overhead Cosine Floor ortho view!).
    #[inline]
    pub fn prob_to_cosine_floor(tau: f32, p_cos: f32, normal_lift: f32) -> Vec3 {
        Vec3::new(
            tau_to_u(tau),
            WALL_OFFSET + normal_lift,
            -HELIX_RADIUS * (2.0 * p_cos - 1.0),
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Basis {
    Cos,
    Sin,
    Z,
}

impl Basis {
    pub fn as_index(self) -> usize {
        match self {
            Self::Cos => 0,
            Self::Sin => 1,
            Self::Z => 2,
        }
    }

    pub fn as_uniform_f32(self) -> f32 {
        self.as_index() as f32
    }

    pub fn label(self, plain: bool) -> &'static str {
        match (self, plain) {
            (Self::Cos, true) => "Cosine (X)",
            (Self::Cos, false) => "Cosine (X-basis)",
            (Self::Sin, true) => "Sine (Y)",
            (Self::Sin, false) => "Sine (Y-basis)",
            (Self::Z, true) => "No Final Pulse",
            (Self::Z, false) => "Direct (Z-basis)",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NoiseModel {
    /// Memoryless white-noise frequency jitter: exponential decay e^(-t/T2*), NOT refocused by Spin Echo.
    Markovian,
    /// Slow static per-shot detuning (1/f): Gaussian decay e^(-(t/T2*)^2), REFOCUSED by a 180-deg Spin Echo!
    QuasiStatic,
}

impl NoiseModel {
    pub fn as_uniform_f32(self) -> f32 {
        match self {
            Self::Markovian => 0.0,
            Self::QuasiStatic => 1.0,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ViewLayout {
    Full3D,
    Split3DAnd2D,
}

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub struct StepBloch {
    pub bx: f32,
    pub by: f32,
    pub bz: f32,
    pub r: f32,
    pub v0: f32,
    pub v_t: f32,
    pub theta: f32,
    pub tau: f32,
    pub alpha: f32,
    pub pre_x: f32,
    pub pre_y: f32,
    pub step: u8,
}

impl StepBloch {
    pub fn vec(&self) -> Vec3 {
        Vec3::new(self.bx, self.by, self.bz)
    }
}

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub struct WilsonCi {
    pub phat: f32,
    pub lo: f32,
    pub hi: f32,
    pub half: f32,
}

#[derive(Clone, Debug)]
pub struct ShotRecord {
    pub basis: Basis,
    pub t_snap: f32,
    pub n: u32,
    pub n0: u32,
    pub recent: Vec<u8>,
}

#[derive(Copy, Clone, Debug)]
pub struct PendingCollapseBurst {
    pub count_0: u32,
    pub count_1: u32,
    pub origin_world: Vec3,
}

#[allow(dead_code)]
#[derive(Copy, Clone, Debug)]
pub struct DualQuadratureResult {
    pub p_hat_x: f32,
    pub p_hat_y: f32,
    pub i_val: f32,
    pub q_val: f32,
    pub r_hat: f32,
    pub theta_hat: f32,
    pub sigma_theta: f32,
    pub n_each: u32,
    pub t_at_run: f32,
    pub true_theta_at_run: f32,
    pub v_at_run: f32,
}

#[derive(Copy, Clone, Debug)]
pub struct ChallengeScore {
    pub true_phase: f32,
    pub guess_phase: f32,
    pub abs_error: f32,
    pub crlb_sigma: f32,
    pub shots_used: u32,
    pub rank: &'static str,
}

#[derive(Clone, Debug)]
pub struct ChallengeState {
    pub active: bool,
    pub budget_total: u32,
    pub shots_used: u32,
    pub guess_phase: f32,
    pub revealed: bool,
    pub last_score: Option<ChallengeScore>,
}

impl Default for ChallengeState {
    fn default() -> Self {
        Self {
            active: false,
            budget_total: 200,
            shots_used: 0,
            guess_phase: 0.0,
            revealed: false,
            last_score: None,
        }
    }
}

impl ChallengeState {
    #[inline]
    pub fn remaining(&self) -> u32 {
        self.budget_total.saturating_sub(self.shots_used)
    }
}

#[inline]
pub fn wrap_pi(angle: f32) -> f32 {
    angle.sin().atan2(angle.cos())
}

#[inline]
pub fn ease_in_out(u: f32) -> f32 {
    let x = u.clamp(0.0, 1.0);
    if x < 0.5 {
        2.0 * x * x
    } else {
        1.0 - (-2.0 * x + 2.0).powi(2) * 0.5
    }
}

/// Exact Wilson score confidence interval (z = 1.0 -> ~68.27% CI, valid even at n = 1 or k = 0, n).
pub fn wilson_ci(k: u32, n: u32, z: f32) -> WilsonCi {
    if n == 0 {
        return WilsonCi {
            phat: 0.5,
            lo: 0.0,
            hi: 1.0,
            half: 0.5,
        };
    }
    let nf = n as f32;
    let phat = (k as f32) / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let center = (phat + z2 / (2.0 * nf)) / denom;
    let half = (z * ((phat * (1.0 - phat)) / nf + z2 / (4.0 * nf * nf)).sqrt()) / denom;
    WilsonCi {
        phat,
        lo: (center - half).clamp(0.0, 1.0),
        hi: (center + half).clamp(0.0, 1.0),
        half,
    }
}

#[inline]
pub fn snapped_t(t: f32) -> f32 {
    (t.clamp(0.0, coords::T_MAX) * 100.0).round() / 100.0
}

pub struct AppState {
    pub phase: f32,
    pub t: f32,
    pub contrast: f32,
    pub use_decay: bool,
    pub t2_star: f32,
    pub noise_model: NoiseModel,
    pub spin_echo: bool,
    /// Fraction of wait time t where the 180-degree Hahn Echo refocusing pulse fires (default 0.50).
    pub echo_frac: f32,
    pub use_t1: bool,
    pub t1_time: f32,
    pub basis: Basis,
    pub hide_phase: bool,
    /// Plain everyday English ON by default!
    pub plain_english: bool,
    pub layout: ViewLayout,
    pub hud_minimized: bool,
    pub show_particles: bool,
    pub show_interference: bool,
    pub ray_tracing: bool,
    pub rt_ultra: bool,
    pub challenge: ChallengeState,

    pub playing_t: bool,
    pub selected_step: u8,
    pub step_anim_progress: f32,
    pub playing_sequence: bool,
    seq_pause_timer: f32,

    pub app_time: f32,
    pub north_shock_age: f32,
    pub south_shock_age: f32,
    /// Smoothly damped 0/1 fraction tower heights for Left Globe poles
    pub tower_zero_frac: f32,
    pub tower_one_frac: f32,

    pub shot_records: Vec<ShotRecord>,
    pub dual_result: Option<DualQuadratureResult>,
    pub pending_bursts: Vec<PendingCollapseBurst>,

    /// Optional active "Aha!" guided scenario: (scenario_id 1..=4, elapsed_sec)
    pub active_aha: Option<(u8, f32)>,
    pub status_toast: Option<(String, f32)>,
    rng: ChaCha8Rng,
}

impl Default for AppState {
    fn default() -> Self {
        Self::new_with_seed(0x5070_713D_2026_CAFE)
    }
}

impl AppState {
    pub fn new_with_seed(seed: u64) -> Self {
        Self {
            phase: 0.85,
            t: 2.10,
            contrast: 0.50,
            use_decay: false,
            t2_star: 4.0,
            noise_model: NoiseModel::Markovian,
            spin_echo: false,
            echo_frac: 0.50,
            use_t1: false,
            t1_time: 7.5,
            basis: Basis::Cos,
            hide_phase: false,
            plain_english: true,
            layout: ViewLayout::Full3D,
            hud_minimized: false,
            show_particles: true,
            show_interference: false,
            ray_tracing: true,
            rt_ultra: false,
            challenge: ChallengeState::default(),
            playing_t: false,
            selected_step: 4,
            step_anim_progress: 1.0,
            playing_sequence: false,
            seq_pause_timer: 0.0,
            app_time: 0.0,
            north_shock_age: 10.0,
            south_shock_age: 10.0,
            tower_zero_frac: 0.0,
            tower_one_frac: 0.0,
            shot_records: Vec::new(),
            dual_result: None,
            pending_bursts: Vec::new(),
            active_aha: None,
            status_toast: None,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    #[inline]
    pub fn txt<'a>(&self, physics: &'a str, plain: &'a str) -> &'a str {
        if self.plain_english {
            plain
        } else {
            physics
        }
    }

    #[inline]
    pub fn echo_tau(&self) -> f32 {
        (self.echo_frac.clamp(0.15, 0.85) * self.t).clamp(0.05, coords::T_MAX - 0.05)
    }

    #[inline]
    pub fn z_relax_at(&self, tau: f32) -> f32 {
        if !self.use_t1 {
            0.0
        } else {
            (1.0 - (-tau.max(0.0) / self.t1_time.max(0.2)).exp()).clamp(0.0, 1.0)
        }
    }

    #[inline]
    pub fn eff_contrast_at(&self, tau: f32) -> f32 {
        let tau = tau.max(0.0);
        let t1_factor = if self.use_t1 {
            (-tau / (2.0 * self.t1_time.max(0.2))).exp()
        } else {
            1.0
        };
        let dephase = if !self.use_decay {
            1.0
        } else {
            let t2 = self.t2_star.max(0.1);
            match self.noise_model {
                NoiseModel::Markovian => (-tau / t2).exp(),
                NoiseModel::QuasiStatic => {
                    if self.spin_echo {
                        let te = self.echo_tau();
                        if tau <= te {
                            (-(tau / t2).powi(2)).exp()
                        } else {
                            let dt_echo = tau - 2.0 * te;
                            (-(dt_echo / t2).powi(2)).exp() * (-tau / (3.8 * t2)).exp()
                        }
                    } else {
                        (-(tau / t2).powi(2)).exp()
                    }
                }
            }
        };
        self.contrast * dephase * t1_factor
    }

    #[inline]
    pub fn eff_contrast(&self) -> f32 {
        self.eff_contrast_at(self.t)
    }

    #[inline]
    pub fn visibility_at(&self, tau: f32) -> f32 {
        (2.0 * self.eff_contrast_at(tau)).clamp(0.0, 1.0)
    }

    #[inline]
    pub fn true_prob(&self, basis: Basis, tau: f32) -> f32 {
        let theta = tau * self.phase;
        let c = self.eff_contrast_at(tau);
        match basis {
            Basis::Cos => (0.5 + c * theta.cos()).clamp(0.0, 1.0),
            Basis::Sin => (0.5 + c * theta.sin()).clamp(0.0, 1.0),
            Basis::Z => (0.5 + 0.5 * self.z_relax_at(tau)).clamp(0.0, 1.0),
        }
    }

    /// Single source of truth for CPTP / Lindblad 3D Bloch trajectory across Steps 1..=4.
    pub fn compute_step_bloch(&self) -> StepBloch {
        let v0 = (2.0 * self.contrast).clamp(0.0, 1.0);
        let v_t = self.visibility_at(self.t);
        let z_t = self.z_relax_at(self.t);
        let theta = self.t * self.phase;
        let e = ease_in_out(self.step_anim_progress);

        match self.selected_step {
            1 => {
                // Physical R_y(+pi/2): rotates (0, 0, V0) -> (V0, 0, 0) in XZ plane, preserving norm V0
                let alpha = e * FRAC_PI_2;
                StepBloch {
                    bx: v0 * alpha.sin(),
                    by: 0.0,
                    bz: v0 * alpha.cos(),
                    r: v0,
                    v0,
                    v_t: v0,
                    theta: 0.0,
                    tau: 0.0,
                    alpha,
                    pre_x: 0.0,
                    pre_y: 0.0,
                    step: 1,
                }
            }
            2 => {
                // Physical Lindblad precession + dephasing + T1 relaxation over tau' in [0, e*t]
                let tau = e * self.t;
                let cur_theta = tau * self.phase;
                let cur_v = self.visibility_at(tau);
                let cur_z = self.z_relax_at(tau);
                StepBloch {
                    bx: cur_v * cur_theta.cos(),
                    by: cur_v * cur_theta.sin(),
                    bz: cur_z,
                    r: cur_v.hypot(cur_z),
                    v0,
                    v_t: cur_v,
                    theta: cur_theta,
                    tau,
                    alpha: 0.0,
                    pre_x: v0,
                    pre_y: 0.0,
                    step: 2,
                }
            }
            3 => {
                // Physical SO(3) readout pulse preserving norm of (x0, y0, z_t):
                // R_y(-alpha) for Cos: (x0 cos a - z_t sin a, y0, x0 sin a + z_t cos a)
                // R_x(+alpha) for Sin: (x0, y0 cos a - z_t sin a, y0 sin a + z_t cos a)
                let x0 = v_t * theta.cos();
                let y0 = v_t * theta.sin();
                let alpha = e * FRAC_PI_2;
                let r_norm = v_t.hypot(z_t);
                match self.basis {
                    Basis::Cos => StepBloch {
                        bx: x0 * alpha.cos() - z_t * alpha.sin(),
                        by: y0,
                        bz: x0 * alpha.sin() + z_t * alpha.cos(),
                        r: r_norm,
                        v0,
                        v_t,
                        theta,
                        tau: self.t,
                        alpha,
                        pre_x: x0,
                        pre_y: y0,
                        step: 3,
                    },
                    Basis::Sin => StepBloch {
                        bx: x0,
                        by: y0 * alpha.cos() - z_t * alpha.sin(),
                        bz: y0 * alpha.sin() + z_t * alpha.cos(),
                        r: r_norm,
                        v0,
                        v_t,
                        theta,
                        tau: self.t,
                        alpha,
                        pre_x: x0,
                        pre_y: y0,
                        step: 3,
                    },
                    Basis::Z => StepBloch {
                        bx: x0,
                        by: y0,
                        bz: z_t,
                        r: r_norm,
                        v0,
                        v_t,
                        theta,
                        tau: self.t,
                        alpha: 0.0,
                        pre_x: x0,
                        pre_y: y0,
                        step: 3,
                    },
                }
            }
            _ => StepBloch {
                bx: v_t * theta.cos(),
                by: v_t * theta.sin(),
                bz: z_t,
                r: v_t.hypot(z_t),
                v0,
                v_t,
                theta,
                tau: self.t,
                alpha: 0.0,
                pre_x: v_t * theta.cos(),
                pre_y: v_t * theta.sin(),
                step: 4,
            },
        }
    }

    pub fn set_phase(&mut self, new_phase: f32) {
        self.active_aha = None;
        let clamped = (new_phase.clamp(-2.0, 2.0) * 100.0).round() / 100.0;
        if (clamped - self.phase).abs() > 1e-5 {
            self.phase = clamped;
            self.shot_records.clear();
            self.dual_result = None;
            if self.selected_step == 1 {
                self.selected_step = 4;
                self.step_anim_progress = 1.0;
            }
        }
    }

    pub fn set_time(&mut self, new_t: f32) {
        self.active_aha = None;
        self.t = new_t.clamp(0.0, coords::T_MAX);
        if self.selected_step == 1 {
            self.selected_step = 4;
            self.step_anim_progress = 1.0;
        }
    }

    pub fn reset_time(&mut self) {
        self.active_aha = None;
        self.playing_t = false;
        self.playing_sequence = false;
        self.seq_pause_timer = 0.0;
        self.t = 0.0;
        self.selected_step = 4;
        self.step_anim_progress = 1.0;
    }

    pub fn toggle_play_t(&mut self) {
        self.active_aha = None;
        self.playing_sequence = false;
        self.seq_pause_timer = 0.0;
        self.playing_t = !self.playing_t;
        if self.playing_t {
            // Always unlock to live Step 4 so both the Bloch Globe arrow and 3D Time-Slice visibly animate!
            self.selected_step = 4;
            self.step_anim_progress = 1.0;
        }
    }

    pub fn set_contrast(&mut self, new_c: f32) {
        self.active_aha = None;
        let clamped = new_c.clamp(0.05, 0.50);
        if (clamped - self.contrast).abs() > 1e-5 {
            self.contrast = clamped;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_use_decay(&mut self, enabled: bool) {
        self.active_aha = None;
        if self.use_decay != enabled {
            self.use_decay = enabled;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_t2_star(&mut self, new_t2: f32) {
        self.active_aha = None;
        let clamped = new_t2.clamp(1.0, 10.0);
        if (clamped - self.t2_star).abs() > 1e-5 {
            self.t2_star = clamped;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_noise_model(&mut self, model: NoiseModel) {
        self.active_aha = None;
        if self.noise_model != model {
            self.noise_model = model;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_spin_echo(&mut self, enabled: bool) {
        self.active_aha = None;
        if self.spin_echo != enabled {
            self.spin_echo = enabled;
            if enabled && !self.use_decay {
                self.use_decay = true;
                self.noise_model = NoiseModel::QuasiStatic;
            }
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_echo_frac(&mut self, frac: f32) {
        self.active_aha = None;
        let clamped = frac.clamp(0.15, 0.85);
        if (clamped - self.echo_frac).abs() > 1e-4 {
            self.echo_frac = clamped;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_use_t1(&mut self, enabled: bool) {
        self.active_aha = None;
        if self.use_t1 != enabled {
            self.use_t1 = enabled;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_t1_time(&mut self, new_t1: f32) {
        self.active_aha = None;
        let clamped = new_t1.clamp(1.5, 20.0);
        if (clamped - self.t1_time).abs() > 1e-4 {
            self.t1_time = clamped;
            self.shot_records.clear();
            self.dual_result = None;
        }
    }

    pub fn set_basis(&mut self, basis: Basis) {
        self.active_aha = None;
        if self.basis != basis {
            self.basis = basis;
            if self.selected_step == 3 {
                self.select_step(3, true);
            }
        }
    }

    pub fn randomize_phase(&mut self) {
        self.active_aha = None;
        let u = (self.rng.next_u32() as f32) / (u32::MAX as f32);
        let rnd = ((u * 3.4 - 1.7) * 50.0).round() / 50.0;
        let non_trivial = if rnd.abs() < 0.25 { 0.68 } else { rnd };
        self.phase = non_trivial;
        self.shot_records.clear();
        self.dual_result = None;
    }

    pub fn clear_shots(&mut self) {
        self.active_aha = None;
        self.shot_records.clear();
        self.dual_result = None;
    }

    pub fn select_step(&mut self, step: u8, animate: bool) {
        self.active_aha = None;
        self.playing_t = false;
        self.selected_step = step.clamp(1, 4);
        if !animate {
            self.step_anim_progress = 1.0;
            return;
        }

        // Ensure Step 2 always has non-zero wait time to visibly sweep across
        if self.selected_step == 2 && self.t < 0.25 {
            self.t = 2.40;
            self.status_toast = Some((
                self.txt(
                    "Set t = 2.40 so Step 2 free precession is visible.",
                    "Set wait time to 2.40 so you can watch Step 2 spin!",
                )
                .to_string(),
                2.6,
            ));
        }

        // Explain clearly when Step 3 is triggered in Direct Z (No Final Pulse)
        if self.selected_step == 3 && self.basis == Basis::Z {
            self.status_toast = Some((
                self.txt(
                    "Step 3 skipped (Direct Z): no analyzer π/2 pulse — state stays on the equator (P(0)=0.50).",
                    "Step 3 skipped (No Final Pulse): arrow stays on the 50/50 ring! Pick Cosine or Sine to see the 90° tip.",
                )
                .to_string(),
                3.4,
            ));
        }

        // Step 4 visibly triggers projective 0/1 readout sparks + polar shockwave!
        if self.selected_step == 4 {
            self.step_anim_progress = 0.0;
            if self.challenge.active && !self.challenge.revealed {
                // Visual shockwave pulse without consuming the player's 200-shot Challenge budget
                self.north_shock_age = 0.0;
                self.south_shock_age = 0.0;
            } else {
                self.sample_shots_internal(12);
            }
            return;
        }

        self.step_anim_progress = 0.0;
    }

    pub fn toggle_step_sequence(&mut self) {
        self.active_aha = None;
        if self.playing_sequence {
            self.playing_sequence = false;
            self.seq_pause_timer = 0.0;
        } else {
            self.playing_t = false;
            if self.t < 0.25 {
                self.t = 2.40;
            }
            self.playing_sequence = true;
            self.seq_pause_timer = 0.0;
            self.select_step(1, true);
        }
    }

    pub fn current_shot_record(&self) -> Option<&ShotRecord> {
        let ts = snapped_t(self.t);
        self.shot_records
            .iter()
            .find(|r| r.basis == self.basis && (r.t_snap - ts).abs() < 0.005)
    }

    fn current_shot_record_mut(&mut self) -> &mut ShotRecord {
        let ts = snapped_t(self.t);
        let basis = self.basis;
        if let Some(idx) = self
            .shot_records
            .iter()
            .position(|r| r.basis == basis && (r.t_snap - ts).abs() < 0.005)
        {
            return &mut self.shot_records[idx];
        }
        self.shot_records.push(ShotRecord {
            basis,
            t_snap: ts,
            n: 0,
            n0: 0,
            recent: Vec::with_capacity(150),
        });
        self.shot_records.last_mut().unwrap()
    }

    fn rand_f32(&mut self) -> f32 {
        (self.rng.next_u32() as f32) / ((u32::MAX as f32) + 1.0)
    }

    pub fn start_challenge(&mut self) {
        self.active_aha = None;
        self.playing_t = false;
        self.playing_sequence = false;
        self.randomize_phase();
        self.contrast = 0.46;
        self.use_decay = true;
        self.noise_model = NoiseModel::Markovian;
        self.t2_star = 4.2;
        self.spin_echo = false;
        self.use_t1 = false;
        self.basis = Basis::Cos;
        self.t = 1.00;
        self.selected_step = 4;
        self.step_anim_progress = 1.0;
        self.hide_phase = true;
        self.challenge = ChallengeState {
            active: true,
            budget_total: 200,
            shots_used: 0,
            guess_phase: 0.0,
            revealed: false,
            last_score: None,
        };
    }

    pub fn exit_challenge(&mut self) {
        self.challenge.active = false;
        self.hide_phase = false;
    }

    pub fn reveal_challenge(&mut self) {
        if !self.challenge.active {
            return;
        }
        self.hide_phase = false;
        self.challenge.revealed = true;

        // Compute exact Fisher Information I(omega) = sum_k N_k * (dP_k/domega)^2 / (P_k (1 - P_k))
        let mut fisher = 0.0f32;
        for rec in &self.shot_records {
            if rec.n == 0 || rec.basis == Basis::Z {
                continue;
            }
            let tau = rec.t_snap;
            let c = self.eff_contrast_at(tau);
            let th = tau * self.phase;
            let p = self.true_prob(rec.basis, tau).clamp(0.01, 0.99);
            let dp_dw = match rec.basis {
                Basis::Cos => -tau * c * th.sin(),
                Basis::Sin => tau * c * th.cos(),
                Basis::Z => 0.0,
            };
            fisher += (rec.n as f32) * (dp_dw * dp_dw) / (p * (1.0 - p));
        }
        if let Some(d) = self.dual_result {
            let tau = d.t_at_run;
            let c = self.eff_contrast_at(tau);
            let th = tau * self.phase;
            for b in [Basis::Cos, Basis::Sin] {
                let p = self.true_prob(b, tau).clamp(0.01, 0.99);
                let dp_dw = match b {
                    Basis::Cos => -tau * c * th.sin(),
                    Basis::Sin => tau * c * th.cos(),
                    Basis::Z => 0.0,
                };
                fisher += (d.n_each as f32) * (dp_dw * dp_dw) / (p * (1.0 - p));
            }
        }
        let crlb_sigma = if fisher > 1e-4 {
            (1.0 / fisher.sqrt()).min(2.0)
        } else {
            1.5
        };
        let abs_err = (self.challenge.guess_phase - self.phase).abs();
        let rank = if abs_err <= (0.045_f32).max(1.2 * crlb_sigma) {
            "S"
        } else if abs_err <= (0.11_f32).max(2.4 * crlb_sigma) {
            "A"
        } else if abs_err <= 0.28 {
            "B"
        } else {
            "C"
        };
        self.challenge.last_score = Some(ChallengeScore {
            true_phase: self.phase,
            guess_phase: self.challenge.guess_phase,
            abs_error: abs_err,
            crlb_sigma,
            shots_used: self.challenge.shots_used,
            rank,
        });
    }

    pub fn sample_shots(&mut self, count: u32) {
        self.active_aha = None;
        self.sample_shots_internal(count);
    }

    fn sample_shots_internal(&mut self, count: u32) {
        if count == 0 {
            return;
        }
        let count = if self.challenge.active && !self.challenge.revealed {
            let rem = self.challenge.remaining();
            if rem == 0 {
                self.status_toast = Some((
                    "Shot budget (200) spent! Dial in your speed guess and click Reveal & Score!".to_string(),
                    3.0,
                ));
                return;
            }
            let take = count.min(rem);
            self.challenge.shots_used += take;
            take
        } else {
            count
        };
        let ts = snapped_t(self.t);
        let p = self.true_prob(self.basis, ts);
        let sb = self.compute_step_bloch();
        let origin_world = if self.hide_phase && sb.step != 1 {
            coords::GLOBE_CENTER
        } else {
            coords::bloch_to_globe_world(sb.vec())
        };

        let mut c0 = 0u32;
        let mut c1 = 0u32;
        let mut bits_buf = Vec::with_capacity(count.min(150) as usize);
        for _ in 0..count {
            let bit = if self.rand_f32() < p { 0u8 } else { 1u8 };
            if bit == 0 {
                c0 += 1;
            } else {
                c1 += 1;
            }
            if bits_buf.len() < 150 {
                bits_buf.push(bit);
            }
        }

        {
            let rec = self.current_shot_record_mut();
            rec.n += count;
            rec.n0 += c0;
            for b in bits_buf {
                if rec.recent.len() >= 150 {
                    rec.recent.remove(0);
                }
                rec.recent.push(b);
            }
        }

        if c0 > 0 {
            self.north_shock_age = 0.0;
        }
        if c1 > 0 {
            self.south_shock_age = 0.0;
        }

        self.pending_bursts.push(PendingCollapseBurst {
            count_0: c0,
            count_1: c1,
            origin_world,
        });
    }

    pub fn run_dual_quadrature(&mut self, n_each: u32) {
        self.active_aha = None;
        self.run_dual_quadrature_internal(n_each);
    }

    fn run_dual_quadrature_internal(&mut self, n_each: u32) {
        let n_each = if self.challenge.active && !self.challenge.revealed {
            let rem = self.challenge.remaining();
            if rem < 2 {
                self.status_toast = Some((
                    "Shot budget spent! Click Reveal & Score to see how close you got!".to_string(),
                    3.0,
                ));
                return;
            }
            // In Challenge mode use up to 25 per axis (50 total) so player can probe multiple wait times!
            let take_each = n_each.min(25).min(rem / 2).max(1);
            self.challenge.shots_used += take_each * 2;
            take_each
        } else {
            n_each.max(10)
        };
        let ts = snapped_t(self.t);
        let p_x = self.true_prob(Basis::Cos, ts);
        let p_y = self.true_prob(Basis::Sin, ts);

        let mut n0_x = 0u32;
        let mut n0_y = 0u32;
        for _ in 0..n_each {
            if self.rand_f32() < p_x {
                n0_x += 1;
            }
            if self.rand_f32() < p_y {
                n0_y += 1;
            }
        }

        let nf = n_each as f32;
        let p_hat_x = (n0_x as f32) / nf;
        let p_hat_y = (n0_y as f32) / nf;
        let i_val = 2.0 * (p_hat_x - 0.5);
        let q_val = 2.0 * (p_hat_y - 0.5);
        let r_hat = i_val.hypot(q_val);
        let theta_hat = q_val.atan2(i_val);

        // Jeffreys-regularized delta-method angular standard error sigma_theta
        let px_reg = (n0_x as f32 + 0.5) / (nf + 1.0);
        let py_reg = (n0_y as f32 + 0.5) / (nf + 1.0);
        let var_i = (4.0 * px_reg * (1.0 - px_reg)) / nf;
        let var_q = (4.0 * py_reg * (1.0 - py_reg)) / nf;
        let r2 = i_val * i_val + q_val * q_val;
        let sigma_theta = if r2 > 1e-4 {
            ((q_val * q_val * var_i + i_val * i_val * var_q).sqrt() / r2).min(PI)
        } else {
            PI / 3.0_f32.sqrt()
        };

        self.dual_result = Some(DualQuadratureResult {
            p_hat_x,
            p_hat_y,
            i_val,
            q_val,
            r_hat,
            theta_hat,
            sigma_theta,
            n_each,
            t_at_run: ts,
            true_theta_at_run: ts * self.phase,
            v_at_run: self.visibility_at(ts),
        });

        let sb = self.compute_step_bloch();
        let origin = if self.hide_phase {
            coords::GLOBE_CENTER
        } else {
            coords::bloch_to_globe_world(sb.vec())
        };
        self.north_shock_age = 0.0;
        self.south_shock_age = 0.0;
        self.pending_bursts.push(PendingCollapseBurst {
            count_0: (n0_x + n0_y) / 2,
            count_1: n_each - (n0_x + n0_y) / 2,
            origin_world: origin,
        });
    }

    pub fn trigger_aha_scenario(&mut self, id: u8) {
        self.challenge.active = false;
        self.hide_phase = false;
        self.playing_sequence = false;
        self.playing_t = false;
        self.seq_pause_timer = 0.0;
        self.selected_step = 4;
        self.step_anim_progress = 1.0;
        self.shot_records.clear();
        self.dual_result = None;
        self.status_toast = None;

        match id {
            1 => {
                // Spin -> 3D Corkscrew & Waves
                self.phase = 0.90;
                self.contrast = 0.50;
                self.use_decay = false;
                self.spin_echo = false;
                self.use_t1 = false;
                self.basis = Basis::Cos;
                self.t = 0.05;
                self.active_aha = Some((1, 0.0));
            }
            2 => {
                // Why 1 Direction Isn't Enough (+Speed vs -Speed)
                self.phase = 0.95;
                self.contrast = 0.50;
                self.use_decay = false;
                self.spin_echo = false;
                self.use_t1 = false;
                self.basis = Basis::Cos;
                self.t = 2.20;
                self.run_dual_quadrature_internal(200);
                self.active_aha = Some((2, 0.0));
            }
            3 => {
                // Skip Final Pulse -> Always 50/50 while corkscrew spins wildly!
                self.phase = 1.15;
                self.contrast = 0.50;
                self.use_decay = false;
                self.spin_echo = false;
                self.use_t1 = false;
                self.basis = Basis::Z;
                self.t = 0.40;
                self.sample_shots_internal(30);
                self.active_aha = Some((3, 0.0));
            }
            4 => {
                // Watch T2* Fading & Ensemble Particle Spread
                self.phase = 1.25;
                self.contrast = 0.50;
                self.use_decay = true;
                self.noise_model = NoiseModel::Markovian;
                self.spin_echo = false;
                self.use_t1 = false;
                self.t2_star = 3.0;
                self.basis = Basis::Cos;
                self.t = 0.15;
                self.active_aha = Some((4, 0.0));
            }
            5 => {
                // Hahn Spin Echo: sweep t smoothly so the 180° plane glides and 24,576 particles refocus at t = 2*tau_e!
                self.phase = 1.05;
                self.contrast = 0.50;
                self.use_decay = true;
                self.noise_model = NoiseModel::QuasiStatic;
                self.t2_star = 1.8;
                self.spin_echo = true;
                self.echo_frac = 0.50;
                self.use_t1 = false;
                self.basis = Basis::Cos;
                self.t = 1.60;
                self.active_aha = Some((5, 0.0));
            }
            _ => {}
        }
    }

    pub fn aha_banner_text(&self) -> Option<&'static str> {
        let (id, _) = self.active_aha?;
        Some(match (id, self.plain_english) {
            (1, true) => "Aha #1: As wait time t grows, the spinning 50/50 arrow stretches into a 3D corkscrew whose floor & wall shadows form the Cosine and Sine waves!",
            (1, false) => "Aha #1: Equatorial precession r(t) = V(cos ωt, sin ωt) extrudes along t into a 3D helix projecting ⟨X⟩ = cos(ωt) onto the floor and ⟨Y⟩ = sin(ωt) onto the wall.",
            (2, true) => "Aha #2: Watch +speed vs −speed flip! The Cosine floor shadow stays 100% identical, while the 3D corkscrew reverses twist and the Sine wall flips upside-down!",
            (2, false) => "Aha #2: Since cos(−ωt) = cos(+ωt), X-quadrature alone is sign-blind; Y-quadrature sin(−ωt) = −sin(+ωt) breaks the ±ω degeneracy via atan2(Q, I).",
            (3, true) => "Aha #3: Without a final 90° pulse to tip the horizontal ring onto 0/1, every check lands 50% 0s and 50% 1s—even while the 3D corkscrew spins wildly!",
            (3, false) => "Aha #3: Direct Z measurement samples ρ₀₀ = |1/√2|² = 0.500; off-diagonal phase e^(iωt) cancels completely without an interfering π/2 analyzer pulse.",
            (4, true) => "Aha #4: Tiny random speed jitters spread the 24,000 quantum particles around the ring over time—shrinking their average arrow into 50/50 noise past 2.5 × T₂*!",
            (4, false) => "Aha #4: Stochastic Wiener phase diffusion δφ ~ N(0, 2t/T₂*) disperses ensemble trajectories around S¹, damping ⟨e^(iφ)⟩ = e^(−t/T₂*) into the maximally mixed axis.",
            (5, true) => "Aha #5 (Spin Echo!): A 180° flip halfway through reverses slow speed drift — watch all 24,000 scattered particles race back together into a blazing echo right at t!",
            (5, false) => "Aha #5 (Hahn Echo): R_x(π) at τ_e = t/2 inverts quasi-static detuning δφ = δω(τ − 2τ_e), refocusing Gaussian 1/f dephasing at τ = 2τ_e (T₂ ≫ T₂*).",
            _ => "",
        })
    }

    pub fn update(&mut self, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        self.app_time += dt;
        self.north_shock_age = (self.north_shock_age + dt * 1.45).min(10.0);
        self.south_shock_age = (self.south_shock_age + dt * 1.45).min(10.0);

        if let Some((_, ref mut ttl)) = self.status_toast {
            *ttl -= dt;
            if *ttl <= 0.0 {
                self.status_toast = None;
            }
        }

        // Smoothly damp 0/1 fraction tower heights
        let (target_z0, target_z1) = if let Some(rec) = self.current_shot_record() {
            if rec.n > 0 {
                let f0 = (rec.n0 as f32) / (rec.n as f32);
                (f0, 1.0 - f0)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };
        let damp = 1.0 - (-dt * 12.0).exp();
        self.tower_zero_frac += (target_z0 - self.tower_zero_frac) * damp;
        self.tower_one_frac += (target_z1 - self.tower_one_frac) * damp;

        // Continuous t playback
        if self.playing_t {
            self.t = (self.t + dt * 1.25) % coords::T_MAX;
        }

        // Step animation & 1->4 sequence walkthrough
        if self.step_anim_progress < 1.0 {
            let dur = match self.selected_step {
                2 => 1.05,
                4 => 0.65,
                _ => 0.80,
            };
            self.step_anim_progress = (self.step_anim_progress + dt / dur).min(1.0);
        } else if self.playing_sequence {
            self.seq_pause_timer += dt;
            if self.seq_pause_timer >= 0.55 {
                self.seq_pause_timer = 0.0;
                if self.selected_step < 4 {
                    let next = self.selected_step + 1;
                    self.select_step(next, true);
                } else {
                    self.playing_sequence = false;
                }
            }
        }

        // Guided "Aha!" scenario choreographies
        if let Some((id, prev_elapsed)) = self.active_aha {
            let elapsed = prev_elapsed + dt;
            self.active_aha = Some((id, elapsed));
            match id {
                1 => {
                    if elapsed < 4.6 {
                        self.t = (0.05 + elapsed * 1.35).min(6.2);
                    }
                }
                2 => {
                    // First flip at 1.1s, then every 1.6s so user immediately sees Cosine stay identical while Sine flips!
                    if elapsed >= 1.1 && elapsed < 7.6 {
                        let step_idx = ((elapsed - 1.1) / 1.6) as i32;
                        let sign = if step_idx % 2 == 0 { -1.0 } else { 1.0 };
                        let target_p = 0.95 * sign;
                        if (self.phase - target_p).abs() > 0.1 {
                            self.phase = target_p;
                            self.run_dual_quadrature_internal(200);
                        }
                    }
                }
                3 => {
                    // Sweep t while pulsing 50/50 shots so user sees corkscrew spin while readout stays flat at 0.50!
                    if elapsed < 5.2 {
                        self.t = (0.40 + elapsed * 1.24).min(6.8);
                        let prev_tick = (prev_elapsed / 1.3).floor() as i32;
                        let curr_tick = (elapsed / 1.3).floor() as i32;
                        if curr_tick > prev_tick {
                            self.sample_shots_internal(24);
                        }
                    }
                }
                4 => {
                    if elapsed < 5.6 {
                        self.t = (0.15 + elapsed * 1.65).min(9.4);
                    }
                }
                5 => {
                    // Smoothly sweep t from 1.6 -> 6.4 so the golden 180° Spin Echo plane slides and particles refocus at t!
                    if elapsed < 5.2 {
                        self.t = (1.60 + elapsed * 0.92).min(6.4);
                    }
                }
                _ => {}
            }
            if elapsed > 10.5 {
                self.active_aha = None;
            }
        }
    }

    /// Returns a 2-line Plain-English or Physics diagnostic reading for the current wait time t.
    pub fn coach_diagnosis(&self) -> (String, String, [u8; 3]) {
        let p0 = self.true_prob(self.basis, self.t);
        let p0_pct = p0 * 100.0;
        let p1_pct = (1.0 - p0) * 100.0;
        let rem_frac = (self.eff_contrast() / self.contrast.max(1e-4)).clamp(0.0, 1.0);

        let line1 = if self.hide_phase {
            if self.plain_english {
                "Wave height = Chance of getting 0 (1.00 = almost all 0s · 0.00 = almost all 1s · 0.50 = 50/50 random)".to_string()
            } else {
                "Wall axis = P(0): 1.00 → |0⟩, 0.00 → |1⟩ (strong inverted signal!), 0.50 → maximally mixed noise".to_string()
            }
        } else if self.plain_english {
            format!(
                "At wait time t = {:.2}:  Chance of 0 = {:.1}%   ·   Chance of 1 = {:.1}%",
                self.t, p0_pct, p1_pct
            )
        } else {
            format!(
                "t = {:.2}:  P(0) = {:.1}%  ·  P(1) = {:.1}%   (θ = {:.2} rad = {:.0}°)",
                self.t,
                p0_pct,
                p1_pct,
                self.t * self.phase,
                (self.t * self.phase).to_degrees()
            )
        };

        if self.basis == Basis::Z {
            let msg = if self.plain_english {
                "✗ No signal here: Without a final 90° pulse, every run is a flat 50/50 coin toss. Switch to Cosine or Sine!".to_string()
            } else {
                "✗ Unreadable basis: Direct Z skips the 2nd π/2 pulse, yielding P(0) = 0.500 ∀t (∂P/∂ω = 0).".to_string()
            };
            return (line1, msg, [251, 113, 133]);
        }

        if self.t < 0.08 {
            let msg = if self.plain_english {
                "⚠ Too early (t ≈ 0): Almost zero wait time has passed, so the angle hasn't turned yet—slide wait time t right!".to_string()
            } else {
                "⚠ Zero lever arm (t ≈ 0): θ = ωt ≈ 0 gives ∂P/∂ω = t·(∂P/∂θ) ≈ 0 (zero Fisher info on ω).".to_string()
            };
            return (line1, msg, [251, 191, 36]);
        }

        if self.use_decay && rem_frac < 0.085 {
            let t_cut = 2.5 * self.t2_star;
            let t_lo = 0.5 * self.t2_star;
            let msg = if self.plain_english {
                format!(
                    "✗ Faded out past t ≈ {:.1} ({:.0}% wave left): Flattened into ~50/50 noise. Easiest to read at t ≈ {:.1}–{:.1}!",
                    t_cut,
                    rem_frac * 100.0,
                    t_lo,
                    self.t2_star
                )
            } else {
                format!(
                    "✗ Dephased past 2.5·T₂* ≈ {:.1} ({:.0}% coherence left): Sensitivity t·e^(−t/T₂*) peaks at t ≈ {:.1}–{:.1}.",
                    t_cut,
                    rem_frac * 100.0,
                    t_lo,
                    self.t2_star
                )
            };
            return (line1, msg, [251, 113, 133]);
        }

        if self.use_decay && rem_frac < 0.22 {
            let msg = if self.plain_english {
                format!(
                    "⚠ Fading ({:.0}% wave left): Still readable with extra runs, though clearest earlier around t ≈ {:.1}–{:.1}.",
                    rem_frac * 100.0,
                    0.5 * self.t2_star,
                    self.t2_star
                )
            } else {
                format!(
                    "⚠ Tail decay ({:.0}% coherence): Optimal single-shot frequency sensitivity lies earlier at t ≈ T₂* = {:.1}.",
                    rem_frac * 100.0,
                    self.t2_star
                )
            };
            return (line1, msg, [251, 191, 36]);
        }

        if !self.hide_phase {
            let theta = self.t * self.phase;
            let deriv = match self.basis {
                Basis::Cos => theta.sin().abs(),
                Basis::Sin => theta.cos().abs(),
                Basis::Z => 0.0,
            };
            if deriv < 0.22 {
                let other = match self.basis {
                    Basis::Cos => self.txt("Sine (Y)", "Sine"),
                    _ => self.txt("Cosine (X)", "Cosine"),
                };
                let peak_or_valley = if p0 >= 0.5 { "peak" } else { "valley" };
                let msg = if self.plain_english {
                    format!(
                        "⚠ Flat {} blind spot: Strong odds for {}, but the curve is flat right here—switch to {} for steepest slope!",
                        peak_or_valley,
                        if p0 >= 0.5 { "0" } else { "1" },
                        other
                    )
                } else {
                    format!(
                        "⚠ Extremum blind spot (|∂P/∂θ| ≈ 0): Switch quadrature to {} for maximum local slope!",
                        other
                    )
                };
                return (line1, msg, [251, 191, 36]);
            }
        }

        let msg = if self.plain_english {
            if self.use_decay {
                format!(
                    "✓ Sweet-spot window ({:.0}% wave strength left): Clear signal and steep slope make the speed easy to read!",
                    rem_frac * 100.0
                )
            } else {
                "✓ Great spot to measure: Strong signal away from 0.50 and steep wave sensitivity to rotation speed!".to_string()
            }
        } else {
            let theta = self.t * self.phase;
            let c = self.eff_contrast();
            let d_p_d_omega = match self.basis {
                Basis::Cos => -self.t * c * theta.sin(),
                Basis::Sin => self.t * c * theta.cos(),
                Basis::Z => 0.0,
            };
            format!(
                "✓ High sensitivity: |∂P/∂ω| = {:.3} (visibility V = {:.0}%)",
                d_p_d_omega.abs(),
                200.0 * c
            )
        };
        (line1, msg, [52, 211, 153])
    }
}

#[allow(dead_code)]
pub const FULL_TURN_RAD: f32 = TAU;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_right_handed_coordinate_frames() {
        let cross_globe = coords::GLOBE_EX.cross(coords::GLOBE_EY);
        assert!(
            (cross_globe - coords::GLOBE_EZ).length() < 1e-6,
            "Globe Bloch basis must be right-handed"
        );

        // At tau = 0, theta = 0 -> (bx, by) = (1, 0) -> P_cos = 1.0, P_sin = 0.5
        let p_hel_0 = coords::tunnel_bloch_to_world(0.0, 1.0, 0.0);
        let p_cos_0 = coords::prob_to_cosine_floor(0.0, 1.0, 0.0);
        let p_sin_0 = coords::prob_to_sine_wall(0.0, 0.5, 0.0);
        assert!((p_hel_0.z - p_cos_0.z).abs() < 1e-6);
        assert!((p_hel_0.y - p_sin_0.y).abs() < 1e-6);

        // At theta = +pi/2 -> (bx, by) = (0, 1) -> P_cos = 0.5, P_sin = 1.0
        let p_hel_90 = coords::tunnel_bloch_to_world(2.0, 0.0, 1.0);
        let p_cos_90 = coords::prob_to_cosine_floor(2.0, 0.5, 0.0);
        let p_sin_90 = coords::prob_to_sine_wall(2.0, 1.0, 0.0);
        assert!((p_hel_90.z - p_cos_90.z).abs() < 1e-6);
        assert!((p_hel_90.y - p_sin_90.y).abs() < 1e-6);
    }

    #[test]
    fn verify_lindblad_norm_and_continuity() {
        let mut s = AppState::default();
        s.use_decay = true;
        s.t2_star = 3.5;
        s.contrast = 0.42;

        // Step 1 preserves initial polarization V0 = 0.84 for all progress in [0, 1]
        s.selected_step = 1;
        for i in 0..=20 {
            s.step_anim_progress = (i as f32) / 20.0;
            let sb = s.compute_step_bloch();
            assert!((sb.vec().length() - 0.84).abs() < 1e-5);
        }
        let end_s1 = s.compute_step_bloch().vec();

        // Step 2 starts at end of Step 1 (C^0 continuity)
        s.selected_step = 2;
        s.step_anim_progress = 0.0;
        let start_s2 = s.compute_step_bloch().vec();
        assert!((end_s1 - start_s2).length() < 1e-5);

        s.step_anim_progress = 1.0;
        let end_s2 = s.compute_step_bloch().vec();

        // Step 3 starts at end of Step 2 and preserves decayed norm V(t)
        s.selected_step = 3;
        s.step_anim_progress = 0.0;
        let start_s3 = s.compute_step_bloch().vec();
        assert!((end_s2 - start_s3).length() < 1e-5);
        let vt = s.visibility_at(s.t);
        for i in 0..=20 {
            s.step_anim_progress = (i as f32) / 20.0;
        let sb = s.compute_step_bloch();
            assert!((sb.vec().length() - vt).abs() < 1e-5);
        }
    }

    #[test]
    fn verify_spin_echo_and_t1_cptp_positivity() {
        let mut s = AppState::default();
        s.contrast = 0.50;
        s.use_decay = true;
        s.noise_model = NoiseModel::QuasiStatic;
        s.t2_star = 1.8;
        s.t = 5.6;
        s.spin_echo = true;
        s.echo_frac = 0.5;
        let v_mid = s.visibility_at(s.echo_tau());
        let v_echo = s.visibility_at(s.t);
        assert!(
            v_echo > v_mid * 3.0,
            "Hahn echo must refocus quasi-static drift: mid={v_mid}, echo={v_echo}"
        );

        // Markovian white noise is NOT refocused by echo
        s.noise_model = NoiseModel::Markovian;
        let v_mark_mid = s.visibility_at(s.echo_tau());
        let v_mark_end = s.visibility_at(s.t);
        assert!(v_mark_end < v_mark_mid, "Markovian white noise must remain monotonic");

        // T1 relaxation preserves Bloch ball positivity |r|^2 <= 1 everywhere and climbs Z -> 1
        s.use_t1 = true;
        s.t1_time = 2.5;
        s.selected_step = 4;
        for i in 0..=40 {
            s.t = (i as f32) * 0.25;
            let b = s.compute_step_bloch().vec();
            assert!(
                b.length_squared() <= 1.0 + 1e-5,
                "CPTP Bloch norm violated at t={}: |r|^2={}",
                s.t,
                b.length_squared()
            );
        }
        assert!(s.true_prob(Basis::Z, 10.0) > 0.98);
    }

    #[test]
    fn verify_sensor_challenge_budget_and_crlb() {
        let mut s = AppState::default();
        s.start_challenge();
        assert!(s.challenge.active && s.hide_phase);
        assert_eq!(s.challenge.remaining(), 200);
        s.set_time(1.0);
        s.run_dual_quadrature(200); // capped to 25 each = 50 total
        assert_eq!(s.challenge.shots_used, 50);
        s.set_time(3.6);
        s.sample_shots(1000); // capped to remaining 150
        assert_eq!(s.challenge.shots_used, 200);
        assert_eq!(s.challenge.remaining(), 0);
        s.challenge.guess_phase = s.phase + 0.02;
        s.reveal_challenge();
        assert!(!s.hide_phase && s.challenge.revealed);
        let sc = s.challenge.last_score.expect("score must be computed");
        assert_eq!(sc.rank, "S");
        assert!(sc.crlb_sigma.is_finite() && sc.crlb_sigma > 0.0 && sc.crlb_sigma < 1.0);
    }

    #[test]
    fn verify_all_animation_buttons_and_no_state_fights() {
        let mut s = AppState::default();

        // 1. Play after Step 1 must unlock to live Step 4 and advance both t and slice_tau
        s.select_step(1, true);
        assert_eq!(s.selected_step, 1);
        s.toggle_play_t();
        assert!(s.playing_t);
        assert_eq!(s.selected_step, 4);
        let t0 = s.t;
        let v0 = s.compute_step_bloch().vec();
        for _ in 0..45 {
            s.update(1.0 / 60.0);
        }
        assert!(s.t > t0 + 0.5, "Play must advance wait time t");
        assert!(
            (s.compute_step_bloch().vec() - v0).length() > 0.1,
            "Play must visibly move Bloch arrow even when started from Step 1"
        );

        // 2. t = 0 during Play or active Aha must stop playback/Aha and stay at 0.0
        s.trigger_aha_scenario(1);
        assert!(s.active_aha.is_some());
        s.reset_time();
        assert!(s.active_aha.is_none());
        assert!(!s.playing_t);
        assert_eq!(s.t, 0.0);
        for _ in 0..30 {
            s.update(1.0 / 60.0);
        }
        assert_eq!(s.t, 0.0, "t = 0 must not be overwritten after reset");

        // 3. Step 1 animates +Z -> +X
        s.select_step(1, true);
        let s1_start = s.compute_step_bloch().vec();
        for _ in 0..60 {
            s.update(1.0 / 60.0);
        }
        let s1_end = s.compute_step_bloch().vec();
        assert!((s1_end - s1_start).length() > 1.0, "Step 1 must sweep 90 deg");

        // 4. Step 2 starting from t = 0 auto-bumps t so it visibly sweeps
        s.reset_time();
        s.select_step(2, true);
        assert!(s.t >= 2.0, "Step 2 from t=0 must bump t so precession is visible");
        let s2_tau0 = s.compute_step_bloch().tau;
        for _ in 0..75 {
            s.update(1.0 / 60.0);
        }
        let s2_tau1 = s.compute_step_bloch().tau;
        assert!(s2_tau1 > s2_tau0 + 1.5, "Step 2 must sweep tau");

        // 5. Step 3 animates in Cos, Sin, and gives animated feedback + toast in Z
        s.set_time(1.5);
        s.set_phase(0.8);
        for basis in [Basis::Cos, Basis::Sin] {
            s.set_basis(basis);
            s.select_step(3, true);
            let b0 = s.compute_step_bloch().vec();
            for _ in 0..60 {
                s.update(1.0 / 60.0);
            }
            let b1 = s.compute_step_bloch().vec();
            assert!((b1 - b0).length() > 0.05, "Step 3 must tip arrow in {basis:?}");
        }
        s.set_basis(Basis::Z);
        s.select_step(3, true);
        assert_eq!(s.step_anim_progress, 0.0);
        assert!(s.status_toast.is_some(), "Step 3 in Z must show explanatory toast");
        for _ in 0..60 {
            s.update(1.0 / 60.0);
        }
        assert!((s.step_anim_progress - 1.0).abs() < 1e-4);

        // 6. Step 4 visibly animates + fires burst (and preserves budget in Challenge mode)
        s.pending_bursts.clear();
        s.set_basis(Basis::Cos);
        s.select_step(4, true);
        assert_eq!(s.step_anim_progress, 0.0);
        assert!(!s.pending_bursts.is_empty(), "Step 4 must fire collapse sparks");
        for _ in 0..50 {
            s.update(1.0 / 60.0);
        }
        assert!((s.step_anim_progress - 1.0).abs() < 1e-4);

        s.start_challenge();
        let rem_before = s.challenge.remaining();
        s.select_step(4, true);
        assert_eq!(s.challenge.remaining(), rem_before, "Step 4 must not spend Challenge budget");
        s.exit_challenge();

        // 7. Watch Steps 1->4 sequence visits all 4 steps and finishes cleanly
        s.reset_time();
        s.toggle_step_sequence();
        assert!(s.playing_sequence);
        let mut seen = [false; 5];
        for _ in 0..420 {
            seen[s.selected_step as usize] = true;
            s.update(1.0 / 60.0);
        }
        assert!(seen[1] && seen[2] && seen[3] && seen[4], "Sequence must visit steps 1..=4: {seen:?}");
        assert!(!s.playing_sequence, "Sequence must stop cleanly after Step 4");

        // 8. All 5 Try Aha! scenarios must produce measurable live animation
        for id in 1..=5u8 {
            s.trigger_aha_scenario(id);
            let t_init = s.t;
            let ph_init = s.phase;
            let echo_init = s.echo_tau();
            let shots_init: u32 = s.shot_records.iter().map(|r| r.n).sum();
            let mut saw_phase_flip = false;
            for _ in 0..180 {
                s.update(1.0 / 60.0);
                if (s.phase - ph_init).abs() > 0.5 {
                    saw_phase_flip = true;
                }
            }
            match id {
                1 | 4 => assert!(s.t > t_init + 2.0, "Aha #{id} must sweep t"),
                2 => assert!(saw_phase_flip, "Aha #2 must flip ±phase within 3s"),
                3 => {
                    let shots_after: u32 = s.shot_records.iter().map(|r| r.n).sum();
                    assert!(s.t > t_init + 2.0, "Aha #3 must sweep t");
                    assert!(shots_after > shots_init, "Aha #3 must pulse 50/50 shot bursts");
                }
                5 => {
                    assert!(s.spin_echo, "Aha #5 must enable spin echo");
                    assert!(s.t > t_init + 1.5, "Aha #5 must sweep t");
                    assert!(s.echo_tau() > echo_init + 0.5, "Aha #5 must glide echo plane");
                }
                _ => unreachable!(),
            }
            // Any manual action immediately cancels active_aha
            s.set_time(1.23);
            assert!(s.active_aha.is_none(), "Manual action must cancel Aha #{id}");
        }
    }
}
