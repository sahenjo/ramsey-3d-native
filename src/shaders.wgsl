// Ramsey 3D Quantum Playground — native wgpu (Vulkan / DX12) shaders.
// Bind-group contracts mirror src/renderer.rs. World frame: X right, Y up, Z toward viewer.

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const ENSEMBLE_COUNT: u32 = 24576u;
const COLLAPSE_COUNT: u32 = 8192u;
const TOTAL_COUNT: u32 = 32768u;

struct SceneUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos_ortho: vec4<f32>,
    cam_forward_time: vec4<f32>,
    cam_right_aspect: vec4<f32>,
    cam_up_dt: vec4<f32>,
    phys_params: vec4<f32>,   // phase, t, contrast, t2_star
    flags_alpha: vec4<f32>,   // use_decay, basis, hide_phase, globe_alpha
    globe_geom: vec4<f32>,    // center.xyz, radius
    tunnel_geom: vec4<f32>,   // u_start, u_scale, helix_radius, wall_offset
    bloch_state: vec4<f32>,   // bx, by, bz, slice_tau
    fx_params: vec4<f32>,     // north_age, south_age, hover_kind, bloom
    cos_hotspot: vec4<f32>,
    sin_hotspot: vec4<f32>,
    echo_t1_params: vec4<f32>, // noise_kind(0=Markov,1=1/f), echo_on, echo_tau, t1_inv
    vp_uv_rect: vec4<f32>,     // [vx/W, vy/H, vw/W, vh/H]
    rt_params: vec4<f32>,      // [rt_enabled, rt_quality, frame_idx, rt_refl_gain]
};

struct GpuParticle {
    pos_age: vec4<f32>,
    vel_life: vec4<f32>,
    color_kind: vec4<f32>,
};

struct ComputeSpawnUniforms {
    burst_origin_count: vec4<f32>,
    burst_split_seed: vec4<f32>,
};

struct BloomUniforms {
    params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var<storage, read_write> pr_rw: array<GpuParticle>;
@group(0) @binding(1) var<storage, read> pr_ro: array<GpuParticle>;
@group(0) @binding(2) var<uniform> u_spawn: ComputeSpawnUniforms;

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;
@group(0) @binding(2) var<uniform> u_bloom: BloomUniforms;

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var post_samp: sampler;
@group(0) @binding(3) var<uniform> u_tm: BloomUniforms;

@group(0) @binding(1) var preglass_tex: texture_2d<f32>;
@group(0) @binding(2) var preglass_samp: sampler;

// ---------------------------------------------------------------- helpers
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: ptr<function, u32>) -> f32 {
    *seed = pcg(*seed);
    return f32(*seed) / 4294967296.0;
}

fn gauss(seed: ptr<function, u32>) -> f32 {
    let a = max(rand01(seed), 1e-6);
    let b = rand01(seed);
    return sqrt(-2.0 * log(a)) * cos(TAU * b);
}

fn view_vec(world: vec3<f32>) -> vec3<f32> {
    let persp = normalize(u.cam_pos_ortho.xyz - world);
    let ortho = -normalize(u.cam_forward_time.xyz);
    return normalize(mix(persp, ortho, u.cam_pos_ortho.w));
}

fn u_to_tau(x: f32) -> f32 {
    return clamp((x - u.tunnel_geom.x) / u.tunnel_geom.y, 0.0, 10.0);
}

fn tau_to_u(t: f32) -> f32 {
    return u.tunnel_geom.x + u.tunnel_geom.y * t;
}

fn eff_c(tau: f32) -> f32 {
    let t_pos = max(tau, 0.0);
    let t1_inv = u.echo_t1_params.w;
    let t1_fac = exp(-t_pos * 0.5 * t1_inv);
    var deph = 1.0;
    if (u.flags_alpha.x > 0.5) {
        let t2 = max(u.phys_params.w, 0.1);
        if (u.echo_t1_params.x < 0.5) {
            // Markovian white noise: exponential decay (echo cannot cancel fast white noise)
            deph = exp(-t_pos / t2);
        } else {
            // Quasi-static 1/f drift: Gaussian decay, refocused by 180-deg Hahn Spin Echo!
            if (u.echo_t1_params.y > 0.5) {
                let te = u.echo_t1_params.z;
                if (t_pos <= te) {
                    let q = t_pos / t2;
                    deph = exp(-q * q);
                } else {
                    let q = (t_pos - 2.0 * te) / t2;
                    deph = exp(-q * q) * exp(-t_pos / (3.8 * t2));
                }
            } else {
                let q = t_pos / t2;
                deph = exp(-q * q);
            }
        }
    }
    return u.phys_params.z * deph * t1_fac;
}

fn clip_depth(p: vec3<f32>) -> f32 {
    let c = u.view_proj * vec4<f32>(p, 1.0);
    return clamp(c.z / c.w, 0.0, 1.0);
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---------------------------------------------------------------- compute
@compute @workgroup_size(256)
fn cs_particles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= TOTAL_COUNT) {
        return;
    }
    var p = pr_rw[idx];
    let dt = max(u.cam_up_dt.w, 0.0001);
    var seed = pcg(idx * 9781u + u32(abs(u_spawn.burst_split_seed.z) * 1000.0) + 17u);
    let show = u_spawn.burst_split_seed.w;

    if (idx < ENSEMBLE_COUNT) {
        // Ensemble of single-qubit Bloch vectors streaming along the wait-time tunnel.
        if (p.color_kind.w == 0.0) {
            p.pos_age.w = rand01(&seed) * 10.0;
            p.vel_life.w = gauss(&seed);
            p.vel_life.x = rand01(&seed) * 2.0 - 1.0;
            p.vel_life.y = rand01(&seed) * 2.0 - 1.0;
            p.color_kind.w = 1.0 + rand01(&seed) * 0.5;
        }
        var tau = p.pos_age.w + dt * 1.45;
        if (tau >= 10.0) {
            tau = tau - 10.0;
            p.vel_life.w = gauss(&seed);
            p.vel_life.x = rand01(&seed) * 2.0 - 1.0;
            p.vel_life.y = rand01(&seed) * 2.0 - 1.0;
        }
        p.pos_age.w = tau;
        // Ensemble phase diffusion:
        // - Markovian: Wiener sqrt(2*tau/T2*) -> exponential decay, NOT refocused by echo.
        // - Quasi-static 1/f: static detuning dw_i * tau -> Gaussian decay; with Spin Echo at te,
        //   dw_i * (tau - 2*te) cancels IDENTICALLY to 0 at tau = 2*te!
        var noise = 0.0;
        if (u.flags_alpha.x > 0.5) {
            let t2 = max(u.phys_params.w, 0.2);
            if (u.echo_t1_params.x < 0.5) {
                noise = p.vel_life.w * sqrt(2.0 * tau / t2);
            } else {
                let sigma_w = 1.41421356 / t2;
                if (u.echo_t1_params.y > 0.5 && tau > u.echo_t1_params.z) {
                    let te = u.echo_t1_params.z;
                    let irrev = p.vel_life.y * sqrt(2.0 * tau / (3.8 * t2));
                    noise = p.vel_life.w * sigma_w * (tau - 2.0 * te) + irrev * 0.55;
                } else {
                    noise = p.vel_life.w * sigma_w * tau;
                }
            }
        }
        let phi = u.phys_params.x * tau + noise;
        let t1_shrink = exp(-tau * 0.5 * u.echo_t1_params.w);
        let v0 = clamp(2.0 * u.phys_params.z * t1_shrink, 0.0, 1.0);
        let r = v0 * (1.0 + 0.02 * p.vel_life.x);
        let rh = u.tunnel_geom.z;
        let shimmer = 0.02 * sin(u.cam_forward_time.w * 3.0 + f32(idx) * 0.37);
        p.pos_age.x = tau_to_u(tau);
        p.pos_age.y = rh * r * sin(phi) + 0.02 * p.vel_life.y + shimmer * 0.4;
        p.pos_age.z = -rh * r * cos(phi) + 0.02 * p.vel_life.x;
        p.vel_life.z = abs(noise);
        if (show < 0.5) {
            p.pos_age.x = 9999.0;
        }
    } else {
        let slot = idx - ENSEMBLE_COUNT;
        let cursor = u32(u_spawn.burst_split_seed.y);
        let total = u32(u_spawn.burst_origin_count.w);
        let offs = (slot + COLLAPSE_COUNT - cursor) % COLLAPSE_COUNT;
        if (offs < total) {
            let zero_count = u32(u_spawn.burst_split_seed.x);
            let o = u_spawn.burst_origin_count.xyz;
            let jit = vec3<f32>(rand01(&seed) - 0.5, rand01(&seed) - 0.5, rand01(&seed) - 0.5) * 0.14;
            p.vel_life = vec4<f32>(o + jit, 0.85 + rand01(&seed) * 0.75);
            // Stagger start times slightly (-0.38..0.0) so bursts stream as distinct glowing arcs
            p.pos_age = vec4<f32>(o + jit, -0.38 * rand01(&seed));
            p.color_kind.w = select(-1.0, 1.0, offs < zero_count);
        } else if (abs(p.color_kind.w) > 0.5) {
            let sgn = sign(p.color_kind.w);
            let age = p.pos_age.w + dt * p.vel_life.w;
            if (age >= 1.0) {
                p.color_kind.w = 0.0;
                p.pos_age.w = 1.0;
            } else if (age < 0.0) {
                p.pos_age = vec4<f32>(p.vel_life.xyz, age);
            } else {
                let s0 = p.vel_life.xyz;
                let gc = u.globe_geom.xyz;
                let e = gc + vec3<f32>(0.0, sgn * u.globe_geom.w, 0.0);
                let az = f32(pcg(idx * 31u + 7u)) / 4294967296.0 * TAU;
                let spread = 0.85 + 0.55 * (f32(pcg(idx * 73u + 13u)) / 4294967296.0);
                let side = vec3<f32>(cos(az), 0.35 * sgn, sin(az)) * u.globe_geom.w * spread;
                let m = 0.5 * (s0 + e) + side;
                let a = age * age * (3.0 - 2.0 * age);
                let pos = (1.0 - a) * (1.0 - a) * s0 + 2.0 * (1.0 - a) * a * m + a * a * e;
                p.pos_age = vec4<f32>(pos, age);
            }
        }
    }
    pr_rw[idx] = p;
}

// ---------------------------------------------------------------- backdrop
struct BackOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_backdrop(@builtin(vertex_index) vid: u32) -> BackOut {
    var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: BackOut;
    o.pos = vec4<f32>(xy[vid], 1.0, 1.0);
    o.ndc = xy[vid];
    return o;
}

fn unproject(ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let h = u.inv_view_proj * vec4<f32>(ndc, z, 1.0);
    return h.xyz / h.w;
}

@fragment
fn fs_backdrop(in: BackOut) -> @location(0) vec4<f32> {
    let o = unproject(in.ndc, 0.0);
    let f = unproject(in.ndc, 1.0);
    let d = normalize(f - o);
    let tf = (-2.05 - o.y) / select(-1e-4, d.y, abs(d.y) > 1e-4);
    let hit = o + d * tf;
    let fw = fwidth(hit.xz);
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(vec3<f32>(0.009, 0.015, 0.038), vec3<f32>(0.004, 0.007, 0.022), up);
    col = col + vec3<f32>(0.016, 0.012, 0.042) * exp(-length(in.ndc) * 1.45);
    // Clean anti-aliased spherical sky stars (strictly above horizon — zero blocky squares)
    let az = atan2(d.z, d.x);
    let el = asin(clamp(d.y, -1.0, 1.0));
    let sky_uv = vec2<f32>(az * 24.0, el * 24.0);
    let cell = floor(sky_uv);
    let cell_f = fract(sky_uv) - 0.5;
    let h1 = f32(pcg(u32(abs(cell.x) * 371.0 + abs(cell.y) * 919.0 + 17.0))) / 4294967296.0;
    let h2 = f32(pcg(u32(abs(cell.x) * 719.0 + abs(cell.y) * 283.0 + 53.0))) / 4294967296.0;
    let star_off = vec2<f32>(h1 - 0.5, h2 - 0.5) * 0.55;
    let star_d = length(cell_f - star_off);
    let star_vis = smoothstep(0.03, 0.16, d.y) * select(0.0, 1.0, h1 > 0.86);
    let star_dot = smoothstep(0.075, 0.012, star_d) * star_vis * (0.28 + 0.45 * h2);
    col = col + vec3<f32>(0.55, 0.72, 1.0) * star_dot;
    // Sleek studio optical floor grid + soft analytical contact shadows beneath Globe & Tunnel bench
    if (tf > 0.0 && d.y < -0.012) {
        let g = abs(fract(hit.xz * 0.5 + 0.5) - 0.5) / max(fw * 0.5, vec2<f32>(1e-4));
        let line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
        let fade = exp(-length(hit.xz - vec2<f32>(1.5, 0.0)) * 0.085) * smoothstep(-0.012, -0.08, d.y);
        // Analytical ambient shadow under the Globe pedestal and Cosine Floor bench
        let d_globe = length(hit.xz - u.globe_geom.xz);
        let sh_globe = 1.0 - 0.68 * exp(-d_globe * d_globe * 0.55) * u.flags_alpha.w;
        let dx_bench = max(max(-1.1 - hit.x, hit.x - 7.5), 0.0);
        let dz_bench = max(abs(hit.z) - 1.42, 0.0);
        let d_bench = length(vec2<f32>(dx_bench, dz_bench));
        let sh_bench = 1.0 - 0.62 * exp(-d_bench * d_bench * 0.95);
        let shadow = sh_globe * sh_bench;
        col = col + (vec3<f32>(0.035, 0.14, 0.32) * line * fade * 0.72 + vec3<f32>(0.008, 0.020, 0.048) * fade) * shadow;
    }
    let vig = 1.0 - 0.35 * dot(in.ndc * 0.6, in.ndc * 0.6);
    return vec4<f32>(col * vig, 1.0);
}

// ---------------------------------------------------------------- walls
struct WallIn {
    @location(0) pos: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec4<f32>,
};
struct WallOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) kind: f32,
};

@vertex
fn vs_wall(in: WallIn) -> WallOut {
    var o: WallOut;
    o.clip = u.view_proj * vec4<f32>(in.pos.xyz, 1.0);
    o.world = in.pos.xyz;
    o.uv = in.uv.xy;
    o.kind = in.pos.w;
    return o;
}

fn gline(coord: f32, spacing: f32, fw: f32) -> f32 {
    let d = abs(fract(coord / spacing + 0.5) - 0.5) * spacing;
    return 1.0 - smoothstep(0.0, 1.6 * fw, d);
}

fn hline(d: f32, fw: f32) -> f32 {
    return 1.0 - smoothstep(0.0, 1.6 * fw, abs(d));
}

@fragment
fn fs_wall(in: WallOut) -> @location(0) vec4<f32> {
    let fw = max(fwidth(in.uv), vec2<f32>(1e-5));
    let tau = in.uv.x;
    let p = in.uv.y;
    let inside = step(0.0, tau) * step(tau, 10.0) * step(0.0, p) * step(p, 1.0);
    var col = mix(vec3<f32>(0.010, 0.016, 0.034), vec3<f32>(0.020, 0.032, 0.064), clamp(p, 0.0, 1.0));
    // edge darkening
    let edge = min(min(tau + 0.35, 10.35 - tau) / 0.6, min(p + 0.19, 1.19 - p) / 0.25);
    col = col * (0.55 + 0.45 * clamp(edge, 0.0, 1.0));

    let minor = max(gline(tau, 1.0, fw.x), gline(p, 0.125, fw.y)) * 0.05;
    let major = max(gline(tau, 2.0, fw.x), max(gline(p, 0.25, fw.y), 0.0)) * 0.16;
    col = col + vec3<f32>(0.35, 0.55, 0.95) * (minor + major) * (0.35 + 0.65 * inside);

    // dashed 0.50 centre line
    let dash = step(fract(tau * 2.5), 0.55);
    col = col + vec3<f32>(0.9, 0.95, 1.0) * hline(p - 0.5, fw.y) * dash * 0.45 * inside;

    let t2 = u.phys_params.w;
    if ((u.flags_alpha.x > 0.5 || u.echo_t1_params.w > 0.0) && u.flags_alpha.y < 1.5) {
        if (u.flags_alpha.x > 0.5 && u.echo_t1_params.y < 0.5) {
            let sweet = step(0.5 * t2, tau) * step(tau, 1.25 * t2);
            let faded = step(2.5 * t2, tau) * step(tau, 10.0);
            col = col + vec3<f32>(0.02, 0.22, 0.12) * sweet * 0.55 * inside;
            col = col + vec3<f32>(0.25, 0.04, 0.07) * faded * 0.45 * inside;
        }
        let env = eff_c(tau);
        let e1 = hline(p - (0.5 + env), fw.y);
        let e2 = hline(p - (0.5 - env), fw.y);
        let dsh = step(fract(tau * 1.6), 0.6);
        col = col + vec3<f32>(0.55, 0.4, 1.0) * (e1 + e2) * dsh * 0.85 * step(0.0, tau) * step(tau, 10.0);
    }
    if (u.echo_t1_params.y > 0.5) {
        let te = u.echo_t1_params.z;
        col = col + vec3<f32>(1.0, 0.78, 0.20) * hline(tau - te, fw.x) * 0.85 * step(0.0, p) * step(p, 1.0);
        // Subtle emerald echo-revival zone around tau = 2 * te
        let rev = exp(-pow((tau - 2.0 * te) / max(0.35 * t2, 0.25), 2.0));
        col = col + vec3<f32>(0.05, 0.24, 0.15) * rev * 0.55 * inside;
    }

    // shadow wave halos (analytic, camera-independent)
    if (u.flags_alpha.z < 0.5 && tau >= 0.0 && tau <= 10.0) {
        let th = u.phys_params.x * tau;
        let c = eff_c(tau);
        let pc = 0.5 + c * cos(th);
        let ps = 0.5 + c * sin(th);
        let own = select(pc, ps, in.kind > 0.5);
        let basis = u.flags_alpha.y;
        let is_active = (basis < 0.5 && in.kind < 0.5) || (basis > 0.5 && basis < 1.5 && in.kind > 0.5);
        var wcol = select(vec3<f32>(0.05, 0.55, 1.0), vec3<f32>(1.0, 0.55, 0.04), in.kind > 0.5);
        var target_p = own;
        if (basis > 1.5) {
            wcol = vec3<f32>(1.0, 0.18, 0.3);
            target_p = 0.5 + 0.5 * (1.0 - exp(-tau * u.echo_t1_params.w));
        }
        let dp = p - target_p;
        let halo = exp(-dp * dp / 0.0009) * 0.35 + exp(-dp * dp / 0.012) * 0.10;
        col = col + wcol * halo * select(0.45, 1.0, is_active || basis > 1.5);
    }

    // current wait-time hairline
    let cur = u.bloch_state.w;
    col = col + vec3<f32>(0.7, 0.9, 1.0) * hline(tau - cur, fw.x) * 0.55 * step(0.0, p) * step(p, 1.0);

    // laser contact hotspot
    let spot = select(u.cos_hotspot, u.sin_hotspot, in.kind > 0.5);
    let dd = length(in.world - spot.xyz);
    let hot = spot.w * (5.5 * exp(-dd * dd * 18.0) + 0.9 * exp(-dd * dd * 2.5));
    let hcol = select(vec3<f32>(0.1, 0.6, 1.0), vec3<f32>(1.0, 0.6, 0.08), in.kind > 0.5);
    col = col + hcol * hot * 0.55;

    // bevel border
    let bd = min(min(tau + 0.35, 10.35 - tau), min((p + 0.19) * 3.6, (1.19 - p) * 3.6));
    col = col + vec3<f32>(0.2, 0.5, 0.9) * (1.0 - smoothstep(0.0, 0.05, bd)) * 0.6;
    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------- meshes
struct MeshIn {
    @location(0) pos: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
};
struct MeshOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) params: vec4<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
    var o: MeshOut;
    o.clip = u.view_proj * vec4<f32>(in.pos.xyz, 1.0);
    o.world = in.pos.xyz;
    o.normal = in.normal.xyz;
    o.color = in.color;
    o.params = in.params;
    return o;
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
    let kind = in.params.z;
    let ga = u.flags_alpha.w;
    if (kind > 1.5 && ga < 0.01) {
        discard;
    }
    let v = view_vec(in.world);
    var n = normalize(in.normal);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let emissive = in.params.x;
    let tau = in.params.y;
    let metallic = in.params.w;
    let base = in.color.rgb;
    var alpha = in.color.a;
    if (kind > 1.5) {
        alpha = alpha * ga;
    }

    let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
    let fill = normalize(vec3<f32>(-0.7, 0.2, 0.5));
    let bounce = normalize(vec3<f32>(0.1, -0.8, -0.4));
    let ndl = max(dot(n, key), 0.0);
    let hemi = 0.5 + 0.5 * n.y;
    var lit = base * (0.10 + 0.55 * ndl + 0.18 * max(dot(n, fill), 0.0)) * (1.0 - 0.6 * metallic);
    lit = lit + vec3<f32>(0.35, 0.25, 0.7) * 0.05 * max(dot(n, bounce), 0.0);
    lit = lit * (0.7 + 0.3 * hemi);
    let h = normalize(key + v);
    let spec = pow(max(dot(n, h), 0.0), mix(40.0, 160.0, metallic));
    lit = lit + mix(vec3<f32>(0.35), base, metallic) * spec * (0.35 + 0.8 * metallic);
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    lit = lit + vec3<f32>(0.1, 0.45, 0.9) * rim * 0.35;

    var col = lit;
    if (kind > 0.5 && kind < 1.5) {
        // luminous plasma filament
        var ghost = 1.0;
        var ring = 0.0;
        if (tau >= 0.0) {
            let cutoff = u.bloch_state.w;
            ghost = select(0.26, 1.0, tau <= cutoff);
            let dtau = (tau - cutoff) / 0.07;
            ring = exp(-dtau * dtau) * 3.0;
        }
        let core = pow(max(dot(n, v), 0.0), 2.4);
        col = base * emissive * ghost * (0.55 + 0.8 * core) + vec3<f32>(1.0) * core * 0.58 * emissive * ghost * 0.55;
        col = col + vec3<f32>(1.0, 1.0, 1.0) * ring * (0.5 + 0.5 * core);
        col = col + lit * 0.25;
    } else {
        col = lit + base * emissive * (0.5 + 0.5 * pow(max(dot(n, v), 0.0), 1.5));
    }
    return vec4<f32>(col, alpha);
}

// ---------------------------------------------------------------- ribbons
struct RibIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uvp: vec4<f32>,
};
struct RibOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uvp: vec4<f32>,
};

@vertex
fn vs_ribbon(in: RibIn) -> RibOut {
    var o: RibOut;
    o.clip = u.view_proj * vec4<f32>(in.pos, 1.0);
    o.color = in.color;
    o.uvp = in.uvp;
    return o;
}

@fragment
fn fs_ribbon(in: RibOut) -> @location(0) vec4<f32> {
    let e = in.uvp.x;
    let beam = exp(-e * e * 3.2);
    let core = exp(-e * e * 14.0);
    var pulse = 1.0;
    if (in.uvp.w > 0.0) {
        pulse = 0.65 + 0.35 * sin(in.uvp.y * in.uvp.w - u.cam_forward_time.w * 8.0);
    }
    let g = in.uvp.z * pulse;
    let col = in.color.rgb * g * beam + vec3<f32>(1.0) * core * g * 0.35;
    return vec4<f32>(col, beam * in.color.a);
}

// ---------------------------------------------------------------- glass / volumetrics
struct GlassOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_rayglass(@builtin(vertex_index) vid: u32) -> GlassOut {
    var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: GlassOut;
    o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
    o.ndc = xy[vid];
    return o;
}

struct FragGlass {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

fn over(dst: vec4<f32>, src_rgb: vec3<f32>, src_a: f32) -> vec4<f32> {
    let a = clamp(src_a, 0.0, 1.0);
    let rgb = src_rgb * a + dst.rgb * (1.0 - a);
    return vec4<f32>(rgb, a + dst.a * (1.0 - a));
}

@fragment
fn fs_rayglass(in: GlassOut) -> FragGlass {
    let o = unproject(in.ndc, 0.0);
    let f = unproject(in.ndc, 1.0);
    let d = normalize(f - o);
    let ga = u.flags_alpha.w;
    var acc = vec4<f32>(0.0);
    var nearest = 1e9;
    var near_pt = vec3<f32>(0.0);

    // 1) T2* coherence cone / Spin Echo hourglass revival field (volumetric)
    if (u.flags_alpha.x > 0.5 || u.echo_t1_params.w > 0.0) {
        let rh = u.tunnel_geom.z;
        let rmax = rh * 1.1;
        let a = d.y * d.y + d.z * d.z;
        let b = 2.0 * (o.y * d.y + o.z * d.z);
        let c = o.y * o.y + o.z * o.z - rmax * rmax;
        var tc0 = -1e4;
        var tc1 = 1e4;
        var ok = true;
        if (a < 1e-6) {
            ok = c <= 0.0;
        } else {
            let disc = b * b - 4.0 * a * c;
            if (disc < 0.0) {
                ok = false;
            } else {
                let sq = sqrt(disc);
                tc0 = (-b - sq) / (2.0 * a);
                tc1 = (-b + sq) / (2.0 * a);
            }
        }
        let xa = tau_to_u(0.0);
        let xb = tau_to_u(10.0);
        var tx0 = -1e4;
        var tx1 = 1e4;
        if (abs(d.x) < 1e-6) {
            ok = ok && (o.x >= xa && o.x <= xb);
        } else {
            let t1 = (xa - o.x) / d.x;
            let t2 = (xb - o.x) / d.x;
            tx0 = min(t1, t2);
            tx1 = max(t1, t2);
        }
        let t0 = max(max(tc0, tx0), 0.0);
        let t1 = min(tc1, tx1);
        if (ok && t1 > t0) {
            let steps = 40;
            let dt = (t1 - t0) / f32(steps);
            var dens = 0.0;
            var first = -1.0;
            for (var i = 0; i < steps; i = i + 1) {
                let tt = t0 + (f32(i) + 0.5) * dt;
                let pp = o + d * tt;
                let tau = u_to_tau(pp.x);
                let r = length(pp.yz);
                let rc = rh * 2.0 * eff_c(tau);
                let shell = exp(-pow((r - rc) / 0.042, 2.0));
                let inner = select(0.0, 0.028, r < rc);
                let s = (shell * 0.42 + inner) * dt * 1.75;
                if (s > 0.002 && first < 0.0) {
                    first = tt;
                }
                dens = dens + s;
            }
            if (first > 0.0) {
                if (first < nearest) {
                    nearest = first;
                    near_pt = o + d * first;
                }
                acc = over(acc, vec3<f32>(0.55, 0.42, 1.0) * 1.3, 1.0 - exp(-dens));
            }
        }
    }

    // 2) Time-slice glass pane (plus optional golden 180-deg Spin Echo pulse pane)
    if (u.echo_t1_params.y > 0.5) {
        let xe = tau_to_u(u.echo_t1_params.z);
        if (abs(d.x) > 1e-4) {
            let te_hit = (xe - o.x) / d.x;
            if (te_hit > 0.0) {
                let he = o + d * te_hit;
                let re = length(he.yz);
                if (re <= 1.24) {
                    let rim = exp(-pow((re - 1.23) / 0.028, 2.0));
                    let flip_bar = exp(-pow(he.y / 0.015, 2.0)) * step(re, 1.15) * 0.45;
                    let rgb_e = vec3<f32>(1.0, 0.78, 0.18) * (rim * 2.4 + flip_bar + 0.18);
                    let al_e = clamp(0.055 + rim * 0.65 + flip_bar, 0.0, 0.8);
                    acc = over(acc, rgb_e, al_e);
                    if (te_hit < nearest) {
                        nearest = te_hit;
                        near_pt = he;
                    }
                }
            }
        }
    }
    {
        let xs = tau_to_u(u.bloch_state.w);
        if (abs(d.x) > 1e-4) {
            let t = (xs - o.x) / d.x;
            if (t > 0.0) {
                let h = o + d * t;
                let r = length(h.yz);
                if (r <= 1.27) {
                    let hover = select(0.0, 1.0, abs(u.fx_params.z - 2.0) < 0.1);
                    let rim = exp(-pow((r - 1.26) / 0.025, 2.0));
                    let radar = exp(-pow((fract(r * 3.0) - 0.5) / 0.42, 2.0)) * 0.12 * select(0.0, 1.0, r < 1.2);
                    let cross_a = exp(-pow(h.y / 0.012, 2.0)) * step(r, 1.2) * 0.35;
                    let cross_c = exp(-pow(h.z / 0.012, 2.0)) * step(r, 1.2) * 0.35;
                    let vr = u.tunnel_geom.z * 2.0 * eff_c(u.bloch_state.w);
                    let vring = exp(-pow((r - vr) / 0.012, 2.0)) * 0.5;
                    let unit = exp(-pow((r - u.tunnel_geom.z) / 0.01, 2.0)) * 0.35;
                    var rgb = vec3<f32>(0.1, 0.55, 1.0) * (rim * 2.2 + radar + unit)
                        + vec3<f32>(1.0, 0.6, 0.1) * cross_a + vec3<f32>(0.1, 0.6, 1.0) * cross_c
                        + vec3<f32>(0.6, 0.4, 1.0) * vring;
                    rgb = rgb * (1.0 + hover * 1.5);
                    let al = 0.045 + 0.04 * hover + rim * 0.7 + radar + cross_a + cross_c + vring + unit;
                    acc = over(acc, rgb / max(al, 0.05) * min(al, 1.0), min(al, 0.85));
                    if (t < nearest) {
                        nearest = t;
                        near_pt = h;
                    }
                }
            }
        }
    }

    // 3) Bloch glass sphere (analytic ray-sphere)
    if (ga > 0.01) {
        let c = u.globe_geom.xyz;
        let rr = u.globe_geom.w;
        let oc = o - c;
        let b = dot(oc, d);
        let cc = dot(oc, oc) - rr * rr;
        let disc = b * b - cc;
        if (disc > 0.0) {
            let sq = sqrt(disc);
            let t0 = -b - sq;
            let t1 = -b + sq;
            if (t1 > 0.0) {
                let tf = max(t0, 0.0);
                let p = o + d * tf;
                let n = normalize(p - c);
                let vv = -d;
                let fres = pow(1.0 - max(dot(n, vv), 0.0), 3.0);
                let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
                let hv = normalize(key + vv);
                let spec = pow(max(dot(n, hv), 0.0), 120.0);
                // etched lines
                let eq = exp(-pow(n.y / 0.016, 2.0));
                let ang = atan2(n.z, n.x);
                let mer = exp(-pow((fract(ang / (PI * 0.25)) - 0.5 + 0.5) * 0.0, 2.0)) * 0.0;
                let md = abs(fract(ang / (PI * 0.25) + 0.5) - 0.5) * (PI * 0.25) * sqrt(max(1.0 - n.y * n.y, 0.0));
                let meridian = exp(-pow(md / 0.012, 2.0)) * 0.22;
                let lat = exp(-pow((abs(n.y) - 0.5) / 0.012, 2.0)) * 0.18;
                // polar shockwaves from shot collapses
                let thn = acos(clamp(n.y, -1.0, 1.0));
                let ths = acos(clamp(-n.y, -1.0, 1.0));
                let an = u.fx_params.x;
                let as_ = u.fx_params.y;
                let wn = exp(-pow((thn - an * 0.9) / 0.07, 2.0)) * max(1.0 - an / 1.6, 0.0) * step(an, 1.6);
                let ws = exp(-pow((ths - as_ * 0.9) / 0.07, 2.0)) * max(1.0 - as_ / 1.6, 0.0) * step(as_, 1.6);
                let polen = exp(-thn * thn * 40.0) * 0.9;
                let poles = exp(-ths * ths * 40.0) * 0.9;
                // True Snell's-law glass refraction (IOR = 1.48) with subtle RGB chromatic dispersion!
                let base_uv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - in.ndc.y * 0.5);
                let d_in = refract(d, n, 1.0 / 1.48);
                let exit_dist = max(-2.0 * dot(p - c, d_in), 0.01);
                let p_out = p + d_in * exit_dist;
                let n_out = normalize(p_out - c);
                let d_exit_raw = refract(d_in, -n_out, 1.48);
                let d_exit = select(d, normalize(d_exit_raw), length(d_exit_raw) > 0.01);
                let p_bend = p_out + d_exit * 2.1;
                let c_bend = u.view_proj * vec4<f32>(p_bend, 1.0);
                let bend_ndc = c_bend.xy / max(abs(c_bend.w), 1e-4);
                let bend_uv = vec2<f32>(bend_ndc.x * 0.5 + 0.5, 0.5 - bend_ndc.y * 0.5);
                // Keep lens distortion gentle near center (so inner Bloch arrow stays crystal-clear) and stronger near rim
                let rim_lens = smoothstep(0.18, 0.92, 1.0 - max(dot(n, vv), 0.0));
                let refr_uv_local = mix(base_uv, bend_uv, 0.34 * rim_lens);
                let disp = (refr_uv_local - base_uv) * 0.22;
                let to_full_uv = u.vp_uv_rect.xy;
                let sc_full_uv = u.vp_uv_rect.zw;
                let uv_r = clamp(to_full_uv + (refr_uv_local + disp) * sc_full_uv, vec2<f32>(0.001), vec2<f32>(0.999));
                let uv_g = clamp(to_full_uv + refr_uv_local * sc_full_uv, vec2<f32>(0.001), vec2<f32>(0.999));
                let uv_b = clamp(to_full_uv + (refr_uv_local - disp) * sc_full_uv, vec2<f32>(0.001), vec2<f32>(0.999));
                let refr_col = vec3<f32>(
                    textureSampleLevel(preglass_tex, preglass_samp, uv_r, 0.0).r,
                    textureSampleLevel(preglass_tex, preglass_samp, uv_g, 0.0).g,
                    textureSampleLevel(preglass_tex, preglass_samp, uv_b, 0.0).b
                ) * vec3<f32>(0.92, 0.97, 1.05);

                var glass_surf = vec3<f32>(0.25, 0.6, 1.0) * (fres * 1.15 + eq * 2.1 + meridian + lat)
                    + vec3<f32>(1.0) * spec * 1.55
                    + vec3<f32>(0.1, 0.8, 1.0) * (wn * 1.55 + polen * 0.48)
                    + vec3<f32>(1.0, 0.25, 0.4) * (ws * 1.55 + poles * 0.48)
                    + vec3<f32>(0.015, 0.04, 0.10);
                // faint refracted back-rim
                let back = pow(1.0 - max(dot(-normalize(p + d * (t1 - tf) - c), vv), 0.0), 3.0);
                glass_surf = glass_surf + vec3<f32>(0.22, 0.42, 0.90) * back * 0.28;
                let surf_al = clamp(0.06 + fres * 0.52 + eq * 0.68 + meridian + lat + spec + wn + ws + polen * 0.45 + poles * 0.45 + mer, 0.0, 0.92);
                let lens_blend = clamp(rim_lens * 0.55 + surf_al, 0.0, 0.96);
                let rgb = mix(refr_col, glass_surf, surf_al);
                acc = over(acc, rgb, lens_blend * ga);
                if (tf < nearest) {
                    nearest = tf;
                    near_pt = p;
                }
            }
        }
    }

    if (acc.a < 0.003 || nearest > 1e8) {
        discard;
    }
    var out: FragGlass;
    out.color = vec4<f32>(acc.rgb / max(acc.a, 1e-3), acc.a);
    out.depth = clip_depth(near_pt);
    return out;
}

// ---------------------------------------------------------------- particles
struct PartOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32) -> PartOut {
    var o: PartOut;
    o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec4<f32>(0.0);
    let pi = vid / 6u;
    let corner = vid % 6u;
    let p = pr_ro[pi];
    var live = false;
    var size = 0.02;
    var col = vec3<f32>(0.0);
    var alpha = 0.0;
    if (pi < ENSEMBLE_COUNT) {
        live = p.color_kind.w > 0.5 && u.flags_alpha.z < 0.5 && p.pos_age.x < 500.0;
        size = 0.020;
        let nz = clamp(p.vel_life.z / 1.6, 0.0, 1.0);
        col = mix(vec3<f32>(0.2, 1.0, 0.75), vec3<f32>(0.85, 0.4, 1.0), nz) * 1.5;
        let near_cut = exp(-pow((p.pos_age.w - u.bloch_state.w) / 0.16, 2.0));
        col = col + vec3<f32>(1.0) * near_cut * 1.2;
        alpha = 0.20 + 0.3 * near_cut;
    } else {
        let age = p.pos_age.w;
        live = abs(p.color_kind.w) > 0.5 && age >= 0.0 && age < 1.0 && u.flags_alpha.w > 0.1;
        size = 0.036 * (1.0 - 0.35 * max(age, 0.0));
        let env = sin(clamp(age, 0.0, 1.0) * PI);
        col = select(vec3<f32>(1.0, 0.24, 0.42), vec3<f32>(0.16, 0.82, 1.0), p.color_kind.w > 0.0) * 1.25;
        alpha = 0.46 * env;
    }
    if (!live) {
        return o;
    }
    var q = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));
    let c = q[corner];
    let right = u.cam_right_aspect.xyz;
    let upv = u.cam_up_dt.xyz;
    let wp = p.pos_age.xyz + (right * c.x + upv * c.y) * size;
    o.pos = u.view_proj * vec4<f32>(wp, 1.0);
    o.uv = c;
    o.color = vec4<f32>(col, alpha);
    return o;
}

@fragment
fn fs_particle(in: PartOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let g = exp(-r2 * 4.0);
    return vec4<f32>(in.color.rgb * g, in.color.a * g);
}

// ---------------------------------------------------------------- post
struct PostOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> PostOut {
    var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: PostOut;
    o.pos = vec4<f32>(xy[vid], 0.0, 1.0);
    o.uv = vec2<f32>(xy[vid].x * 0.5 + 0.5, 0.5 - xy[vid].y * 0.5);
    return o;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn prefilter(c: vec3<f32>, thr: f32) -> vec3<f32> {
    let br = max(c.r, max(c.g, c.b));
    let knee = thr * 0.5 + 1e-4;
    let soft = clamp(br - thr + knee, 0.0, 2.0 * knee);
    let contrib = max(soft * soft / (4.0 * knee), br - thr) / max(br, 1e-4);
    return c * max(contrib, 0.0);
}

fn tap(uv: vec2<f32>, mip0: bool, thr: f32) -> vec3<f32> {
    var c = textureSampleLevel(src_tex, src_samp, uv, 0.0).rgb;
    c = min(c, vec3<f32>(60.0));
    if (mip0) {
        c = prefilter(c, thr);
    }
    return c;
}

@fragment
fn fs_bloom_downsample(in: PostOut) -> @location(0) vec4<f32> {
    let ts = u_bloom.params.xy;
    let mip0 = u_bloom.params.z < 0.5;
    let thr = u_bloom.params.w;
    let uv = in.uv;
    let a = tap(uv + ts * vec2<f32>(-2.0, 2.0), mip0, thr);
    let b = tap(uv + ts * vec2<f32>(0.0, 2.0), mip0, thr);
    let c = tap(uv + ts * vec2<f32>(2.0, 2.0), mip0, thr);
    let d = tap(uv + ts * vec2<f32>(-2.0, 0.0), mip0, thr);
    let e = tap(uv, mip0, thr);
    let f = tap(uv + ts * vec2<f32>(2.0, 0.0), mip0, thr);
    let g = tap(uv + ts * vec2<f32>(-2.0, -2.0), mip0, thr);
    let h = tap(uv + ts * vec2<f32>(0.0, -2.0), mip0, thr);
    let i = tap(uv + ts * vec2<f32>(2.0, -2.0), mip0, thr);
    let j = tap(uv + ts * vec2<f32>(-1.0, 1.0), mip0, thr);
    let k = tap(uv + ts * vec2<f32>(1.0, 1.0), mip0, thr);
    let l = tap(uv + ts * vec2<f32>(-1.0, -1.0), mip0, thr);
    let m = tap(uv + ts * vec2<f32>(1.0, -1.0), mip0, thr);
    var res = vec3<f32>(0.0);
    if (mip0) {
        let g0 = (a + b + d + e) * 0.25;
        let g1 = (b + c + e + f) * 0.25;
        let g2 = (d + e + g + h) * 0.25;
        let g3 = (e + f + h + i) * 0.25;
        let g4 = (j + k + l + m) * 0.25;
        let w0 = 1.0 / (1.0 + luma(g0));
        let w1 = 1.0 / (1.0 + luma(g1));
        let w2 = 1.0 / (1.0 + luma(g2));
        let w3 = 1.0 / (1.0 + luma(g3));
        let w4 = 1.0 / (1.0 + luma(g4));
        res = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5)
            / (0.125 * (w0 + w1 + w2 + w3) + 0.5 * w4);
    } else {
        res = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    return vec4<f32>(res, 1.0);
}

@fragment
fn fs_bloom_upsample(in: PostOut) -> @location(0) vec4<f32> {
    let ts = u_bloom.params.xy;
    let uv = in.uv;
    var s = textureSampleLevel(src_tex, src_samp, uv, 0.0).rgb * 4.0;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(-1.0, 0.0), 0.0).rgb * 2.0;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(1.0, 0.0), 0.0).rgb * 2.0;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(0.0, -1.0), 0.0).rgb * 2.0;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(0.0, 1.0), 0.0).rgb * 2.0;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(1.0, -1.0), 0.0).rgb;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(-1.0, 1.0), 0.0).rgb;
    s = s + textureSampleLevel(src_tex, src_samp, uv + ts * vec2<f32>(1.0, 1.0), 0.0).rgb;
    return vec4<f32>(s / 16.0 * u_bloom.params.w, 1.0);
}

@fragment
fn fs_tonemap(in: PostOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(hdr_tex, post_samp, in.uv, 0.0).rgb;
    let bl = textureSampleLevel(bloom_tex, post_samp, in.uv, 0.0).rgb;
    var col = hdr + bl * u_tm.params.w * 2.2;
    col = aces(col * 1.05);
    let q = in.uv * 2.0 - 1.0;
    col = col * (1.0 - 0.16 * dot(q * 0.7, q * 0.7));
    let n = f32(pcg(u32(in.pos.x) * 1973u + u32(in.pos.y) * 9277u)) / 4294967296.0 - 0.5;
    col = col + vec3<f32>(n / 255.0);
    return vec4<f32>(col, 1.0);
}
