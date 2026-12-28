// Ramsey 3D Quantum Playground — Hardware Vulkan Ray Tracing Shaders (wgpu_ray_query / RT Cores).
// Uses real GPU BVH acceleration structures (BLAS + TLAS) for:
//   1. Hardware ray-traced reflections on the optical lab floor, Cosine/Sine walls, metallic gimbal/pedestal, and crystal Bloch sphere.
//   2. Hardware ray-traced shadows (single-ray Balanced / multi-ray soft penumbra Ultra) cast by the 3D corkscrew, echo ring, and Bloch apparatus.
//   3. Hardware ray-traced optical refraction + RGB chromatic dispersion through the blown-crystal Bloch dome and Time-Slice lens.
enable wgpu_ray_query;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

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
    rt_params: vec4<f32>,      // [rt_enabled, rt_quality(1=Balanced,2=Ultra), frame_idx, rt_refl_gain]
};

struct RtMeshVertex {
    pos: vec4<f32>,    // xyz = world pos
    normal: vec4<f32>, // xyz = world normal
    color: vec4<f32>,  // rgba
    params: vec4<f32>, // [emissive, tau, kind, metallic]
};

struct RtWallVertex {
    pos: vec4<f32>,    // xyz = world pos, w = wall_kind
    normal: vec4<f32>, // xyz = world normal
    uv: vec4<f32>,     // xy = [tau, p]
};

@group(0) @binding(0) var<uniform> u: SceneUniforms;
@group(0) @binding(1) var preglass_tex: texture_2d<f32>;
@group(0) @binding(2) var preglass_samp: sampler;

@group(1) @binding(0) var acc_struct: acceleration_structure;
@group(1) @binding(1) var<storage, read> rt_mesh_verts: array<RtMeshVertex>;
@group(1) @binding(2) var<storage, read> rt_mesh_indices: array<u32>;
@group(1) @binding(3) var<storage, read> rt_wall_verts: array<RtWallVertex>;
@group(1) @binding(4) var<storage, read> rt_wall_indices: array<u32>;

// ---------------------------------------------------------------- helpers
fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash_f(seed: u32) -> f32 {
    return f32(pcg(seed)) / 4294967296.0;
}

fn view_vec(world: vec3<f32>) -> vec3<f32> {
    let persp = normalize(u.cam_pos_ortho.xyz - world);
    let ortho = -normalize(u.cam_forward_time.xyz);
    return normalize(mix(persp, ortho, u.cam_pos_ortho.w));
}

fn unproject(ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let h = u.inv_view_proj * vec4<f32>(ndc, z, 1.0);
    return h.xyz / h.w;
}

fn u_to_tau(x: f32) -> f32 {
    return clamp((x - u.tunnel_geom.x) / u.tunnel_geom.y, 0.0, 10.0);
}

fn tau_to_u(t: f32) -> f32 {
    return u.tunnel_geom.x + u.tunnel_geom.y * t;
}

fn clip_depth(p: vec3<f32>) -> f32 {
    let c = u.view_proj * vec4<f32>(p, 1.0);
    return clamp(c.z / c.w, 0.0, 1.0);
}

fn eff_c(tau: f32) -> f32 {
    let t_pos = max(tau, 0.0);
    let t1_inv = u.echo_t1_params.w;
    let t1_fac = exp(-t_pos * 0.5 * t1_inv);
    var deph = 1.0;
    if (u.flags_alpha.x > 0.5) {
        let t2 = max(u.phys_params.w, 0.1);
        if (u.echo_t1_params.x < 0.5) {
            deph = exp(-t_pos / t2);
        } else {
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

fn gline(coord: f32, spacing: f32, fw: f32) -> f32 {
    let d = abs(fract(coord / spacing + 0.5) - 0.5) * spacing;
    return 1.0 - smoothstep(0.0, 1.6 * fw, d);
}

fn hline(d: f32, fw: f32) -> f32 {
    return 1.0 - smoothstep(0.0, 1.6 * fw, abs(d));
}

// Procedural studio environment sky + floor for missed rays (derivative-free!)
fn eval_studio_env(origin: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(vec3<f32>(0.010, 0.018, 0.044), vec3<f32>(0.004, 0.008, 0.025), up);
    // Overhead studio softbox strip reflections (gives crystal glass & titanium crisp studio highlights!)
    let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
    let rim_l = normalize(vec3<f32>(-0.75, 0.55, -0.35));
    let k_box = pow(max(dot(d, key), 0.0), 28.0) * 1.45;
    let r_box = pow(max(dot(d, rim_l), 0.0), 18.0) * 0.65;
    col = col + vec3<f32>(0.78, 0.90, 1.0) * k_box + vec3<f32>(0.25, 0.52, 1.0) * r_box;

    // Horizon studio band
    let horiz = exp(-abs(d.y) * 9.0);
    col = col + vec3<f32>(0.03, 0.08, 0.18) * horiz;

    if (d.y < -0.015) {
        let tf = (-2.05 - origin.y) / d.y;
        if (tf > 0.0 && tf < 48.0) {
            let hit = origin + d * tf;
            let fw = vec2<f32>(0.022) * clamp(tf * 0.12, 0.5, 4.0);
            let g = abs(fract(hit.xz * 0.5 + 0.5) - 0.5) / max(fw, vec2<f32>(1e-4));
            let line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
            let fade = exp(-length(hit.xz - vec2<f32>(1.5, 0.0)) * 0.09) * smoothstep(-0.015, -0.10, d.y);
            col = col + vec3<f32>(0.035, 0.14, 0.32) * line * fade * 0.65 + vec3<f32>(0.008, 0.020, 0.048) * fade;
        }
    }
    return col;
}

// Derivative-free wall shading used for both primary walls (with real fwidth) and RT bounce hits!
fn shade_wall_core(world: vec3<f32>, uv: vec2<f32>, kind: f32, fw: vec2<f32>) -> vec3<f32> {
    let tau = uv.x;
    let p = uv.y;
    let inside = step(0.0, tau) * step(tau, 10.0) * step(0.0, p) * step(p, 1.0);
    var col = mix(vec3<f32>(0.009, 0.015, 0.032), vec3<f32>(0.019, 0.031, 0.062), clamp(p, 0.0, 1.0));
    let edge = min(min(tau + 0.35, 10.35 - tau) / 0.6, min(p + 0.19, 1.19 - p) / 0.25);
    col = col * (0.55 + 0.45 * clamp(edge, 0.0, 1.0));

    let minor = max(gline(tau, 1.0, fw.x), gline(p, 0.125, fw.y)) * 0.05;
    let major = max(gline(tau, 2.0, fw.x), gline(p, 0.25, fw.y)) * 0.16;
    col = col + vec3<f32>(0.35, 0.55, 0.95) * (minor + major) * (0.35 + 0.65 * inside);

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
        let rev = exp(-pow((tau - 2.0 * te) / max(0.35 * t2, 0.25), 2.0));
        col = col + vec3<f32>(0.05, 0.24, 0.15) * rev * 0.55 * inside;
    }

    if (u.flags_alpha.z < 0.5 && tau >= 0.0 && tau <= 10.0) {
        let th = u.phys_params.x * tau;
        let c = eff_c(tau);
        let pc = 0.5 + c * cos(th);
        let ps = 0.5 + c * sin(th);
        let own = select(pc, ps, kind > 0.5);
        let basis = u.flags_alpha.y;
        let is_active = (basis < 0.5 && kind < 0.5) || (basis > 0.5 && basis < 1.5 && kind > 0.5);
        var wcol = select(vec3<f32>(0.05, 0.55, 1.0), vec3<f32>(1.0, 0.55, 0.04), kind > 0.5);
        var target_p = own;
        if (basis > 1.5) {
            wcol = vec3<f32>(1.0, 0.18, 0.3);
            target_p = 0.5 + 0.5 * (1.0 - exp(-tau * u.echo_t1_params.w));
        }
        let dp = p - target_p;
        let halo = exp(-dp * dp / 0.0009) * 0.35 + exp(-dp * dp / 0.012) * 0.10;
        col = col + wcol * halo * select(0.45, 1.0, is_active || basis > 1.5);
    }

    let cur = u.bloch_state.w;
    col = col + vec3<f32>(0.7, 0.9, 1.0) * hline(tau - cur, fw.x) * 0.55 * step(0.0, p) * step(p, 1.0);

    let spot = select(u.cos_hotspot, u.sin_hotspot, kind > 0.5);
    let dd = length(world - spot.xyz);
    let hot = spot.w * (5.5 * exp(-dd * dd * 18.0) + 0.9 * exp(-dd * dd * 2.5));
    let hcol = select(vec3<f32>(0.1, 0.6, 1.0), vec3<f32>(1.0, 0.6, 0.08), kind > 0.5);
    col = col + hcol * hot * 0.55;

    let bd = min(min(tau + 0.35, 10.35 - tau), min((p + 0.19) * 3.6, (1.19 - p) * 3.6));
    col = col + vec3<f32>(0.2, 0.5, 0.9) * (1.0 - smoothstep(0.0, 0.05, bd)) * 0.6;
    return col;
}

// Shade a mesh surface hit (used for both primary shading and RT reflection/refraction hits!)
fn shade_mesh_surface(
    world: vec3<f32>,
    n_in: vec3<f32>,
    v: vec3<f32>,
    base: vec3<f32>,
    params: vec4<f32>,
    shadow: f32,
) -> vec3<f32> {
    var n = normalize(n_in);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let emissive = params.x;
    let tau = params.y;
    let kind = params.z;
    let metallic = params.w;

    let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
    let fill = normalize(vec3<f32>(-0.7, 0.2, 0.5));
    let bounce = normalize(vec3<f32>(0.1, -0.8, -0.4));
    let ndl = max(dot(n, key), 0.0) * shadow;
    let hemi = 0.5 + 0.5 * n.y;
    var lit = base * (0.10 + 0.58 * ndl + 0.18 * max(dot(n, fill), 0.0)) * (1.0 - 0.6 * metallic);
    lit = lit + vec3<f32>(0.35, 0.25, 0.7) * 0.05 * max(dot(n, bounce), 0.0);
    lit = lit * (0.7 + 0.3 * hemi);
    let h = normalize(key + v);
    let spec = pow(max(dot(n, h), 0.0), mix(40.0, 160.0, metallic)) * shadow;
    lit = lit + mix(vec3<f32>(0.35), base, metallic) * spec * (0.35 + 0.8 * metallic);
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    lit = lit + vec3<f32>(0.1, 0.45, 0.9) * rim * 0.35;

    var col = lit;
    if (kind > 0.5 && kind < 1.5) {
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
    return col;
}

// ---------------------------------------------------------------- Hardware RT Core Queries
fn rt_shadow_single(origin: vec3<f32>, ldir: vec3<f32>, tmax: f32) -> f32 {
    var rq: ray_query;
    var desc: RayDesc;
    desc.flags = RAY_FLAG_TERMINATE_ON_FIRST_HIT | RAY_FLAG_FORCE_OPAQUE;
    desc.cull_mask = 0xFFu;
    desc.tmin = 0.02;
    desc.tmax = tmax;
    desc.origin = origin;
    desc.dir = ldir;
    rayQueryInitialize(&rq, acc_struct, desc);
    while (rayQueryProceed(&rq)) {}
    let hit = rayQueryGetCommittedIntersection(&rq);
    return select(1.0, 0.24, hit.kind != RAY_QUERY_INTERSECTION_NONE);
}

// Stratified soft area-light hardware RT shadow (1-ray Balanced, 4-ray Ultra)
fn rt_shadow_soft(origin: vec3<f32>, normal: vec3<f32>, seed_px: vec2<f32>) -> f32 {
    let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
    let start = origin + normal * 0.022;
    if (u.rt_params.y < 1.5) {
        return rt_shadow_single(start, key, 28.0);
    }
    // Ultra: 4-tap stratified area light disk around key light for velvety hardware-traced penumbras
    let t1 = normalize(cross(key, vec3<f32>(0.0, 0.0, 1.0)));
    let t2 = cross(key, t1);
    let ang0 = hash_f(u32(seed_px.x) * 1973u + u32(seed_px.y) * 9277u) * TAU;
    var sum = 0.0;
    let rad = 0.085;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let a = ang0 + f32(i) * (TAU * 0.25);
        let ld = normalize(key + (t1 * cos(a) + t2 * sin(a)) * rad);
        sum = sum + rt_shadow_single(start, ld, 28.0);
    }
    return sum * 0.25;
}

// Trace a single hardware RT ray through the Vulkan TLAS and return full HDR linear radiance.
// Returns vec4(radiance.rgb, hit_distance_or_negative_if_miss)
fn rt_trace_radiance(origin: vec3<f32>, dir: vec3<f32>, tmin: f32, tmax: f32, include_crystal_shell: bool) -> vec4<f32> {
    var rq: ray_query;
    var desc: RayDesc;
    desc.flags = RAY_FLAG_FORCE_OPAQUE;
    desc.cull_mask = 0xFFu;
    desc.tmin = tmin;
    desc.tmax = tmax;
    desc.origin = origin;
    desc.dir = dir;
    rayQueryInitialize(&rq, acc_struct, desc);
    while (rayQueryProceed(&rq)) {}
    let hit = rayQueryGetCommittedIntersection(&rq);

    var best_t = tmax + 1.0;
    var col = eval_studio_env(origin, dir);
    var did_hit = false;

    if (hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE) {
        best_t = hit.t;
        did_hit = true;
        let hit_pos = origin + dir * hit.t;
        let b = hit.barycentrics;
        let w0 = 1.0 - b.x - b.y;
        let w1 = b.x;
        let w2 = b.y;
        let base_i = hit.primitive_index * 3u;

        if (hit.instance_custom_data == 0u) {
            let i0 = rt_mesh_indices[base_i];
            let i1 = rt_mesh_indices[base_i + 1u];
            let i2 = rt_mesh_indices[base_i + 2u];
            let v0 = rt_mesh_verts[i0];
            let v1 = rt_mesh_verts[i1];
            let v2 = rt_mesh_verts[i2];
            let nrm = normalize(v0.normal.xyz * w0 + v1.normal.xyz * w1 + v2.normal.xyz * w2);
            let c_rgba = v0.color * w0 + v1.color * w1 + v2.color * w2;
            let prm = v0.params * w0 + v1.params * w1 + v2.params * w2;
            col = shade_mesh_surface(hit_pos, nrm, -dir, c_rgba.rgb, prm, 1.0);
        } else {
            let i0 = rt_wall_indices[base_i];
            let i1 = rt_wall_indices[base_i + 1u];
            let i2 = rt_wall_indices[base_i + 2u];
            let v0 = rt_wall_verts[i0];
            let v1 = rt_wall_verts[i1];
            let v2 = rt_wall_verts[i2];
            let uv = v0.uv.xy * w0 + v1.uv.xy * w1 + v2.uv.xy * w2;
            let wkind = v0.pos.w;
            let fw = vec2<f32>(0.015, 0.005) * clamp(hit.t * 0.25, 0.5, 3.2);
            col = shade_wall_core(hit_pos, uv, wkind, fw);
        }
    }

    // Also composite the etched glass Bloch Sphere if a reflection ray hits it before/over the BVH hit!
    let ga = u.flags_alpha.w;
    if (include_crystal_shell && ga > 0.05) {
        let gc = u.globe_geom.xyz;
        let gr = u.globe_geom.w;
        let oc = origin - gc;
        let b = dot(oc, dir);
        let c = dot(oc, oc) - gr * gr;
        let disc = b * b - c;
        if (disc > 0.0) {
            let t_sp = -b - sqrt(disc);
            if (t_sp > tmin && t_sp < best_t) {
                let p_sp = origin + dir * t_sp;
                let n_sp = normalize(p_sp - gc);
                let fres = pow(1.0 - max(dot(n_sp, -dir), 0.0), 2.8);
                let eq = exp(-pow(n_sp.y / 0.025, 2.0));
                let shell_col = vec3<f32>(0.24, 0.64, 1.0) * (fres * 1.45 + eq * 2.0) + vec3<f32>(0.02, 0.05, 0.12);
                let shell_a = clamp((0.12 + fres * 0.55 + eq * 0.65) * ga, 0.0, 0.85);
                col = mix(col, shell_col, shell_a);
                did_hit = true;
                best_t = t_sp;
            }
        }
    }

    return vec4<f32>(col, select(-1.0, best_t, did_hit));
}

// ---------------------------------------------------------------- RT Backdrop (Studio Optical Table w/ True Reflections & Shadows)
struct BackOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_backdrop_rt(@builtin(vertex_index) vid: u32) -> BackOut {
    var xy = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    var o: BackOut;
    o.pos = vec4<f32>(xy[vid], 1.0, 1.0);
    o.ndc = xy[vid];
    return o;
}

@fragment
fn fs_backdrop_rt(in: BackOut) -> @location(0) vec4<f32> {
    let o = unproject(in.ndc, 0.0);
    let f = unproject(in.ndc, 1.0);
    let d = normalize(f - o);
    let tf = (-2.05 - o.y) / select(-1e-4, d.y, abs(d.y) > 1e-4);
    let hit = o + d * tf;
    let fw = fwidth(hit.xz);

    let up = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
    var col = mix(vec3<f32>(0.009, 0.015, 0.038), vec3<f32>(0.004, 0.007, 0.022), up);
    col = col + vec3<f32>(0.016, 0.012, 0.042) * exp(-length(in.ndc) * 1.45);

    // Crisp spherical sky stars above horizon
    let az = atan2(d.z, d.x);
    let el = asin(clamp(d.y, -1.0, 1.0));
    let sky_uv = vec2<f32>(az * 24.0, el * 24.0);
    let cell = floor(sky_uv);
    let cell_f = fract(sky_uv) - 0.5;
    let h1 = hash_f(u32(abs(cell.x) * 371.0 + abs(cell.y) * 919.0 + 17.0));
    let h2 = hash_f(u32(abs(cell.x) * 719.0 + abs(cell.y) * 283.0 + 53.0));
    let star_off = vec2<f32>(h1 - 0.5, h2 - 0.5) * 0.55;
    let star_d = length(cell_f - star_off);
    let star_vis = smoothstep(0.03, 0.16, d.y) * select(0.0, 1.0, h1 > 0.86);
    let star_dot = smoothstep(0.075, 0.012, star_d) * star_vis * (0.28 + 0.45 * h2);
    col = col + vec3<f32>(0.55, 0.72, 1.0) * star_dot;

    // Polished obsidian studio optical table with REAL HARDWARE RT reflections + shadows!
    if (tf > 0.0 && d.y < -0.012) {
        let g = abs(fract(hit.xz * 0.5 + 0.5) - 0.5) / max(fw * 0.5, vec2<f32>(1e-4));
        let line = 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
        let dist_bench = length(hit.xz - vec2<f32>(1.5, 0.0));
        let fade = exp(-dist_bench * 0.082) * smoothstep(-0.012, -0.08, d.y);

        // Hardware RT shadow ray from the optical table toward the studio key light
        var rt_sh = 1.0;
        var rt_refl = vec3<f32>(0.0);
        if (fade > 0.03) {
            rt_sh = rt_shadow_soft(hit, vec3<f32>(0.0, 1.0, 0.0), in.pos.xy);
            // Mirror reflection across the polished obsidian lab table (y = -2.05)
            let r_dir = normalize(reflect(d, vec3<f32>(0.0, 1.0, 0.0)));
            let r_res = rt_trace_radiance(hit + vec3<f32>(0.0, 0.015, 0.0), r_dir, 0.02, 26.0, true);
            if (r_res.w > 0.0) {
                let dist_atten = exp(-r_res.w * 0.095);
                let fres = mix(0.14, 0.52, pow(1.0 - max(-d.y, 0.0), 3.0));
                rt_refl = min(r_res.rgb, vec3<f32>(4.5)) * fres * dist_atten * fade * u.rt_params.w;
            }
        }
        let table_base = (vec3<f32>(0.035, 0.14, 0.32) * line * fade * 0.72 + vec3<f32>(0.009, 0.022, 0.052) * fade) * rt_sh;
        col = col + table_base + rt_refl;
    }

    let vig = 1.0 - 0.35 * dot(in.ndc * 0.6, in.ndc * 0.6);
    return vec4<f32>(col * vig, 1.0);
}

// ---------------------------------------------------------------- RT Walls (Cosine Floor & Sine Wall w/ Glossy RT Reflections & Shadows)
struct WallIn {
    @location(0) pos: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) uv: vec4<f32>,
};
struct WallOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) kind: f32,
};

@vertex
fn vs_wall_rt(in: WallIn) -> WallOut {
    var o: WallOut;
    o.clip = u.view_proj * vec4<f32>(in.pos.xyz, 1.0);
    o.world = in.pos.xyz;
    o.normal = in.normal.xyz;
    o.uv = in.uv.xy;
    o.kind = in.pos.w;
    return o;
}

@fragment
fn fs_wall_rt(in: WallOut) -> @location(0) vec4<f32> {
    let fw = max(fwidth(in.uv), vec2<f32>(1e-5));
    var col = shade_wall_core(in.world, in.uv, in.kind, fw);

    // Keep exact 2D orthographic wall readouts crisp; enable rich RT reflections/shadows strongest in 3D view!
    let persp_w = 1.0 - smoothstep(0.35, 0.92, u.cam_pos_ortho.w);
    if (persp_w > 0.01) {
        let n = normalize(in.normal);
        let v = view_vec(in.world);

        // 1. Hardware RT Shadows from the 3D corkscrew, Time-Slice ring & Spin Echo ring
        let sh = rt_shadow_soft(in.world, n, in.clip.xy);
        col = col * mix(1.0, 0.58 + 0.42 * sh, persp_w);

        // 2. Hardware RT Specular Reflection of the glowing 3D corkscrew, Echo ring, and opposite wall
        let r_dir = normalize(reflect(-v, n));
        let r_res = rt_trace_radiance(in.world + n * 0.025, r_dir, 0.03, 18.0, true);
        if (r_res.w > 0.0) {
            let ndv = max(dot(n, v), 0.0);
            let fres = mix(0.10, 0.46, pow(1.0 - ndv, 3.2));
            let atten = exp(-r_res.w * 0.14);
            // Gently clamp reflection brightness so cyan/amber waves & grid stay 100% legible
            let refl_hdr = min(r_res.rgb, vec3<f32>(3.2)) * fres * atten * persp_w * u.rt_params.w;
            col = col + refl_hdr;
        }
    }

    return vec4<f32>(col, 1.0);
}

// ---------------------------------------------------------------- RT Meshes (Metallic Reflections + Hardware RT Shadows)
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
fn vs_mesh_rt(in: MeshIn) -> MeshOut {
    var o: MeshOut;
    o.clip = u.view_proj * vec4<f32>(in.pos.xyz, 1.0);
    o.world = in.pos.xyz;
    o.normal = in.normal.xyz;
    o.color = in.color;
    o.params = in.params;
    return o;
}

@fragment
fn fs_mesh_rt(in: MeshOut) -> @location(0) vec4<f32> {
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
    let metallic = in.params.w;
    var alpha = in.color.a;
    if (kind > 1.5) {
        alpha = alpha * ga;
    }

    // Hardware RT shadow on non-emissive solid & metallic hardware
    var sh = 1.0;
    if (in.params.x < 1.2) {
        sh = rt_shadow_soft(in.world, n, in.clip.xy);
    }
    var col = shade_mesh_surface(in.world, n, v, in.color.rgb, in.params, sh);

    // Hardware RT mirror reflections on brushed titanium / chrome hardware (pedestal, gimbal, chrome rings)
    if (metallic > 0.22) {
        let r_dir = normalize(reflect(-v, n));
        let r_res = rt_trace_radiance(in.world + n * 0.025, r_dir, 0.03, 20.0, false);
        let ndv = max(dot(n, v), 0.0);
        let f0 = mix(vec3<f32>(0.08), in.color.rgb * 1.35 + vec3<f32>(0.15), metallic);
        let fres = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - ndv, 4.0);
        col = col + min(r_res.rgb, vec3<f32>(4.0)) * fres * (0.38 + 0.52 * metallic) * u.rt_params.w;
    }

    return vec4<f32>(col, alpha);
}

// ---------------------------------------------------------------- RT Crystal Glass Sphere & Volumetrics
struct GlassOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_rayglass_rt(@builtin(vertex_index) vid: u32) -> GlassOut {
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

// Trace a refracted wavelength through a physical thin-walled optical crystal shell (R_out = gr, R_in = gr * 0.915).
// Preserves crystal-clear internal Bloch arrow legibility at center while producing true 3D RT rim refraction + dispersion!
fn trace_crystal_channel(p_enter: vec3<f32>, n_enter: vec3<f32>, d: vec3<f32>, center: vec3<f32>, gr: f32, ior: f32) -> vec3<f32> {
    let d1 = refract(d, n_enter, 1.0 / ior);
    let d1_n = select(d, normalize(d1), length(d1) > 0.001);
    let r_in = gr * 0.915;
    let oc1 = p_enter - center;
    let b1 = dot(oc1, d1_n);
    let c1 = dot(oc1, oc1) - r_in * r_in;
    let disc1 = b1 * b1 - c1;

    if (disc1 > 0.0) {
        // Ray crosses into the hollow inner cavity: refract back to air at inner wall!
        let t_in = max(-b1 - sqrt(disc1), 0.005);
        let p_in = p_enter + d1_n * t_in;
        let n_in = normalize(p_in - center);
        let d_cav_raw = refract(d1_n, -n_in, ior);
        let d_cav = select(d1_n, normalize(d_cav_raw), length(d_cav_raw) > 0.001);
        // Trace the real 3D scene inside & behind the sphere via Hardware RT Cores!
        return rt_trace_radiance(p_in + d_cav * 0.008, d_cav, 0.005, 28.0, false).rgb;
    } else {
        // Grazing rim ray travels inside the thick crystal glass lip -> exits outer sphere with prism dispersion!
        let t_exit = max(-2.0 * dot(oc1, d1_n), 0.01);
        let p_exit = p_enter + d1_n * t_exit;
        let n_exit = normalize(p_exit - center);
        let d_out_raw = refract(d1_n, -n_exit, ior);
        let d_out = select(reflect(d1_n, -n_exit), normalize(d_out_raw), length(d_out_raw) > 0.001);
        return rt_trace_radiance(p_exit + d_out * 0.012, d_out, 0.01, 28.0, false).rgb;
    }
}

@fragment
fn fs_rayglass_rt(in: GlassOut) -> FragGlass {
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

    // 2) Golden 180-deg Spin Echo pulse pane + Time-Slice glass lens (with Hardware RT Fresnel reflections!)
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
                    // Real hardware RT reflection off the glass Time-Slice disk
                    let pane_n = vec3<f32>(select(1.0, -1.0, d.x > 0.0), 0.0, 0.0);
                    let r_pane = normalize(reflect(d, pane_n));
                    let pane_refl = rt_trace_radiance(h + pane_n * 0.02, r_pane, 0.02, 16.0, true);
                    let pfres = mix(0.04, 0.32, pow(1.0 - abs(d.x), 3.0));
                    var rgb = vec3<f32>(0.1, 0.55, 1.0) * (rim * 2.2 + radar + unit)
                        + vec3<f32>(1.0, 0.6, 0.1) * cross_a + vec3<f32>(0.1, 0.6, 1.0) * cross_c
                        + vec3<f32>(0.6, 0.4, 1.0) * vring;
                    if (pane_refl.w > 0.0) {
                        rgb = rgb + min(pane_refl.rgb, vec3<f32>(2.5)) * pfres * 0.45 * u.rt_params.w;
                    }
                    rgb = rgb * (1.0 + hover * 1.5);
                    let al = 0.055 + 0.04 * hover + rim * 0.7 + radar + cross_a + cross_c + vring + unit + pfres * 0.18;
                    acc = over(acc, rgb / max(al, 0.05) * min(al, 1.0), min(al, 0.85));
                    if (t < nearest) {
                        nearest = t;
                        near_pt = h;
                    }
                }
            }
        }
    }

    // 3) Crystal Bloch Sphere — TRUE HARDWARE RAY-TRACED REFLECTION + RGB DISPERSION REFRACTION!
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
                let ndv = max(dot(n, vv), 0.0);
                let fres = 0.04 + 0.96 * pow(1.0 - ndv, 4.2);

                let key = normalize(vec3<f32>(0.5, 0.85, 0.6));
                let hv = normalize(key + vv);
                let spec = pow(max(dot(n, hv), 0.0), 140.0);

                // Etched precision graduations on the crystal dome
                let eq = exp(-pow(n.y / 0.016, 2.0));
                let ang = atan2(n.z, n.x);
                let md = abs(fract(ang / (PI * 0.25) + 0.5) - 0.5) * (PI * 0.25) * sqrt(max(1.0 - n.y * n.y, 0.0));
                let meridian = exp(-pow(md / 0.012, 2.0)) * 0.22;
                let lat = exp(-pow((abs(n.y) - 0.5) / 0.012, 2.0)) * 0.18;

                // Polar shockwaves from shot collapses
                let thn = acos(clamp(n.y, -1.0, 1.0));
                let ths = acos(clamp(-n.y, -1.0, 1.0));
                let an = u.fx_params.x;
                let as_ = u.fx_params.y;
                let wn = exp(-pow((thn - an * 0.9) / 0.07, 2.0)) * max(1.0 - an / 1.6, 0.0) * step(an, 1.6);
                let ws = exp(-pow((ths - as_ * 0.9) / 0.07, 2.0)) * max(1.0 - as_ / 1.6, 0.0) * step(as_, 1.6);
                let polen = exp(-thn * thn * 40.0) * 0.9;
                let poles = exp(-ths * ths * 40.0) * 0.9;

                // A) True 3D Hardware RT Fresnel Reflection off the outer crystal dome!
                let refl_dir = normalize(reflect(d, n));
                let rt_refl = rt_trace_radiance(p + n * 0.012, refl_dir, 0.01, 28.0, false).rgb;

                // B) True 3D Hardware RT Refraction through the hollow crystal shell (with RGB prism dispersion near rim!)
                let rim_factor = smoothstep(0.18, 0.85, 1.0 - ndv);
                var refr_col = vec3<f32>(0.0);
                if (rim_factor > 0.12) {
                    // Full 3-wavelength RGB chromatic dispersion on the curved crystal rim!
                    let r_ch = trace_crystal_channel(p, n, d, c, rr, 1.44).r;
                    let g_ch = trace_crystal_channel(p, n, d, c, rr, 1.48).g;
                    let b_ch = trace_crystal_channel(p, n, d, c, rr, 1.53).b;
                    refr_col = vec3<f32>(r_ch, g_ch, b_ch) * vec3<f32>(0.95, 0.98, 1.04);
                } else {
                    // Center of crystal dome: single clean optical ray (preserves razor-sharp internal Bloch arrow!)
                    refr_col = trace_crystal_channel(p, n, d, c, rr, 1.48) * vec3<f32>(0.96, 0.99, 1.03);
                }

                // Also blend any glowing collapse particles from preglass_tex inside the crystal sphere!
                let base_uv = vec2<f32>(in.ndc.x * 0.5 + 0.5, 0.5 - in.ndc.y * 0.5);
                let full_uv = clamp(u.vp_uv_rect.xy + base_uv * u.vp_uv_rect.zw, vec2<f32>(0.001), vec2<f32>(0.999));
                let pre_hdr = textureSampleLevel(preglass_tex, preglass_samp, full_uv, 0.0).rgb;
                // Take max with subtle particle/ribbon luminance so GPU sparks inside the glass always shine through!
                let interior_col = max(refr_col, pre_hdr * 0.86);

                let etched = vec3<f32>(0.24, 0.62, 1.0) * (eq * 2.1 + meridian + lat)
                    + vec3<f32>(1.0) * spec * 1.65
                    + vec3<f32>(0.1, 0.82, 1.0) * (wn * 1.55 + polen * 0.48)
                    + vec3<f32>(1.0, 0.25, 0.42) * (ws * 1.55 + poles * 0.48);

                let crystal_rgb = mix(interior_col, min(rt_refl, vec3<f32>(4.5)) * vec3<f32>(0.85, 0.94, 1.06) + vec3<f32>(0.18, 0.48, 0.95) * fres * 0.55, clamp(fres * 0.88 * u.rt_params.w, 0.04, 0.88)) + etched;
                let surf_al = clamp(0.68 + fres * 0.30 + eq * 0.4 + wn + ws, 0.0, 0.98);
                acc = over(acc, crystal_rgb, surf_al * ga);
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
