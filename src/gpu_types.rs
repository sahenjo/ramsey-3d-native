use bytemuck::{Pod, Zeroable};

pub const ENSEMBLE_PARTICLE_COUNT: u32 = 24_576;
pub const COLLAPSE_PARTICLE_COUNT: u32 = 8_192;
pub const TOTAL_PARTICLE_COUNT: u32 = ENSEMBLE_PARTICLE_COUNT + COLLAPSE_PARTICLE_COUNT;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SceneUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    /// [eye.x, eye.y, eye.z, ortho_blend]
    pub cam_pos_ortho: [f32; 4],
    /// [fwd.x, fwd.y, fwd.z, app_time_sec]
    pub cam_forward_time: [f32; 4],
    /// [right.x, right.y, right.z, aspect]
    pub cam_right_aspect: [f32; 4],
    /// [up.x, up.y, up.z, dt]
    pub cam_up_dt: [f32; 4],
    /// [phase, current_t, contrast, t2_star]
    pub phys_params: [f32; 4],
    /// [use_decay(0/1), basis(0=cos,1=sin,2=z), hide_phase(0/1), globe_alpha]
    pub flags_alpha: [f32; 4],
    /// [globe_center.x, globe_center.y, globe_center.z, globe_radius]
    pub globe_geom: [f32; 4],
    /// [tunnel_u_start, tunnel_u_scale, helix_radius, wall_offset]
    pub tunnel_geom: [f32; 4],
    /// [bloch_x, bloch_y, bloch_z, step_tau_cutoff]
    pub bloch_state: [f32; 4],
    /// [north_shock_age, south_shock_age, hover_kind(0=none,1=arrow,2=slice), bloom_strength]
    pub fx_params: [f32; 4],
    /// [cos_spot.x, cos_spot.y, cos_spot.z, cos_spot_intensity]
    pub cos_hotspot: [f32; 4],
    /// [sin_spot.x, sin_spot.y, sin_spot.z, sin_spot_intensity]
    pub sin_hotspot: [f32; 4],
    /// [noise_kind (0=Markovian, 1=QuasiStatic 1/f), echo_enabled (0/1), echo_tau, t1_inv (0.0 if off)]
    pub echo_t1_params: [f32; 4],
    /// [vp_x/full_w, vp_y/full_h, vp_w/full_w, vp_h/full_h] for exact Snell glass refraction UV mapping
    pub vp_uv_rect: [f32; 4],
    /// [rt_enabled(0/1), rt_quality(1=Balanced,2=Ultra), frame_index, rt_reflection_gain]
    pub rt_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ComputeSpawnUniforms {
    /// [origin.x, origin.y, origin.z, total_to_spawn]
    pub burst_origin_count: [f32; 4],
    /// [zero_count, ring_cursor_start, frame_seed, show_particles(0/1)]
    pub burst_split_seed: [f32; 4],
}

/// 48-byte, 16-byte aligned wall vertex shared across Raster, Vulkan BLAS, and WGSL RT storage buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct WallVertex {
    /// xyz = world position, w = wall_kind (0.0 = Cosine Floor, 1.0 = Sine Back Wall)
    pub pos: [f32; 4],
    /// xyz = world normal, w = 0.0
    pub normal: [f32; 4],
    /// [tau, p, 0.0, 0.0]
    pub uv: [f32; 4],
}

/// 64-byte, 16-byte aligned mesh vertex shared across Raster, Vulkan BLAS, and WGSL RT storage buffer.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    /// xyz = world position, w = 1.0
    pub pos: [f32; 4],
    /// xyz = world normal, w = 0.0
    pub normal: [f32; 4],
    pub color: [f32; 4],
    /// [emissive_gain, tau_param (-1.0 if N/A), kind (0=solid/metal, 1=plasma_tube, 2=globe_part), metallic]
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RibbonVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
    /// [edge_v in [-1, 1], along_u, hdr_glow, dash_freq (0 = solid, >0 = dashed/pulsed)]
    pub uv_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct GpuParticle {
    /// Ensemble: [x, y, z, tau]; Collapse: [x, y, z, age_0_to_1]
    pub pos_age: [f32; 4],
    /// Ensemble: [vx, vy, vz, phase_noise]; Collapse: [start_x, start_y, start_z, speed]
    pub vel_life: [f32; 4],
    /// [r, g, b, kind_or_target] (Ensemble: alpha_seed; Collapse: +1.0 for |0> North, -1.0 for |1> South, 0.0 inactive)
    pub color_kind: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct BloomUniforms {
    /// [texel_w, texel_h, mip_level, bloom_intensity_or_threshold]
    pub params: [f32; 4],
}
