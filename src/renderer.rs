use crate::camera::CameraState;
use crate::geometry::SceneGeometry;
use crate::gpu_types::{
    BloomUniforms, ComputeSpawnUniforms, GpuParticle, MeshVertex, RibbonVertex, SceneUniforms,
    WallVertex, COLLAPSE_PARTICLE_COUNT, TOTAL_PARTICLE_COUNT,
};
use crate::physics::{coords, AppState, Basis};
use bytemuck::Zeroable;
use std::fs::File;
use std::io::BufWriter;
use std::mem::size_of;
use std::num::NonZeroU64;
use std::path::Path;
use wgpu::util::DeviceExt;

const MSAA_SAMPLES: u32 = 4;
const BLOOM_MIP_COUNT: usize = 5;
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const IDENTITY_3X4: [f32; 12] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];

const WALL_ATTRS: [wgpu::VertexAttribute; 3] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 16,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 32,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x4,
    },
];

const MESH_ATTRS: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 16,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 32,
        shader_location: 2,
        format: wgpu::VertexFormat::Float32x4,
    },
    wgpu::VertexAttribute {
        offset: 48,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32x4,
    },
];

fn wall_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<WallVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &WALL_ATTRS,
    }
}

fn mesh_vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: size_of::<MeshVertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &MESH_ATTRS,
    }
}

struct HardwareRtState {
    mesh_blas: wgpu::Blas,
    mesh_blas_vcap: u32,
    mesh_blas_icap: u32,
    wall_blas: wgpu::Blas,
    wall_blas_vcap: u32,
    wall_blas_icap: u32,
    tlas: wgpu::Tlas,
    rt_bgl: wgpu::BindGroupLayout,
    rt_bg: wgpu::BindGroup,
    backdrop_rt_pipeline: wgpu::RenderPipeline,
    wall_rt_pipeline: wgpu::RenderPipeline,
    mesh_rt_pipeline: wgpu::RenderPipeline,
    rayglass_rt_pipeline: wgpu::RenderPipeline,
}

impl HardwareRtState {
    fn create_blas(
        device: &wgpu::Device,
        label: &'static str,
        vcap: u32,
        icap: u32,
    ) -> wgpu::Blas {
        device.create_blas(
            &wgpu::CreateBlasDescriptor {
                label: Some(label),
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            },
            wgpu::BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: vcap.max(3),
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some((icap.max(3) + 2) / 3 * 3),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                }],
            },
        )
    }

    fn make_bind_group(
        device: &wgpu::Device,
        rt_bgl: &wgpu::BindGroupLayout,
        tlas: &wgpu::Tlas,
        mesh_vbuf: &wgpu::Buffer,
        mesh_ibuf: &wgpu::Buffer,
        wall_vbuf: &wgpu::Buffer,
        wall_ibuf: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("hardware_rt_bg"),
            layout: rt_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: tlas.as_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: mesh_vbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: mesh_ibuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wall_vbuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wall_ibuf.as_entire_binding(),
                },
            ],
        })
    }
}

struct HdrTargets {
    width: u32,
    height: u32,
    msaa_hdr_view: wgpu::TextureView,
    msaa_depth_view: wgpu::TextureView,
    resolved_hdr_tex: wgpu::Texture,
    resolved_hdr_view: wgpu::TextureView,
    preglass_hdr_tex: wgpu::Texture,
    rayglass_bg: wgpu::BindGroup,
    bloom_views: Vec<wgpu::TextureView>,
    bloom_sizes: Vec<[u32; 2]>,
    downsample_bgs: Vec<wgpu::BindGroup>,
    upsample_bgs: Vec<wgpu::BindGroup>,
    tonemap_bg: wgpu::BindGroup,
}

struct GrowableBuffer {
    buffer: wgpu::Buffer,
    capacity_bytes: u64,
    usage: wgpu::BufferUsages,
    label: &'static str,
}

impl GrowableBuffer {
    fn new(device: &wgpu::Device, initial_bytes: u64, usage: wgpu::BufferUsages, label: &'static str) -> Self {
        let cap = initial_bytes.max(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: cap,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            capacity_bytes: cap,
            usage,
            label,
        }
    }

    fn upload<T: bytemuck::Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, data: &[T]) -> (u32, bool) {
        if data.is_empty() {
            return (0, false);
        }
        let bytes = bytemuck::cast_slice(data);
        let needed = bytes.len() as u64;
        let mut reallocated = false;
        if needed > self.capacity_bytes {
            let new_cap = (needed * 2).next_power_of_two().max(512);
            self.buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(self.label),
                size: new_cap,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.capacity_bytes = new_cap;
            reallocated = true;
        }
        queue.write_buffer(&self.buffer, 0, bytes);
        (data.len() as u32, reallocated)
    }
}

#[allow(dead_code)]
pub struct GpuRenderer {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub gpu_name: String,
    pub rt_supported: bool,
    pub base_format: wgpu::TextureFormat,
    pub srgb_format: wgpu::TextureFormat,

    scene_uniform_buf: wgpu::Buffer,
    spawn_uniform_buf: wgpu::Buffer,
    particle_buf: wgpu::Buffer,
    collapse_ring_cursor: u32,
    frame_counter: u32,

    scene_bgl: wgpu::BindGroupLayout,
    scene_bg: wgpu::BindGroup,
    particle_render_bgl: wgpu::BindGroupLayout,
    particle_render_bg: wgpu::BindGroup,
    compute_bgl: wgpu::BindGroupLayout,
    compute_bg: wgpu::BindGroup,
    rayglass_bgl: wgpu::BindGroupLayout,
    bloom_bgl: wgpu::BindGroupLayout,
    tonemap_bgl: wgpu::BindGroupLayout,

    bloom_down_ubufs: Vec<wgpu::Buffer>,
    bloom_up_ubufs: Vec<wgpu::Buffer>,
    tonemap_ubuf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,

    compute_pipeline: wgpu::ComputePipeline,
    backdrop_pipeline: wgpu::RenderPipeline,
    wall_pipeline: wgpu::RenderPipeline,
    mesh_pipeline: wgpu::RenderPipeline,
    ribbon_pipeline: wgpu::RenderPipeline,
    rayglass_pipeline: wgpu::RenderPipeline,
    particle_pipeline: wgpu::RenderPipeline,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,

    wall_vbuf: GrowableBuffer,
    wall_ibuf: GrowableBuffer,
    wall_vert_count: u32,
    wall_index_count: u32,
    mesh_vbuf: GrowableBuffer,
    mesh_ibuf: GrowableBuffer,
    mesh_vert_count: u32,
    mesh_index_count: u32,
    ribbon_vbuf: GrowableBuffer,
    ribbon_ibuf: GrowableBuffer,
    ribbon_index_count: u32,

    rt: Option<HardwareRtState>,
    targets: HdrTargets,
    pub egui_renderer: egui_wgpu::Renderer,
    pub geometry: SceneGeometry,
}

impl GpuRenderer {
    pub fn new(
        compatible_surface: Option<&wgpu::Surface<'_>>,
        existing_instance: Option<wgpu::Instance>,
        initial_width: u32,
        initial_height: u32,
    ) -> Self {
        let instance = existing_instance.unwrap_or_else(|| {
            wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            })
        });

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .expect("Failed to acquire high-performance GPU adapter");

        let info = adapter.get_info();
        let rt_supported = adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_RAY_QUERY);
        let gpu_name = format!(
            "{} ({:?}{})",
            info.name,
            info.backend,
            if rt_supported { " · Hardware RT" } else { "" }
        );

        let (req_features, exp_features) = if rt_supported {
            (
                wgpu::Features::EXPERIMENTAL_RAY_QUERY,
                unsafe { wgpu::ExperimentalFeatures::enabled() },
            )
        } else {
            (
                wgpu::Features::empty(),
                wgpu::ExperimentalFeatures::disabled(),
            )
        };

        let req_limits = if rt_supported {
            adapter.limits()
        } else {
            wgpu::Limits::default()
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("RTX_5070Ti_Ramsey_Device"),
            required_features: req_features,
            required_limits: req_limits,
            experimental_features: exp_features,
            ..Default::default()
        }))
        .expect("Failed to create wgpu Device");

        let raw_format = if let Some(surf) = compatible_surface {
            let caps = surf.get_capabilities(&adapter);
            caps.formats
                .iter()
                .copied()
                .find(|f| {
                    matches!(
                        f.remove_srgb_suffix(),
                        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                    )
                })
                .unwrap_or(caps.formats[0])
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let base_format = raw_format.remove_srgb_suffix();
        let srgb_format = base_format.add_srgb_suffix();

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("ramsey_rtx_shaders"),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                "shaders.wgsl"
            ))),
        });

        let scene_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene_uniform_buf"),
            size: size_of::<SceneUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let spawn_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spawn_uniform_buf"),
            size: size_of::<ComputeSpawnUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let zero_particles = vec![GpuParticle::zeroed(); TOTAL_PARTICLE_COUNT as usize];
        let particle_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("gpu_particles_storage"),
            contents: bytemuck::cast_slice(&zero_particles),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let scene_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX
                    | wgpu::ShaderStages::FRAGMENT
                    | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(size_of::<SceneUniforms>() as u64),
                },
                count: None,
            }],
        });

        let scene_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene_bg"),
            layout: &scene_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: scene_uniform_buf.as_entire_binding(),
            }],
        });

        let particle_render_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particle_render_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(size_of::<SceneUniforms>() as u64),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(size_of::<GpuParticle>() as u64),
                        },
                        count: None,
                    },
                ],
            });

        let particle_render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle_render_bg"),
            layout: &particle_render_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
            ],
        });

        let compute_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("compute_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<SceneUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<GpuParticle>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<ComputeSpawnUniforms>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let compute_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("compute_bg"),
            layout: &compute_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: particle_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: spawn_uniform_buf.as_entire_binding(),
                },
            ],
        });

        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<BloomUniforms>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<BloomUniforms>() as u64),
                    },
                    count: None,
                },
            ],
        });

        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("hdr_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let bloom_down_ubufs: Vec<wgpu::Buffer> = (0..BLOOM_MIP_COUNT)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("bloom_down_ubuf"),
                    size: size_of::<BloomUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let bloom_up_ubufs: Vec<wgpu::Buffer> = (0..(BLOOM_MIP_COUNT - 1))
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("bloom_up_ubuf"),
                    size: size_of::<BloomUniforms>() as u64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();

        let tonemap_ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tonemap_ubuf"),
            size: size_of::<BloomUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Pipelines
        let compute_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compute_pl_layout"),
            bind_group_layouts: &[Some(&compute_bgl)],
            immediate_size: 0,
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cs_particles_pipeline"),
            layout: Some(&compute_pl_layout),
            module: &shader,
            entry_point: Some("cs_particles"),
            compilation_options: Default::default(),
            cache: None,
        });

        let rayglass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rayglass_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(size_of::<SceneUniforms>() as u64),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let scene_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_pl_layout"),
            bind_group_layouts: &[Some(&scene_bgl)],
            immediate_size: 0,
        });

        let rayglass_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rayglass_pl_layout"),
            bind_group_layouts: &[Some(&rayglass_bgl)],
            immediate_size: 0,
        });

        let particle_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle_pl_layout"),
            bind_group_layouts: &[Some(&particle_render_bgl)],
            immediate_size: 0,
        });

        let bloom_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom_pl_layout"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });

        let tonemap_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap_pl_layout"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let msaa_state = wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        };

        let backdrop_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("backdrop_pipeline"),
            layout: Some(&scene_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_backdrop"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_backdrop"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let wall_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("wall_pipeline"),
            layout: Some(&scene_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_wall"),
                buffers: &[Some(wall_vertex_layout())],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_wall"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let alpha_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mesh_pipeline"),
            layout: Some(&scene_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(mesh_vertex_layout())],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(alpha_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let ribbon_vlayout = wgpu::VertexBufferLayout {
            array_stride: size_of::<RibbonVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 28,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let ribbon_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ribbon_pipeline"),
            layout: Some(&scene_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_ribbon"),
                buffers: &[Some(ribbon_vlayout)],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_ribbon"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let rayglass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("rayglass_pipeline"),
            layout: Some(&rayglass_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_rayglass"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_rayglass"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(alpha_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particle_pipeline"),
            layout: Some(&particle_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_particle"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: msaa_state,
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_particle"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let bloom_down_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom_down_pipeline"),
            layout: Some(&bloom_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_post"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bloom_downsample"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let bloom_up_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("bloom_up_pipeline"),
            layout: Some(&bloom_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_post"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_bloom_upsample"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap_pipeline"),
            layout: Some(&tonemap_pl_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_post"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_tonemap"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: srgb_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let rt_v_extra = if rt_supported {
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::BLAS_INPUT
        } else {
            wgpu::BufferUsages::empty()
        };
        let wall_vbuf = GrowableBuffer::new(
            &device,
            16 * 1024,
            wgpu::BufferUsages::VERTEX | rt_v_extra,
            "wall_vbuf",
        );
        let wall_ibuf = GrowableBuffer::new(
            &device,
            8 * 1024,
            wgpu::BufferUsages::INDEX | rt_v_extra,
            "wall_ibuf",
        );
        let mesh_vbuf = GrowableBuffer::new(
            &device,
            4 * 1024 * 1024,
            wgpu::BufferUsages::VERTEX | rt_v_extra,
            "mesh_vbuf",
        );
        let mesh_ibuf = GrowableBuffer::new(
            &device,
            2 * 1024 * 1024,
            wgpu::BufferUsages::INDEX | rt_v_extra,
            "mesh_ibuf",
        );

        let rt = if rt_supported {
            let rt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("ramsey_rtx_hardware_rt_shaders"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed(include_str!(
                    "rt_shaders.wgsl"
                ))),
            });

            let rt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("hardware_rt_bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::AccelerationStructure {
                            vertex_return: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

            let scene_rt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("scene_rt_pl_layout"),
                bind_group_layouts: &[Some(&scene_bgl), Some(&rt_bgl)],
                immediate_size: 0,
            });
            let rayglass_rt_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("rayglass_rt_pl_layout"),
                bind_group_layouts: &[Some(&rayglass_bgl), Some(&rt_bgl)],
                immediate_size: 0,
            });

            let backdrop_rt_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("backdrop_rt_pipeline"),
                    layout: Some(&scene_rt_pl),
                    vertex: wgpu::VertexState {
                        module: &rt_shader,
                        entry_point: Some("vs_backdrop_rt"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::Always),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: msaa_state,
                    fragment: Some(wgpu::FragmentState {
                        module: &rt_shader,
                        entry_point: Some("fs_backdrop_rt"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                });

            let wall_rt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("wall_rt_pipeline"),
                layout: Some(&scene_rt_pl),
                vertex: wgpu::VertexState {
                    module: &rt_shader,
                    entry_point: Some("vs_wall_rt"),
                    buffers: &[Some(wall_vertex_layout())],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                fragment: Some(wgpu::FragmentState {
                    module: &rt_shader,
                    entry_point: Some("fs_wall_rt"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            });

            let mesh_rt_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("mesh_rt_pipeline"),
                layout: Some(&scene_rt_pl),
                vertex: wgpu::VertexState {
                    module: &rt_shader,
                    entry_point: Some("vs_mesh_rt"),
                    buffers: &[Some(mesh_vertex_layout())],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: msaa_state,
                fragment: Some(wgpu::FragmentState {
                    module: &rt_shader,
                    entry_point: Some("fs_mesh_rt"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(alpha_blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            });

            let rayglass_rt_pipeline =
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some("rayglass_rt_pipeline"),
                    layout: Some(&rayglass_rt_pl),
                    vertex: wgpu::VertexState {
                        module: &rt_shader,
                        entry_point: Some("vs_rayglass_rt"),
                        buffers: &[],
                        compilation_options: Default::default(),
                    },
                    primitive: wgpu::PrimitiveState::default(),
                    depth_stencil: Some(wgpu::DepthStencilState {
                        format: DEPTH_FORMAT,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(wgpu::CompareFunction::LessEqual),
                        stencil: Default::default(),
                        bias: Default::default(),
                    }),
                    multisample: msaa_state,
                    fragment: Some(wgpu::FragmentState {
                        module: &rt_shader,
                        entry_point: Some("fs_rayglass_rt"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: HDR_FORMAT,
                            blend: Some(alpha_blend),
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: Default::default(),
                    }),
                    multiview_mask: None,
                    cache: None,
                });

            let mesh_blas_vcap = 80_000u32;
            let mesh_blas_icap = 260_000u32;
            let wall_blas_vcap = 64u32;
            let wall_blas_icap = 96u32;
            let mesh_blas =
                HardwareRtState::create_blas(&device, "mesh_blas", mesh_blas_vcap, mesh_blas_icap);
            let wall_blas =
                HardwareRtState::create_blas(&device, "wall_blas", wall_blas_vcap, wall_blas_icap);
            let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
                label: Some("scene_tlas"),
                max_instances: 2,
                flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: wgpu::AccelerationStructureUpdateMode::Build,
            });
            let rt_bg = HardwareRtState::make_bind_group(
                &device,
                &rt_bgl,
                &tlas,
                &mesh_vbuf.buffer,
                &mesh_ibuf.buffer,
                &wall_vbuf.buffer,
                &wall_ibuf.buffer,
            );
            Some(HardwareRtState {
                mesh_blas,
                mesh_blas_vcap,
                mesh_blas_icap,
                wall_blas,
                wall_blas_vcap,
                wall_blas_icap,
                tlas,
                rt_bgl,
                rt_bg,
                backdrop_rt_pipeline,
                wall_rt_pipeline,
                mesh_rt_pipeline,
                rayglass_rt_pipeline,
            })
        } else {
            None
        };

        let targets = Self::create_hdr_targets(
            &device,
            initial_width.max(64),
            initial_height.max(64),
            &scene_uniform_buf,
            &rayglass_bgl,
            &bloom_bgl,
            &tonemap_bgl,
            &linear_sampler,
            &bloom_down_ubufs,
            &bloom_up_ubufs,
            &tonemap_ubuf,
        );

        let egui_renderer =
            egui_wgpu::Renderer::new(&device, base_format, egui_wgpu::RendererOptions::default());

        Self {
            instance,
            adapter,
            device: device.clone(),
            queue,
            gpu_name,
            rt_supported,
            base_format,
            srgb_format,
            scene_uniform_buf,
            spawn_uniform_buf,
            particle_buf,
            collapse_ring_cursor: 0,
            frame_counter: 0,
            scene_bgl,
            scene_bg,
            particle_render_bgl,
            particle_render_bg,
            compute_bgl,
            compute_bg,
            rayglass_bgl,
            bloom_bgl,
            tonemap_bgl,
            bloom_down_ubufs,
            bloom_up_ubufs,
            tonemap_ubuf,
            linear_sampler,
            compute_pipeline,
            backdrop_pipeline,
            wall_pipeline,
            mesh_pipeline,
            ribbon_pipeline,
            rayglass_pipeline,
            particle_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            tonemap_pipeline,
            wall_vbuf,
            wall_ibuf,
            wall_vert_count: 0,
            wall_index_count: 0,
            mesh_vbuf,
            mesh_ibuf,
            mesh_vert_count: 0,
            mesh_index_count: 0,
            ribbon_vbuf: GrowableBuffer::new(&device, 64 * 1024, wgpu::BufferUsages::VERTEX, "ribbon_vbuf"),
            ribbon_ibuf: GrowableBuffer::new(&device, 32 * 1024, wgpu::BufferUsages::INDEX, "ribbon_ibuf"),
            ribbon_index_count: 0,
            rt,
            targets,
            egui_renderer,
            geometry: SceneGeometry::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn create_hdr_targets(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        scene_ubuf: &wgpu::Buffer,
        rayglass_bgl: &wgpu::BindGroupLayout,
        bloom_bgl: &wgpu::BindGroupLayout,
        tonemap_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        down_ubufs: &[wgpu::Buffer],
        up_ubufs: &[wgpu::Buffer],
        tonemap_ubuf: &wgpu::Buffer,
    ) -> HdrTargets {
        let width = width.max(64);
        let height = height.max(64);
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let msaa_hdr = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa_hdr"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let msaa_depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("msaa_depth"),
            size,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let resolved_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("resolved_hdr"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let preglass_hdr_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("preglass_hdr"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let msaa_hdr_view = msaa_hdr.create_view(&Default::default());
        let msaa_depth_view = msaa_depth.create_view(&Default::default());
        let resolved_hdr_view = resolved_hdr_tex.create_view(&Default::default());
        let preglass_hdr_view = preglass_hdr_tex.create_view(&Default::default());

        let rayglass_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rayglass_bg"),
            layout: rayglass_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&preglass_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });

        let mut bloom_views = Vec::with_capacity(BLOOM_MIP_COUNT);
        let mut bloom_sizes = Vec::with_capacity(BLOOM_MIP_COUNT);
        let mut mw = (width / 2).max(2);
        let mut mh = (height / 2).max(2);
        for i in 0..BLOOM_MIP_COUNT {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("bloom_mip_{i}")),
                size: wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            bloom_views.push(tex.create_view(&Default::default()));
            bloom_sizes.push([mw, mh]);
            mw = (mw / 2).max(2);
            mh = (mh / 2).max(2);
        }

        let mut downsample_bgs = Vec::with_capacity(BLOOM_MIP_COUNT);
        for i in 0..BLOOM_MIP_COUNT {
            let src_view = if i == 0 {
                &resolved_hdr_view
            } else {
                &bloom_views[i - 1]
            };
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bloom_down_bg_{i}")),
                layout: bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: down_ubufs[i].as_entire_binding(),
                    },
                ],
            });
            downsample_bgs.push(bg);
        }

        // Upsample from mip[i+1] -> mip[i] for i = (BLOOM_MIP_COUNT - 2) down to 0
        let mut upsample_bgs = Vec::with_capacity(BLOOM_MIP_COUNT - 1);
        for i in 0..(BLOOM_MIP_COUNT - 1) {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("bloom_up_bg_{i}")),
                layout: bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&bloom_views[i + 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: up_ubufs[i].as_entire_binding(),
                    },
                ],
            });
            upsample_bgs.push(bg);
        }

        let tonemap_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("tonemap_bg"),
            layout: tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolved_hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&bloom_views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tonemap_ubuf.as_entire_binding(),
                },
            ],
        });

        HdrTargets {
            width,
            height,
            msaa_hdr_view,
            msaa_depth_view,
            resolved_hdr_tex,
            resolved_hdr_view,
            preglass_hdr_tex,
            rayglass_bg,
            bloom_views,
            bloom_sizes,
            downsample_bgs,
            upsample_bgs,
            tonemap_bg,
        }
    }

    pub fn ensure_size(&mut self, width: u32, height: u32) {
        let w = width.max(64);
        let h = height.max(64);
        if self.targets.width != w || self.targets.height != h {
            self.targets = Self::create_hdr_targets(
                &self.device,
                w,
                h,
                &self.scene_uniform_buf,
                &self.rayglass_bgl,
                &self.bloom_bgl,
                &self.tonemap_bgl,
                &self.linear_sampler,
                &self.bloom_down_ubufs,
                &self.bloom_up_ubufs,
                &self.tonemap_ubuf,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        state: &mut AppState,
        cam: &CameraState,
        dt: f32,
        viewport_3d_px: [f32; 4], // [x, y, w, h] in physical pixels
        target_srgb_view: &wgpu::TextureView,
        target_base_view: &wgpu::TextureView,
        egui_paint_jobs: &[egui::ClippedPrimitive],
        egui_textures_delta: &egui::TexturesDelta,
        screen_desc: &egui_wgpu::ScreenDescriptor,
    ) {
        let full_w = screen_desc.size_in_pixels[0].max(64);
        let full_h = screen_desc.size_in_pixels[1].max(64);
        self.ensure_size(full_w, full_h);

        let vp_w = viewport_3d_px[2].max(64.0);
        let vp_h = viewport_3d_px[3].max(64.0);
        let aspect = vp_w / vp_h;

        let hud_bias = if state.hud_minimized { 0.04 } else { 0.24 };
        let (right, up, forward, eye) = cam.basis(hud_bias);
        let (view_proj, inv_view_proj) = cam.view_proj_and_inv(aspect, state.hud_minimized);

        // Rebuild dynamic 3D geometry & upload buffers
        self.geometry.rebuild(state, cam);
        let (wv_cnt, wv_re) = self
            .wall_vbuf
            .upload(&self.device, &self.queue, &self.geometry.wall_verts);
        let (wi_cnt, wi_re) = self
            .wall_ibuf
            .upload(&self.device, &self.queue, &self.geometry.wall_indices);
        self.wall_vert_count = wv_cnt;
        self.wall_index_count = wi_cnt;

        let (mv_cnt, mv_re) = self
            .mesh_vbuf
            .upload(&self.device, &self.queue, &self.geometry.mesh_verts);
        let (mi_cnt, mi_re) = self
            .mesh_ibuf
            .upload(&self.device, &self.queue, &self.geometry.mesh_indices);
        self.mesh_vert_count = mv_cnt;
        self.mesh_index_count = mi_cnt;

        let _ = self
            .ribbon_vbuf
            .upload(&self.device, &self.queue, &self.geometry.ribbon_verts);
        let (ri_cnt, _) = self
            .ribbon_ibuf
            .upload(&self.device, &self.queue, &self.geometry.ribbon_indices);
        self.ribbon_index_count = ri_cnt;

        let use_rt = self.rt_supported && state.ray_tracing && self.rt.is_some();
        if let Some(rt) = self.rt.as_mut() {
            if wv_re || wi_re || mv_re || mi_re {
                rt.rt_bg = HardwareRtState::make_bind_group(
                    &self.device,
                    &rt.rt_bgl,
                    &rt.tlas,
                    &self.mesh_vbuf.buffer,
                    &self.mesh_ibuf.buffer,
                    &self.wall_vbuf.buffer,
                    &self.wall_ibuf.buffer,
                );
            }
            if use_rt {
                if self.mesh_vert_count > rt.mesh_blas_vcap
                    || self.mesh_index_count > rt.mesh_blas_icap
                {
                    rt.mesh_blas_vcap = (self.mesh_vert_count * 3 / 2).max(rt.mesh_blas_vcap);
                    rt.mesh_blas_icap = ((self.mesh_index_count * 3 / 2 + 2) / 3 * 3)
                        .max(rt.mesh_blas_icap);
                    rt.mesh_blas = HardwareRtState::create_blas(
                        &self.device,
                        "mesh_blas",
                        rt.mesh_blas_vcap,
                        rt.mesh_blas_icap,
                    );
                }
                if self.wall_vert_count > rt.wall_blas_vcap
                    || self.wall_index_count > rt.wall_blas_icap
                {
                    rt.wall_blas_vcap = (self.wall_vert_count * 2).max(rt.wall_blas_vcap);
                    rt.wall_blas_icap = ((self.wall_index_count * 2 + 2) / 3 * 3)
                        .max(rt.wall_blas_icap);
                    rt.wall_blas = HardwareRtState::create_blas(
                        &self.device,
                        "wall_blas",
                        rt.wall_blas_vcap,
                        rt.wall_blas_icap,
                    );
                }
                rt.tlas[0] = if self.mesh_vert_count >= 3 && self.mesh_index_count >= 3 {
                    Some(wgpu::TlasInstance::new(&rt.mesh_blas, IDENTITY_3X4, 0, 0xFF))
                } else {
                    None
                };
                rt.tlas[1] = if self.wall_vert_count >= 3 && self.wall_index_count >= 3 {
                    Some(wgpu::TlasInstance::new(&rt.wall_blas, IDENTITY_3X4, 1, 0xFF))
                } else {
                    None
                };
            }
        }

        let sb = state.compute_step_bloch();
        let slice_tau = if state.selected_step <= 3 {
            sb.tau
        } else {
            state.t
        };
        let p_cos_now = state.true_prob(Basis::Cos, slice_tau);
        let p_sin_now = state.true_prob(Basis::Sin, slice_tau);
        let cos_spot_pos = coords::prob_to_cosine_floor(slice_tau, p_cos_now, 0.0);
        let sin_spot_pos = coords::prob_to_sine_wall(slice_tau, p_sin_now, 0.0);
        let (cos_spot_i, sin_spot_i) = if state.hide_phase {
            (0.0, 0.0)
        } else {
            match state.basis {
                Basis::Cos => (1.0, 0.35),
                Basis::Sin => (0.35, 1.0),
                Basis::Z => (0.45, 0.45),
            }
        };

        let scene_u = SceneUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            cam_pos_ortho: [eye.x, eye.y, eye.z, cam.ortho_blend],
            cam_forward_time: [forward.x, forward.y, forward.z, state.app_time],
            cam_right_aspect: [right.x, right.y, right.z, aspect],
            cam_up_dt: [up.x, up.y, up.z, dt.clamp(0.0, 0.05)],
            phys_params: [state.phase, state.t, state.contrast, state.t2_star],
            flags_alpha: [
                if state.use_decay { 1.0 } else { 0.0 },
                state.basis.as_uniform_f32(),
                if state.hide_phase { 1.0 } else { 0.0 },
                cam.globe_alpha(),
            ],
            globe_geom: [
                coords::GLOBE_CENTER.x,
                coords::GLOBE_CENTER.y,
                coords::GLOBE_CENTER.z,
                coords::GLOBE_RADIUS,
            ],
            tunnel_geom: [
                coords::TUNNEL_U_START,
                coords::TUNNEL_U_SCALE,
                coords::HELIX_RADIUS,
                coords::WALL_OFFSET,
            ],
            bloch_state: [sb.bx, sb.by, sb.bz, slice_tau],
            fx_params: [
                state.north_shock_age,
                state.south_shock_age,
                cam.hover.uniform_code(),
                0.62,
            ],
            cos_hotspot: [cos_spot_pos.x, cos_spot_pos.y, cos_spot_pos.z, cos_spot_i],
            sin_hotspot: [sin_spot_pos.x, sin_spot_pos.y, sin_spot_pos.z, sin_spot_i],
            echo_t1_params: [
                state.noise_model.as_uniform_f32(),
                if state.spin_echo { 1.0 } else { 0.0 },
                state.echo_tau(),
                if state.use_t1 {
                    1.0 / state.t1_time.max(0.2)
                } else {
                    0.0
                },
            ],
            vp_uv_rect: {
                let vx = viewport_3d_px[0].clamp(0.0, (full_w - 1) as f32);
                let vy = viewport_3d_px[1].clamp(0.0, (full_h - 1) as f32);
                let vw = viewport_3d_px[2].clamp(1.0, (full_w as f32) - vx);
                let vh = viewport_3d_px[3].clamp(1.0, (full_h as f32) - vy);
                [
                    vx / (full_w as f32),
                    vy / (full_h as f32),
                    vw / (full_w as f32),
                    vh / (full_h as f32),
                ]
            },
            rt_params: [
                if use_rt { 1.0 } else { 0.0 },
                if state.rt_ultra { 2.0 } else { 1.0 },
                self.frame_counter as f32,
                1.0,
            ],
        };
        self.queue
            .write_buffer(&self.scene_uniform_buf, 0, bytemuck::bytes_of(&scene_u));

        // Drain pending shot collapse bursts into GPU ring spawner
        let mut spawn_total = 0u32;
        let mut spawn_zeros = 0u32;
        let mut spawn_origin = coords::GLOBE_CENTER;
        for burst in state.pending_bursts.drain(..) {
            spawn_origin = burst.origin_world;
            let raw_total = burst.count_0 + burst.count_1;
            if raw_total > 0 {
                let visual_particles = (raw_total * 4).clamp(18, 220);
                let z_ratio = (burst.count_0 as f32) / (raw_total as f32);
                let z_vis = ((visual_particles as f32) * z_ratio).round() as u32;
                spawn_total += visual_particles;
                spawn_zeros += z_vis;
            }
        }
        spawn_total = spawn_total.min(260);
        spawn_zeros = spawn_zeros.min(spawn_total);

        self.frame_counter = self.frame_counter.wrapping_add(1);
        let spawn_u = ComputeSpawnUniforms {
            burst_origin_count: [
                spawn_origin.x,
                spawn_origin.y,
                spawn_origin.z,
                spawn_total as f32,
            ],
            burst_split_seed: [
                spawn_zeros as f32,
                self.collapse_ring_cursor as f32,
                (self.frame_counter as f32) * 1.618_034,
                if state.show_particles { 1.0 } else { 0.0 },
            ],
        };
        self.collapse_ring_cursor =
            (self.collapse_ring_cursor + spawn_total) % COLLAPSE_PARTICLE_COUNT;
        self.queue
            .write_buffer(&self.spawn_uniform_buf, 0, bytemuck::bytes_of(&spawn_u));

        // Update Bloom uniforms
        for i in 0..BLOOM_MIP_COUNT {
            let src_sz = if i == 0 {
                [self.targets.width, self.targets.height]
            } else {
                self.targets.bloom_sizes[i - 1]
            };
            let bu = BloomUniforms {
                params: [
                    1.0 / (src_sz[0].max(1) as f32),
                    1.0 / (src_sz[1].max(1) as f32),
                    i as f32,
                    0.92, // soft HDR bloom threshold on mip 0
                ],
            };
            self.queue
                .write_buffer(&self.bloom_down_ubufs[i], 0, bytemuck::bytes_of(&bu));
        }
        for i in 0..(BLOOM_MIP_COUNT - 1) {
            let src_sz = self.targets.bloom_sizes[i + 1];
            let bu = BloomUniforms {
                params: [
                    1.0 / (src_sz[0].max(1) as f32),
                    1.0 / (src_sz[1].max(1) as f32),
                    i as f32,
                    0.72,
                ],
            };
            self.queue
                .write_buffer(&self.bloom_up_ubufs[i], 0, bytemuck::bytes_of(&bu));
        }
        let tm_u = BloomUniforms {
            params: [
                1.0 / (full_w as f32),
                1.0 / (full_h as f32),
                0.0,
                0.42, // final bloom composite intensity
            ],
        };
        self.queue
            .write_buffer(&self.tonemap_ubuf, 0, bytemuck::bytes_of(&tm_u));

        // Update egui textures & vertex buffers
        for (id, img_delta) in &egui_textures_delta.set {
            for d in img_delta.iter() {
                self.egui_renderer
                    .update_texture(&self.device, &self.queue, *id, d);
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ramsey_frame_encoder"),
            });

        let user_cmd_bufs = self.egui_renderer.update_buffers(
            &self.device,
            &self.queue,
            &mut encoder,
            egui_paint_jobs,
            screen_desc,
        );

        // 1A. Hardware Vulkan BVH Build (BLAS + TLAS on RTX RT Cores!)
        if use_rt {
            if let Some(rt) = self.rt.as_ref() {
                let mesh_sz = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: self.mesh_vert_count,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(self.mesh_index_count),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                };
                let wall_sz = wgpu::BlasTriangleGeometrySizeDescriptor {
                    vertex_format: wgpu::VertexFormat::Float32x3,
                    vertex_count: self.wall_vert_count,
                    index_format: Some(wgpu::IndexFormat::Uint32),
                    index_count: Some(self.wall_index_count),
                    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
                };
                let mut entries: Vec<wgpu::BlasBuildEntry<'_>> = Vec::with_capacity(2);
                if self.mesh_vert_count >= 3 && self.mesh_index_count >= 3 {
                    entries.push(wgpu::BlasBuildEntry {
                        blas: &rt.mesh_blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &mesh_sz,
                                vertex_buffer: &self.mesh_vbuf.buffer,
                                first_vertex: 0,
                                vertex_stride: size_of::<MeshVertex>() as u64,
                                index_buffer: Some(&self.mesh_ibuf.buffer),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    });
                }
                if self.wall_vert_count >= 3 && self.wall_index_count >= 3 {
                    entries.push(wgpu::BlasBuildEntry {
                        blas: &rt.wall_blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &wall_sz,
                                vertex_buffer: &self.wall_vbuf.buffer,
                                first_vertex: 0,
                                vertex_stride: size_of::<WallVertex>() as u64,
                                index_buffer: Some(&self.wall_ibuf.buffer),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    });
                }
                encoder.build_acceleration_structures(entries.iter(), [&rt.tlas]);
            }
        }

        // 1B. GPU Compute Pass: 32,768 Quantum Ensemble & Collapse Particles
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cs_particles_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compute_pipeline);
            cpass.set_bind_group(0, &self.compute_bg, &[]);
            cpass.dispatch_workgroups((TOTAL_PARTICLE_COUNT + 255) / 256, 1, 1);
        }

        // 2A. 4x MSAA 16-bit HDR 3D Scene Pass (Opaque + Ribbons + 32k Particles) -> Resolves into resolved_hdr
        let vx = viewport_3d_px[0].clamp(0.0, (full_w - 1) as f32);
        let vy = viewport_3d_px[1].clamp(0.0, (full_h - 1) as f32);
        let vw = viewport_3d_px[2].clamp(1.0, (full_w as f32) - vx);
        let vh = viewport_3d_px[3].clamp(1.0, (full_h as f32) - vy);
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_3d_msaa_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.msaa_hdr_view,
                    depth_slice: None,
                    resolve_target: Some(&self.targets.resolved_hdr_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.008,
                            g: 0.013,
                            b: 0.028,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);

            // 2a. Backdrop (Hardware RT Reflections & Shadows on Studio Optical Table)
            if use_rt {
                let rt = self.rt.as_ref().unwrap();
                rpass.set_pipeline(&rt.backdrop_rt_pipeline);
                rpass.set_bind_group(0, &self.scene_bg, &[]);
                rpass.set_bind_group(1, &rt.rt_bg, &[]);
            } else {
                rpass.set_pipeline(&self.backdrop_pipeline);
                rpass.set_bind_group(0, &self.scene_bg, &[]);
            }
            rpass.draw(0..3, 0..1);

            // 2b. Procedural Optical Shadow Walls (Hardware RT Reflections + Shadows)
            if self.wall_index_count > 0 {
                if use_rt {
                    let rt = self.rt.as_ref().unwrap();
                    rpass.set_pipeline(&rt.wall_rt_pipeline);
                    rpass.set_bind_group(0, &self.scene_bg, &[]);
                    rpass.set_bind_group(1, &rt.rt_bg, &[]);
                } else {
                    rpass.set_pipeline(&self.wall_pipeline);
                    rpass.set_bind_group(0, &self.scene_bg, &[]);
                }
                rpass.set_vertex_buffer(0, self.wall_vbuf.buffer.slice(..));
                rpass.set_index_buffer(self.wall_ibuf.buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.wall_index_count, 0, 0..1);
            }

            // 2c. Hot-Core Plasma Tubes & Metallic PBR Hardware Meshes (Hardware RT Reflections + Shadows)
            if self.mesh_index_count > 0 {
                if use_rt {
                    let rt = self.rt.as_ref().unwrap();
                    rpass.set_pipeline(&rt.mesh_rt_pipeline);
                    rpass.set_bind_group(0, &self.scene_bg, &[]);
                    rpass.set_bind_group(1, &rt.rt_bg, &[]);
                } else {
                    rpass.set_pipeline(&self.mesh_pipeline);
                    rpass.set_bind_group(0, &self.scene_bg, &[]);
                }
                rpass.set_vertex_buffer(0, self.mesh_vbuf.buffer.slice(..));
                rpass.set_index_buffer(self.mesh_ibuf.buffer.slice(..), wgpu::IndexFormat::Uint32);
                rpass.draw_indexed(0..self.mesh_index_count, 0, 0..1);
            }

            // 2d. HDR Laser Drop-Lines & Billboard Error Bars
            if self.ribbon_index_count > 0 {
                rpass.set_pipeline(&self.ribbon_pipeline);
                rpass.set_bind_group(0, &self.scene_bg, &[]);
                rpass.set_vertex_buffer(0, self.ribbon_vbuf.buffer.slice(..));
                rpass.set_index_buffer(
                    self.ribbon_ibuf.buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                rpass.draw_indexed(0..self.ribbon_index_count, 0, 0..1);
            }

            // 2e. GPU Compute Particles (24k Ensemble Stream + 8k Shot Collapses)
            rpass.set_pipeline(&self.particle_pipeline);
            rpass.set_bind_group(0, &self.particle_render_bg, &[]);
            rpass.draw(0..(TOTAL_PARTICLE_COUNT * 6), 0..1);
        }

        // Snapshot pre-glass HDR scene for particles/ribbons + fallback refraction
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.resolved_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets.preglass_hdr_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.targets.width,
                height: self.targets.height,
                depth_or_array_layers: 1,
            },
        );

        // 2B. Hardware Ray-Traced Crystal Bloch Sphere (Reflection + RGB Snell Dispersion), Echo/Slice Panes & Volumetrics
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_3d_rayglass_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.msaa_hdr_view,
                    depth_slice: None,
                    resolve_target: Some(&self.targets.resolved_hdr_view),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.msaa_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_viewport(vx, vy, vw, vh, 0.0, 1.0);
            if use_rt {
                let rt = self.rt.as_ref().unwrap();
                rpass.set_pipeline(&rt.rayglass_rt_pipeline);
                rpass.set_bind_group(0, &self.targets.rayglass_bg, &[]);
                rpass.set_bind_group(1, &rt.rt_bg, &[]);
            } else {
                rpass.set_pipeline(&self.rayglass_pipeline);
                rpass.set_bind_group(0, &self.targets.rayglass_bg, &[]);
            }
            rpass.draw(0..3, 0..1);
        }

        // 3. 5-Mip Jimenez HDR Bloom Downsample + Tent Upsample Chain
        for i in 0..BLOOM_MIP_COUNT {
            let mut bpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_down_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_views[i],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            bpass.set_pipeline(&self.bloom_down_pipeline);
            bpass.set_bind_group(0, &self.targets.downsample_bgs[i], &[]);
            bpass.draw(0..3, 0..1);
        }

        for i in (0..(BLOOM_MIP_COUNT - 1)).rev() {
            let mut upass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom_up_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_views[i],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            upass.set_pipeline(&self.bloom_up_pipeline);
            upass.set_bind_group(0, &self.targets.upsample_bgs[i], &[]);
            upass.draw(0..3, 0..1);
        }

        // 4. ACES Filmic Tone Mapping Pass into sRGB View
        {
            let mut tpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("aces_tonemap_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_srgb_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            tpass.set_pipeline(&self.tonemap_pipeline);
            tpass.set_bind_group(0, &self.targets.tonemap_bg, &[]);
            tpass.draw(0..3, 0..1);
        }

        // 5. Native egui Glass HUD & 3D Floating Labels Pass (into gamma-space base_format view!)
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_hud_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_base_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut rpass_static = rpass.forget_lifetime();
            self.egui_renderer
                .render(&mut rpass_static, egui_paint_jobs, screen_desc);
        }

        let mut cmds = user_cmd_bufs;
        cmds.push(encoder.finish());
        self.queue.submit(cmds);

        for id in &egui_textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
    }

    /// Renders a complete offscreen frame (Compute + 4x MSAA HDR + 5-Mip Bloom + ACES + egui HUD)
    /// directly on the GPU and writes a lossless RGBA PNG (or returns raw RGBA bytes for self-tests).
    pub fn capture_offscreen_frame(
        &mut self,
        width: u32,
        height: u32,
        pixels_per_point: f32,
        egui_ctx: &egui::Context,
        ui_state: &mut crate::ui::UiState,
        state: &mut AppState,
        cam: &mut CameraState,
        save_png_path: Option<&Path>,
    ) -> Vec<u8> {
        let raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(
                    (width as f32) / pixels_per_point,
                    (height as f32) / pixels_per_point,
                ),
            )),
            time: Some(state.app_time as f64),
            focused: true,
            ..Default::default()
        };

        let mut vp_rect_pts = egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(
                (width as f32) / pixels_per_point,
                (height as f32) / pixels_per_point,
            ),
        );
        let full_output = egui_ctx.run_pass(raw_input, |ctx| {
            ctx.set_pixels_per_point(pixels_per_point);
            let out = ui_state.draw_ui(ctx, state, cam, 240.0, &self.gpu_name, false);
            vp_rect_pts = out.viewport_3d_rect;
        });

        let paint_jobs = egui_ctx.tessellate(full_output.shapes, pixels_per_point);
        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [width, height],
            pixels_per_point,
        };

        let offscreen_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_capture_tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.base_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[self.srgb_format],
        });

        let srgb_view = offscreen_tex.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.srgb_format),
            ..Default::default()
        });
        let base_view = offscreen_tex.create_view(&wgpu::TextureViewDescriptor {
            format: Some(self.base_format),
            ..Default::default()
        });

        let vp_px = [
            vp_rect_pts.min.x * pixels_per_point,
            vp_rect_pts.min.y * pixels_per_point,
            vp_rect_pts.width() * pixels_per_point,
            vp_rect_pts.height() * pixels_per_point,
        ];

        self.render_frame(
            state,
            cam,
            1.0 / 60.0,
            vp_px,
            &srgb_view,
            &base_view,
            &paint_jobs,
            &full_output.textures_delta,
            &screen_desc,
        );

        // Read back RGBA8 pixels with 256-byte row alignment
        let unpadded_bytes_per_row = width * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = ((unpadded_bytes_per_row + align - 1) / align) * align;
        let buffer_size = (padded_bytes_per_row * height) as u64;

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("png_readback_buf"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut copy_enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("readback_copy_enc"),
            });
        copy_enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &offscreen_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit([copy_enc.finish()]);

        let slice = readback_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let mapped = slice
            .get_mapped_range()
            .expect("Failed to map GPU capture buffer");
        let is_bgra = matches!(
            self.base_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            let row_start = (y * padded_bytes_per_row) as usize;
            let row = &mapped[row_start..row_start + (unpadded_bytes_per_row as usize)];
            if is_bgra {
                for px in row.chunks_exact(4) {
                    rgba.push(px[2]);
                    rgba.push(px[1]);
                    rgba.push(px[0]);
                    rgba.push(255);
                }
            } else {
                for px in row.chunks_exact(4) {
                    rgba.push(px[0]);
                    rgba.push(px[1]);
                    rgba.push(px[2]);
                    rgba.push(255);
                }
            }
        }
        drop(mapped);
        readback_buf.unmap();

        if let Some(path) = save_png_path {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let file = File::create(path).expect("Failed to create PNG output file");
            let w = BufWriter::new(file);
            let mut encoder = png::Encoder::new(w, width, height);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().expect("PNG header error");
            writer.write_image_data(&rgba).expect("PNG write error");
        }

        rgba
    }
}
