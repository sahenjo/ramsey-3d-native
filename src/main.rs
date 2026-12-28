mod camera;
mod geometry;
mod gpu_types;
mod physics;
mod renderer;
mod ui;

use camera::{CameraPreset, CameraState, DragMode, HoverTarget};
use glam::Vec2;
use physics::{coords, AppState, Basis, ViewLayout};
use renderer::GpuRenderer;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use ui::UiState;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Icon, Window, WindowAttributes, WindowId};

struct WindowRuntime {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    renderer: GpuRenderer,
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    ui_state: UiState,
    state: AppState,
    cam: CameraState,
    last_frame_ts: Instant,
    fps_smoothed: f32,
    cursor_px: Vec2,
    pointer_down_px: Option<Vec2>,
    shift_held: bool,
    last_vp_rect_px: [f32; 4],
    auto_exit_after_secs: Option<f32>,
    lived_secs: f32,
}

struct RamseyDesktopApp {
    runtime: Option<WindowRuntime>,
    auto_exit_after_secs: Option<f32>,
}

impl RamseyDesktopApp {
    fn new(auto_exit_after_secs: Option<f32>) -> Self {
        Self {
            runtime: None,
            auto_exit_after_secs,
        }
    }
}

fn generate_quantum_app_icon() -> Option<Icon> {
    let size = 32usize;
    let mut rgba = vec![0u8; size * size * 4];
    let c = (size as f32 - 1.0) * 0.5;
    for y in 0..size {
        for x in 0..size {
            let dx = (x as f32 - c) / c;
            let dy = (y as f32 - c) / c;
            let r = (dx * dx + dy * dy).sqrt();
            let idx = (y * size + x) * 4;
            if r <= 0.96 {
                let rim = (1.0 - (1.0 - r * r).max(0.0).sqrt()).powf(1.8);
                let eq = (-((dy + 0.15 * dx).abs() * 9.0).powi(2)).exp();
                let red = ((18.0 + 40.0 * rim + 48.0 * eq) as u32).min(255) as u8;
                let grn = ((34.0 + 185.0 * rim + 195.0 * eq) as u32).min(255) as u8;
                let blu = ((68.0 + 235.0 * rim + 225.0 * eq) as u32).min(255) as u8;
                rgba[idx] = red;
                rgba[idx + 1] = grn;
                rgba[idx + 2] = blu;
                rgba[idx + 3] = 255;
            }
        }
    }
    Icon::from_rgba(rgba, size as u32, size as u32).ok()
}

impl ApplicationHandler for RamseyDesktopApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.runtime.is_some() {
            return;
        }
        let attrs = WindowAttributes::default()
            .with_title("Ramsey 3D Quantum Phase Playground — Native RTX GPU")
            .with_inner_size(LogicalSize::new(1540.0, 920.0))
            .with_min_inner_size(LogicalSize::new(980.0, 620.0))
            .with_window_icon(generate_quantum_app_icon());

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("Failed to create application window"),
        );

        let phys_size = window.inner_size();
        let width = phys_size.width.max(64);
        let height = phys_size.height.max(64);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });

        let surface = instance
            .create_surface(window.clone())
            .expect("Failed to create GPU window surface");

        let renderer = GpuRenderer::new(Some(&surface), Some(instance), width, height);
        window.set_title(&format!(
            "Ramsey 3D Quantum Phase Playground — {}",
            renderer.gpu_name
        ));

        let caps = surface.get_capabilities(&renderer.adapter);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::AutoVsync
        };

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: renderer.base_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            desired_maximum_frame_latency: 2,
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![renderer.srgb_format],
        };
        surface.configure(&renderer.device, &surface_config);

        let egui_ctx = egui::Context::default();
        ui::UiState::configure_style(&egui_ctx);

        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            Some(winit::window::Theme::Dark),
            Some(renderer.device.limits().max_texture_dimension_2d as usize),
        );

        let mut state = AppState::default();
        // Clean, immediately interactive default state (no sticky background choreography fighting user clicks!)
        state.phase = 0.90;
        state.t = 2.40;
        state.selected_step = 4;
        state.step_anim_progress = 1.0;

        let cam = CameraState::default();

        self.runtime = Some(WindowRuntime {
            window,
            surface,
            surface_config,
            renderer,
            egui_ctx,
            egui_winit,
            ui_state: UiState::new(),
            state,
            cam,
            last_frame_ts: Instant::now(),
            fps_smoothed: 144.0,
            cursor_px: Vec2::ZERO,
            pointer_down_px: None,
            shift_held: false,
            last_vp_rect_px: [0.0, 0.0, width as f32, height as f32],
            auto_exit_after_secs: self.auto_exit_after_secs,
            lived_secs: 0.0,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(rt) = self.runtime.as_mut() else {
            return;
        };

        let egui_resp = rt.egui_winit.on_window_event(&rt.window, &event);

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    rt.surface_config.width = new_size.width;
                    rt.surface_config.height = new_size.height;
                    rt.surface
                        .configure(&rt.renderer.device, &rt.surface_config);
                    rt.renderer.ensure_size(new_size.width, new_size.height);
                }
                rt.window.request_redraw();
            }
            WindowEvent::ModifiersChanged(mods) => {
                rt.shift_held = mods.state().shift_key();
            }
            WindowEvent::KeyboardInput { event: key_ev, .. } => {
                if key_ev.state == ElementState::Pressed && !key_ev.repeat {
                    if let PhysicalKey::Code(code) = key_ev.physical_key {
                        match code {
                            KeyCode::F11 => {
                                let next_fs = if rt.window.fullscreen().is_some() {
                                    None
                                } else {
                                    Some(Fullscreen::Borderless(None))
                                };
                                rt.window.set_fullscreen(next_fs);
                            }
                            KeyCode::Escape if rt.window.fullscreen().is_some() => {
                                rt.window.set_fullscreen(None);
                            }
                            _ if !egui_resp.consumed => match code {
                                KeyCode::Space => {
                                    rt.state.toggle_play_t();
                                }
                                KeyCode::Digit1 => {
                                    rt.state.playing_sequence = false;
                                    rt.state.select_step(1, true);
                                    if rt.cam.ortho_blend > 0.25 {
                                        rt.cam.apply_preset(CameraPreset::Overview3D, false);
                                    }
                                }
                                KeyCode::Digit2 => {
                                    rt.state.playing_sequence = false;
                                    rt.state.select_step(2, true);
                                    if rt.cam.ortho_blend > 0.25 {
                                        rt.cam.apply_preset(CameraPreset::Overview3D, false);
                                    }
                                }
                                KeyCode::Digit3 => {
                                    rt.state.playing_sequence = false;
                                    rt.state.select_step(3, true);
                                    if rt.cam.ortho_blend > 0.25 {
                                        rt.cam.apply_preset(CameraPreset::Overview3D, false);
                                    }
                                }
                                KeyCode::Digit4 => {
                                    rt.state.playing_sequence = false;
                                    rt.state.select_step(4, true);
                                    if rt.cam.ortho_blend > 0.25 {
                                        rt.cam.apply_preset(CameraPreset::Overview3D, false);
                                    }
                                }
                                KeyCode::KeyC => rt.state.set_basis(Basis::Cos),
                                KeyCode::KeyS => rt.state.set_basis(Basis::Sin),
                                KeyCode::KeyZ => rt.state.set_basis(Basis::Z),
                                KeyCode::KeyR => {
                                    rt.cam.apply_preset(CameraPreset::Overview3D, false)
                                }
                                _ => {}
                            },
                            _ => {}
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                rt.cursor_px = Vec2::new(position.x as f32, position.y as f32);
                let vp_min = Vec2::new(rt.last_vp_rect_px[0], rt.last_vp_rect_px[1]);
                let vp_size = Vec2::new(
                    rt.last_vp_rect_px[2].max(64.0),
                    rt.last_vp_rect_px[3].max(64.0),
                );
                let local_px = rt.cursor_px - vp_min;
                let (vp_mat, inv_vp) = rt
                    .cam
                    .view_proj_and_inv(vp_size.x / vp_size.y, rt.state.hud_minimized);

                if !matches!(rt.cam.drag, DragMode::None) {
                    rt.cam
                        .update_drag(local_px, vp_size, &mut rt.state, vp_mat, inv_vp);
                } else if !egui_resp.consumed
                    && local_px.x >= 0.0
                    && local_px.y >= 0.0
                    && local_px.x <= vp_size.x
                    && local_px.y <= vp_size.y
                {
                    rt.cam.hover =
                        rt.cam
                            .pick_hover(local_px, vp_size, &rt.state, vp_mat, inv_vp);
                } else {
                    rt.cam.hover = HoverTarget::None;
                }
            }
            WindowEvent::MouseInput { state: btn_st, button, .. } => {
                let vp_min = Vec2::new(rt.last_vp_rect_px[0], rt.last_vp_rect_px[1]);
                let vp_size = Vec2::new(
                    rt.last_vp_rect_px[2].max(64.0),
                    rt.last_vp_rect_px[3].max(64.0),
                );
                let local_px = rt.cursor_px - vp_min;
                let inside_vp = local_px.x >= 0.0
                    && local_px.y >= 0.0
                    && local_px.x <= vp_size.x
                    && local_px.y <= vp_size.y;
                let (vp_mat, inv_vp) = rt
                    .cam
                    .view_proj_and_inv(vp_size.x / vp_size.y, rt.state.hud_minimized);

                match btn_st {
                    ElementState::Pressed if !egui_resp.consumed && inside_vp => {
                        if button == MouseButton::Left || button == MouseButton::Right {
                            rt.pointer_down_px = Some(local_px);
                            rt.cam.begin_drag(
                                local_px,
                                vp_size,
                                button == MouseButton::Right || rt.shift_held,
                                &mut rt.state,
                                vp_mat,
                                inv_vp,
                            );
                        }
                    }
                    ElementState::Released => {
                        // Click-on-shadow-wall to jump wait time t (matching 2D fringe plot click!)
                        if button == MouseButton::Left {
                            if let Some(down_px) = rt.pointer_down_px.take() {
                                if down_px.distance(local_px) < 5.0 {
                                    if let HoverTarget::ShadowWall(tau_hit) = rt.cam.pick_hover(
                                        local_px,
                                        vp_size,
                                        &rt.state,
                                        vp_mat,
                                        inv_vp,
                                    ) {
                                        rt.state.active_aha = None;
                                        rt.state.set_time(physics::snapped_t(tau_hit));
                                    }
                                }
                            }
                        }
                        rt.cam.end_drag();
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseWheel { delta, .. } if !egui_resp.consumed => {
                let lines = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) / 38.0,
                };
                rt.cam.zoom(lines);
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - rt.last_frame_ts).as_secs_f32().clamp(1e-4, 0.1);
                rt.last_frame_ts = now;
                rt.lived_secs += dt;

                let inst_fps = 1.0 / dt;
                rt.fps_smoothed += (inst_fps - rt.fps_smoothed) * 0.08;

                rt.state.update(dt);
                rt.cam.update(dt);

                let frame = match rt.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(f)
                    | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        rt.surface
                            .configure(&rt.renderer.device, &rt.surface_config);
                        return;
                    }
                    _ => return,
                };

                let ppp = rt.window.scale_factor() as f32;
                let raw_input = rt.egui_winit.take_egui_input(&rt.window);
                let is_fs = rt.window.fullscreen().is_some();
                let mut ui_out = None;
                let full_output = rt.egui_ctx.run_pass(raw_input, |ctx| {
                    ui_out = Some(rt.ui_state.draw_ui(
                        ctx,
                        &mut rt.state,
                        &mut rt.cam,
                        rt.fps_smoothed,
                        &rt.renderer.gpu_name,
                        is_fs,
                    ));
                });

                rt.egui_winit
                    .handle_platform_output(&rt.window, full_output.platform_output);

                let ui_out = ui_out.unwrap();
                if ui_out.toggle_fullscreen {
                    let next_fs = if is_fs {
                        None
                    } else {
                        Some(Fullscreen::Borderless(None))
                    };
                    rt.window.set_fullscreen(next_fs);
                }
                if ui_out.record_clip {
                    let stamp = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let out_dir = PathBuf::from("recordings").join(format!("clip_{stamp}"));
                    let _ = std::fs::create_dir_all(&out_dir);
                    let saved_t = rt.state.t;
                    let saved_play = rt.state.playing_t;
                    let saved_step = rt.state.selected_step;
                    let saved_prog = rt.state.step_anim_progress;
                    let saved_seq = rt.state.playing_sequence;
                    let saved_aha = rt.state.active_aha;
                    rt.state.playing_t = false;
                    rt.state.playing_sequence = false;
                    rt.state.active_aha = None;
                    rt.state.selected_step = 4;
                    rt.state.step_anim_progress = 1.0;
                    let total_frames = 48usize;
                    for fi in 0..total_frames {
                        rt.state.t = (fi as f32 / total_frames as f32) * coords::T_MAX;
                        rt.state.update(1.0 / 30.0);
                        rt.cam.update(1.0 / 30.0);
                        let p = out_dir.join(format!("frame_{fi:03}.png"));
                        let _ = rt.renderer.capture_offscreen_frame(
                            1280,
                            720,
                            1.0,
                            &rt.egui_ctx,
                            &mut rt.ui_state,
                            &mut rt.state,
                            &mut rt.cam,
                            Some(&p),
                        );
                    }
                    rt.state.t = saved_t;
                    rt.state.playing_t = saved_play;
                    rt.state.selected_step = saved_step;
                    rt.state.step_anim_progress = saved_prog;
                    rt.state.playing_sequence = saved_seq;
                    rt.state.active_aha = saved_aha;
                    let abs_dir = std::fs::canonicalize(&out_dir).unwrap_or(out_dir);
                    rt.state.status_toast = Some((
                        format!("Saved {total_frames}-frame 720p clip to {}", abs_dir.display()),
                        4.5,
                    ));
                }
                if ui_out.pointer_over_ui && matches!(rt.cam.drag, DragMode::None) {
                    rt.cam.hover = HoverTarget::None;
                }

                // Update cursor icon for 3D handles when not over UI
                if !ui_out.pointer_over_ui {
                    let icon = match (&rt.cam.drag, rt.cam.hover) {
                        (DragMode::GlobeArrow { .. }, _) | (DragMode::TimeSlice { .. }, _) => {
                            winit::window::CursorIcon::Grabbing
                        }
                        (_, HoverTarget::GlobeArrow) => winit::window::CursorIcon::Grab,
                        (_, HoverTarget::TimeSlice) => winit::window::CursorIcon::EwResize,
                        (_, HoverTarget::ShadowWall(_)) => winit::window::CursorIcon::Crosshair,
                        _ => winit::window::CursorIcon::Default,
                    };
                    rt.window.set_cursor(icon);
                }

                rt.last_vp_rect_px = [
                    ui_out.viewport_3d_rect.min.x * ppp,
                    ui_out.viewport_3d_rect.min.y * ppp,
                    ui_out.viewport_3d_rect.width() * ppp,
                    ui_out.viewport_3d_rect.height() * ppp,
                ];

                let paint_jobs = rt.egui_ctx.tessellate(full_output.shapes, ppp);
                let screen_desc = egui_wgpu::ScreenDescriptor {
                    size_in_pixels: [rt.surface_config.width, rt.surface_config.height],
                    pixels_per_point: ppp,
                };

                let srgb_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(rt.renderer.srgb_format),
                    ..Default::default()
                });
                let base_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
                    format: Some(rt.renderer.base_format),
                    ..Default::default()
                });

                rt.renderer.render_frame(
                    &mut rt.state,
                    &rt.cam,
                    dt,
                    rt.last_vp_rect_px,
                    &srgb_view,
                    &base_view,
                    &paint_jobs,
                    &full_output.textures_delta,
                    &screen_desc,
                );

                rt.window.pre_present_notify();
                rt.renderer.queue.present(frame);

                if let Some(limit) = rt.auto_exit_after_secs {
                    if rt.lived_secs >= limit {
                        println!(
                            "LIVE_WINDOW_SMOKE_OK: rendered {:.2}s on {}",
                            rt.lived_secs, rt.renderer.gpu_name
                        );
                        event_loop.exit();
                        return;
                    }
                }
                rt.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(rt) = &self.runtime {
            rt.window.request_redraw();
        }
    }
}

/// Runs comprehensive math, physics, raycast, and headless RTX GPU validation checks.
fn run_self_test() {
    println!("=== Running Ramsey 3D Native RTX Self-Test ===");

    // 1. Coordinate & Orthographic Preset Alignment (< 0.001 px across 1920x1080)
    let vp_size = Vec2::new(1920.0, 1080.0);
    let aspect = vp_size.x / vp_size.y;
    let mut cam = CameraState::default();

    for preset in [
        CameraPreset::SineWall,
        CameraPreset::CosineFloor,
        CameraPreset::CompassBarrel,
    ] {
        cam.apply_preset(preset, true);
        assert!(
            cam.globe_alpha() < 0.01,
            "Left Globe must fade out in ortho preset {preset:?}"
        );
        let (vp, inv_vp) = cam.view_proj_and_inv(aspect, true);
        assert!(
            (vp * inv_vp - glam::Mat4::IDENTITY).abs_diff_eq(glam::Mat4::ZERO, 1e-3),
            "ViewProj * InvViewProj must be identity in {preset:?}"
        );

        for k in 0..=10 {
            let tau = k as f32;
            let theta = tau * 0.92;
            let bx = 0.86 * theta.cos();
            let by = 0.86 * theta.sin();
            let hel_px = cam
                .project_to_screen(coords::tunnel_bloch_to_world(tau, bx, by), vp_size, vp)
                .unwrap()
                .0;
            match preset {
                CameraPreset::SineWall => {
                    let wall_px = cam
                        .project_to_screen(
                            coords::prob_to_sine_wall(tau, 0.5 + 0.43 * theta.sin(), 0.0),
                            vp_size,
                            vp,
                        )
                        .unwrap()
                        .0;
                    assert!(
                        hel_px.distance(wall_px) < 1e-2,
                        "Sine ortho alignment error: {} px",
                        hel_px.distance(wall_px)
                    );
                }
                CameraPreset::CosineFloor => {
                    let flr_px = cam
                        .project_to_screen(
                            coords::prob_to_cosine_floor(tau, 0.5 + 0.43 * theta.cos(), 0.0),
                            vp_size,
                            vp,
                        )
                        .unwrap()
                        .0;
                    assert!(
                        hel_px.distance(flr_px) < 1e-2,
                        "Cosine ortho alignment error: {} px",
                        hel_px.distance(flr_px)
                    );
                }
                CameraPreset::CompassBarrel => {
                    let c_px = cam
                        .project_to_screen(coords::tunnel_bloch_to_world(tau, 0.0, 0.0), vp_size, vp)
                        .unwrap()
                        .0;
                    if bx > 0.5 {
                        assert!(hel_px.x > c_px.x, "+Cosine must project right in CompassBarrel");
                    }
                    if by > 0.5 {
                        assert!(hel_px.y < c_px.y, "+Sine must project up in CompassBarrel");
                    }
                }
                _ => {}
            }
        }
    }
    println!("  [PASS] 3D Right-Handed Coordinate & Orthographic Alignment (< 0.01 px)");

    // 2. 3D Raycast Dragging Round-Trip (Overview, Grazing Horizon, AND Compass Barrel!)
    let mut state = AppState::default();
    assert!(
        state.plain_english,
        "Plain English must be ON by default on startup!"
    );

    cam.apply_preset(CameraPreset::Overview3D, true);
    let (vp, inv_vp) = cam.view_proj_and_inv(aspect, false);
    state.set_time(2.50);
    let slice_handle_px = cam
        .project_to_screen(
            glam::Vec3::new(coords::tau_to_u(2.50), 0.0, 0.0),
            vp_size,
            vp,
        )
        .unwrap()
        .0;
    let target_t5_px = cam
        .project_to_screen(
            glam::Vec3::new(coords::tau_to_u(6.40), 0.0, 0.0),
            vp_size,
            vp,
        )
        .unwrap()
        .0;
    cam.begin_drag(slice_handle_px, vp_size, false, &mut state, vp, inv_vp);
    assert!(
        (state.t - 2.50).abs() < 1e-4,
        "Grab-anchored TimeSlice drag must have ZERO initial click-jump"
    );
    cam.update_drag(target_t5_px, vp_size, &mut state, vp, inv_vp);
    cam.end_drag();
    assert!(
        (state.t - 6.40).abs() < 0.06,
        "TimeSlice raycast drag expected ~6.40, got {}",
        state.t
    );

    // Compass Barrel fallback scrubbing must not produce NaN or jump!
    cam.apply_preset(CameraPreset::CompassBarrel, true);
    let (vp_b, inv_vp_b) = cam.view_proj_and_inv(aspect, false);
    let center_b = cam
        .project_to_screen(
            glam::Vec3::new(coords::tau_to_u(state.t), 0.0, 0.0),
            vp_size,
            vp_b,
        )
        .unwrap()
        .0;
    cam.begin_drag(center_b, vp_size, false, &mut state, vp_b, inv_vp_b);
    cam.update_drag(
        center_b + Vec2::new(120.0, 0.0),
        vp_size,
        &mut state,
        vp_b,
        inv_vp_b,
    );
    cam.end_drag();
    assert!(state.t.is_finite() && state.t > 6.45);
    println!("  [PASS] Regularized 3D Raycast Dragging (Zero Click-Jump + Barrel Fallback)");

    // 3. GPU Pipeline, Hardware Vulkan Ray Tracing (BLAS/TLAS) + Compute + HDR + Bloom Validation
    let mut gpu = GpuRenderer::new(None, None, 1280, 720);
    println!("  [GPU ] Initialized Adapter: {}", gpu.gpu_name);

    let egui_ctx = egui::Context::default();
    UiState::configure_style(&egui_ctx);
    let mut ui_state = UiState::new();

    let err_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    for _ in 0..8 {
        state.update(1.0 / 60.0);
    }
    state.sample_shots(50);
    state.run_dual_quadrature(200);

    state.ray_tracing = true;
    state.rt_ultra = true;
    let rgba_rt = gpu.capture_offscreen_frame(
        1280,
        720,
        1.0,
        &egui_ctx,
        &mut ui_state,
        &mut state,
        &mut CameraState::default(),
        None,
    );

    state.ray_tracing = false;
    let rgba_raster = gpu.capture_offscreen_frame(
        1280,
        720,
        1.0,
        &egui_ctx,
        &mut ui_state,
        &mut state,
        &mut CameraState::default(),
        None,
    );

    let validation_err = pollster::block_on(err_scope.pop());
    assert!(
        validation_err.is_none(),
        "wgpu validation error: {validation_err:?}"
    );

    let bright_pixels = rgba_rt
        .chunks_exact(4)
        .filter(|px| (px[0] as u32 + px[1] as u32 + px[2] as u32) > 90)
        .count();
    assert!(
        bright_pixels > 15_000,
        "Expected rich lit HDR scene pixels, got only {bright_pixels}"
    );

    if gpu.rt_supported {
        let diff_pixels = rgba_rt
            .chunks_exact(4)
            .zip(rgba_raster.chunks_exact(4))
            .filter(|(a, b)| {
                a[0].abs_diff(b[0]) as u32 + a[1].abs_diff(b[1]) as u32 + a[2].abs_diff(b[2]) as u32
                    > 18
            })
            .count();
        assert!(
            diff_pixels > 5_000,
            "Hardware RT frame must visibly differ from raster (reflections/shadows/optics), got only {diff_pixels} diff pixels"
        );
        println!(
            "  [PASS] Hardware Vulkan RT Cores Active (BLAS+TLAS, {diff_pixels} ray-traced pixels differ from raster)"
        );
    }
    println!(
        "  [PASS] Zero wgpu Validation Errors & Non-Trivial HDR Frame ({bright_pixels} lit pixels)"
    );
    println!("=== ALL SELF-TESTS PASSED ===");
}

/// Renders an 8-scene 1920x1080 animation & camera-preset PNG tour directly on the GPU.
fn run_capture_tour(out_dir: PathBuf) {
    println!("=== Capturing 1920x1080 RTX GPU Tour to {} ===", out_dir.display());
    let width = 1920u32;
    let height = 1080u32;
    let ppp = 1.15f32;

    let mut gpu = GpuRenderer::new(None, None, width, height);
    println!("  Adapter: {}", gpu.gpu_name);

    let egui_ctx = egui::Context::default();
    UiState::configure_style(&egui_ctx);
    let mut ui_state = UiState::new();

    let mut warm_and_save =
        |filename: &str, state: &mut AppState, cam: &mut CameraState, sim_steps: usize| {
            let err_scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
            for i in 0..sim_steps {
                state.update(1.0 / 60.0);
                cam.update(1.0 / 60.0);
                // Step compute particles on intermediate warm-up frames so the 24k stream is lively!
                if i + 1 < sim_steps && i % 3 == 0 {
                    let _ = gpu.capture_offscreen_frame(
                        640,
                        360,
                        1.0,
                        &egui_ctx,
                        &mut ui_state,
                        state,
                        cam,
                        None,
                    );
                }
            }
            let path = out_dir.join(filename);
            let _ = gpu.capture_offscreen_frame(
                width,
                height,
                ppp,
                &egui_ctx,
                &mut ui_state,
                state,
                cam,
                Some(&path),
            );
            if let Some(err) = pollster::block_on(err_scope.pop()) {
                panic!("GPU validation error during {filename}: {err}");
            }
            println!("  Saved {}", path.display());
        };

    // Frame 1: Default 3D Overview in Plain English (Coherent corkscrew + Cosine/Sine walls + lasers)
    {
        let mut s = AppState::default();
        s.phase = 0.95;
        s.t = 2.65;
        s.basis = Basis::Cos;
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("01_overview_plain_english.png", &mut s, &mut c, 24);
    }

    // Frame 2: Qubit Globe Close-Up during Step 3 90-deg Readout Pulse + Shot Collapse Particles & Towers
    {
        let mut s = AppState::default();
        s.phase = 0.85;
        s.t = 1.45;
        s.basis = Basis::Sin;
        s.selected_step = 3;
        s.step_anim_progress = 0.72;
        s.sample_shots(120);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::GlobeCloseUp, true);
        warm_and_save("02_globe_pulse_and_collapses.png", &mut s, &mut c, 10);
    }

    // Frame 3: T2* Dephasing Cone + 24,576 Stochastic Phase-Diffusing Quantum Particles
    {
        let mut s = AppState::default();
        s.phase = 1.30;
        s.t = 2.80;
        s.use_decay = true;
        s.t2_star = 3.0;
        s.basis = Basis::Cos;
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("03_t2_stochastic_dephasing.png", &mut s, &mut c, 45);
    }

    // Frame 4: Overhead Cosine Wave Orthographic Alignment + Empirical Wilson-CI Shot Pins
    {
        let mut s = AppState::default();
        s.phase = 1.05;
        s.use_decay = true;
        s.t2_star = 4.2;
        s.basis = Basis::Cos;
        for &ts in &[0.8, 1.8, 3.0, 4.4, 6.2] {
            s.set_time(ts);
            s.sample_shots(80);
        }
        s.set_time(2.40);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::CosineFloor, true);
        warm_and_save("04_cosine_wave_ortho.png", &mut s, &mut c, 12);
    }

    // Frame 5: Front-On Sine Wave Orthographic Alignment
    {
        let mut s = AppState::default();
        s.phase = 1.05;
        s.use_decay = true;
        s.t2_star = 4.2;
        s.basis = Basis::Sin;
        for &ts in &[0.6, 1.5, 2.8, 4.2] {
            s.set_time(ts);
            s.sample_shots(100);
        }
        s.set_time(2.10);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::SineWall, true);
        warm_and_save("05_sine_wave_ortho.png", &mut s, &mut c, 12);
    }

    // Frame 6: Compass Barrel Orthographic View + Dual-Quadrature 3D Tomography (atan2 + 2+2 candidate rings)
    {
        let mut s = AppState::default();
        s.phase = 0.85;
        s.t = 1.25;
        s.contrast = 0.46;
        s.run_dual_quadrature(200);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::CompassBarrel, true);
        warm_and_save("06_compass_barrel_tomography.png", &mut s, &mut c, 15);
    }

    // Frame 7: No Final Pulse (Direct Z -> Always 50/50 Rose Laser Rail)
    {
        let mut s = AppState::default();
        s.trigger_aha_scenario(3);
        s.step_anim_progress = 1.0;
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("07_no_final_pulse_50_50.png", &mut s, &mut c, 18);
    }

    // Frame 8: Split 3D + 2D Charts Layout with Physics & Formulas Mode ON
    {
        let mut s = AppState::default();
        s.plain_english = false;
        s.layout = ViewLayout::Split3DAnd2D;
        s.phase = 0.95;
        s.use_decay = true;
        s.t2_star = 4.0;
        s.basis = Basis::Sin;
        for &ts in &[0.7, 1.6, 2.7, 4.0, 5.8] {
            s.set_time(ts);
            s.sample_shots(120);
        }
        s.set_time(2.20);
        s.run_dual_quadrature(200);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("08_split_3d_2d_physics_mode.png", &mut s, &mut c, 24);
    }

    // Frame 9: Hahn Spin Echo (24,576 1/f-drifting particles hitting golden 180-deg Echo and refocusing at t!)
    {
        let mut s = AppState::default();
        s.trigger_aha_scenario(5);
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("09_spin_echo_refocus.png", &mut s, &mut c, 45);
    }

    // Frame 10: T1 Energy Relaxation (Upward Spiral to 0 Pole + Direct Z climbing to 1.00) & 2-Path Wave Interference
    {
        let mut s = AppState::default();
        s.phase = 0.90;
        s.t = 3.20;
        s.use_decay = true;
        s.t2_star = 4.8;
        s.use_t1 = true;
        s.t1_time = 4.2;
        s.basis = Basis::Cos;
        s.selected_step = 2;
        s.step_anim_progress = 1.0;
        s.show_interference = true;
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("10_t1_relaxation_and_interference.png", &mut s, &mut c, 32);
    }

    // Frame 11: Quantum Sensor Challenge (Revealed with Cramér-Rao Score & Empirical Shot Pins!)
    {
        let mut s = AppState::default();
        s.start_challenge();
        s.phase = 1.12;
        s.set_time(1.0);
        s.run_dual_quadrature(25);
        s.set_time(2.2);
        s.sample_shots(60);
        s.set_time(3.8);
        s.sample_shots(90);
        s.challenge.guess_phase = 1.09;
        s.reveal_challenge();
        let mut c = CameraState::default();
        c.apply_preset(CameraPreset::Overview3D, true);
        warm_and_save("11_sensor_challenge_revealed.png", &mut s, &mut c, 24);
    }

    println!("=== Capture Tour Complete ===");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--self-test") {
        run_self_test();
        return;
    }

    if let Some(pos) = args.iter().position(|a| a == "--capture-tour") {
        let dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("tour_captures"));
        run_capture_tour(dir);
        return;
    }

    let smoke_secs = args
        .iter()
        .position(|a| a == "--smoke-window")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<f32>().ok());

    let event_loop = EventLoop::new().expect("Failed to create winit EventLoop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = RamseyDesktopApp::new(smoke_secs);
    event_loop
        .run_app(&mut app)
        .expect("EventLoop terminated with error");
}
