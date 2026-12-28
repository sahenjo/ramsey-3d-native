use crate::camera::{CameraPreset, CameraState};
use crate::physics::{coords, snapped_t, wilson_ci, wrap_pi, AppState, Basis, NoiseModel, ViewLayout};
use egui::{Align2, Color32, FontId, Pos2, Rect, RichText, Stroke, Vec2 as EVec2};
use glam::Vec3;

const CYAN: Color32 = Color32::from_rgb(56, 189, 248);
const AMBER: Color32 = Color32::from_rgb(251, 191, 36);
const EMERALD: Color32 = Color32::from_rgb(52, 211, 153);
const ROSE: Color32 = Color32::from_rgb(251, 113, 133);
const VIOLET: Color32 = Color32::from_rgb(167, 139, 250);
const TEXT: Color32 = Color32::from_rgb(230, 237, 248);
const MUTED: Color32 = Color32::from_rgb(160, 174, 200);
const GLASS: Color32 = Color32::from_rgba_premultiplied(9, 13, 26, 230);

pub struct UiOutput {
    pub toggle_fullscreen: bool,
    pub record_clip: bool,
    pub viewport_3d_rect: Rect,
    pub pointer_over_ui: bool,
}

pub struct UiState {
    pub show_labels: bool,
    dragging_echo: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self::new()
    }
}

struct Label {
    world: Vec3,
    text: String,
    color: Color32,
    priority: i32,
    offset: EVec2,
}

impl UiState {
    pub fn new() -> Self {
        Self {
            show_labels: true,
            dragging_echo: false,
        }
    }

    pub fn configure_style(ctx: &egui::Context) {
        // Load crisp native Windows system fonts (Segoe UI, Consolas, Segoe UI Symbol) with egui defaults as fallback
        let mut fonts = egui::FontDefinitions::default();
        if let Ok(bytes) = std::fs::read("C:\\Windows\\Fonts\\segoeui.ttf") {
            fonts.font_data.insert(
                "segoe_ui".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "segoe_ui".to_owned());
        }
        if let Ok(bytes) = std::fs::read("C:\\Windows\\Fonts\\consola.ttf") {
            fonts.font_data.insert(
                "consolas".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .insert(0, "consolas".to_owned());
        }
        if let Ok(bytes) = std::fs::read("C:\\Windows\\Fonts\\seguisym.ttf") {
            fonts.font_data.insert(
                "segoe_sym".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .push("segoe_sym".to_owned());
            fonts
                .families
                .entry(egui::FontFamily::Monospace)
                .or_default()
                .push("segoe_sym".to_owned());
        }
        ctx.set_fonts(fonts);

        let mut v = egui::Visuals::dark();
        v.panel_fill = GLASS;
        v.window_fill = GLASS;
        v.override_text_color = Some(TEXT);
        v.widgets.inactive.bg_fill = Color32::from_rgb(24, 35, 61);
        v.widgets.inactive.weak_bg_fill = Color32::from_rgb(24, 35, 61);
        v.widgets.hovered.bg_fill = Color32::from_rgb(33, 48, 84);
        v.widgets.hovered.weak_bg_fill = Color32::from_rgb(33, 48, 84);
        v.widgets.active.bg_fill = Color32::from_rgb(40, 62, 110);
        v.selection.bg_fill = Color32::from_rgb(20, 94, 140);
        ctx.set_visuals(v);
        let mut style = (*ctx.global_style()).clone();
        style.spacing.item_spacing = egui::vec2(7.0, 5.0);
        style.spacing.button_padding = egui::vec2(9.0, 4.0);
        ctx.set_global_style(style);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_ui(
        &mut self,
        ctx: &egui::Context,
        state: &mut AppState,
        cam: &mut CameraState,
        fps: f32,
        gpu_name: &str,
        is_fullscreen: bool,
    ) -> UiOutput {
        let mut toggle_fullscreen = false;
        let mut record_clip = false;
        let plain = state.plain_english;

        let mut rect = ctx.content_rect();
        ctx.root_ui(|root| {
        egui::Panel::top("top_bar")
            .exact_size(46.0)
            .frame(egui::Frame::new().fill(GLASS).inner_margin(egui::Margin::symmetric(12, 6)))
            .show(root, |ui| {
                ui.horizontal_centered(|ui| {
                    ui.label(
                        RichText::new(state.txt(
                            "Ramsey Phase 3D",
                            "Qubit Rotation 3D",
                        ))
                        .strong()
                        .size(15.5),
                    );
                    ui.separator();
                    let mut layout = state.layout;
                    ui.selectable_value(&mut layout, ViewLayout::Full3D, "3D Playground");
                    ui.selectable_value(&mut layout, ViewLayout::Split3DAnd2D, "3D + 2D Charts");
                    state.layout = layout;
                    ui.separator();
                    let mut pe = state.plain_english;
                    ui.selectable_value(&mut pe, true, "Plain English");
                    ui.selectable_value(&mut pe, false, "Physics & Formulas");
                    state.plain_english = pe;
                    ui.separator();
                    if ui
                        .selectable_label(state.challenge.active, "Challenge")
                        .on_hover_text("Quantum Sensor Challenge: find a mystery rotation speed within a 200-run shot budget!")
                        .clicked()
                    {
                        if state.challenge.active {
                            state.exit_challenge();
                        } else {
                            state.start_challenge();
                        }
                    }
                    if ui
                        .selectable_label(state.show_interference, state.txt("2-Path Waves", "Wave Mixing"))
                        .on_hover_text("Visualize the two quantum paths interfering constructively into 0 or destructively into 1!")
                        .clicked()
                    {
                        state.show_interference = !state.show_interference;
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let fs = if is_fullscreen { "Exit F11" } else { "F11" };
                        if ui.button(fs).on_hover_text("Toggle borderless fullscreen (F11)").clicked() {
                            toggle_fullscreen = true;
                        }
                        if ui
                            .button("Record Clip")
                            .on_hover_text("Export a 48-frame 1280x720 GPU PNG animation sequence of the current setup")
                            .clicked()
                        {
                            record_clip = true;
                        }
                        if gpu_name.contains("Hardware RT") {
                            if state.ray_tracing {
                                if ui
                                    .selectable_label(state.rt_ultra, "Ultra RT")
                                    .on_hover_text("Enable 4-ray stratified hardware RT soft area-light shadows (RT Cores)")
                                    .clicked()
                                {
                                    state.rt_ultra = !state.rt_ultra;
                                }
                            }
                            let rt_lbl = if state.ray_tracing { "⚡ RTX ON" } else { "RTX OFF" };
                            let rt_col = if state.ray_tracing { TEXT } else { MUTED };
                            if ui
                                .selectable_label(state.ray_tracing, RichText::new(rt_lbl).color(rt_col).strong())
                                .on_hover_text("Toggle live Hardware Vulkan Ray Tracing (BLAS/TLAS RT-Core reflections, soft shadows & crystal optics)")
                                .clicked()
                            {
                                state.ray_tracing = !state.ray_tracing;
                            }
                        }
                        ui.checkbox(&mut state.show_particles, "Particles");
                        ui.label(
                            RichText::new(format!("{} · {:.0} FPS", short_gpu(gpu_name), fps))
                                .color(EMERALD)
                                .monospace()
                                .size(11.5),
                        );
                    });
                });
            });

        // ------------------------------------------------------------ bottom dock
        let minimized = state.hud_minimized;
        let (l1, l2, rgb) = state.coach_diagnosis();
        let coach_col = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
        egui::Panel::bottom("control_dock")
            .frame(egui::Frame::new().fill(GLASS).inner_margin(egui::Margin::symmetric(12, 6)))
            .show(root, |ui| {
                ui.horizontal(|ui| {
                    ui.vertical(|ui| {
                        ui.label(RichText::new(&l1).monospace().size(12.5));
                        ui.label(RichText::new(&l2).color(coach_col).size(12.5));
                    });
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                        let txt = if minimized { "▴ Show Controls" } else { "▾ Hide Controls" };
                        if ui.button(txt).clicked() {
                            state.hud_minimized = !state.hud_minimized;
                        }
                    });
                });
                if !state.hud_minimized {
                    self.pulse_timeline(ui, state, cam);
                    ui.separator();
                    self.controls(ui, state, cam);
                }
            });

        // ------------------------------------------------------------ right charts drawer
        if state.layout == ViewLayout::Split3DAnd2D {
            egui::Panel::right("charts_drawer")
                .default_size(440.0)
                .frame(egui::Frame::new().fill(GLASS).inner_margin(egui::Margin::same(10)))
                .show(root, |ui| {
                    self.charts(ui, state);
                });
        }
        rect = root.available_rect_before_wrap();
        });

        // ------------------------------------------------------------ floating pills (strictly inside 3D viewport rect!)
        let stack_pills = rect.width() < 930.0;
        egui::Area::new(egui::Id::unique("top_pills_row"))
            .fixed_pos(rect.min + egui::vec2(10.0, 10.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                ui.set_width((rect.width() - 20.0).max(320.0));
                let draw_try = |ui: &mut egui::Ui, state: &mut AppState, cam: &mut CameraState| {
                    egui::Frame::new()
                        .fill(GLASS)
                        .corner_radius(9.0)
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label(RichText::new("★ Try:").color(AMBER).strong().size(12.0));
                                let names = [
                                    (state.txt("1. Helix", "1. Corkscrew"), "Watch the spinning arrow stretch into a 3D corkscrew whose shadows are the Cosine and Sine waves."),
                                    (state.txt("2. ±ω Flip", "2. ±Speed"), "Flip the speed sign: Cosine stays identical while Sine flips upside-down!"),
                                    (state.txt("3. Direct Z", "3. 50/50"), "Skip the final 90° pulse: every run becomes a 50/50 toss."),
                                    (state.txt("4. T₂* Fade", "4. Fading"), "Watch 24,000 quantum particles drift out of step and flatten the wave."),
                                    (state.txt("5. Hahn Echo", "5. Spin Echo"), "Fire a 180° flip halfway through: watch 24,000 scattered particles race back into a glowing echo!"),
                                ];
                                for (i, (n, tip)) in names.iter().enumerate() {
                                    let id = (i + 1) as u8;
                                    let active = state.active_aha.map(|(a, _)| a) == Some(id);
                                    if ui
                                        .selectable_label(active, RichText::new(*n).size(12.0))
                                        .on_hover_text(*tip)
                                        .clicked()
                                    {
                                        state.trigger_aha_scenario(id);
                                        cam.apply_preset(CameraPreset::Overview3D, false);
                                    }
                                }
                            });
                        });
                };
                let draw_view = |ui: &mut egui::Ui, cam: &mut CameraState| {
                    egui::Frame::new()
                        .fill(GLASS)
                        .corner_radius(9.0)
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                                ui.label(RichText::new("View:").color(CYAN).strong().size(12.0));
                                for p in [
                                    CameraPreset::Overview3D,
                                    CameraPreset::GlobeCloseUp,
                                    CameraPreset::CosineFloor,
                                    CameraPreset::SineWall,
                                    CameraPreset::CompassBarrel,
                                ] {
                                    let sel = cam.active_preset == Some(p);
                                    let short = match (p, plain) {
                                        (CameraPreset::Overview3D, _) => "3D",
                                        (CameraPreset::GlobeCloseUp, true) => "Globe",
                                        (CameraPreset::GlobeCloseUp, false) => "Bloch",
                                        (CameraPreset::CosineFloor, _) => "Cosine",
                                        (CameraPreset::SineWall, _) => "Sine",
                                        (CameraPreset::CompassBarrel, _) => "Compass",
                                    };
                                    if ui.selectable_label(sel, RichText::new(short).size(12.0)).clicked() {
                                        cam.apply_preset(p, false);
                                    }
                                }
                            });
                        });
                };

                if stack_pills {
                    ui.vertical(|ui| {
                        draw_try(ui, state, cam);
                        draw_view(ui, cam);
                    });
                } else {
                    ui.horizontal(|ui| {
                        draw_try(ui, state, cam);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            draw_view(ui, cam);
                        });
                    });
                }
            });

        let banner_y = if stack_pills { rect.min.y + 84.0 } else { rect.min.y + 52.0 };
        let banner = state
            .aha_banner_text()
            .map(|s| s.to_string())
            .or_else(|| state.status_toast.as_ref().map(|(s, _)| s.clone()));
        if let Some(text) = banner {
            let bw = (rect.width() - 40.0).min(680.0);
            egui::Area::new(egui::Id::unique("banner"))
                .fixed_pos(Pos2::new(rect.center().x - bw * 0.5, banner_y))
                .order(egui::Order::Foreground)
                .show(ctx, |ui| {
                    egui::Frame::new()
                        .fill(Color32::from_rgba_premultiplied(16, 34, 62, 236))
                        .corner_radius(9.0)
                        .inner_margin(egui::Margin::symmetric(12, 6))
                        .stroke(Stroke::new(1.0, CYAN))
                        .show(ui, |ui| {
                            ui.set_max_width(bw);
                            ui.label(RichText::new(text).size(12.5));
                        });
                });
        }

        egui::Area::new(egui::Id::unique("hint"))
            .fixed_pos(Pos2::new(rect.min.x + 12.0, rect.max.y - 20.0))
            .order(egui::Order::Foreground)
            .interactable(false)
            .show(ctx, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
                ui.label(
                    RichText::new(state.txt(
                        "Drag: orbit · Right-drag: pan · Scroll: zoom · Grab green arrow tip (ω) or glass slice (t) · Click wall to jump",
                        "Drag empty space to orbit · Scroll to zoom · Grab green arrow tip (speed) or glass slice (wait time) · Click a wall to jump",
                    ))
                    .color(MUTED)
                    .size(11.0),
                );
            });

        // Floating Quantum Sensor Challenge card (bottom-right of 3D viewport)
        if state.challenge.active {
            self.challenge_card(ctx, state, rect);
        }

        // Floating 2-Path Wave Interference card (bottom-left above hint when enabled)
        if state.show_interference {
            self.interference_card(ctx, state, rect);
        }

        // ------------------------------------------------------------ 3D labels
        if self.show_labels && rect.width() > 100.0 && rect.height() > 100.0 {
            self.paint_labels(ctx, state, cam, rect);
        }

        UiOutput {
            toggle_fullscreen,
            record_clip,
            viewport_3d_rect: rect,
            pointer_over_ui: ctx.egui_wants_pointer_input() || ctx.egui_is_using_pointer(),
        }
    }

    // ---------------------------------------------------------------- pulse sequence timeline
    fn pulse_timeline(&mut self, ui: &mut egui::Ui, state: &mut AppState, cam: &mut CameraState) {
        let w = ui.available_width().max(260.0);
        let (resp, p) = ui.allocate_painter(egui::vec2(w, 34.0), egui::Sense::click_and_drag());
        let r = resp.rect;
        p.rect_filled(r, 6.0, Color32::from_rgb(10, 16, 32));
        p.rect_stroke(
            r,
            6.0,
            Stroke::new(1.0, Color32::from_rgb(35, 50, 84)),
            egui::StrokeKind::Inside,
        );

        let x0 = r.min.x + 12.0;
        let x1 = r.max.x - 12.0;
        let mid_y = r.center().y;
        p.line_segment(
            [Pos2::new(x0, mid_y), Pos2::new(x1, mid_y)],
            Stroke::new(1.5, Color32::from_rgb(58, 78, 118)),
        );

        let prep_x = x0 + 58.0;
        let meas_x = x1 - 58.0;
        let read_x = meas_x - 86.0;
        let wait_start = prep_x + 48.0;
        let wait_end = read_x - 48.0;

        let draw_block = |cx: f32, bw: f32, col: Color32, text: &str, active: bool| -> Rect {
            let br = Rect::from_center_size(Pos2::new(cx, mid_y), egui::vec2(bw, 22.0));
            let fill = Color32::from_rgba_unmultiplied(
                col.r(),
                col.g(),
                col.b(),
                if active { 95 } else { 42 },
            );
            p.rect_filled(br, 5.0, fill);
            p.rect_stroke(
                br,
                5.0,
                Stroke::new(if active { 1.8 } else { 1.0 }, col),
                egui::StrokeKind::Inside,
            );
            p.text(
                br.center(),
                Align2::CENTER_CENTER,
                text,
                FontId::proportional(11.0),
                TEXT,
            );
            br
        };

        // Wait span highlight
        let wait_r = Rect::from_min_max(
            Pos2::new(wait_start, mid_y - 9.0),
            Pos2::new(wait_end, mid_y + 9.0),
        );
        p.rect_filled(
            wait_r,
            4.0,
            Color32::from_rgba_unmultiplied(
                167,
                139,
                250,
                if state.selected_step == 2 { 55 } else { 22 },
            ),
        );

        let r1 = draw_block(
            prep_x,
            88.0,
            CYAN,
            state.txt("1: R_y(+π/2)", "1: 90° Start"),
            state.selected_step == 1,
        );
        let r3_lbl = match state.basis {
            Basis::Cos => state.txt("3: R_y(−π/2)", "3: 90° Cos"),
            Basis::Sin => state.txt("3: R_x(+π/2)", "3: 90° Sin"),
            Basis::Z => state.txt("3: No Pulse", "3: Skip Pulse"),
        };
        let r3_col = match state.basis {
            Basis::Cos => CYAN,
            Basis::Sin => AMBER,
            Basis::Z => ROSE,
        };
        let r3 = draw_block(read_x, 86.0, r3_col, r3_lbl, state.selected_step == 3);
        let r4 = draw_block(
            meas_x,
            86.0,
            EMERALD,
            state.txt("4: Z Readout", "4: Check 0/1"),
            state.selected_step == 4,
        );

        // Draggable 180-deg Spin Echo pulse block inside wait interval
        let mut echo_r: Option<Rect> = None;
        if state.spin_echo && wait_end > wait_start + 90.0 {
            let ex = wait_start + state.echo_frac * (wait_end - wait_start);
            let er = draw_block(
                ex,
                96.0,
                AMBER,
                &format!("⚡ 180° ({:.0}%)", state.echo_frac * 100.0),
                true,
            );
            echo_r = Some(er);
        } else {
            p.text(
                wait_r.center(),
                Align2::CENTER_CENTER,
                format!(
                    "{}: t = {:.2}{}",
                    state.txt("2: Free evolution", "2: Wait while angle turns"),
                    state.t,
                    if state.use_decay { " (fading)" } else { "" }
                ),
                FontId::proportional(11.0),
                VIOLET,
            );
        }

        // Cleanly separate dragging the 180-deg echo handle from clicking Step 1/2/3/4 blocks
        if resp.drag_started() {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.dragging_echo = state.spin_echo
                    && wait_end > wait_start + 40.0
                    && echo_r.map(|er| er.expand(14.0).contains(pos)).unwrap_or(false);
            }
        }
        if resp.drag_stopped() {
            self.dragging_echo = false;
        }

        if let Some(pos) = resp.interact_pointer_pos() {
            if self.dragging_echo && state.spin_echo && resp.dragged() && wait_end > wait_start + 40.0 {
                let frac = ((pos.x - wait_start) / (wait_end - wait_start)).clamp(0.15, 0.85);
                state.set_echo_frac(frac);
            } else if resp.clicked() {
                if let Some(er) = echo_r {
                    if er.contains(pos) {
                        state.set_echo_frac(0.50);
                        return;
                    }
                }
                let clicked_step = if r1.contains(pos) {
                    Some(1)
                } else if r3.contains(pos) {
                    Some(3)
                } else if r4.contains(pos) {
                    Some(4)
                } else if wait_r.contains(pos) {
                    Some(2)
                } else {
                    None
                };
                if let Some(s) = clicked_step {
                    state.playing_sequence = false;
                    state.select_step(s, true);
                    if cam.ortho_blend > 0.25 {
                        cam.apply_preset(CameraPreset::Overview3D, false);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- challenge HUD card
    fn challenge_card(&mut self, ctx: &egui::Context, state: &mut AppState, vp: Rect) {
        let card_w = 310.0;
        let pos = Pos2::new(
            (vp.max.x - card_w - 12.0).max(vp.min.x + 12.0),
            (vp.max.y - 216.0).max(vp.min.y + 60.0),
        );
        egui::Area::new(egui::Id::unique("challenge_card"))
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_premultiplied(11, 18, 36, 240))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::same(11))
                    .stroke(Stroke::new(1.2, AMBER))
                    .show(ui, |ui| {
                        ui.set_width(card_w - 22.0);
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("🎯 Quantum Sensor Challenge")
                                    .color(AMBER)
                                    .strong()
                                    .size(13.5),
                            );
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("✕").clicked() {
                                    state.exit_challenge();
                                }
                            });
                        });

                        let rem = state.challenge.remaining();
                        let frac = (rem as f32) / (state.challenge.budget_total.max(1) as f32);
                        ui.label(
                            RichText::new(format!(
                                "Shots left: {} / {}",
                                rem, state.challenge.budget_total
                            ))
                            .monospace()
                            .color(if rem > 40 { EMERALD } else { ROSE })
                            .size(12.0),
                        );
                        ui.add(egui::ProgressBar::new(frac).desired_height(6.0));

                        if !state.challenge.revealed {
                            ui.label(
                                RichText::new(state.txt(
                                    "Sample small t first (unwrap 2π), then refine near t ≈ T₂*.",
                                    "Tip: Measure at short t ≈ 1.0 first so it hasn't lapped 360°, then refine near T₂*!",
                                ))
                                .color(MUTED)
                                .size(11.0),
                            );
                            let mut g = state.challenge.guess_phase;
                            ui.add(
                                egui::Slider::new(&mut g, -2.0..=2.0)
                                    .fixed_decimals(2)
                                    .text(state.txt("ω guess", "Your guess")),
                            );
                            state.challenge.guess_phase = g;
                            ui.horizontal(|ui| {
                                if ui.button("Reveal & Score!").clicked() {
                                    state.reveal_challenge();
                                }
                                if ui.button("New Mystery").clicked() {
                                    state.start_challenge();
                                }
                            });
                        } else if let Some(sc) = state.challenge.last_score {
                            let rank_col = match sc.rank {
                                "S" => EMERALD,
                                "A" => CYAN,
                                "B" => AMBER,
                                _ => ROSE,
                            };
                            ui.label(
                                RichText::new(format!(
                                    "Rank {}  |  Error: {:.3} rad/t",
                                    sc.rank, sc.abs_error
                                ))
                                .color(rank_col)
                                .strong()
                                .size(14.0),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "True: {:+.2} · Guess: {:+.2} · Bound σ≈{:.3} ({} runs)",
                                    sc.true_phase, sc.guess_phase, sc.crlb_sigma, sc.shots_used
                                ))
                                .monospace()
                                .size(11.0),
                            );
                            ui.horizontal(|ui| {
                                if ui.button("Play Another Round").clicked() {
                                    state.start_challenge();
                                }
                                if ui.button("Done").clicked() {
                                    state.exit_challenge();
                                }
                            });
                        }
                    });
            });
    }

    // ---------------------------------------------------------------- Step-3 2-path wave interference overlay
    fn interference_card(&mut self, ctx: &egui::Context, state: &AppState, vp: Rect) {
        let card_w = 340.0;
        let pos = Pos2::new(
            vp.min.x + 12.0,
            (vp.max.y - 232.0).max(vp.min.y + 60.0),
        );
        egui::Area::new(egui::Id::unique("interference_card"))
            .fixed_pos(pos)
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::new()
                    .fill(Color32::from_rgba_premultiplied(10, 16, 32, 238))
                    .corner_radius(10.0)
                    .inner_margin(egui::Margin::same(10))
                    .stroke(Stroke::new(1.0, CYAN))
                    .show(ui, |ui| {
                        ui.set_width(card_w - 20.0);
                        ui.label(
                            RichText::new(state.txt(
                                "Step-3 Two-Path Amplitude Interference",
                                "Why Step 3 Works: Two Waves Adding & Cancelling",
                            ))
                            .color(CYAN)
                            .strong()
                            .size(12.5),
                        );

                        let (resp, painter) =
                            ui.allocate_painter(egui::vec2(card_w - 22.0, 118.0), egui::Sense::hover());
                        let r = resp.rect;
                        painter.rect_filled(r, 6.0, Color32::from_rgb(7, 11, 22));

                        if state.hide_phase {
                            painter.text(
                                r.center(),
                                Align2::CENTER_CENTER,
                                "Wave phase hidden during Challenge / Quiz mode",
                                FontId::proportional(11.5),
                                AMBER,
                            );
                        } else if state.basis == Basis::Z {
                            painter.text(
                                r.center(),
                                Align2::CENTER_CENTER,
                                "No Final Pulse — the two paths never mix!",
                                FontId::proportional(11.5),
                                ROSE,
                            );
                        } else {
                            let shift = match state.basis {
                                Basis::Cos => state.t * state.phase,
                                Basis::Sin => state.t * state.phase - std::f32::consts::FRAC_PI_2,
                                Basis::Z => 0.0,
                            };
                            let mid_y = r.center().y;
                            let amp = r.height() * 0.20;
                            let n = 100usize;
                            let mk = |f: &dyn Fn(f32) -> f32| -> Vec<Pos2> {
                                (0..=n)
                                    .map(|i| {
                                        let u = i as f32 / n as f32;
                                        let x = r.min.x + 8.0 + u * (r.width() - 16.0);
                                        let carrier = u * std::f32::consts::TAU * 2.5;
                                        Pos2::new(x, mid_y - f(carrier) * amp)
                                    })
                                    .collect()
                            };
                            let w0 = mk(&|c| c.cos());
                            let w1 = mk(&|c| (c + shift).cos());
                            let w_sum = mk(&|c| 0.5 * (c.cos() + (c + shift).cos()) * 1.85);
                            let w_diff = mk(&|c| 0.5 * (c.cos() - (c + shift).cos()) * 1.85);

                            painter.add(egui::Shape::line(
                                w0,
                                Stroke::new(1.1, Color32::from_rgba_unmultiplied(148, 163, 184, 150)),
                            ));
                            painter.add(egui::Shape::line(
                                w1,
                                Stroke::new(1.1, Color32::from_rgba_unmultiplied(167, 139, 250, 180)),
                            ));
                            painter.add(egui::Shape::line(w_sum, Stroke::new(2.2, CYAN)));
                            painter.add(egui::Shape::line(
                                w_diff,
                                Stroke::new(1.6, Color32::from_rgba_unmultiplied(251, 113, 133, 210)),
                            ));

                            let p0 = state.true_prob(state.basis, state.t) * 100.0;
                            painter.text(
                                Pos2::new(r.min.x + 8.0, r.min.y + 8.0),
                                Align2::LEFT_TOP,
                                format!("Sum → 0 ({p0:.0}%)"),
                                FontId::monospace(10.5),
                                CYAN,
                            );
                            painter.text(
                                Pos2::new(r.max.x - 8.0, r.min.y + 8.0),
                                Align2::RIGHT_TOP,
                                format!("Diff → 1 ({:.0}%)", 100.0 - p0),
                                FontId::monospace(10.5),
                                ROSE,
                            );
                        }
                        ui.label(
                            RichText::new(state.txt(
                                "Gray: |0⟩ · Violet: e^(iθ)|1⟩ · Cyan: (|0⟩+e^(iθ)|1⟩)/2 · Rose: difference",
                                "In sync → waves add up (mostly 0s). Opposite → waves cancel (mostly 1s)!",
                            ))
                            .color(MUTED)
                            .size(10.5),
                        );
                    });
            });
    }

    // ---------------------------------------------------------------- controls dock
    fn controls(&mut self, ui: &mut egui::Ui, state: &mut AppState, cam: &mut CameraState) {
        let plain = state.plain_english;
        ui.columns(4, |cols| {
            // Column 1: rotation speed
            {
                let ui = &mut cols[0];
                ui.label(RichText::new(state.txt("Phase rate ω", "Rotation Speed")).color(AMBER).strong());
                let mut ph = state.phase;
                ui.add_enabled_ui(!state.hide_phase, |ui| {
                    let r = ui
                        .add(egui::Slider::new(&mut ph, -2.0..=2.0).fixed_decimals(2).suffix(" rad/t"))
                        .on_hover_text(if plain {
                            "How fast the qubit's hidden angle turns while you wait."
                        } else {
                            "Hidden phase rate ω: θ = ω·t."
                        });
                    if r.changed() {
                        state.active_aha = None;
                        state.set_phase(ph);
                    }
                });
                ui.horizontal(|ui| {
                    let label = if state.hide_phase {
                        state.txt("Reveal ω", "Show True Speed")
                    } else {
                        state.txt("Quiz mode", "Hide Speed (Test Yourself)")
                    };
                    if ui
                        .selectable_label(state.hide_phase, label)
                        .on_hover_text("Hide the true speed, arrow and waves — infer it from measurements.")
                        .clicked()
                    {
                        state.hide_phase = !state.hide_phase;
                    }
                    if ui.button(state.txt("Randomize", "New Random Speed")).clicked() {
                        state.randomize_phase();
                    }
                });
            }
            // Column 2: wait time, strength, fading
            {
                let ui = &mut cols[1];
                ui.label(RichText::new(state.txt("Evolution time t", "Wait Time")).color(CYAN).strong());
                let mut t = state.t;
                if ui
                    .add(egui::Slider::new(&mut t, 0.0..=10.0).fixed_decimals(2))
                    .on_hover_text(if plain {
                        "How long the angle keeps turning before the check. Waiting longer turns it further."
                    } else {
                        "Free-evolution time between the two π/2 pulses."
                    })
                    .changed()
                {
                    state.active_aha = None;
                    state.set_time(t);
                }
                ui.horizontal(|ui| {
                    let pl = if state.playing_t { "⏸ Pause" } else { "▶ Play" };
                    if ui.button(pl).clicked() {
                        state.toggle_play_t();
                    }
                    if ui.button("t = 0").clicked() {
                        state.reset_time();
                    }
                });
                let mut c = state.contrast;
                if ui
                    .add(egui::Slider::new(&mut c, 0.05..=0.5).fixed_decimals(2).text(state.txt("contrast", "Wave strength")))
                    .on_hover_text("How tall the wave swings around 0.50. 0.50 = full 0%–100%.")
                    .changed()
                {
                    state.set_contrast(c);
                }
                let mut dec = state.use_decay;
                if ui
                    .checkbox(&mut dec, state.txt("T₂* dephasing", "Fade over wait time (T₂*)"))
                    .on_hover_text("Real hardware blurs the angle the longer you wait, flattening the wave toward 50/50.")
                    .changed()
                {
                    state.set_use_decay(dec);
                }
                if state.use_decay {
                    ui.horizontal(|ui| {
                        let mut t2 = state.t2_star;
                        if ui
                            .add(egui::Slider::new(&mut t2, 1.0..=10.0).fixed_decimals(1).text("T₂*"))
                            .changed()
                        {
                            state.set_t2_star(t2);
                        }
                        let mut nm = state.noise_model;
                        ui.selectable_value(&mut nm, NoiseModel::Markovian, state.txt("White", "Jitter"))
                            .on_hover_text("Fast random jitter (exponential decay; Spin Echo cannot undo it).");
                        ui.selectable_value(&mut nm, NoiseModel::QuasiStatic, state.txt("1/f Gauss", "1/f Drift"))
                            .on_hover_text("Slow static drift (Gaussian decay; 180° Spin Echo cancels it!).");
                        if nm != state.noise_model {
                            state.set_noise_model(nm);
                        }
                    });
                }
                ui.horizontal(|ui| {
                    let mut echo = state.spin_echo;
                    if ui
                        .checkbox(&mut echo, state.txt("180° Hahn Echo", "180° Spin Echo"))
                        .on_hover_text("Inserts a 180° flip pulse halfway through wait time to refocus slow 1/f drift!")
                        .changed()
                    {
                        state.set_spin_echo(echo);
                    }
                    let mut t1_on = state.use_t1;
                    if ui
                        .checkbox(&mut t1_on, state.txt("T₁ relax", "T₁ Energy Loss"))
                        .on_hover_text("Models real qubits gradually relaxing back up to 0 (Top), bounding T₂ ≤ 2·T₁.")
                        .changed()
                    {
                        state.set_use_t1(t1_on);
                    }
                });
                if state.use_t1 {
                    let mut t1 = state.t1_time;
                    if ui
                        .add(egui::Slider::new(&mut t1, 1.5..=20.0).fixed_decimals(1).text("T₁"))
                        .changed()
                    {
                        state.set_t1_time(t1);
                    }
                }
            }
            // Column 3: direction + steps
            {
                let ui = &mut cols[2];
                ui.label(RichText::new(state.txt("Measurement basis", "Which Direction To Check")).color(EMERALD).strong());
                ui.horizontal(|ui| {
                    for b in [Basis::Cos, Basis::Sin, Basis::Z] {
                        let sel = state.basis == b;
                        if ui
                            .selectable_label(sel, b.label(plain))
                            .on_hover_text(match b {
                                Basis::Cos => "Final 90° pulse maps the front-back (Cosine) axis onto 0/1.",
                                Basis::Sin => "Final 90° pulse shifted by 90° maps the left-right (Sine) axis onto 0/1.",
                                Basis::Z => "Skip the final pulse: the angle stays hidden and every check is 50/50.",
                            })
                            .clicked()
                        {
                            state.set_basis(b);
                        }
                    }
                });
                ui.horizontal(|ui| {
                    for s in 1..=4u8 {
                        let sel = state.selected_step == s;
                        if ui.selectable_label(sel, format!("Step {s}")).clicked() {
                            state.playing_sequence = false;
                            state.select_step(s, true);
                            if cam.ortho_blend > 0.25 {
                                cam.apply_preset(CameraPreset::Overview3D, false);
                            }
                        }
                    }
                });
                let lbl = if state.playing_sequence { "⏹ Stop" } else { "▶ Watch Steps 1→4" };
                if ui.button(lbl).clicked() {
                    state.toggle_step_sequence();
                    if state.playing_sequence && cam.ortho_blend > 0.25 {
                        cam.apply_preset(CameraPreset::Overview3D, false);
                    }
                }
                ui.label(RichText::new(step_caption(state.selected_step, plain)).color(MUTED).size(11.5));
            }
            // Column 4: shots
            {
                let ui = &mut cols[3];
                ui.label(RichText::new(state.txt("Repeated shots", "Repeat The Measurement")).color(ROSE).strong());
                ui.horizontal(|ui| {
                    for (n, name) in [(1u32, "+1 Run"), (10, "+10"), (100, "+100"), (1000, "+1000")] {
                        if ui.button(name).clicked() {
                            state.sample_shots(n);
                        }
                    }
                    if ui.button("Clear").clicked() {
                        state.clear_shots();
                    }
                });
                if ui
                    .button(state.txt("Run Cos + Sin (200 each)", "Run Cosine + Sine (200 each)"))
                    .on_hover_text("Measure both directions to pinpoint the exact angle.")
                    .clicked()
                {
                    state.run_dual_quadrature(200);
                }
                if let Some(r) = state.current_shot_record() {
                    let ci = wilson_ci(r.n0, r.n, 1.0);
                    ui.label(
                        RichText::new(format!(
                            "N = {} · 0s {:.1}% [{:.1}–{:.1}] · true {:.1}%",
                            r.n,
                            ci.phat * 100.0,
                            ci.lo * 100.0,
                            ci.hi * 100.0,
                            if state.hide_phase { f32::NAN } else { state.true_prob(state.basis, snapped_t(state.t)) * 100.0 }
                        ))
                        .monospace()
                        .size(11.5),
                    );
                } else {
                    ui.label(RichText::new("No runs yet at this wait time.").color(MUTED).size(11.5));
                }
            }
        });
    }

    // ---------------------------------------------------------------- 2D charts
    fn charts(&mut self, ui: &mut egui::Ui, state: &mut AppState) {
        let plain = state.plain_english;
        ui.label(
            RichText::new(state.txt("P(0) vs. evolution time t", "Chance of Getting 0 vs. Wait Time"))
                .strong()
                .size(14.0),
        );
        let w = ui.available_width();
        let (resp, painter) = ui.allocate_painter(egui::vec2(w, 250.0), egui::Sense::click_and_drag());
        let r = resp.rect;
        painter.rect_filled(r, 8.0, Color32::from_rgb(8, 13, 26));
        let pl = r.shrink2(egui::vec2(8.0, 14.0));
        let plot = Rect::from_min_max(Pos2::new(pl.min.x + 34.0, pl.min.y), Pos2::new(pl.max.x - 6.0, pl.max.y - 18.0));
        let xo = |t: f32| plot.min.x + t / 10.0 * plot.width();
        let yo = |p: f32| plot.max.y - p * plot.height();
        for k in 0..=4 {
            let p = k as f32 * 0.25;
            painter.line_segment(
                [Pos2::new(plot.min.x, yo(p)), Pos2::new(plot.max.x, yo(p))],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, if k == 2 { 70 } else { 28 })),
            );
            painter.text(Pos2::new(plot.min.x - 4.0, yo(p)), Align2::RIGHT_CENTER, format!("{p:.2}"), FontId::monospace(10.0), MUTED);
        }
        for k in 0..=5 {
            let t = k as f32 * 2.0;
            painter.line_segment(
                [Pos2::new(xo(t), plot.min.y), Pos2::new(xo(t), plot.max.y)],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 28)),
            );
            painter.text(Pos2::new(xo(t), plot.max.y + 3.0), Align2::CENTER_TOP, format!("{t:.0}"), FontId::monospace(10.0), MUTED);
        }
        painter.text(
            Pos2::new(plot.min.x + 6.0, yo(0.93)),
            Align2::LEFT_CENTER,
            state.txt("↑ 1.00 → |0⟩", "↑ 1.00 = almost all 0s"),
            FontId::proportional(10.0),
            Color32::from_rgba_unmultiplied(56, 189, 248, 190),
        );
        painter.text(
            Pos2::new(plot.min.x + 6.0, yo(0.07)),
            Align2::LEFT_CENTER,
            state.txt("↓ 0.00 → |1⟩ (equally strong)", "↓ 0.00 = almost all 1s (equally strong!)"),
            FontId::proportional(10.0),
            Color32::from_rgba_unmultiplied(251, 113, 133, 190),
        );
        if state.use_decay && state.basis != Basis::Z {
            let a = (0.5 * state.t2_star).min(10.0);
            let b = (1.25 * state.t2_star).min(10.0);
            painter.rect_filled(
                Rect::from_min_max(Pos2::new(xo(a), plot.min.y), Pos2::new(xo(b), plot.max.y)),
                0.0,
                Color32::from_rgba_unmultiplied(52, 211, 153, 20),
            );
            let f = 2.5 * state.t2_star;
            if f < 10.0 {
                painter.rect_filled(
                    Rect::from_min_max(Pos2::new(xo(f), plot.min.y), Pos2::new(xo(10.0), plot.max.y)),
                    0.0,
                    Color32::from_rgba_unmultiplied(251, 113, 133, 16),
                );
            }
            let env = |s: f32| -> Vec<Pos2> {
                (0..=120)
                    .map(|i| {
                        let t = i as f32 / 120.0 * 10.0;
                        Pos2::new(xo(t), yo(0.5 + s * state.eff_contrast_at(t)))
                    })
                    .collect()
            };
            painter.add(egui::Shape::line(env(1.0), Stroke::new(1.0, Color32::from_rgba_unmultiplied(167, 139, 250, 150))));
            painter.add(egui::Shape::line(env(-1.0), Stroke::new(1.0, Color32::from_rgba_unmultiplied(167, 139, 250, 150))));
        }
        if !state.hide_phase {
            for (b, col) in [(Basis::Cos, CYAN), (Basis::Sin, AMBER)] {
                let pts: Vec<Pos2> = (0..=300)
                    .map(|i| {
                        let t = i as f32 / 300.0 * 10.0;
                        Pos2::new(xo(t), yo(state.true_prob(b, t)))
                    })
                    .collect();
                let w = if state.basis == b { 2.4 } else { 1.2 };
                painter.add(egui::Shape::line(pts, Stroke::new(w, col)));
            }
            let p = state.true_prob(state.basis, state.t);
            painter.circle_filled(Pos2::new(xo(state.t), yo(p)), 5.0, EMERALD);
        } else {
            painter.text(plot.center(), Align2::CENTER_CENTER, state.txt("Curve hidden — sample at several t", "True wave hidden — measure at a few wait times to map it out!"), FontId::proportional(12.0), AMBER);
        }
        painter.line_segment(
            [Pos2::new(xo(state.t), plot.min.y), Pos2::new(xo(state.t), plot.max.y)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 90)),
        );
        let recs = state.shot_records.clone();
        for rec in recs.iter().filter(|r| r.n > 0 && r.basis == state.basis) {
            let ci = wilson_ci(rec.n0, rec.n, 1.0);
            let x = xo(rec.t_snap);
            painter.line_segment([Pos2::new(x, yo(ci.lo)), Pos2::new(x, yo(ci.hi))], Stroke::new(1.5, EMERALD));
            painter.circle_filled(Pos2::new(x, yo(ci.phat)), 3.5, EMERALD);
        }
        if resp.clicked() || resp.dragged() {
            if let Some(pos) = resp.interact_pointer_pos() {
                let t = ((pos.x - plot.min.x) / plot.width() * 10.0).clamp(0.0, 10.0);
                state.active_aha = None;
                state.set_time((t * 100.0).round() / 100.0);
            }
        }

        ui.add_space(8.0);
        ui.label(
            RichText::new(state.txt("I–Q phase compass", "Finding The Exact Angle"))
                .strong()
                .size(14.0),
        );
        let (_resp2, p2) = ui.allocate_painter(egui::vec2(w, 230.0), egui::Sense::hover());
        let r2 = _resp2.rect;
        p2.rect_filled(r2, 8.0, Color32::from_rgb(8, 13, 26));
        let c = Pos2::new(r2.min.x + 86.0, r2.center().y);
        let rad = 64.0;
        p2.circle_stroke(c, rad, Stroke::new(1.0, Color32::from_rgba_unmultiplied(148, 163, 184, 90)));
        p2.line_segment([Pos2::new(c.x - rad - 8.0, c.y), Pos2::new(c.x + rad + 8.0, c.y)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 120)));
        p2.line_segment([Pos2::new(c.x, c.y + rad + 8.0), Pos2::new(c.x, c.y - rad - 8.0)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(251, 191, 36, 120)));
        p2.text(Pos2::new(c.x + rad + 6.0, c.y + 8.0), Align2::RIGHT_TOP, state.txt("+I cos", "+X Cos"), FontId::monospace(10.0), CYAN);
        p2.text(Pos2::new(c.x + 4.0, c.y - rad - 10.0), Align2::LEFT_BOTTOM, state.txt("+Q sin", "+Y Sin"), FontId::monospace(10.0), AMBER);
        let to = |x: f32, y: f32| Pos2::new(c.x + x * rad, c.y - y * rad);
        let tx = r2.min.x + 178.0;
        if let Some(d) = state.dual_result {
            let rc = d.v_at_run.max(0.05);
            p2.circle_stroke(c, rc * rad, Stroke::new(1.0, Color32::from_rgba_unmultiplied(167, 139, 250, 150)));
            if !state.hide_phase {
                p2.line_segment([c, to(rc * d.true_theta_at_run.cos(), rc * d.true_theta_at_run.sin())], Stroke::new(1.5, Color32::from_rgba_unmultiplied(203, 213, 225, 190)));
            }
            let ic = d.i_val.clamp(-1.0, 1.0);
            let qc = d.q_val.clamp(-1.0, 1.0);
            p2.line_segment([to(ic, -1.0), to(ic, 1.0)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 130)));
            p2.line_segment([to(-1.0, qc), to(1.0, qc)], Stroke::new(1.0, Color32::from_rgba_unmultiplied(251, 191, 36, 130)));
            let ca = (d.i_val / rc).clamp(-1.0, 1.0).acos();
            for a in [ca, -ca] {
                p2.circle_stroke(to(rc * a.cos(), rc * a.sin()), 4.5, Stroke::new(1.6, CYAN));
            }
            let sa = (d.q_val / rc).clamp(-1.0, 1.0).asin();
            for a in [sa, std::f32::consts::PI - sa] {
                p2.circle_stroke(to(rc * a.cos(), rc * a.sin()), 4.5, Stroke::new(1.6, AMBER));
            }
            let sc = if d.r_hat > 1.0 { 1.0 / d.r_hat } else { 1.0 };
            p2.line_segment([c, to(d.i_val * sc, d.q_val * sc)], Stroke::new(2.6, EMERALD));
            p2.circle_filled(to(d.i_val * sc, d.q_val * sc), 5.0, EMERALD);
            let arc: Vec<Pos2> = (0..=24)
                .map(|i| {
                    let a = d.theta_hat - d.sigma_theta + 2.0 * d.sigma_theta * i as f32 / 24.0;
                    let rr = d.r_hat.clamp(0.18, 1.0);
                    to(rr * a.cos(), rr * a.sin())
                })
                .collect();
            p2.add(egui::Shape::line(arc, Stroke::new(3.5, Color32::from_rgba_unmultiplied(52, 211, 153, 140))));
            let lines = [
                (CYAN, format!("{}: ±{:.2} rad (2 ○)", state.txt("Cos alone", "Cosine alone"), ca)),
                (AMBER, format!("{}: {:.2} or {:.2} (2 ○)", state.txt("Sin alone", "Sine alone"), sa, wrap_pi(std::f32::consts::PI - sa))),
                (EMERALD, format!("{} {:.2} ± {:.2} rad", state.txt("θ̂ = atan2:", "Combined →"), d.theta_hat, d.sigma_theta)),
                (MUTED, if state.hide_phase { "True angle hidden".to_string() } else { format!("{} {:.2} rad", state.txt("True θ mod 2π:", "True angle:"), wrap_pi(d.true_theta_at_run)) }),
                (MUTED, format!("t = {:.2} · {} runs each", d.t_at_run, d.n_each)),
            ];
            for (i, (col, s)) in lines.iter().enumerate() {
                p2.text(Pos2::new(tx, r2.min.y + 22.0 + i as f32 * 22.0), Align2::LEFT_CENTER, s, FontId::monospace(11.0), *col);
            }
        } else {
            let v = state.visibility_at(state.t);
            if !state.hide_phase {
                let th = state.t * state.phase;
                p2.line_segment([c, to(v * th.cos(), v * th.sin())], Stroke::new(2.0, Color32::from_rgba_unmultiplied(52, 211, 153, 170)));
            }
            p2.text(Pos2::new(tx, r2.center().y - 12.0), Align2::LEFT_CENTER, state.txt("Click “Run Cos + Sin” in the dock", "Click “Run Cosine + Sine” below"), FontId::proportional(12.0), MUTED);
            p2.text(Pos2::new(tx, r2.center().y + 8.0), Align2::LEFT_CENTER, state.txt("to compare single-axis candidates.", "to see why one direction leaves 2 guesses."), FontId::proportional(12.0), MUTED);
        }

        ui.add_space(8.0);
        let theta = state.t * state.phase;
        let c_eff = state.eff_contrast();
        let hide = state.hide_phase;
        let q = |v: f32| if hide { "?".to_string() } else { format!("{v:.2}") };
        ui.label(RichText::new(state.txt("Live formulas", "The Four Steps, With Your Numbers")).strong());
        let f = [
            format!("1) |0⟩ → (|0⟩+|1⟩)/√2    V₀ = {:.2}", 2.0 * state.contrast),
            format!("2) θ = t·ω = {:.2} × {} = {} rad", state.t, q(state.phase), q(theta)),
            format!("3) P(0) = 0.5 + {:.3}·{}(θ)", c_eff, match state.basis { Basis::Cos => "cos", Basis::Sin => "sin", Basis::Z => "—" }),
            format!(
                "4) P(0) = {}",
                if hide { "?".to_string() } else { format!("{:.3}", state.true_prob(state.basis, state.t)) }
            ),
        ];
        for (i, s) in f.iter().enumerate() {
            let sel = state.selected_step as usize == i + 1;
            ui.label(RichText::new(s).monospace().size(12.0).color(if sel { EMERALD } else { MUTED }));
        }
        let _ = plain;
    }

    // ---------------------------------------------------------------- 3D labels
    fn paint_labels(&self, ctx: &egui::Context, state: &AppState, cam: &CameraState, rect: Rect) {
        let aspect = rect.width() / rect.height().max(1.0);
        let (vp, _) = cam.view_proj_and_inv(aspect, state.hud_minimized);
        let size = glam::Vec2::new(rect.width(), rect.height());
        let ga = cam.globe_alpha();
        let (_, _, fwd, _) = cam.basis(0.0);
        let axis_on = fwd.x.abs() > 0.9;
        let plain = state.plain_english;
        let b2w = coords::bloch_to_globe_world;
        let rh = coords::HELIX_RADIUS;
        let off = coords::WALL_OFFSET;
        let u = coords::tau_to_u;
        let mut labels: Vec<Label> = Vec::new();
        let mut add = |w: Vec3, t: String, c: Color32, p: i32, o: EVec2| labels.push(Label { world: w, text: t, color: c, priority: p, offset: o });

        if ga > 0.3 {
            add(b2w(Vec3::new(0.0, 0.0, 1.38)), state.txt("|0⟩ (+Z)", "0 (Top)").to_string(), TEXT, 9, egui::vec2(0.0, -4.0));
            add(b2w(Vec3::new(0.0, 0.0, -1.38)), state.txt("|1⟩ (−Z)", "1 (Bottom)").to_string(), ROSE, 9, egui::vec2(0.0, 6.0));
            add(b2w(Vec3::new(1.4, 0.0, 0.0)), state.txt("+X cos", "+X Cosine").to_string(), CYAN, 7, EVec2::ZERO);
            add(b2w(Vec3::new(0.0, 1.4, 0.0)), state.txt("+Y sin", "+Y Sine").to_string(), AMBER, 7, EVec2::ZERO);
            add(b2w(Vec3::new(-0.72, -0.72, 0.0)), state.txt("equator: P(0)=½", "50/50 Mix Ring").to_string(), Color32::from_rgb(120, 180, 230), 4, egui::vec2(-4.0, 4.0));
            if state.hide_phase && state.selected_step != 1 {
                add(coords::GLOBE_CENTER, state.txt("? hidden state ?", "? hidden direction ?").to_string(), AMBER, 10, EVec2::ZERO);
            }
            if let Some(r) = state.current_shot_record() {
                if r.n > 0 {
                    let f0 = r.n0 as f32 / r.n as f32;
                    add(Vec3::new(coords::TOWER_CENTER_X, 1.45, 0.0), format!("0s: {:.0}%", f0 * 100.0), CYAN, 8, EVec2::ZERO);
                    add(Vec3::new(coords::TOWER_CENTER_X, -1.45, 0.0), format!("1s: {:.0}%", (1.0 - f0) * 100.0), ROSE, 8, EVec2::ZERO);
                }
            }
        }

        let slice_tau = if state.selected_step <= 3 { state.compute_step_bloch().tau } else { state.t };
        add(Vec3::new(u(slice_tau), 1.62, 0.0), format!("t = {:.2}", slice_tau), CYAN, 10, EVec2::ZERO);
        if state.spin_echo && state.t > 0.25 && !axis_on {
            let te = state.echo_tau();
            add(
                Vec3::new(u(te), 1.56, 0.0),
                format!("⚡ 180° Echo (t={:.2})", te),
                AMBER,
                9,
                EVec2::ZERO,
            );
        }
        let is_cos_ortho = cam.ortho_blend > 0.7 && fwd.y.abs() > 0.85;
        let is_sin_ortho = cam.ortho_blend > 0.7 && fwd.z.abs() > 0.85;
        if !axis_on {
            if !is_cos_ortho {
                add(Vec3::new(u(5.0), 1.62, off), state.txt("Sine wall: P(0) after the Sine pulse", "Sine Wall: chance of 0 (Sine check)").to_string(), AMBER, 6, EVec2::ZERO);
            }
            if !is_sin_ortho {
                add(Vec3::new(u(5.0), off, 1.62), state.txt("Cosine floor: P(0) after the Cosine pulse", "Cosine Floor: chance of 0 (Cosine check)").to_string(), CYAN, 6, EVec2::ZERO);
            }
            if is_cos_ortho {
                add(Vec3::new(u(10.35), off, -rh), state.txt("1.00 → |0⟩", "1.00 almost all 0s").to_string(), MUTED, 4, egui::vec2(46.0, 0.0));
                add(Vec3::new(u(10.35), off, 0.0), "0.50".to_string(), MUTED, 4, egui::vec2(20.0, 0.0));
                add(Vec3::new(u(10.35), off, rh), state.txt("0.00 → |1⟩", "0.00 almost all 1s").to_string(), MUTED, 4, egui::vec2(46.0, 0.0));
            } else {
                add(Vec3::new(u(10.35), rh, off), state.txt("1.00 → |0⟩", "1.00 almost all 0s").to_string(), MUTED, 4, egui::vec2(46.0, 0.0));
                add(Vec3::new(u(10.35), 0.0, off), "0.50".to_string(), MUTED, 4, egui::vec2(20.0, 0.0));
                add(Vec3::new(u(10.35), -rh, off), state.txt("0.00 → |1⟩", "0.00 almost all 1s").to_string(), MUTED, 4, egui::vec2(46.0, 0.0));
            }
            // Crisp wait-time axis ticks t = 0, 2, 4, 6, 8, 10 along the active wall edge
            for k in [0, 2, 4, 6, 8, 10] {
                let tick_pos = if is_sin_ortho {
                    Vec3::new(u(k as f32), -1.52, off)
                } else {
                    Vec3::new(u(k as f32), off, 1.48)
                };
                add(tick_pos, format!("t={k}"), MUTED, 2, egui::vec2(0.0, 4.0));
            }
            if state.use_decay && !state.spin_echo {
                let band_pos = if is_cos_ortho {
                    Vec3::new(u((0.875 * state.t2_star).min(9.6)), off, 1.15)
                } else {
                    Vec3::new(u((0.875 * state.t2_star).min(9.6)), -1.2, off)
                };
                add(band_pos, state.txt("★ best window ≈ T₂*", "★ Best window").to_string(), EMERALD, 5, EVec2::ZERO);
                if 2.5 * state.t2_star < 9.0 {
                    let fade_pos = if is_cos_ortho {
                        Vec3::new(u((2.5 * state.t2_star + 0.9).min(9.5)), off, 1.15)
                    } else {
                        Vec3::new(u((2.5 * state.t2_star + 0.9).min(9.5)), -1.2, off)
                    };
                    add(fade_pos, state.txt("faded → 50/50", "Faded: 50/50 random").to_string(), ROSE, 5, EVec2::ZERO);
                }
            }
        } else {
            add(Vec3::new(u(slice_tau), 0.0, -rh * 1.12), state.txt("+I cos", "+Cosine").to_string(), CYAN, 8, EVec2::ZERO);
            add(Vec3::new(u(slice_tau), rh * 1.12, 0.0), state.txt("+Q sin", "+Sine").to_string(), AMBER, 8, EVec2::ZERO);
        }
        if !axis_on {
            add(Vec3::new(u(0.0), -1.45, 0.0), state.txt("τ=0 portal (50/50 ring upright)", "Start: the 50/50 ring stood upright").to_string(), VIOLET, 3, EVec2::ZERO);
        }
        let _ = plain;

        labels.sort_by(|a, b| b.priority.cmp(&a.priority));
        let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Middle, egui::Id::unique("labels3d")));
        let painter = painter.with_clip_rect(rect);
        let keep_out = [
            Rect::from_min_size(rect.min, egui::vec2(rect.width(), 52.0)),
            Rect::from_min_size(Pos2::new(rect.min.x, rect.max.y - 30.0), egui::vec2(rect.width(), 30.0)),
        ];
        let mut placed: Vec<Rect> = Vec::new();
        let ppp = ctx.pixels_per_point();
        let safe = rect.shrink(6.0);
        for l in labels {
            let Some((p, _w)) = cam.project_to_screen(l.world, size, vp) else { continue };
            let mut pos = rect.min + egui::vec2(p.x, p.y) + l.offset;
            pos.x = (pos.x * ppp).round() / ppp;
            pos.y = (pos.y * ppp).round() / ppp;
            let galley = painter.layout_no_wrap(l.text.clone(), FontId::proportional(12.0), l.color);
            let r = Align2::CENTER_CENTER.anchor_size(pos, galley.size() + egui::vec2(10.0, 4.0));
            if !safe.contains_rect(r) {
                continue;
            }
            if keep_out.iter().any(|k| k.intersects(r)) || placed.iter().any(|q| q.expand(2.0).intersects(r)) {
                continue;
            }
            painter.rect_filled(r, 5.0, Color32::from_rgba_unmultiplied(8, 13, 26, 205));
            painter.rect_stroke(r, 5.0, Stroke::new(1.0, Color32::from_rgba_unmultiplied(l.color.r(), l.color.g(), l.color.b(), 90)), egui::StrokeKind::Inside);
            painter.galley(r.min + egui::vec2(5.0, 2.0), galley, l.color);
            placed.push(r);
        }
    }
}

fn short_gpu(name: &str) -> String {
    name.replace("NVIDIA GeForce ", "")
        .replace(" (Vulkan · Hardware RT)", " · RT")
        .replace(" (Vulkan)", " · Vulkan")
        .replace(" (Dx12 · Hardware RT)", " · DX12 RT")
        .replace(" (Dx12)", " · DX12")
}

fn step_caption(step: u8, plain: bool) -> &'static str {
    match (step, plain) {
        (1, true) => "Step 1: First 90° pulse tips the qubit from 0 (top) onto the 50/50 ring.",
        (1, false) => "Step 1: R_y(+π/2) maps +Z → +X (|0⟩ → |+⟩).",
        (2, true) => "Step 2: Wait. The arrow turns around the ring at the hidden speed (and shrinks if it fades).",
        (2, false) => "Step 2: Free precession R_z(ωτ) with optional Lindblad dephasing.",
        (3, true) => "Step 3: Second 90° pulse tips Cosine or Sine onto the 0/1 axis.",
        (3, false) => "Step 3: Analyzer pulse maps ⟨X⟩ or ⟨Y⟩ onto ⟨Z⟩.",
        (_, true) => "Step 4: Check 0 or 1, repeat many times, count the 0s.",
        (_, false) => "Step 4: Projective Z readout; estimate P(0) from N shots.",
    }
}
