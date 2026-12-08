//! Look and feel, matched to kani.kelus.org (web/src/styles.css): warm paper in light mode, deep navy in dark mode,
//! Kelus blue accent, DM Sans for text, Instrument Serif for headings, JetBrains Mono for code. Follows the system theme.
use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, Shadow, Stroke, TextStyle, Theme, Visuals,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct Palette {
    pub bg: Color32,
    pub panel: Color32,
    pub surface: Color32,
    pub surface2: Color32,
    pub ink: Color32,
    pub ink2: Color32,
    pub muted: Color32,
    pub faint: Color32,
    pub line: Color32,
    pub line_strong: Color32,
    pub accent: Color32,
    pub accent_ink: Color32,
    pub accent_text: Color32,
    pub accent_soft: Color32,
    pub danger: Color32,
    pub ok: Color32,
}

const fn hex(rgb: u32) -> Color32 {
    Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}

const fn tint(rgb: u32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied_const((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, alpha)
}

pub const LIGHT: Palette = Palette {
    bg: hex(0xf5f3ed),
    panel: hex(0xefeee7),
    surface: hex(0xfdfcf8),
    surface2: hex(0xe9e7de),
    ink: hex(0x222822),
    ink2: hex(0x3d443d),
    muted: hex(0x73786e),
    faint: hex(0x91958b),
    line: tint(0x212a23, 0x14),
    line_strong: tint(0x212a23, 0x26),
    accent: hex(0x2c4fe6),
    accent_ink: hex(0xffffff),
    accent_text: hex(0x2c4fe6),
    accent_soft: tint(0x2c4fe6, 0x14),
    danger: hex(0xb94038),
    ok: hex(0x3f9a5c),
};

pub const DARK: Palette = Palette {
    bg: hex(0x171d29),
    panel: hex(0x121824),
    surface: hex(0x202838),
    surface2: hex(0x2a3242),
    ink: hex(0xf2efe7),
    ink2: hex(0xc7cbd2),
    muted: hex(0xa1a9b7),
    faint: hex(0x7e889a),
    line: tint(0xe0e8ff, 0x14),
    line_strong: tint(0xe0e8ff, 0x28),
    accent: hex(0x4a68f0),
    accent_ink: hex(0xffffff),
    accent_text: hex(0xa2b5ff),
    accent_soft: tint(0xa2b5ff, 0x1c),
    danger: hex(0xf9a395),
    ok: hex(0x6fcf8e),
};

pub fn palette(ui: &egui::Ui) -> Palette {
    if ui.visuals().dark_mode { DARK } else { LIGHT }
}

pub fn medium(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("medium".into()))
}

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}

pub fn serif(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("serif".into()))
}

pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);
    for (theme, p) in [(Theme::Light, LIGHT), (Theme::Dark, DARK)] {
        ctx.set_visuals_of(theme, visuals(theme, p));
        ctx.style_mut_of(theme, |style| {
            style.text_styles = [
                (TextStyle::Small, FontId::new(12.0, FontFamily::Proportional)),
                (TextStyle::Body, FontId::new(15.0, FontFamily::Proportional)),
                (TextStyle::Button, FontId::new(14.0, FontFamily::Name("medium".into()))),
                (TextStyle::Heading, FontId::new(22.0, FontFamily::Name("semibold".into()))),
                (TextStyle::Monospace, FontId::new(13.5, FontFamily::Monospace)),
            ]
            .into();
            style.spacing.item_spacing = egui::vec2(8.0, 8.0);
            style.spacing.button_padding = egui::vec2(12.0, 6.0);
            style.spacing.interact_size.y = 30.0;
            style.spacing.window_margin = Margin::same(18);
            style.spacing.menu_margin = Margin::same(6);
            style.spacing.scroll = egui::style::ScrollStyle::floating();
            style.interaction.selectable_labels = true;
        });
    }
}

fn visuals(theme: Theme, p: Palette) -> Visuals {
    let mut v = if theme == Theme::Dark { Visuals::dark() } else { Visuals::light() };
    let radius = CornerRadius::same(10);
    v.override_text_color = Some(p.ink);
    v.panel_fill = p.bg;
    v.window_fill = p.surface;
    v.window_stroke = Stroke::new(1.0, p.line_strong);
    v.window_corner_radius = CornerRadius::same(18);
    v.window_shadow = Shadow { offset: [0, 16], blur: 48, spread: 0, color: Color32::from_black_alpha(if theme == Theme::Dark { 90 } else { 28 }) };
    v.popup_shadow = Shadow { offset: [0, 10], blur: 30, spread: 0, color: Color32::from_black_alpha(if theme == Theme::Dark { 80 } else { 24 }) };
    v.menu_corner_radius = CornerRadius::same(12);
    v.extreme_bg_color = p.surface;
    v.faint_bg_color = p.surface2;
    v.code_bg_color = p.surface2;
    v.hyperlink_color = p.accent_text;
    v.warn_fg_color = p.danger;
    v.error_fg_color = p.danger;
    v.selection.bg_fill = p.accent_soft.gamma_multiply(3.0);
    v.selection.stroke = Stroke::new(1.0, p.accent_text);
    v.text_cursor.stroke = Stroke::new(2.0, p.accent_text);
    v.slider_trailing_fill = true;
    let w = &mut v.widgets;
    w.noninteractive.bg_fill = p.surface;
    w.noninteractive.weak_bg_fill = p.surface;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.ink);
    w.noninteractive.corner_radius = radius;
    for (state, fill) in [(&mut w.inactive, p.surface2), (&mut w.hovered, p.line_strong), (&mut w.active, p.line_strong), (&mut w.open, p.surface2)] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::NONE;
        state.fg_stroke = Stroke::new(1.5, p.ink);
        state.corner_radius = radius;
        state.expansion = 0.0;
    }
    w.inactive.weak_bg_fill = Color32::TRANSPARENT;
    w.hovered.weak_bg_fill = p.line;
    w.active.weak_bg_fill = p.line_strong;
    w.inactive.bg_fill = p.surface2;
    v
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    let mut add = |name: &str, bytes: &'static [u8]| {
        fonts.font_data.insert(name.into(), Arc::new(FontData::from_static(bytes)));
    };
    add("dm", include_bytes!("../assets/fonts/DMSans-Regular.ttf"));
    add("dm-medium", include_bytes!("../assets/fonts/DMSans-Medium.ttf"));
    add("dm-semibold", include_bytes!("../assets/fonts/DMSans-SemiBold.ttf"));
    add("serif", include_bytes!("../assets/fonts/InstrumentSerif-Regular.ttf"));
    add("mono", include_bytes!("../assets/fonts/JetBrainsMono-Regular.ttf"));
    // The defaults (Ubuntu, Hack, egui's icons and emoji) stay as fallbacks behind ours, then the system's CJK fonts.
    let fallback: Vec<String> = fonts.families[&FontFamily::Proportional].clone();
    let system = system_fonts(&mut fonts);
    let chain = |first: &[&str]| -> Vec<String> {
        first.iter().map(|s| s.to_string()).chain(fallback.iter().cloned()).chain(system.iter().cloned()).collect()
    };
    fonts.families.insert(FontFamily::Proportional, chain(&["dm"]));
    fonts.families.insert(FontFamily::Name("medium".into()), chain(&["dm-medium", "dm"]));
    fonts.families.insert(FontFamily::Name("semibold".into()), chain(&["dm-semibold", "dm"]));
    fonts.families.insert(FontFamily::Name("serif".into()), chain(&["serif", "dm"]));
    let mut mono = vec!["mono".to_string()];
    mono.extend(fonts.families[&FontFamily::Monospace].iter().cloned());
    mono.extend(chain(&[]));
    fonts.families.insert(FontFamily::Monospace, mono);
    ctx.set_fonts(fonts);
}

/// Fallback fonts from the system, so Korean, Chinese, Japanese and symbols in replies are drawn rather than boxes.
fn system_fonts(fonts: &mut FontDefinitions) -> Vec<String> {
    #[cfg(target_os = "macos")]
    const CANDIDATES: &[&str] = &[
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/Apple Symbols.ttf",
    ];
    #[cfg(target_os = "windows")]
    const CANDIDATES: &[&str] = &[
        "C:\\Windows\\Fonts\\malgun.ttf",
        "C:\\Windows\\Fonts\\msyh.ttc",
        "C:\\Windows\\Fonts\\YuGothR.ttc",
        "C:\\Windows\\Fonts\\seguisym.ttf",
    ];
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    const CANDIDATES: &[&str] = &[];
    let mut names = Vec::new();
    for (i, path) in CANDIDATES.iter().enumerate() {
        let Ok(bytes) = std::fs::read(path) else { continue };
        let name = format!("system-{i}");
        fonts.font_data.insert(name.clone(), Arc::new(FontData::from_owned(bytes)));
        names.push(name);
    }
    names
}

/// A round icon button drawn with shapes (no font glyphs), named for screen readers.
pub fn round_button(ui: &mut egui::Ui, label: &str, enabled: bool, fill: Color32, draw: impl FnOnce(&egui::Painter, egui::Rect, Color32)) -> egui::Response {
    let size = egui::vec2(36.0, 36.0);
    let (rect, response) = ui.allocate_exact_size(size, if enabled { egui::Sense::click() } else { egui::Sense::hover() });
    let label = label.to_owned();
    response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::Button, enabled, &label));
    let p = palette(ui);
    let fill = if !enabled { p.surface2 } else if response.hovered() { fill.gamma_multiply(0.88) } else { fill };
    let painter = ui.painter_at(rect.expand(2.0));
    painter.circle_filled(rect.center(), size.x / 2.0, fill);
    draw(&painter, rect, if enabled { p.accent_ink } else { p.faint });
    if enabled {
        response.clone().on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

pub fn arrow_up(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    let c = rect.center();
    let stroke = Stroke::new(2.2, color);
    painter.line_segment([c + egui::vec2(0.0, 7.0), c + egui::vec2(0.0, -7.0)], stroke);
    painter.line_segment([c + egui::vec2(-6.0, -1.5), c + egui::vec2(0.0, -7.5)], stroke);
    painter.line_segment([c + egui::vec2(6.0, -1.5), c + egui::vec2(0.0, -7.5)], stroke);
}

pub fn square(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    painter.rect_filled(egui::Rect::from_center_size(rect.center(), egui::vec2(11.0, 11.0)), 2.5, color);
}

pub fn chevron_down(painter: &egui::Painter, center: egui::Pos2, color: Color32) {
    let stroke = Stroke::new(1.6, color);
    painter.line_segment([center + egui::vec2(-4.0, -2.0), center + egui::vec2(0.0, 2.0)], stroke);
    painter.line_segment([center + egui::vec2(4.0, -2.0), center + egui::vec2(0.0, 2.0)], stroke);
}

pub fn plus(painter: &egui::Painter, center: egui::Pos2, color: Color32) {
    let stroke = Stroke::new(1.8, color);
    painter.line_segment([center + egui::vec2(-6.0, 0.0), center + egui::vec2(6.0, 0.0)], stroke);
    painter.line_segment([center + egui::vec2(0.0, -6.0), center + egui::vec2(0.0, 6.0)], stroke);
}

/// A microphone: a rounded capsule in a cradle on a stand.
pub fn mic(painter: &egui::Painter, center: egui::Pos2, color: Color32) {
    let stroke = Stroke::new(1.8, color);
    let capsule = egui::Rect::from_center_size(center + egui::vec2(0.0, -3.0), egui::vec2(7.0, 11.0));
    painter.rect_stroke(capsule, 3.5, stroke, egui::StrokeKind::Middle);
    let cradle: Vec<egui::Pos2> = (0..=12)
        .map(|i| {
            let angle = std::f32::consts::PI * i as f32 / 12.0;
            center + egui::vec2(-6.0 * angle.cos(), -1.0 + 6.0 * angle.sin())
        })
        .collect();
    painter.add(egui::Shape::line(cradle, stroke));
    painter.line_segment([center + egui::vec2(0.0, 5.0), center + egui::vec2(0.0, 8.0)], stroke);
}

/// A cog: a ring with eight teeth.
pub fn gear(painter: &egui::Painter, center: egui::Pos2, color: Color32) {
    for i in 0..8 {
        let angle = i as f32 * std::f32::consts::TAU / 8.0;
        let dir = egui::vec2(angle.cos(), angle.sin());
        painter.line_segment([center + dir * 5.0, center + dir * 7.5], Stroke::new(2.4, color));
    }
    painter.circle_stroke(center, 4.6, Stroke::new(1.8, color));
}

/// Three dots that pulse in turn while the model is thinking.
pub fn thinking(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(40.0, 20.0), egui::Sense::hover());
    let t = ui.input(|i| i.time) as f32;
    let p = palette(ui);
    for i in 0..3 {
        let phase = ((t * 4.0 - i as f32 * 0.7).sin() * 0.5 + 0.5).powf(2.0);
        let center = rect.left_center() + egui::vec2(6.0 + i as f32 * 12.0, 0.0);
        ui.painter().circle_filled(center, 3.2 + phase * 1.2, p.muted.gamma_multiply(0.45 + 0.55 * phase));
    }
    ui.ctx().request_repaint();
}
