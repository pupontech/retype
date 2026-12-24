use eframe::egui::*;
use unicode_bidi::BidiInfo;

#[derive(Clone, Copy)]
pub(super) struct Palette {
    pub bg: Color32,
    pub side: Color32,
    pub text: Color32,
    pub muted: Color32,
    pub accent: Color32,
    pub selected: Color32,
    pub green: Color32,
    card: Color32,
    border: Color32,
}

pub(super) fn palette(ctx: &Context) -> Palette {
    let dark = ctx.style().visuals.dark_mode;
    let c = |night: u32, day: u32| {
        let [_, r, g, b] = if dark { night } else { day }.to_be_bytes();
        Color32::from_rgb(r, g, b)
    };
    let p = Palette {
        bg: c(0x252220, 0xfaf7f2),
        side: c(0x1e1b19, 0xf1ebe3),
        card: c(0x2f2b28, 0xffffff),
        border: c(0x3a3532, 0xe2dbd1),
        text: c(0xefe9e1, 0x1c1814),
        muted: c(0xafa69e, 0x5f574f),
        selected: c(0x34302c, 0xe3dcd3),
        accent: c(0xf38148, 0xb74a16),
        green: c(0x4ed882, 0x147b40),
    };
    ctx.style_mut(|s| {
        s.spacing.item_spacing = vec2(9., 7.);
        s.spacing.button_padding = vec2(12., 7.);
        s.visuals.override_text_color = Some(p.text);
        s.visuals.hyperlink_color = p.accent;
        s.visuals.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, p.border);
        s.visuals.widgets.inactive.weak_bg_fill = p.selected;
        s.visuals.widgets.hovered.weak_bg_fill = p.border;
        s.visuals.selection.bg_fill = p.selected;
        s.visuals.window_fill = p.card;
    });
    p
}

pub(super) fn install_fonts(ctx: &Context) {
    let mut fonts = FontDefinitions::default();
    for (name, family, paths) in [
        (
            "serif",
            FontFamily::Name("title".into()),
            [
                r"C:\Windows\Fonts\georgia.ttf",
                "/System/Library/Fonts/Supplemental/Georgia.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/noto/NotoSerif-Regular.ttf",
            ],
        ),
        (
            "body",
            FontFamily::Proportional,
            [
                r"C:\Windows\Fonts\segoeui.ttf",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
            ],
        ),
    ] {
        let mut list = fonts.families[&FontFamily::Proportional].clone();
        if let Some(data) = paths.iter().find_map(|path| std::fs::read(path).ok()) {
            fonts
                .font_data
                .insert(name.into(), FontData::from_owned(data).into());
            list.insert(0, name.into());
        }
        fonts.families.insert(family, list);
    }
    ctx.set_fonts(fonts);
}

pub(super) fn title(text: &str, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, FontFamily::Name("title".into())))
}

pub(super) fn card(p: Palette) -> Frame {
    Frame::NONE
        .fill(p.card)
        .stroke(Stroke::new(1_f32, p.border))
        .inner_margin(Margin::symmetric(14, 10))
        .corner_radius(12.)
}

pub(super) fn heading(ui: &mut Ui, label: &str) {
    ui.add_space(12.);
    ui.strong(label);
    ui.add_space(2.);
}

pub(super) fn row(
    ui: &mut Ui,
    p: Palette,
    name: &str,
    detail: &str,
    control: impl FnOnce(&mut Ui),
) {
    ui.horizontal(|ui| {
        ui.set_min_height(48.);
        ui.vertical(|ui| {
            ui.spacing_mut().item_spacing.y = 2.;
            ui.label(RichText::new(name).strong().size(15.));
            ui.label(RichText::new(detail).color(p.muted).size(13.));
        });
        ui.with_layout(Layout::right_to_left(Align::Center), control);
    });
}

pub(super) fn switch(ui: &mut Ui, p: Palette, name: &str, on: &mut bool) -> bool {
    let (r, mut response) = ui.allocate_exact_size(vec2(44., 25.), Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, true, *on, name));
    let t = ui.ctx().animate_bool(response.id, *on);
    ui.painter()
        .rect_filled(r, 13., if *on { p.accent } else { p.muted });
    ui.painter().circle_filled(
        pos2(r.left() + 12.5 + t * 19., r.center().y),
        if response.hovered() || response.has_focus() {
            10.
        } else {
            9.
        },
        Color32::WHITE,
    );
    response.on_hover_cursor(CursorIcon::PointingHand).changed()
}

pub(super) fn count(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub(super) fn badge(ui: &mut Ui, p: Palette, kind: &str) {
    let (label, color) = match kind {
        "layout" => ("Layout", p.accent),
        "spacing" => ("Spacing", p.accent),
        "punctuation" => ("Punctuation", p.accent),
        "shortcut" => ("Shortcut", p.accent),
        _ => ("Typo", p.green),
    };
    Frame::NONE
        .fill(color.gamma_multiply(0.14))
        .inner_margin(Margin::symmetric(8, 3))
        .corner_radius(10.)
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(12.).color(color).strong());
        });
}

fn display(text: &str) -> String {
    if text == " " {
        return "Space".into();
    }
    if text == "  " {
        return "Double space".into();
    }
    let bidi = BidiInfo::new(text, None);
    bidi.paragraphs
        .iter()
        .map(|p| bidi.reorder_line(p, p.range.clone()))
        .collect()
}

pub(super) fn words(ui: &mut Ui, p: Palette, from: &str, to: &str) {
    let w = ((ui.available_width() - 36.) / 2.).max(20.);
    for (i, word) in [from, to].into_iter().enumerate() {
        if i == 1 {
            ui.colored_label(p.accent, "→");
        }
        let text =
            RichText::new(display(word))
                .size(15.)
                .color(if i == 0 { p.muted } else { p.text });
        ui.add_sized([w, 24.], Label::new(text).truncate());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn hebrew_words_are_rendered_for_a_left_to_right_painter() {
        assert_eq!(super::display("שלום 12"), "12 םולש");
        assert_eq!(super::display("hello"), "hello");
    }
}
