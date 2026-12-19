"""Visual design tokens and CSS for Retype's GTK4 UI.

Mirrors the warm charcoal / warm paper palette, orange accent, serif page titles,
soft cards and pill switches from the Cotabby UI (Cotabby.App/UI/Theme.xaml and
WindowTheme.cs).
"""

from __future__ import annotations

DARK_PALETTE = {
    "window_bg": "#252220",
    "sidebar_bg": "#1E1B19",
    "card_bg": "#2F2B28",
    "card_border": "#3A3532",
    "text_primary": "#EFE9E1",
    "text_secondary": "#A89F95",
    "input_bg": "#2F2B28",
    "keycap_bg": "#2F2B28",
    "track_off": "#4A443F",
    "hover_bg": "rgba(255, 255, 255, 0.07)",
    "nav_sel": "#34302C",
    "toggle_off": "#8F867C",
    "bar_fill": "#6E6862",
    "accent": "#DD6528",
    "accent_tint": "rgba(221, 101, 40, 0.16)",
    "green": "#22C55E",
    "green_tint": "rgba(34, 197, 94, 0.15)",
    "orange": "#F97316",
    "orange_tint": "rgba(249, 115, 22, 0.16)",
    "purple": "#A855F7",
    "purple_tint": "rgba(168, 85, 247, 0.16)",
    "blue": "#60A5FA",
    "blue_tint": "rgba(96, 165, 250, 0.16)",
    "shadow": "rgba(0, 0, 0, 0.42)",
    "badge_text": "#FFFFFF",
}

LIGHT_PALETTE = {
    "window_bg": "#FAF7F2",
    "sidebar_bg": "#F1EBE3",
    "card_bg": "#FFFFFF",
    "card_border": "#E2DBD1",
    "text_primary": "#1C1814",
    "text_secondary": "#5F574F",
    "input_bg": "#FFFFFF",
    "keycap_bg": "#EEE8E0",
    "track_off": "#D9D1C6",
    "hover_bg": "rgba(0, 0, 0, 0.05)",
    "nav_sel": "#E3DCD3",
    "toggle_off": "#6B635B",
    "bar_fill": "#96908A",
    "accent": "#C9561C",
    "accent_tint": "rgba(201, 86, 28, 0.12)",
    "green": "#16A34A",
    "green_tint": "rgba(22, 163, 74, 0.12)",
    "orange": "#EA580C",
    "orange_tint": "rgba(234, 88, 12, 0.12)",
    "purple": "#9333EA",
    "purple_tint": "rgba(147, 51, 234, 0.12)",
    "blue": "#2563EB",
    "blue_tint": "rgba(37, 99, 235, 0.12)",
    "shadow": "rgba(28, 24, 20, 0.18)",
    "badge_text": "#FFFFFF",
}

KIND_LABELS = {
    "typo": "Typo",
    "layout": "Layout",
    "shortcut": "Shortcut",
    "punctuation": "Punctuation",
    "spacing": "Spacing",
}

KIND_CLASSES = {
    "typo": "kind-typo",
    "layout": "kind-layout",
    "shortcut": "kind-shortcut",
    "punctuation": "kind-punctuation",
    "spacing": "kind-spacing",
}


def palette(dark: bool) -> dict[str, str]:
    return DARK_PALETTE if dark else LIGHT_PALETTE


def kind_label(kind: str) -> str:
    return KIND_LABELS.get(kind, (kind or "Correction").title())


def kind_css_class(kind: str) -> str:
    return KIND_CLASSES.get(kind, "kind-typo")


def format_count(value: object) -> str:
    try:
        return f"{max(0, int(value)):,}"
    except (TypeError, ValueError):
        return "0"


def build_css(dark: bool = True) -> str:
    """Return the full GTK4 stylesheet for the given appearance."""
    p = palette(dark)
    return f"""
window.main-window {{
    background-color: {p['window_bg']};
    color: {p['text_primary']};
    font-family: "Cantarell", "Noto Sans", sans-serif;
    font-size: 14px;
}}
window.toast-window {{
    background-color: transparent;
    color: {p['text_primary']};
    font-family: "Cantarell", "Noto Sans", sans-serif;
}}
label {{
    color: {p['text_primary']};
    font-family: "Cantarell", "Noto Sans", sans-serif;
}}
.page-title {{
    font-family: "Noto Serif", Georgia, serif;
    font-size: 32px;
    font-weight: 500;
    color: {p['text_primary']};
}}
.hero-title {{
    font-size: 22px;
    font-weight: 700;
    color: {p['text_primary']};
}}
.brand-title {{
    font-size: 16px;
    font-weight: 700;
    color: {p['text_primary']};
}}
.section-title {{
    font-size: 13px;
    font-weight: 700;
    color: {p['text_primary']};
}}
.row-label {{
    font-size: 14px;
    font-weight: 600;
    color: {p['text_primary']};
}}
.caption {{
    font-size: 13px;
    color: {p['text_secondary']};
}}
.tiny {{
    font-size: 11px;
    color: {p['text_secondary']};
}}
.stat-number {{
    font-family: "Noto Serif", Georgia, serif;
    font-size: 32px;
    font-weight: 500;
    color: {p['text_primary']};
}}
.stat-number-inline {{
    font-family: "Noto Serif", Georgia, serif;
    font-size: 26px;
    font-weight: 500;
    color: {p['text_primary']};
}}
.muted {{
    color: {p['text_secondary']};
}}
.sidebar {{
    background-color: {p['sidebar_bg']};
    border-right: 1px solid {p['card_border']};
    padding: 16px 10px 12px 10px;
}}
.sidebar-brand {{
    padding: 4px 8px 16px 8px;
}}
.sidebar-status {{
    background-color: {p['card_bg']};
    border: 1px solid {p['card_border']};
    border-radius: 10px;
    padding: 10px 12px;
    margin: 8px 4px 0 4px;
}}
button.nav-item {{
    background-color: transparent;
    background-image: none;
    border: none;
    box-shadow: none;
    outline: none;
    padding: 9px 10px;
    margin: 1px 0 1px 0;
    border-radius: 8px;
    min-height: 18px;
}}
button.nav-item:hover {{
    background-color: {p['hover_bg']};
}}
button.nav-item.selected {{
    background-color: {p['nav_sel']};
}}
button.nav-item label.nav-label {{
    color: {p['text_secondary']};
    font-size: 14px;
    font-weight: 500;
}}
button.nav-item.selected label.nav-label {{
    color: {p['text_primary']};
    font-weight: 600;
}}
button.nav-item image.nav-icon {{
    color: {p['accent']};
}}
.card {{
    background-color: {p['card_bg']};
    border: 1px solid {p['card_border']};
    border-radius: 10px;
    padding: 6px 16px;
}}
.card.plain {{
    padding: 16px;
}}
.card.hero {{
    padding: 16px 18px;
}}
.card.tight {{
    padding: 4px 14px;
}}
.row {{
    padding: 12px 0;
}}
.row-sep {{
    background-color: {p['card_border']};
    min-height: 1px;
}}
.pill {{
    border-radius: 9px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 700;
}}
.pill.kind-typo {{
    background-color: {p['green_tint']};
    color: {p['green']};
}}
.pill.kind-layout {{
    background-color: {p['accent_tint']};
    color: {p['accent']};
}}
.pill.kind-shortcut {{
    background-color: {p['purple_tint']};
    color: {p['purple']};
}}
.pill.kind-punctuation {{
    background-color: {p['orange_tint']};
    color: {p['orange']};
}}
.pill.kind-spacing {{
    background-color: {p['blue_tint']};
    color: {p['blue']};
}}
.pill.local {{
    background-color: {p['green_tint']};
    color: {p['green']};
}}
button.btn {{
    background-color: {p['keycap_bg']};
    background-image: none;
    color: {p['text_primary']};
    border: 1px solid {p['card_border']};
    border-radius: 7px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 600;
    box-shadow: none;
    outline: none;
    min-height: 18px;
}}
button.btn:hover {{
    background-color: {p['nav_sel']};
}}
button.btn.accent {{
    background-color: {p['accent']};
    border-color: {p['accent']};
    color: {p['badge_text']};
}}
button.btn.accent:hover {{
    background-color: {p['accent']};
    opacity: 0.9;
}}
.toggle {{
    background-color: transparent;
    background-image: none;
    border: none;
    box-shadow: none;
    outline: none;
    padding: 0;
    margin: 0;
    min-width: 46px;
    min-height: 26px;
}}
.toggle:hover {{
    background-color: transparent;
}}
.toggle-track {{
    min-width: 46px;
    min-height: 26px;
    border-radius: 13px;
    background-color: {p['track_off']};
    border: 1.5px solid {p['toggle_off']};
}}
.toggle.on .toggle-track {{
    background-color: {p['accent']};
    border-color: {p['accent']};
}}
.toggle-knob {{
    min-width: 16px;
    min-height: 16px;
    border-radius: 9px;
    background-color: {p['toggle_off']};
    margin: 4px;
}}
.toggle.on .toggle-knob {{
    min-width: 18px;
    min-height: 18px;
    background-color: {p['badge_text']};
    margin: 3px;
}}
.status-dot {{
    min-width: 9px;
    min-height: 9px;
    border-radius: 5px;
    background-color: {p['green']};
}}
.status-dot.off {{
    background-color: {p['orange']};
}}
.corr-old {{
    color: {p['text_secondary']};
    font-size: 14px;
}}
.corr-arrow {{
    color: {p['accent']};
    font-size: 14px;
    font-weight: 700;
}}
.corr-new {{
    color: {p['text_primary']};
    font-size: 14px;
    font-weight: 700;
}}
.corr-reason {{
    color: {p['text_secondary']};
    font-size: 12px;
}}
.corr-time {{
    color: {p['text_secondary']};
    font-size: 12px;
}}
.empty-state {{
    color: {p['text_secondary']};
    font-size: 13px;
    padding: 10px 0 12px 0;
}}
.toast-card {{
    background-color: {p['card_bg']};
    border: 1px solid {p['card_border']};
    border-radius: 16px;
    padding: 12px 18px 12px 14px;
    box-shadow: 0 10px 28px 4px {p['shadow']};
}}
.toast-kicker {{
    font-size: 11px;
    font-weight: 700;
    color: {p['text_secondary']};
}}
.toast-from {{
    font-size: 15px;
    color: {p['text_secondary']};
}}
.toast-arrow {{
    font-size: 15px;
    font-weight: 700;
    color: {p['accent']};
}}
.toast-to {{
    font-size: 15px;
    font-weight: 700;
    color: {p['text_primary']};
}}
.toast-count {{
    font-family: "Noto Serif", Georgia, serif;
    font-size: 22px;
    font-weight: 500;
    color: {p['text_primary']};
}}
.toast-count-caption {{
    font-size: 10px;
    font-weight: 700;
    color: {p['text_secondary']};
}}
.link-button {{
    color: {p['accent']};
    font-size: 13px;
    padding: 0;
}}
dropdown {{
    background-color: {p['keycap_bg']};
    background-image: none;
    color: {p['text_primary']};
    border: 1px solid {p['card_border']};
    border-radius: 7px;
    min-height: 30px;
    padding: 0;
    box-shadow: none;
}}
dropdown > button {{
    background-color: transparent;
    background-image: none;
    color: {p['text_primary']};
    border: none;
    border-radius: 7px;
    padding: 4px 10px;
    box-shadow: none;
    outline: none;
    min-height: 22px;
}}
dropdown > button:hover {{
    background-color: {p['hover_bg']};
}}
dropdown > button label {{
    color: {p['text_primary']};
    font-size: 13px;
}}
dropdown arrow {{
    color: {p['text_secondary']};
}}
popover > contents {{
    background-color: {p['card_bg']};
    color: {p['text_primary']};
    border: 1px solid {p['card_border']};
    border-radius: 8px;
    padding: 4px;
    box-shadow: 0 6px 18px 2px {p['shadow']};
}}
popover listview {{
    background-color: transparent;
    color: {p['text_primary']};
}}
popover listview > row {{
    color: {p['text_primary']};
    padding: 5px 8px;
    border-radius: 5px;
}}
popover listview > row:hover {{
    background-color: {p['accent_tint']};
}}
popover listview > row label {{
    color: {p['text_primary']};
    font-size: 13px;
}}
"""
