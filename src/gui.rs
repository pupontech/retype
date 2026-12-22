use eframe::egui::*;
use retype::{
    config::{runtime_dir, Config, UsageState, VERSION},
    ipc::send_ipc,
    popup::{Popup, Publisher},
    tray::{render_icon_rgba, toggle_hotkey_label, TOGGLE_HOTKEY_OPTIONS},
};
use serde::Deserialize;
use std::{
    fs,
    io::{self, BufRead},
    sync::mpsc::{self, Receiver, Sender},
    time::{Duration, Instant},
};

mod theme;
use theme::*;

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

const POPUP_SIZE: Vec2 = vec2(420., 86.);

struct Toast {
    events: Receiver<Popup>,
    event: Popup,
    until: Instant,
    visible: bool,
}

fn run_popup() -> Result {
    let mut lines = io::stdin().lock().lines();
    let Some(line) = lines.next() else {
        return Ok(());
    };
    let event = serde_json::from_str(&line?)?;
    drop(lines);
    let viewport = ViewportBuilder::default()
        .with_inner_size(POPUP_SIZE)
        .with_transparent(true)
        .with_decorations(false)
        .with_resizable(false)
        .with_taskbar(false)
        .with_always_on_top()
        .with_active(false)
        .with_mouse_passthrough(true);
    eframe::run_native(
        "Retype correction",
        eframe::NativeOptions {
            viewport,
            ..Default::default()
        },
        Box::new(move |cc| {
            let ctx = cc.egui_ctx.clone();
            install_fonts(&ctx);
            #[cfg(windows)]
            let hwnd = {
                use raw_window_handle::{HasWindowHandle, RawWindowHandle};
                use windows_sys::Win32::UI::WindowsAndMessaging::*;
                if let RawWindowHandle::Win32(hwnd) = cc.window_handle()?.as_raw() {
                    let handle = hwnd.hwnd.get() as *mut std::ffi::c_void;
                    // Winit's initial active flag only applies to the first show.
                    unsafe {
                        let style = GetWindowLongW(handle, GWL_EXSTYLE);
                        SetWindowLongW(
                            handle,
                            GWL_EXSTYLE,
                            style | WS_EX_NOACTIVATE as i32 | WS_EX_TOOLWINDOW as i32,
                        );
                    }
                    hwnd.hwnd.get()
                } else {
                    unreachable!()
                }
            };
            let (tx, events) = mpsc::channel();
            std::thread::spawn(move || {
                for line in io::stdin()
                    .lock()
                    .lines()
                    .map_while(std::result::Result::ok)
                {
                    if let Ok(event) = serde_json::from_str(&line) {
                        if tx.send(event).is_err() {
                            break;
                        }
                        // Hidden Win32 windows do not dispatch repaint requests.
                        #[cfg(windows)]
                        unsafe {
                            use windows_sys::Win32::UI::WindowsAndMessaging::*;
                            ShowWindowAsync(hwnd as _, SW_SHOWNOACTIVATE);
                        }
                        ctx.request_repaint();
                    }
                }
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::UI::WindowsAndMessaging::*;
                    PostMessageW(hwnd as _, WM_CLOSE, 0, 0);
                }
                drop(tx);
                ctx.request_repaint();
            });
            Ok(Box::new(Toast {
                event,
                events,
                until: Instant::now() + Duration::from_millis(2400),
                visible: false,
            }))
        }),
    )?;
    Ok(())
}

impl eframe::App for Toast {
    fn clear_color(&self, _: &Visuals) -> [f32; 4] {
        [0.; 4]
    }

    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        loop {
            match self.events.try_recv() {
                Ok(event) => {
                    self.event = event;
                    self.until = Instant::now() + Duration::from_millis(2400);
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(_) => {
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                    return;
                }
            }
        }
        let remaining = self.until.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            #[cfg(windows)]
            if self.visible {
                ctx.send_viewport_cmd(ViewportCommand::Visible(false));
            }
            self.visible = false;
            return;
        }
        if !self.visible {
            if let Some(size) = ctx.input(|i| i.viewport().monitor_size) {
                ctx.send_viewport_cmd(ViewportCommand::OuterPosition(pos2(
                    (size.x - POPUP_SIZE.x) * 0.5,
                    (size.y - POPUP_SIZE.y - 80.).max(0.),
                )));
            }
            ctx.send_viewport_cmd(ViewportCommand::Visible(true));
            self.visible = true;
        }
        ctx.request_repaint_after(remaining);
        let p = palette(ctx);
        CentralPanel::default().frame(card(p)).show(ctx, |ui| {
            ui.horizontal(|ui| {
                badge(ui, p, &self.event.kind);
                ui.strong("Retype");
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.colored_label(p.muted, format!("{} fixes", count(self.event.total)));
                });
            });
            ui.horizontal(|ui| words(ui, p, &self.event.from, &self.event.to));
        });
    }
}

pub fn run(popup: bool) -> Result {
    if popup {
        return run_popup();
    }
    let lock = fs::File::options()
        .create(true)
        .truncate(false)
        .write(true)
        .open(runtime_dir().join("dashboard.lock"))?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(fs::TryLockError::WouldBlock) => {
            fs::write(runtime_dir().join("dashboard.show"), [])?;
            return Ok(());
        }
        Err(err) => return Err(err.into()),
    }
    let viewport = ViewportBuilder::default()
        .with_inner_size([920., 680.])
        .with_min_inner_size([780., 540.])
        .with_icon(IconData {
            rgba: render_icon_rgba(true, 64),
            width: 64,
            height: 64,
        });
    eframe::run_native(
        "Retype",
        eframe::NativeOptions {
            viewport,
            ..Default::default()
        },
        Box::new(|cc| {
            install_fonts(&cc.egui_ctx);
            Ok(Box::new(Dashboard::new(cc.egui_ctx.clone())))
        }),
    )?;
    Ok(())
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Status {
    running: bool,
    current_layout: String,
    switch_count: u64,
    recent_switches: Vec<Event>,
    #[serde(flatten)]
    config: Config,
    #[serde(flatten)]
    usage: UsageState,
}

#[derive(Deserialize)]
struct Event {
    time: String,
    kind: String,
    from_text: String,
    to_text: String,
    reason: String,
}

enum Update {
    Show,
    Status(Box<Status>, Option<String>),
}

struct Dashboard {
    page: &'static str,
    status: Status,
    error: Option<String>,
    commands: Sender<String>,
    updates: Receiver<Update>,
    preview: Publisher,
}

impl Dashboard {
    fn new(ctx: Context) -> Self {
        let (commands, rx) = mpsc::channel::<String>();
        let (tx, updates) = mpsc::channel();
        std::thread::spawn(move || {
            let mut cmd = "status".to_owned();
            let show = runtime_dir().join("dashboard.show");
            loop {
                let mut error = None;
                let status = if let Some(value) = send_ipc(&cmd) {
                    serde_json::from_value(value).unwrap_or_else(|e| {
                        error = Some(format!("Could not read the daemon status. {e}"));
                        Status::default()
                    })
                } else {
                    let mut config = Config::load();
                    if config.apply_setting(&cmd) {
                        if let Err(e) = config.save() {
                            error = Some(format!("Could not save preferences. {e}"));
                        }
                    }
                    Status {
                        config,
                        usage: UsageState::load(None),
                        ..Default::default()
                    }
                };
                if fs::remove_file(&show).is_ok() {
                    let _ = tx.send(Update::Show);
                }
                if tx.send(Update::Status(Box::new(status), error)).is_err() {
                    break;
                }
                ctx.request_repaint();
                cmd = match rx.recv_timeout(Duration::from_millis(600)) {
                    Ok(command) => command,
                    Err(mpsc::RecvTimeoutError::Timeout) => "status".into(),
                    Err(_) => break,
                };
            }
        });
        Self {
            page: "Overview",
            status: Status::default(),
            error: None,
            commands,
            updates,
            preview: Default::default(),
        }
    }

    fn controls(&mut self, ui: &mut Ui, p: Palette) {
        let cfg = &mut self.status.config;
        card(p).show(ui, |ui| {
            for (id, name, detail, flag) in [
                (
                    "enabled",
                    "Automatic correction",
                    "Fix wrong-layout words as you type.",
                    &mut cfg.enabled,
                ),
                (
                    "typos",
                    "Minor typo fixes",
                    "Correct spelling slips in the current layout.",
                    &mut cfg.minor_typo_correction,
                ),
                (
                    "correction_toast",
                    "Correction popups",
                    "Show each fix briefly at the bottom of the screen.",
                    &mut cfg.correction_toast,
                ),
            ] {
                if id != "enabled" {
                    ui.separator();
                }
                row(ui, p, name, detail, |ui| {
                    if switch(ui, p, name, flag) {
                        let command = match (id, *flag) {
                            ("enabled", true) => "resume".into(),
                            ("enabled", false) => "pause".into(),
                            (_, value) => format!("{id} {}", if value { "on" } else { "off" }),
                        };
                        if !*flag && id == "correction_toast" {
                            self.preview.close();
                        }
                        let _ = self.commands.send(command);
                    }
                });
            }
        });
    }

    fn settings(&mut self, ui: &mut Ui, p: Palette) {
        self.controls(ui, p);
        heading(ui, "Keyboard");
        let cfg = &mut self.status.config;
        card(p).show(ui, |ui| {
            for (id, name, detail, selected) in [
                (
                    "hotkey",
                    "Toggle key",
                    "Pause or resume Retype.",
                    &mut cfg.toggle_hotkey,
                ),
                (
                    "report_hotkey",
                    "Report key",
                    "Capture an issue report.",
                    &mut cfg.report_hotkey,
                ),
            ] {
                if id != "hotkey" {
                    ui.separator();
                }
                row(ui, p, name, detail, |ui| {
                    ComboBox::from_id_salt(id)
                        .width(194.)
                        .selected_text(toggle_hotkey_label(selected))
                        .show_ui(ui, |ui| {
                            for &(key, label) in TOGGLE_HOTKEY_OPTIONS {
                                if ui.selectable_label(key == selected, label).clicked() {
                                    *selected = key.into();
                                    let _ = self.commands.send(format!("{id} {key}"));
                                }
                            }
                        });
                });
            }
        });
        heading(ui, "Privacy");
        ui.colored_label(p.muted, "Recent corrections stay in memory. Retype saves numeric totals between sessions. Issue reports are stored separately.");
    }

    fn history(&mut self, ui: &mut Ui, p: Palette) {
        let compact = self.page == "Overview";
        let events = &self.status.recent_switches;
        ui.add_space(14.);
        ui.horizontal(|ui| {
            ui.strong("Recent corrections");
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if compact {
                    if ui.button("View all").clicked() {
                        self.page = "Corrections";
                    }
                    if ui.button("Preview popup").clicked() {
                        self.preview.show(Popup {
                            kind: "typo".into(),
                            from: "teh".into(),
                            to: "the".into(),
                            total: self.status.usage.correction_count,
                        });
                    }
                } else if ui
                    .add_enabled(!events.is_empty(), Button::new("Clear recent"))
                    .clicked()
                {
                    let _ = self.commands.send("clear_recent".into());
                }
            });
        });
        if !compact {
            ui.colored_label(
                p.muted,
                "The last 50 corrections stay in memory until you clear them or restart Retype.",
            );
        }
        ui.add_space(4.);
        card(p).show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            if events.is_empty() {
                ui.add_space(8.);
                ui.colored_label(
                    p.muted,
                    "No recent corrections. Your next fix will appear here.",
                );
                ui.add_space(8.);
            }
            for (i, event) in events.iter().take(if compact { 4 } else { 50 }).enumerate() {
                if i > 0 {
                    ui.separator();
                }
                ui.horizontal(|ui| {
                    badge(ui, p, &event.kind);
                    ui.label(RichText::new(&event.time).small().color(p.muted));
                    words(ui, p, &event.from_text, &event.to_text);
                })
                .response
                .on_hover_text(&event.reason);
            }
        });
    }

    fn content(&mut self, ui: &mut Ui, p: Palette) {
        ui.label(title(self.page, 33.));
        ui.add_space(10.);
        if let Some(msg) = &self.error {
            ui.colored_label(p.accent, msg);
        }
        if !self.status.running && self.page != "About" {
            ui.colored_label(
                p.muted,
                "Retype is offline. Preferences will apply when the daemon starts.",
            );
            ui.add_space(8.);
        }
        let usage = &self.status.usage;
        match self.page {
            "Overview" => {
                card(p).show(ui, |ui| {
                    row(
                        ui,
                        p,
                        "Corrections since installation",
                        "Layout switches and typo fixes on this computer.",
                        |ui| {
                            ui.label(title(&count(usage.correction_count), 28.));
                        },
                    );
                });
                heading(ui, "Status");
                self.controls(ui, p);
                self.history(ui, p);
            }
            "Corrections" => {
                ui.columns(4, |cols| {
                    for (col, (name, n)) in cols.iter_mut().zip([
                        ("All-time fixes", usage.correction_count),
                        ("This session", self.status.switch_count),
                        ("Typos fixed", usage.typo_count),
                        ("Layout switches", usage.layout_count),
                    ]) {
                        card(p).show(col, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(title(&count(n), 25.));
                            ui.label(RichText::new(name).color(p.muted).size(12.));
                        });
                    }
                });
                self.history(ui, p);
            }
            "Settings" => self.settings(ui, p),
            _ => {
                card(p).show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(title("Retype", 26.));
                    ui.colored_label(p.muted, format!("Version {VERSION}"));
                    ui.add_space(8.);
                    ui.label("Retype detects English and Hebrew layout mistakes and fixes small typos locally as you type.");
                    ui.add_space(12.);
                    ui.hyperlink_to("pupontech/retype", "https://github.com/pupontech/retype");
                    ui.hyperlink_to("uriva/retype (upstream)", "https://github.com/uriva/retype");
                });
            }
        }
    }
}

impl eframe::App for Dashboard {
    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        for update in self.updates.try_iter() {
            match update {
                Update::Show => {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(false));
                    ctx.send_viewport_cmd(ViewportCommand::Focus);
                }
                Update::Status(status, error) => {
                    self.status = *status;
                    self.error = error;
                }
            }
        }
        let p = palette(ctx);
        SidePanel::left("nav")
            .exact_width(172.)
            .resizable(false)
            .frame(Frame::NONE.fill(p.side).inner_margin(14))
            .show(ctx, |ui| {
                ui.add_space(13.);
                ui.horizontal(|ui| {
                    let (rect, _) = ui.allocate_exact_size(vec2(30., 30.), Sense::hover());
                    ui.painter().rect_filled(rect, 8., p.accent);
                    for dir in [-1_f32, 1.] {
                        ui.painter().arrow(
                            rect.center() - vec2(8., 4.) * dir,
                            vec2(16. * dir, 0.),
                            Stroke::new(2_f32, Color32::WHITE),
                        );
                    }
                    ui.label(title("Retype", 23.));
                });
                ui.add_space(25.);
                for label in ["Overview", "Corrections", "Settings", "About"] {
                    let selected = self.page == label;
                    let button = Button::new(RichText::new(label).size(15.).color(if selected {
                        p.text
                    } else {
                        p.muted
                    }))
                    .fill(if selected {
                        p.selected
                    } else {
                        Color32::TRANSPARENT
                    })
                    .stroke(Stroke::NONE)
                    .corner_radius(8.);
                    if ui.add_sized([ui.available_width(), 39.], button).clicked() {
                        self.page = label;
                    }
                }
                ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
                    let (text, color) = if !self.status.running {
                        ("Offline", p.muted)
                    } else if self.status.config.enabled {
                        ("Active", p.green)
                    } else {
                        ("Paused", p.accent)
                    };
                    ui.colored_label(p.muted, format!("Retype  {VERSION}"));
                    ui.horizontal(|ui| {
                        ui.colored_label(color, "●");
                        ui.strong(text);
                        ui.colored_label(p.muted, self.status.current_layout.to_uppercase());
                    });
                });
            });
        CentralPanel::default()
            .frame(Frame::NONE.fill(p.bg).inner_margin(26))
            .show(ctx, |ui| {
                ScrollArea::vertical()
                    .id_salt(self.page)
                    .auto_shrink([false, false])
                    .show(ui, |ui| self.content(ui, p));
            });
    }
}
