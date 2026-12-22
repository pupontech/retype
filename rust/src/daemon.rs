//! Core Rust daemon loop: single-stream evdev -> uinput pass-through with zero-stall inference.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::config::{control_socket_path, load_ignore_words, models_dir, Config, VERSION};
use crate::detector::LanguageDetector;
use crate::ipc::bind_ipc_listener;
use crate::keycodes::{
    is_enter_key, is_non_shift_modifier, is_printable_key, is_reset_key, is_shift_key,
    is_universal_trigger, render_keystrokes, string_to_keystrokes, KeyStroke, Layout,
    KEY_BACKSPACE, KEY_RIGHTSHIFT, KEY_SPACE,
};
use crate::linux_io::{send_desktop_notification, GnomeLayoutTracker, InputMonitor, RawKeyEvent, VirtualKeyboard};

#[derive(serde::Serialize, Clone)]
struct RecentSwitch {
    time: String,
    from: String,
    to: String,
    from_text: String,
    to_text: String,
    reason: String,
}

pub struct RetypeDaemon {
    pub config: Config,
    pub detector: LanguageDetector,
    pub enabled: bool,
    pub running: Arc<AtomicBool>,
    started_at: Instant,
    enabled_layouts: Vec<Layout>,
    word_buf: Vec<KeyStroke>,
    buf_poisoned: bool,
    mid_switched: bool,
    idle_corrected: bool,
    last_key_at: Option<Instant>,
    prev_words: VecDeque<String>,
    held_shift: bool,
    held_non_shift_mod: bool,
    last_rshift_tap: Option<Instant>,
    switch_count: u64,
    recent_switches: VecDeque<RecentSwitch>,
}

impl RetypeDaemon {
    pub fn new(config: Config) -> io::Result<Self> {
        let mdir = models_dir();
        let ignore = load_ignore_words();
        let detector = LanguageDetector::load(&mdir, config.min_word_length, ignore)?;
        let enabled_layouts: Vec<Layout> = config
            .layouts
            .iter()
            .filter_map(|s| Layout::from_code(s))
            .collect();
        let enabled = config.enabled;
        Ok(Self {
            config,
            detector,
            enabled,
            running: Arc::new(AtomicBool::new(true)),
            started_at: Instant::now(),
            enabled_layouts,
            word_buf: Vec::with_capacity(32),
            buf_poisoned: false,
            mid_switched: false,
            idle_corrected: false,
            last_key_at: None,
            prev_words: VecDeque::with_capacity(8),
            held_shift: false,
            held_non_shift_mod: false,
            last_rshift_tap: None,
            switch_count: 0,
            recent_switches: VecDeque::with_capacity(16),
        })
    }

    fn clear_word(&mut self) {
        self.word_buf.clear();
        self.buf_poisoned = false;
        self.mid_switched = false;
        self.idle_corrected = false;
        self.last_key_at = None;
    }

    fn record_switch(&mut self, from: Layout, to: Layout, from_text: &str, to_text: &str, reason: &str) {
        self.switch_count += 1;
        let secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() % 86400)
            .unwrap_or(0);
        let ts = format!("{:02}:{:02}:{:02}", secs / 3600, (secs % 3600) / 60, secs % 60);
        if self.recent_switches.len() >= 15 {
            self.recent_switches.pop_back();
        }
        self.recent_switches.push_front(RecentSwitch {
            time: ts,
            from: from.as_str().to_string(),
            to: to.as_str().to_string(),
            from_text: from_text.to_string(),
            to_text: to_text.to_string(),
            reason: reason.to_string(),
        });
    }

    fn push_prev_word(&mut self, w: String) {
        if w.is_empty() {
            return;
        }
        if self.prev_words.len() >= 6 {
            self.prev_words.pop_front();
        }
        self.prev_words.push_back(w);
    }

    fn handle_event(
        &mut self,
        ev: RawKeyEvent,
        vkbd: &mut VirtualKeyboard,
        layout_mgr: &mut GnomeLayoutTracker,
    ) {
        let code = ev.code;
        let val = ev.value;

        // Track modifiers
        if is_shift_key(code) {
            self.held_shift = val != 0;
            if code == KEY_RIGHTSHIFT && val == 1 && self.config.toggle_hotkey == "double_rshift" {
                let now = Instant::now();
                if let Some(prev) = self.last_rshift_tap {
                    if now.duration_since(prev) <= Duration::from_millis(380) {
                        self.last_rshift_tap = None;
                        self.enabled = !self.enabled;
                        self.clear_word();
                        send_desktop_notification(
                            "retype",
                            if self.enabled { "Active" } else { "Paused" },
                        );
                    } else {
                        self.last_rshift_tap = Some(now);
                    }
                } else {
                    self.last_rshift_tap = Some(now);
                }
            }
            vkbd.forward_raw(code, val);
            return;
        }
        if is_non_shift_modifier(code) {
            self.held_non_shift_mod = val != 0;
            self.clear_word();
            vkbd.forward_raw(code, val);
            return;
        }

        // Always forward key-up and key-repeat immediately
        if val != 1 || !self.enabled || self.held_non_shift_mod {
            vkbd.forward_raw(code, val);
            return;
        }

        if code == KEY_BACKSPACE {
            if self.word_buf.pop().is_none() {
                self.buf_poisoned = true;
            }
            vkbd.forward_raw(code, val);
            return;
        }

        // Word boundary (Space, Enter, '!', '?')
        if is_universal_trigger(code, self.held_shift) || is_enter_key(code) {
            let trigger_ks = KeyStroke::new(code, self.held_shift);
            if !self.buf_poisoned && !self.word_buf.is_empty() {
                let cur_layout = layout_mgr.current();
                if let Some(dec) =
                    self.detector
                        .detect(&self.word_buf, cur_layout, &self.enabled_layouts)
                {
                    let keys = self.word_buf.clone();
                    thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                    vkbd.send_backspaces(keys.len());
                    layout_mgr.switch_to(dec.to_layout, vkbd, self.config.switch_timeout_ms);
                    vkbd.send_keystrokes(&keys);
                    vkbd.forward_raw(trigger_ks.code, 1);
                    self.record_switch(
                        dec.from_layout,
                        dec.to_layout,
                        &dec.from_text,
                        &dec.to_text,
                        &dec.reason,
                    );
                    eprintln!("[INFO] Auto-switch [{} -> {}] ({}): {:?} -> {:?}",
                        dec.from_layout.as_str(), dec.to_layout.as_str(), dec.reason, dec.from_text, dec.to_text);
                    self.push_prev_word(dec.to_text);
                    self.clear_word();
                    return;
                }

                if self.config.minor_typo_correction {
                    let prev_vec: Vec<String> = self.prev_words.iter().cloned().collect();
                    let typo = self
                        .detector
                        .suggest_minor_typo(&self.word_buf, cur_layout, &prev_vec)
                        .or_else(|| self.detector.suggest_missing_space_typo(&self.word_buf, cur_layout));
                    if let Some(td) = typo {
                        if let Some(new_keys) = string_to_keystrokes(&td.to_text, cur_layout) {
                            let old_len = self.word_buf.len();
                            thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                            vkbd.send_backspaces(old_len);
                            vkbd.send_keystrokes(&new_keys);
                            vkbd.forward_raw(trigger_ks.code, 1);
                            self.record_switch(
                                cur_layout,
                                cur_layout,
                                &td.from_text,
                                &td.to_text,
                                &td.reason,
                            );
                            eprintln!("[INFO] Minor typo fix [{}] ({}): {:?} -> {:?}",
                                cur_layout.as_str(), td.reason, td.from_text, td.to_text);
                            self.push_prev_word(td.to_text);
                            self.clear_word();
                            return;
                        }
                    }
                }

                let rendered = render_keystrokes(&self.word_buf, cur_layout);
                self.push_prev_word(rendered);
            }
            self.clear_word();
            vkbd.forward_raw(code, val);
            return;
        }

        if is_reset_key(code) {
            self.clear_word();
            self.prev_words.clear();
            vkbd.forward_raw(code, val);
            return;
        }

        if is_printable_key(code) {
            // Forward keystroke IMMEDIATELY before running mid-word check so typing never lags!
            vkbd.forward_raw(code, val);
            if !self.buf_poisoned {
                self.word_buf.push(KeyStroke::new(code, self.held_shift));
                self.last_key_at = Some(Instant::now());
                self.idle_corrected = false;

                if self.config.mid_word_switch && !self.mid_switched && self.word_buf.len() >= 4 {
                    let cur_layout = layout_mgr.current();
                    if let Some(dec) = self.detector.detect_mid_word(
                        &self.word_buf,
                        cur_layout,
                        &self.enabled_layouts,
                    ) {
                        let keys = self.word_buf.clone();
                        thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                        vkbd.send_backspaces(keys.len());
                        layout_mgr.switch_to(dec.to_layout, vkbd, self.config.switch_timeout_ms);
                        vkbd.send_keystrokes(&keys);
                        self.mid_switched = true;
                        self.record_switch(
                            dec.from_layout,
                            dec.to_layout,
                            &dec.from_text,
                            &dec.to_text,
                            &dec.reason,
                        );
                        eprintln!("[INFO] Mid-word switch [{} -> {}] ({}): {:?} -> {:?}",
                            dec.from_layout.as_str(), dec.to_layout.as_str(), dec.reason, dec.from_text, dec.to_text);
                    }
                }
            }
            return;
        }

        vkbd.forward_raw(code, val);
    }

    fn handle_ipc(
        &mut self,
        listener: &UnixListener,
        layout_mgr: &mut GnomeLayoutTracker,
        keyboards: &[String],
    ) {
        let Ok((mut conn, _)) = listener.accept() else {
            return;
        };
        let _ = conn.set_read_timeout(Some(Duration::from_secs(1)));
        let mut raw = String::new();
        let _ = conn.read_to_string(&mut raw);
        let trimmed = raw.trim();
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("status");
        let arg = parts.next().unwrap_or("").trim();

        match cmd {
            "toggle" => self.enabled = !self.enabled,
            "pause" => self.enabled = false,
            "resume" => self.enabled = true,
            "typos" => {
                if matches!(arg, "on" | "1" | "true") {
                    self.config.minor_typo_correction = true;
                } else if matches!(arg, "off" | "0" | "false") {
                    self.config.minor_typo_correction = false;
                }
            }
            "updates" => {
                if matches!(arg, "on" | "1" | "true") {
                    self.config.check_updates = true;
                } else if matches!(arg, "off" | "0" | "false") {
                    self.config.check_updates = false;
                }
            }
            "quit" => self.running.store(false, Ordering::SeqCst),
            _ => {}
        }

        let resp = serde_json::json!({
            "version": VERSION,
            "running": self.running.load(Ordering::SeqCst),
            "enabled": self.enabled,
            "minor_typo_correction": self.config.minor_typo_correction,
            "toggle_hotkey": self.config.toggle_hotkey,
            "check_updates": self.config.check_updates,
            "pid": std::process::id(),
            "uptime_s": self.started_at.elapsed().as_secs(),
            "current_layout": layout_mgr.current().as_str(),
            "gnome_sources": self.config.layouts,
            "switch_method": "super_space",
            "mode": "passthrough-rust",
            "model": self.detector.model_info(),
            "keyboards": keyboards,
            "switch_count": self.switch_count,
            "recent_switches": self.recent_switches,
        });
        let _ = conn.write_all(format!("{resp}\n").as_bytes());
    }

    pub fn run(&mut self) -> io::Result<()> {
        let mut vkbd = VirtualKeyboard::new(self.config.key_delay_ms)?;
        let mut monitor = InputMonitor::new();
        monitor.scan(true);
        if monitor.devices.is_empty() && !monitor.permission_errors.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("Input permission denied: {}", monitor.permission_errors.join("; ")),
            ));
        }

        let listener = bind_ipc_listener()?;
        let mut layout_mgr = GnomeLayoutTracker::new();
        let kb_names: Vec<String> = monitor.devices.iter().map(|d| d.name.clone()).collect();
        eprintln!(
            "[INFO] retype (Rust v{VERSION}) started | layout={} | model={} | keyboards={:?}",
            layout_mgr.current().as_str(),
            self.detector.model_info(),
            kb_names
        );

        let _ = KEY_SPACE;
        while self.running.load(Ordering::SeqCst) {
            let (events, ipc_ready) = monitor.poll_events(Some(listener.as_raw_fd()), 100);
            for ev in events {
                self.handle_event(ev, &mut vkbd, &mut layout_mgr);
            }
            if ipc_ready {
                self.handle_ipc(&listener, &mut layout_mgr, &kb_names);
            }
        }

        let _ = std::fs::remove_file(control_socket_path());
        eprintln!("[INFO] retype stopped.");
        Ok(())
    }
}
