//! Cross-platform Rust daemon loop (Linux evdev/uinput, macOS CGEventTap/TIS, Windows WH_KEYBOARD_LL).

use rustc_hash::FxHashSet;
use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::config::{load_ignore_words, models_dir, Config, UsageState, VERSION};
use crate::detector::LanguageDetector;
use crate::detector_switch::strip_outer_punct;
use crate::keycodes::{
    is_enter_key, is_layout_sensitive_key, is_non_shift_modifier, is_printable_key, is_reset_key,
    is_shift_key, is_shortcut_exclude_modifier, is_shortcut_switch_modifier, is_universal_trigger,
    map_key, render_keystrokes, string_to_keystrokes, KeyStroke, Layout, KEY_BACKSPACE,
    KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_RIGHTALT, KEY_RIGHTCTRL, KEY_RIGHTSHIFT, KEY_SPACE,
};
use crate::reports::{
    append_report, prepare_report_upload, submit_report_async, FlightRecorder,
};
use crate::tray::{TrayController, TrayHandle, TrayState};
use crate::update_check::{
    fetch_latest_version, format_update_toast, is_newer_version, is_update_check_disabled_by_env,
    open_download_url, DEFAULT_DOWNLOAD_URL, UPDATE_CHECK_INTERVAL_S, UPDATE_CHECK_STARTUP_DELAY_S,
};

#[derive(serde::Serialize, Clone)]
struct RecentSwitch {
    time: String,
    from: String,
    to: String,
    from_text: String,
    to_text: String,
    reason: String,
}

#[derive(Debug, Clone, Copy)]
struct KeyEvent {
    code: u16,
    value: i32,
}

trait PlatformBackend {
    fn current_layout(&mut self) -> Layout;
    fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool;
    fn forward_raw(&mut self, code: u16, value: i32);
    fn release_all_held(&mut self) -> Vec<u16>;
    fn send_backspaces(&mut self, count: usize);
    fn send_keystrokes(&mut self, keys: &[KeyStroke]);
    /// If supported (Windows passive hook), atomically send `backspaces` + `keys` in a single
    /// non-interleavable OS input call (`SendInput`). When `trigger` is `Some(t)`, deletes the
    /// already-delivered trigger key too and re-sends it at the end of the batch.
    fn replace_batch(
        &mut self,
        _backspaces: usize,
        _keys: &[KeyStroke],
        _trigger: Option<KeyStroke>,
    ) -> Option<bool> {
        None
    }
    fn supports_batch_replace(&self) -> bool {
        false
    }
    fn notify(&self, title: &str, message: &str);
    fn keyboard_names(&self) -> Vec<String>;
}

#[cfg(unix)]
static GLOBAL_STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn handle_unix_signal(_sig: libc::c_int) {
    GLOBAL_STOP.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn install_signal_handlers() {
    GLOBAL_STOP.store(false, Ordering::SeqCst);
    unsafe {
        libc::signal(libc::SIGINT, handle_unix_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_unix_signal as *const () as libc::sighandler_t);
    }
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
    just_selected_all: bool,
    mid_switched: bool,
    idle_corrected: bool,
    last_key_at: Option<Instant>,
    prev_words: VecDeque<String>,
    /// Previous completed word `(keys, trigger, layout)` for space-shift & contextual lookahead typos.
    prev_word_entry: Option<(Vec<KeyStroke>, KeyStroke, Layout)>,
    /// Up to 2 recent short/ambiguous words `(keys, trigger, layout)` eligible for prefix back-correction
    /// when the following word confirms a layout switch (e.g. `מם ן dstill` -> `no i still`).
    prev_ambig_words: VecDeque<(Vec<KeyStroke>, KeyStroke, Layout)>,
    held_shift: bool,
    held_non_shift_mod: bool,
    held_mods: FxHashSet<u16>,
    last_space_at: Option<Instant>,
    last_unshifted_sym: Option<(u16, Instant)>,
    last_typo_fix: Option<(String, String, Instant)>,
    typo_bs_count: u8,
    suppressed_typos: FxHashSet<(String, String)>,
    last_rshift_tap: Option<Instant>,
    last_report_tap: Option<(u16, Instant)>,
    edit_report_armed_at: Option<Instant>,
    last_auto_report_at: Option<Instant>,
    pending_tray_shake: bool,
    flight_recorder: FlightRecorder,
    switch_count: u64,
    recent_switches: VecDeque<RecentSwitch>,
    usage_state: Arc<Mutex<UsageState>>,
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
        let usage_state = Arc::new(Mutex::new(UsageState::load(None)));
        Ok(Self {
            config,
            detector,
            enabled,
            running: Arc::new(AtomicBool::new(true)),
            started_at: Instant::now(),
            enabled_layouts,
            word_buf: Vec::with_capacity(32),
            buf_poisoned: false,
            just_selected_all: false,
            mid_switched: false,
            idle_corrected: false,
            last_key_at: None,
            prev_words: VecDeque::with_capacity(8),
            prev_word_entry: None,
            prev_ambig_words: VecDeque::with_capacity(3),
            held_shift: false,
            held_non_shift_mod: false,
            held_mods: FxHashSet::default(),
            last_space_at: None,
            last_unshifted_sym: None,
            last_typo_fix: None,
            typo_bs_count: 0,
            suppressed_typos: FxHashSet::default(),
            last_rshift_tap: None,
            last_report_tap: None,
            edit_report_armed_at: None,
            last_auto_report_at: None,
            pending_tray_shake: false,
            flight_recorder: FlightRecorder::new(480, 80, 60.0),
            switch_count: 0,
            recent_switches: VecDeque::with_capacity(16),
            usage_state,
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
        let kind = if from == to { "typo_fix" } else { "switch" };
        self.flight_recorder.record_decision(
            kind,
            from.as_str(),
            to.as_str(),
            from_text,
            to_text,
            reason,
            self.prev_words.len(),
            None,
            None,
            None,
            None,
            None,
        );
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

    fn update_prev_word_entry(&mut self, text: &str, trigger_ks: KeyStroke, layout: Layout) {
        if trigger_ks.code == KEY_SPACE {
            let last_tok = text.split_whitespace().last().unwrap_or(text);
            self.prev_word_entry = string_to_keystrokes(last_tok, layout)
                .map(|k| (k, trigger_ks, layout));
        } else {
            self.prev_word_entry = None;
        }
    }

    fn start_update_checker(&self) {
        if !self.config.check_updates || is_update_check_disabled_by_env() {
            return;
        }
        let running = Arc::clone(&self.running);
        let state = Arc::clone(&self.usage_state);
        thread::spawn(move || {
            let mut waited = 0.0;
            while waited < UPDATE_CHECK_STARTUP_DELAY_S {
                if !running.load(Ordering::SeqCst) {
                    return;
                }
                thread::sleep(Duration::from_secs(1));
                waited += 1.0;
            }
            while running.load(Ordering::SeqCst) {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(0.0);
                let should_check = {
                    let st = state.lock().unwrap();
                    now - st.last_update_check_ts >= UPDATE_CHECK_INTERVAL_S
                };
                if should_check {
                    let res = fetch_latest_version(None, 5.0, None);
                    let mut st = state.lock().unwrap();
                    st.last_update_check_ts = now;
                    if res.ok {
                        st.latest_known_version = res.latest_version.clone();
                        st.latest_download_url = res.download_url.clone();
                        if res.update_available && st.last_notified_version != res.latest_version {
                            st.last_notified_version = res.latest_version.clone();
                            let msg = format_update_toast(&res.latest_version, Some(VERSION), None, None);
                            eprintln!("[INFO] {msg}");
                            #[cfg(target_os = "linux")]
                            crate::linux_io::send_desktop_notification("retype", &msg);
                        }
                    }
                    let _ = st.save(None);
                }
                for _ in 0..3600 {
                    if !running.load(Ordering::SeqCst) {
                        return;
                    }
                    thread::sleep(Duration::from_secs(1));
                }
            }
        });
    }

    /// Collect up to 2 contiguous preceding short/ambiguous words typed in `from_layout`
    /// that read as valid words in `to_layout` (e.g. `מם ן` -> `no i`, `fi` -> `כן`).
    fn collect_back_correctable_prefix(
        &self,
        from_layout: Layout,
        to_layout: Layout,
    ) -> Vec<(Vec<KeyStroke>, KeyStroke)> {
        let mut chosen: Vec<(Vec<KeyStroke>, KeyStroke)> = Vec::new();
        for (pkeys, ptrig, play) in self.prev_ambig_words.iter().rev() {
            if *play != from_layout {
                break;
            }
            let cur_txt = render_keystrokes(pkeys, from_layout).to_lowercase();
            let tgt_txt = render_keystrokes(pkeys, to_layout).to_lowercase();
            if cur_txt == tgt_txt || tgt_txt.is_empty() {
                break;
            }
            let cur_z = self.detector.wf(from_layout).zipf(&cur_txt);
            let tgt_z = self.detector.wf(to_layout).zipf(&tgt_txt);
            // Back-correct if target is clearly a real word (e.g. 'no' z=6.6, 'i' z=7.3, 'כן' z=6.2)
            // and stronger than the accidental word in `from_layout` (e.g. 'מם' z=3.2, 'ן' z=2.5).
            if tgt_z >= 4.5 && tgt_z > cur_z + 0.5 {
                chosen.push((pkeys.clone(), *ptrig));
            } else {
                break;
            }
        }
        chosen.reverse();
        chosen
    }

    fn try_idle_correction<B: PlatformBackend>(&mut self, backend: &mut B) {
        if self.config.idle_correction_ms == 0
            || !self.enabled
            || self.buf_poisoned
            || self.idle_corrected
            || self.word_buf.len() < 2
            || self.held_shift
            || self.held_non_shift_mod
        {
            return;
        }
        let Some(last_t) = self.last_key_at else {
            return;
        };
        if last_t.elapsed() < Duration::from_millis(self.config.idle_correction_ms) {
            return;
        }
        self.idle_corrected = true;
        let cur_layout = backend.current_layout();

        let idle_core_len = strip_outer_punct(&render_keystrokes(&self.word_buf, cur_layout), cur_layout)
            .chars()
            .count();
        if idle_core_len >= 3 && !self.detector.is_common_prefix(&self.word_buf, cur_layout) {
            if let Some(dec) = self
                .detector
                .detect(&self.word_buf, cur_layout, &self.enabled_layouts)
            {
            let keys = self.word_buf.clone();
            let back_prefix = self.collect_back_correctable_prefix(cur_layout, dec.to_layout);
            let total_bs: usize = back_prefix
                .iter()
                .map(|(pk, _)| pk.len() + 1)
                .sum::<usize>()
                + keys.len();
            let _ = backend.release_all_held();
            thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
            backend.send_backspaces(total_bs);
            backend.switch_layout(dec.to_layout, self.config.switch_timeout_ms);
            for (pk, pt) in &back_prefix {
                backend.send_keystrokes(pk);
                backend.send_keystrokes(&[*pt]);
            }
            backend.send_keystrokes(&keys);
            self.prev_ambig_words.clear();
            self.record_switch(
                dec.from_layout,
                dec.to_layout,
                &dec.from_text,
                &dec.to_text,
                &dec.reason,
            );
            eprintln!(
                "[INFO] Idle switch [{} -> {}] ({}): {:?} -> {:?}",
                dec.from_layout.as_str(),
                dec.to_layout.as_str(),
                dec.reason,
                dec.from_text,
                dec.to_text
            );
            return;
            }
        }

        if self.config.minor_typo_correction {
            let prev_vec: Vec<String> = self.prev_words.iter().cloned().collect();
            if let Some(td) = self.detector.suggest_minor_typo(&self.word_buf, cur_layout, &prev_vec) {
                if !self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
                    if let Some(new_keys) = string_to_keystrokes(&td.to_text, cur_layout) {
                        let old_len = self.word_buf.len();
                        let _ = backend.release_all_held();
                        thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                        backend.send_backspaces(old_len);
                        backend.send_keystrokes(&new_keys);
                        self.word_buf = new_keys;
                        self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
                        self.typo_bs_count = 0;
                        self.record_switch(
                            cur_layout,
                            cur_layout,
                            &td.from_text,
                            &td.to_text,
                            &td.reason,
                        );
                        eprintln!(
                            "[INFO] Idle typo fix [{}] ({}): {:?} -> {:?}",
                            cur_layout.as_str(),
                            td.reason,
                            td.from_text,
                            td.to_text
                        );
                    }
                }
            }

            if let Some((prev_keys, prev_trig, prev_lay)) = self.prev_word_entry.clone() {
                if prev_lay == cur_layout && prev_trig.code == KEY_SPACE {
                    let prev_ctx = if prev_vec.len() > 1 {
                        &prev_vec[..prev_vec.len() - 1]
                    } else {
                        &[]
                    };
                    if let Some((td, replaces_prev)) =
                        self.detector.suggest_context_typo(&prev_keys, &self.word_buf, cur_layout, prev_ctx)
                    {
                        if !self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
                            let del_len = if replaces_prev {
                                prev_keys.len() + 1 + self.word_buf.len()
                            } else {
                                self.word_buf.len()
                            };
                            if let Some(new_keys) = string_to_keystrokes(&td.to_text, cur_layout) {
                                let _ = backend.release_all_held();
                                thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                                backend.send_backspaces(del_len);
                                backend.send_keystrokes(&new_keys);
                                if replaces_prev {
                                    if let Some((fixed_prev, fixed_cur)) = td.to_text.split_once(' ') {
                                        if let Some(pk) = string_to_keystrokes(fixed_prev, cur_layout) {
                                            self.prev_word_entry = Some((pk, prev_trig, cur_layout));
                                        }
                                        if let Some(ck) = string_to_keystrokes(fixed_cur, cur_layout) {
                                            self.word_buf = ck;
                                        }
                                        let _ = self.prev_words.pop_back();
                                        self.push_prev_word(fixed_prev.to_string());
                                    }
                                } else {
                                    self.word_buf = new_keys;
                                }
                                self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
                                self.typo_bs_count = 0;
                                self.record_switch(
                                    cur_layout,
                                    cur_layout,
                                    &td.from_text,
                                    &td.to_text,
                                    &td.reason,
                                );
                                eprintln!(
                                    "[INFO] Idle context typo fix [{}] ({}): {:?} -> {:?}",
                                    cur_layout.as_str(),
                                    td.reason,
                                    td.from_text,
                                    td.to_text
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn capture_issue_report<B: PlatformBackend>(
        &mut self,
        source: &str,
        note: &str,
        strip_key: Option<u16>,
        backend: &mut B,
    ) {
        let cur_layout = backend.current_layout();
        let state = serde_json::json!({
            "enabled": self.enabled,
            "minor_typo_correction": self.config.minor_typo_correction,
            "layout": cur_layout.as_str(),
            "version": VERSION,
        });
        let snap = self.flight_recorder.build_snapshot(
            source,
            note,
            Some(cur_layout.as_str()),
            state,
            strip_key,
            6,
            None,
        );
        match append_report(&snap, None) {
            Ok(saved) => {
                let rid = saved["id"].as_u64().unwrap_or(0);
                let summary = saved["summary"].as_str().unwrap_or("");
                eprintln!("[INFO] Captured issue report #{rid} ({source}): {summary}");
                // Shake the taskbar icon instead of firing a desktop toast (works even in DND/fullscreen)
                self.pending_tray_shake = true;
                if self.config.reporting_enabled {
                    let prep = prepare_report_upload(
                        &saved,
                        true,
                        &self.config.report_endpoint,
                        Some(VERSION),
                        None,
                    );
                    if prep.should_upload {
                        if let Some(payload) = prep.payload {
                            submit_report_async(payload, prep.endpoint, 5.0, None);
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("[WARN] Failed to save issue report: {e}");
            }
        }
    }

    fn handle_event<B: PlatformBackend>(&mut self, ev: KeyEvent, backend: &mut B) {
        let code = ev.code;
        let val = ev.value;

        // Record into rolling in-memory flight recorder with active layout so reports capture full sentences
        let cur_layout_for_rec = backend.current_layout();
        self.flight_recorder.record_event(
            code,
            val,
            Some(cur_layout_for_rec.as_str()),
            self.held_shift,
            &[],
            None,
            false,
            "",
        );

        let toggle_code = match self.config.toggle_hotkey.as_str() {
            "double_rshift" => Some(KEY_RIGHTSHIFT),
            "double_lshift" => Some(KEY_LEFTSHIFT),
            "double_rctrl" => Some(KEY_RIGHTCTRL),
            "double_lctrl" => Some(KEY_LEFTCTRL),
            "double_ralt" => Some(KEY_RIGHTALT),
            _ => None,
        };
        let report_code = match self.config.report_hotkey.as_str() {
            "double_rctrl" => Some(KEY_RIGHTCTRL),
            "double_lctrl" => Some(KEY_LEFTCTRL),
            "double_rshift" => Some(KEY_RIGHTSHIFT),
            "double_lshift" => Some(KEY_LEFTSHIFT),
            "double_ralt" => Some(KEY_RIGHTALT),
            _ => None,
        };

        if val == 1 && report_code == Some(code) && self.enabled {
            let now = Instant::now();
            if let Some((prev_code, prev_t)) = self.last_report_tap {
                if prev_code == code && now.duration_since(prev_t) <= Duration::from_millis(380) {
                    self.last_report_tap = None;
                    self.capture_issue_report("Double-tap Right Ctrl", "", Some(code), backend);
                } else {
                    self.last_report_tap = Some((code, now));
                }
            } else {
                self.last_report_tap = Some((code, now));
            }
        }

        if is_shift_key(code) {
            self.held_shift = val != 0;
            // Late-shift symbol fix: Shift pressed within 35ms after unshifted symbol (e.g. '/' -> '?')
            if val == 1 && self.enabled {
                if let Some((sym_code, sym_t)) = self.last_unshifted_sym.take() {
                    if sym_t.elapsed() <= Duration::from_millis(35) {
                        let cur_layout = backend.current_layout();
                        if let Some((lo, hi)) = map_key(sym_code, cur_layout) {
                            if !lo.is_alphabetic() && !hi.is_alphabetic() && lo != hi {
                                backend.send_backspaces(1);
                                backend.send_keystrokes(&[KeyStroke::new(sym_code, true)]);
                                if let Some(last) = self.word_buf.last_mut() {
                                    if last.code == sym_code && !last.shift {
                                        last.shift = true;
                                    }
                                }
                                eprintln!("[INFO] Late-shift symbol fix [{}]: {:?} -> {:?}", cur_layout.as_str(), lo, hi);
                                backend.forward_raw(code, val);
                                return;
                            }
                        }
                    }
                }
            }
            if toggle_code == Some(code) && val == 1 {
                let now = Instant::now();
                if let Some(prev) = self.last_rshift_tap {
                    if now.duration_since(prev) <= Duration::from_millis(380) {
                        self.last_rshift_tap = None;
                        self.enabled = !self.enabled;
                        self.clear_word();
                        backend.notify("retype", if self.enabled { "Active" } else { "Paused" });
                    } else {
                        self.last_rshift_tap = Some(now);
                    }
                } else {
                    self.last_rshift_tap = Some(now);
                }
            }
            backend.forward_raw(code, val);
            return;
        }
        if is_non_shift_modifier(code) {
            if val != 0 {
                self.held_mods.insert(code);
            } else {
                self.held_mods.remove(&code);
            }
            self.held_non_shift_mod = !self.held_mods.is_empty();
            if toggle_code == Some(code) && val == 1 {
                let now = Instant::now();
                if let Some(prev) = self.last_rshift_tap {
                    if now.duration_since(prev) <= Duration::from_millis(380) {
                        self.last_rshift_tap = None;
                        self.enabled = !self.enabled;
                        self.clear_word();
                        backend.notify("retype", if self.enabled { "Active" } else { "Paused" });
                    } else {
                        self.last_rshift_tap = Some(now);
                    }
                } else {
                    self.last_rshift_tap = Some(now);
                }
            }
            self.clear_word();
            backend.forward_raw(code, val);
            return;
        }

        // Track Ctrl+A so a following Backspace/Delete clears the selection without poisoning the next word
        if val == 1
            && code == crate::keycodes::KEY_A
            && self.held_mods.iter().any(|&m| crate::keycodes::is_ctrl_key(m))
        {
            self.just_selected_all = true;
        }

        // Pure in-field Ctrl editing/clipboard shortcuts (Ctrl+A/C/V/Z/Y/E without Shift/Alt/Meta)
        // work natively in Hebrew across modern apps and never need a layout switch.
        let is_pure_ctrl_edit_shortcut = !self.held_shift
            && !self.held_mods.is_empty()
            && self.held_mods.iter().all(|&m| crate::keycodes::is_ctrl_key(m))
            && matches!(
                code,
                crate::keycodes::KEY_A
                    | crate::keycodes::KEY_C
                    | crate::keycodes::KEY_V
                    | crate::keycodes::KEY_Z
                    | crate::keycodes::KEY_Y
                    | crate::keycodes::KEY_E
            );

        // Any non-shift modifier chord (Ctrl+Backspace, Ctrl+V, Ctrl+Z, Alt+Tab, etc.)
        // invalidates previous-word tracking so follow-up words never over-backspace
        // a deleted or out-of-position word (e.g. `solution fro <Ctrl+BS>that `).
        if val == 1 && self.held_non_shift_mod {
            self.clear_word();
            self.prev_word_entry = None;
            self.prev_ambig_words.clear();
            self.prev_words.clear();
        }

        // Keyboard shortcut auto-switch in Hebrew: chord/Alt shortcuts (e.g. Ctrl+x l, Alt+<letter>) -> switch to US
        if val == 1
            && self.enabled
            && self.config.switch_on_shortcut
            && self.held_non_shift_mod
            && !is_pure_ctrl_edit_shortcut
            && self.held_mods.iter().any(|&m| is_shortcut_switch_modifier(m))
            && !self.held_mods.iter().any(|&m| is_shortcut_exclude_modifier(m))
        {
            let cur_layout = backend.current_layout();
            if cur_layout != Layout::Us && is_layout_sensitive_key(code, cur_layout, Layout::Us) {
                let released = backend.release_all_held();
                let mods_to_restore: Vec<u16> = released
                    .into_iter()
                    .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                    .collect();
                if backend.switch_layout(Layout::Us, self.config.switch_timeout_ms) {
                    eprintln!(
                        "[INFO] Shortcut switch [{} -> us]: key={code}",
                        cur_layout.as_str()
                    );
                }
                for &m in &mods_to_restore {
                    backend.forward_raw(m, 1);
                }
                if !mods_to_restore.is_empty() {
                    thread::sleep(Duration::from_secs_f64(
                        (self.config.key_delay_ms / 1000.0).max(0.002),
                    ));
                }
            }
            backend.forward_raw(code, val);
            return;
        }

        if val != 1 || !self.enabled || self.held_non_shift_mod {
            backend.forward_raw(code, val);
            return;
        }

        if code == KEY_BACKSPACE {
            // Auto-report on arrow-key + Backspace edit (when enabled in config)
            if self.config.auto_report_on_edit {
                if let Some(armed_t) = self.edit_report_armed_at {
                    if armed_t.elapsed() <= Duration::from_secs(6) {
                        let cooldown_ok = self
                            .last_auto_report_at
                            .map_or(true, |t| t.elapsed() >= Duration::from_secs(15));
                        if cooldown_ok {
                            self.edit_report_armed_at = None;
                            self.last_auto_report_at = Some(Instant::now());
                            self.capture_issue_report("Auto (arrow-key edit)", "", None, backend);
                        }
                    } else {
                        self.edit_report_armed_at = None;
                    }
                }
            }
            if let Some((ref from_w, ref to_w, t)) = self.last_typo_fix {
                if t.elapsed() <= Duration::from_secs(4) {
                    self.typo_bs_count = self.typo_bs_count.saturating_add(1);
                    if self.typo_bs_count >= 2 {
                        self.suppressed_typos.insert((from_w.clone(), to_w.clone()));
                        self.last_typo_fix = None;
                        self.typo_bs_count = 0;
                    }
                } else {
                    self.last_typo_fix = None;
                    self.typo_bs_count = 0;
                }
            }
            if self.word_buf.pop().is_none() {
                if self.just_selected_all {
                    self.just_selected_all = false;
                    self.buf_poisoned = false;
                    self.prev_words.clear();
                    self.prev_word_entry = None;
                    self.prev_ambig_words.clear();
                } else {
                    self.buf_poisoned = true;
                }
            }
            backend.forward_raw(code, val);
            return;
        }

        // Double-space fix: suppress accidental double space within 350ms after a word
        if code == KEY_SPACE && !self.held_shift && self.word_buf.is_empty() && !self.buf_poisoned {
            if let Some(prev_sp) = self.last_space_at {
                if prev_sp.elapsed() <= Duration::from_millis(350) {
                    self.last_space_at = None;
                    eprintln!("[INFO] Double-space fix: '  ' -> ' '");
                    return;
                }
            }
        }

        if is_universal_trigger(code, self.held_shift) || is_enter_key(code) {
            let trigger_ks = KeyStroke::new(code, self.held_shift);
            if code == KEY_SPACE && !self.held_shift {
                self.last_space_at = Some(Instant::now());
            } else {
                self.last_space_at = None;
            }
            if !self.word_buf.is_empty()
                && (!self.buf_poisoned || self.word_buf.len() >= 4)
            {
                let cur_layout = backend.current_layout();
                let switch_dec = self
                    .detector
                    .detect(&self.word_buf, cur_layout, &self.enabled_layouts)
                    .filter(|dec| {
                        if !self.buf_poisoned {
                            return true;
                        }
                        // After an empty-buffer Backspace (e.g. mashing BS at start of line),
                        // still rescue high-confidence 4+ char wrong-layout words (`שכאקר` -> `after`)
                        // without touching real words or typo-correction paths.
                        if dec.from_layout == dec.to_layout {
                            return false;
                        }
                        let from_low = dec.from_text.to_lowercase();
                        let to_low = dec.to_text.to_lowercase();
                        self.detector.wf(dec.from_layout).zipf(&from_low) == 0.0
                            && self.detector.wf(dec.to_layout).zipf(&to_low) >= 4.0
                    });
                if let Some(dec) = switch_dec {
                    let keys = self.word_buf.clone();
                    // Check if 1-2 preceding short/ambiguous words in `cur_layout` should be back-corrected too
                    let back_prefix = if self.buf_poisoned {
                        Vec::new()
                    } else {
                        self.collect_back_correctable_prefix(cur_layout, dec.to_layout)
                    };
                    let total_bs: usize = back_prefix
                        .iter()
                        .map(|(pk, _)| pk.len() + 1)
                        .sum::<usize>()
                        + keys.len();
                    // Release all held keys (fast-typing rollover!) so uinput doesn't ignore
                    // re-pressing a key that is still physically held down (e.g. 'yes' -> 'ye').
                    if backend.supports_batch_replace() {
                        // On Windows, confirm layout switch BEFORE deleting so a failed switch
                        // leaves the original text intact, then send the entire edit atomically.
                        if !backend.switch_layout(dec.to_layout, self.config.switch_timeout_ms) {
                            self.prev_ambig_words.clear();
                            self.clear_word();
                            return;
                        }
                        let mut batch_keys = Vec::with_capacity(total_bs);
                        for (pk, pt) in &back_prefix {
                            batch_keys.extend_from_slice(pk);
                            batch_keys.push(*pt);
                        }
                        batch_keys.extend_from_slice(&keys);
                        backend.replace_batch(total_bs, &batch_keys, Some(trigger_ks));
                    } else {
                        let released = backend.release_all_held();
                        let held_mods: Vec<u16> = released
                            .into_iter()
                            .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                            .collect();
                        thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                        backend.send_backspaces(total_bs);
                        backend.switch_layout(dec.to_layout, self.config.switch_timeout_ms);
                        for (pk, pt) in &back_prefix {
                            backend.send_keystrokes(pk);
                            backend.send_keystrokes(&[*pt]);
                        }
                        backend.send_keystrokes(&keys);
                        for &mc in &held_mods {
                            backend.forward_raw(mc, 1);
                        }
                        if !held_mods.is_empty() {
                            thread::sleep(Duration::from_secs_f64((self.config.key_delay_ms / 1000.0).max(0.002)));
                        }
                        backend.forward_raw(trigger_ks.code, 1);
                    }
                    self.record_switch(
                        dec.from_layout,
                        dec.to_layout,
                        &dec.from_text,
                        &dec.to_text,
                        &dec.reason,
                    );
                    eprintln!(
                        "[INFO] Auto-switch [{} -> {}] ({}): {:?} -> {:?} (back_prefix={})",
                        dec.from_layout.as_str(),
                        dec.to_layout.as_str(),
                        dec.reason,
                        dec.from_text,
                        dec.to_text,
                        back_prefix.len()
                    );
                    self.prev_ambig_words.clear();
                    self.update_prev_word_entry(&dec.to_text, trigger_ks, dec.to_layout);
                    self.push_prev_word(dec.to_text);
                    self.clear_word();
                    return;
                }

                if !self.buf_poisoned && self.config.minor_typo_correction {
                    let prev_vec: Vec<String> = self.prev_words.iter().cloned().collect();

                    // 1) Space-shift & accidental-space merge across (prev_word, cur_word)
                    //    (e.g. `i f -> if`, `t hing -> thing`, `th ecat -> the cat`, `that 's -> that's`, `can t -> can't`)
                    if let Some((prev_keys, prev_trig, prev_lay)) = self.prev_word_entry.clone() {
                        if prev_lay == cur_layout && prev_trig.code == KEY_SPACE {
                            let prev_ctx = if prev_vec.len() > 1 {
                                &prev_vec[..prev_vec.len() - 1]
                            } else {
                                &[]
                            };
                            let space_fix = self
                                .detector
                                .suggest_space_shift_typo(&prev_keys, &self.word_buf, cur_layout, prev_ctx)
                                .or_else(|| {
                                    let prev_txt = render_keystrokes(&prev_keys, cur_layout);
                                    let cur_txt = render_keystrokes(&self.word_buf, cur_layout);
                                    self.detector
                                        .suggest_space_merge(&prev_txt, &cur_txt, cur_layout)
                                        .map(|m| crate::detector::TypoDecision {
                                            layout: cur_layout,
                                            from_text: format!("{prev_txt} {cur_txt}"),
                                            to_text: m,
                                            kind: "space".to_string(),
                                            reason: "typo:space(merge)".to_string(),
                                        })
                                });
                            if let Some(td) = space_fix {
                                if !self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
                                    if let Some(new_keys) = string_to_keystrokes(&td.to_text, cur_layout) {
                                        let del_len = prev_keys.len() + 1 + self.word_buf.len();
                                        if backend.replace_batch(del_len, &new_keys, Some(trigger_ks)).is_none() {
                                            let released = backend.release_all_held();
                                            let held_mods: Vec<u16> = released
                                                .into_iter()
                                                .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                                                .collect();
                                            thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                                            backend.send_backspaces(del_len);
                                            backend.send_keystrokes(&new_keys);
                                            for &mc in &held_mods {
                                                backend.forward_raw(mc, 1);
                                            }
                                            if !held_mods.is_empty() {
                                                thread::sleep(Duration::from_secs_f64((self.config.key_delay_ms / 1000.0).max(0.002)));
                                            }
                                            backend.forward_raw(trigger_ks.code, 1);
                                        }
                                        self.record_switch(cur_layout, cur_layout, &td.from_text, &td.to_text, &td.reason);
                                        self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
                                        self.typo_bs_count = 0;
                                        eprintln!("[INFO] Space-shift fix [{}] ({}): {:?} -> {:?}", cur_layout.as_str(), td.reason, td.from_text, td.to_text);
                                        self.prev_ambig_words.clear();
                                        self.prev_word_entry = None;
                                        let _ = self.prev_words.pop_back();
                                        for tok in td.to_text.split_whitespace() {
                                            self.push_prev_word(tok.to_string());
                                        }
                                        self.clear_word();
                                        return;
                                    }
                                }
                            }

                            // 2) Contextual real-word / lookahead / trigram typo fix (e.g. `where ware you -> where are you`)
                            if let Some((td, replaces_prev)) =
                                self.detector.suggest_context_typo(&prev_keys, &self.word_buf, cur_layout, prev_ctx)
                            {
                                if !self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
                                    let replace_str = td.to_text.clone();
                                    let del_len = if replaces_prev {
                                        prev_keys.len() + 1 + self.word_buf.len()
                                    } else {
                                        self.word_buf.len()
                                    };
                                    if let Some(new_keys) = string_to_keystrokes(&replace_str, cur_layout) {
                                        if backend.replace_batch(del_len, &new_keys, Some(trigger_ks)).is_none() {
                                            let released = backend.release_all_held();
                                            let held_mods: Vec<u16> = released
                                                .into_iter()
                                                .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                                                .collect();
                                            thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                                            backend.send_backspaces(del_len);
                                            backend.send_keystrokes(&new_keys);
                                            for &mc in &held_mods {
                                                backend.forward_raw(mc, 1);
                                            }
                                            if !held_mods.is_empty() {
                                                thread::sleep(Duration::from_secs_f64((self.config.key_delay_ms / 1000.0).max(0.002)));
                                            }
                                            backend.forward_raw(trigger_ks.code, 1);
                                        }
                                        self.record_switch(cur_layout, cur_layout, &td.from_text, &td.to_text, &td.reason);
                                        self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
                                        self.typo_bs_count = 0;
                                        eprintln!("[INFO] Context typo fix [{}] ({}): {:?} -> {:?}", cur_layout.as_str(), td.reason, td.from_text, td.to_text);
                                        self.prev_ambig_words.clear();
                                        self.update_prev_word_entry(&td.to_text, trigger_ks, cur_layout);
                                        if replaces_prev {
                                            let _ = self.prev_words.pop_back();
                                            for tok in td.to_text.split_whitespace() {
                                                self.push_prev_word(tok.to_string());
                                            }
                                        } else {
                                            self.push_prev_word(td.to_text);
                                        }
                                        self.clear_word();
                                        return;
                                    }
                                }
                            }
                        }
                    }
                    let typo = self
                        .detector
                        .suggest_minor_typo(&self.word_buf, cur_layout, &prev_vec)
                        .or_else(|| self.detector.suggest_missing_space_typo(&self.word_buf, cur_layout));
                    if let Some(td) = typo {
                        if !self.suppressed_typos.contains(&(td.from_text.clone(), td.to_text.clone())) {
                            if let Some(new_keys) = string_to_keystrokes(&td.to_text, cur_layout) {
                                let old_len = self.word_buf.len();
                                if backend.replace_batch(old_len, &new_keys, Some(trigger_ks)).is_none() {
                                    let released = backend.release_all_held();
                                    let held_mods: Vec<u16> = released
                                        .into_iter()
                                        .filter(|&c| is_shift_key(c) || is_non_shift_modifier(c))
                                        .collect();
                                    thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                                    backend.send_backspaces(old_len);
                                    backend.send_keystrokes(&new_keys);
                                    for &mc in &held_mods {
                                        backend.forward_raw(mc, 1);
                                    }
                                    if !held_mods.is_empty() {
                                        thread::sleep(Duration::from_secs_f64((self.config.key_delay_ms / 1000.0).max(0.002)));
                                    }
                                    backend.forward_raw(trigger_ks.code, 1);
                                }
                                self.record_switch(
                                    cur_layout,
                                    cur_layout,
                                    &td.from_text,
                                    &td.to_text,
                                    &td.reason,
                                );
                                self.last_typo_fix = Some((td.from_text.clone(), td.to_text.clone(), Instant::now()));
                                self.typo_bs_count = 0;
                                eprintln!(
                                    "[INFO] Minor typo fix [{}] ({}): {:?} -> {:?}",
                                    cur_layout.as_str(),
                                    td.reason,
                                    td.from_text,
                                    td.to_text
                                );
                                self.prev_ambig_words.clear();
                                self.update_prev_word_entry(&td.to_text, trigger_ks, cur_layout);
                                for tok in td.to_text.split_whitespace() {
                                    self.push_prev_word(tok.to_string());
                                }
                                self.clear_word();
                                return;
                            }
                        }
                    }
                }

                if !self.buf_poisoned {
                    // Track previous word for space-shift & contextual lookahead/trigram fixes
                    if code == KEY_SPACE {
                        self.prev_word_entry = Some((self.word_buf.clone(), trigger_ks, cur_layout));
                    } else {
                        self.prev_word_entry = None;
                    }

                    // Track short/ambiguous words (len <= 3) for potential prefix back-correction
                    if code == KEY_SPACE && self.word_buf.len() <= 3 {
                        if self.prev_ambig_words.len() >= 2 {
                            self.prev_ambig_words.pop_front();
                        }
                        self.prev_ambig_words.push_back((self.word_buf.clone(), trigger_ks, cur_layout));
                    } else {
                        self.prev_ambig_words.clear();
                    }

                    let rendered = render_keystrokes(&self.word_buf, cur_layout);
                    self.push_prev_word(rendered);
                }
            }
            self.clear_word();
            backend.forward_raw(code, val);
            return;
        }

        if is_reset_key(code) {
            if self.config.auto_report_on_edit
                && matches!(
                    code,
                    crate::keycodes::KEY_LEFT | crate::keycodes::KEY_RIGHT | crate::keycodes::KEY_UP | crate::keycodes::KEY_DOWN
                )
            {
                self.edit_report_armed_at = Some(Instant::now());
            } else if code == crate::keycodes::KEY_DELETE && self.config.auto_report_on_edit {
                if let Some(armed_t) = self.edit_report_armed_at {
                    if armed_t.elapsed() <= Duration::from_secs(6)
                        && self.last_auto_report_at.map_or(true, |t| t.elapsed() >= Duration::from_secs(15))
                    {
                        self.edit_report_armed_at = None;
                        self.last_auto_report_at = Some(Instant::now());
                        self.capture_issue_report("Auto (arrow-key edit)", "", None, backend);
                    }
                }
            }
            self.clear_word();
            self.prev_words.clear();
            self.prev_word_entry = None;
            self.prev_ambig_words.clear();
            self.last_space_at = None;
            backend.forward_raw(code, val);
            return;
        }

        if is_printable_key(code) {
            self.just_selected_all = false;
            self.last_space_at = None;
            if !self.held_shift {
                self.last_unshifted_sym = Some((code, Instant::now()));
            } else {
                self.last_unshifted_sym = None;
            }
            backend.forward_raw(code, val);
            self.word_buf.push(KeyStroke::new(code, self.held_shift));
            if !self.buf_poisoned {
                self.last_key_at = Some(Instant::now());
                self.idle_corrected = false;

                if self.config.mid_word_switch && !self.mid_switched && self.word_buf.len() >= 4 {
                    let cur_layout = backend.current_layout();
                    if let Some(dec) = self.detector.detect_mid_word(
                        &self.word_buf,
                        cur_layout,
                        &self.enabled_layouts,
                    ) {
                        let keys = self.word_buf.clone();
                        let back_prefix = self.collect_back_correctable_prefix(cur_layout, dec.to_layout);
                        let total_bs: usize = back_prefix
                            .iter()
                            .map(|(pk, _)| pk.len() + 1)
                            .sum::<usize>()
                            + keys.len();
                        let _ = backend.release_all_held();
                        thread::sleep(Duration::from_secs_f64(self.config.pre_delete_settle_ms / 1000.0));
                        backend.send_backspaces(total_bs);
                        backend.switch_layout(dec.to_layout, self.config.switch_timeout_ms);
                        for (pk, pt) in &back_prefix {
                            backend.send_keystrokes(pk);
                            backend.send_keystrokes(&[*pt]);
                        }
                        backend.send_keystrokes(&keys);
                        self.mid_switched = true;
                        self.prev_ambig_words.clear();
                        self.record_switch(
                            dec.from_layout,
                            dec.to_layout,
                            &dec.from_text,
                            &dec.to_text,
                            &dec.reason,
                        );
                        eprintln!(
                            "[INFO] Mid-word switch [{} -> {}] ({}): {:?} -> {:?} (back_prefix={})",
                            dec.from_layout.as_str(),
                            dec.to_layout.as_str(),
                            dec.reason,
                            dec.from_text,
                            dec.to_text,
                            back_prefix.len()
                        );
                    }
                }
            }
            return;
        }

        backend.forward_raw(code, val);
    }

    fn build_status_json(&self, current_layout: Layout, keyboards: &[String]) -> serde_json::Value {
        let st = self.usage_state.lock().unwrap();
        let latest = st.latest_known_version.clone();
        let url = if st.latest_download_url.is_empty() {
            DEFAULT_DOWNLOAD_URL.to_string()
        } else {
            st.latest_download_url.clone()
        };
        let upd_avail = !latest.is_empty() && is_newer_version(&latest, Some(VERSION));
        serde_json::json!({
            "version": VERSION,
            "running": self.running.load(Ordering::SeqCst),
            "enabled": self.enabled,
            "minor_typo_correction": self.config.minor_typo_correction,
            "toggle_hotkey": self.config.toggle_hotkey,
            "check_updates": self.config.check_updates,
            "update_available": upd_avail,
            "latest_version": latest,
            "latest_download_url": url,
            "pid": std::process::id(),
            "uptime_s": self.started_at.elapsed().as_secs(),
            "current_layout": current_layout.as_str(),
            "gnome_sources": self.config.layouts,
            "switch_method": "native",
            "mode": "passthrough-rust",
            "model": self.detector.model_info(),
            "keyboards": keyboards,
            "switch_count": self.switch_count,
            "recent_switches": self.recent_switches,
        })
    }

    #[cfg(unix)]
    fn handle_ipc(&mut self, listener: &std::os::unix::net::UnixListener, current_layout: Layout, keyboards: &[String]) {
        use std::io::{Read, Write};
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

        let resp = self.build_status_json(current_layout, keyboards);
        let _ = conn.write_all(format!("{resp}\n").as_bytes());
    }

    #[cfg(target_os = "linux")]
    pub fn run(&mut self) -> io::Result<()> {
        use std::os::fd::AsRawFd;
        use crate::config::control_socket_path;
        use crate::ipc::bind_ipc_listener;
        use crate::linux_io::{send_desktop_notification, GnomeLayoutTracker, InputMonitor, VirtualKeyboard};

        struct LinuxBackend {
            vkbd: VirtualKeyboard,
            layout_mgr: GnomeLayoutTracker,
            kb_names: Vec<String>,
            switch_settle_ms: f64,
        }
        impl PlatformBackend for LinuxBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.current()
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                self.layout_mgr
                    .switch_to(target, &mut self.vkbd, timeout_ms, self.switch_settle_ms)
            }
            fn forward_raw(&mut self, code: u16, value: i32) {
                self.vkbd.forward_raw(code, value);
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                self.vkbd.release_all_held()
            }
            fn send_backspaces(&mut self, count: usize) {
                self.vkbd.send_backspaces(count);
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                self.vkbd.send_keystrokes(keys);
            }
            fn notify(&self, title: &str, message: &str) {
                send_desktop_notification(title, message);
            }
            fn keyboard_names(&self) -> Vec<String> {
                self.kb_names.clone()
            }
        }

        let vkbd = VirtualKeyboard::new(self.config.key_delay_ms)?;
        let mut monitor = InputMonitor::new();
        monitor.scan(true);
        if monitor.devices.is_empty() && !monitor.permission_errors.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!("Input permission denied: {}", monitor.permission_errors.join("; ")),
            ));
        }

        let listener = bind_ipc_listener()?;
        let layout_mgr = GnomeLayoutTracker::new();
        let kb_names: Vec<String> = monitor.devices.iter().map(|d| d.name.clone()).collect();
        let mut backend = LinuxBackend {
            vkbd,
            layout_mgr,
            kb_names,
            switch_settle_ms: self.config.switch_settle_ms,
        };
        self.start_update_checker();

        // Start native Linux StatusNotifierItem tray icon
        let tray_enabled_flag = Arc::new(AtomicBool::new(self.enabled));
        let tray_typos_flag = Arc::new(AtomicBool::new(self.config.minor_typo_correction));
        let tray_running = Arc::clone(&self.running);
        let tray_state_arc = Arc::clone(&self.usage_state);
        let tray_hotkey = Arc::new(Mutex::new(self.config.toggle_hotkey.clone()));
        let mut tray = if self.config.tray_enabled {
            let ef_get = Arc::clone(&tray_enabled_flag);
            let tf_get = Arc::clone(&tray_typos_flag);
            let st_get = Arc::clone(&tray_state_arc);
            let hk_get = Arc::clone(&tray_hotkey);
            let ef_set = Arc::clone(&tray_enabled_flag);
            let tf_set = Arc::clone(&tray_typos_flag);
            let hk_set = Arc::clone(&tray_hotkey);
            let run_quit = Arc::clone(&tray_running);
            let st_open = Arc::clone(&tray_state_arc);
            let st_chk = Arc::clone(&tray_state_arc);
            let ctrl = TrayController {
                get_state: Arc::new(move || {
                    let st = st_get.lock().unwrap();
                    let latest = st.latest_known_version.clone();
                    let upd = !latest.is_empty() && is_newer_version(&latest, Some(VERSION));
                    TrayState {
                        enabled: ef_get.load(Ordering::SeqCst),
                        minor_typo_correction: tf_get.load(Ordering::SeqCst),
                        toggle_hotkey: hk_get.lock().unwrap().clone(),
                        layout: "us".to_string(),
                        update_available: upd,
                        latest_version: latest,
                        ..Default::default()
                    }
                }),
                set_enabled: Arc::new(move |v| ef_set.store(v, Ordering::SeqCst)),
                set_minor_typo_correction: Arc::new(move |v| tf_set.store(v, Ordering::SeqCst)),
                set_toggle_hotkey: Arc::new(move |hk: &str| *hk_set.lock().unwrap() = hk.to_string()),
                request_quit: Arc::new(move || {
                    run_quit.store(false, Ordering::SeqCst);
                    GLOBAL_STOP.store(true, Ordering::SeqCst);
                }),
                set_autostart: None,
                open_accessibility_settings: None,
                set_report_hotkey: None,
                set_auto_report_on_edit: None,
                open_update_url: Some(Arc::new(move || {
                    let url = st_open.lock().unwrap().latest_download_url.clone();
                    open_download_url(if url.is_empty() { None } else { Some(&url) });
                })),
                check_for_updates: Some(Arc::new(move || {
                    let st_c = Arc::clone(&st_chk);
                    thread::spawn(move || {
                        let res = fetch_latest_version(None, 5.0, None);
                        if res.ok {
                            let mut st = st_c.lock().unwrap();
                            st.latest_known_version = res.latest_version.clone();
                            st.latest_download_url = res.download_url.clone();
                            let _ = st.save(None);
                            let msg = if res.update_available {
                                format_update_toast(&res.latest_version, Some(VERSION), None, None)
                            } else {
                                format!("Retype v{VERSION} is up to date.")
                            };
                            send_desktop_notification("retype", &msg);
                        }
                    });
                })),
            };
            let mut handle = TrayHandle::new(Arc::new(ctrl));
            if handle.start() {
                eprintln!("[INFO] Taskbar tray icon active");
                Some(handle)
            } else {
                None
            }
        } else {
            None
        };

        eprintln!(
            "[INFO] retype (Rust v{VERSION}) started | layout={} | model={} | keyboards={:?}",
            backend.current_layout().as_str(),
            self.detector.model_info(),
            backend.keyboard_names()
        );

        install_signal_handlers();
        let mut last_rescan = Instant::now();
        while self.running.load(Ordering::SeqCst) && !GLOBAL_STOP.load(Ordering::SeqCst) {
            if last_rescan.elapsed() >= Duration::from_secs(2) {
                last_rescan = Instant::now();
                if monitor.rescan_if_changed(true) > 0
                    || monitor.devices.len() != backend.kb_names.len()
                {
                    backend.kb_names = monitor.devices.iter().map(|d| d.name.clone()).collect();
                }
            }
            // Sync any tray toggle changes back into daemon state
            let te = tray_enabled_flag.load(Ordering::SeqCst);
            if te != self.enabled {
                self.enabled = te;
                self.clear_word();
                if let Some(ref mut t) = tray {
                    t.refresh();
                }
            }
            let tt = tray_typos_flag.load(Ordering::SeqCst);
            if tt != self.config.minor_typo_correction {
                self.config.minor_typo_correction = tt;
                let _ = self.config.save();
            }
            let (events, ipc_ready) = monitor.poll_events(Some(listener.as_raw_fd()), 60);
            if events.is_empty() {
                self.try_idle_correction(&mut backend);
            } else {
                for ev in events {
                    self.handle_event(KeyEvent { code: ev.code, value: ev.value }, &mut backend);
                    tray_enabled_flag.store(self.enabled, Ordering::SeqCst);
                    if self.pending_tray_shake {
                        self.pending_tray_shake = false;
                        if let Some(ref mut t) = tray {
                            t.shake();
                        }
                    }
                }
            }
            if ipc_ready {
                let lay = backend.current_layout();
                let kbs = backend.keyboard_names();
                self.handle_ipc(&listener, lay, &kbs);
                tray_enabled_flag.store(self.enabled, Ordering::SeqCst);
                tray_typos_flag.store(self.config.minor_typo_correction, Ordering::SeqCst);
                if let Some(ref mut t) = tray {
                    t.refresh();
                }
            }
        }

        if let Some(ref mut t) = tray {
            t.stop();
        }

        let _ = std::fs::remove_file(control_socket_path());
        eprintln!("[INFO] retype stopped.");
        Ok(())
    }

    #[cfg(target_os = "macos")]
    pub fn run(&mut self) -> io::Result<()> {
        use crate::ipc::bind_ipc_listener;
        use crate::platform_mac::{MacInputMonitor, MacLayoutManager, MacVirtualKeyboard};

        struct MacBackend {
            vkbd: MacVirtualKeyboard,
            layout_mgr: MacLayoutManager,
        }
        impl PlatformBackend for MacBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.get_current_layout().unwrap_or(Layout::Us)
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                self.layout_mgr.switch_to(target, None, timeout_ms, 12.0)
            }
            fn forward_raw(&mut self, _code: u16, _value: i32) {
                // Passive CGEventTap forwards natively unless grabbed
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                Vec::new()
            }
            fn send_backspaces(&mut self, count: usize) {
                self.vkbd.send_backspaces(count);
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                self.vkbd.replay_keystrokes(keys);
            }
            fn notify(&self, _title: &str, message: &str) {
                eprintln!("[NOTIFY] {message}");
            }
            fn keyboard_names(&self) -> Vec<String> {
                vec!["macOS CGEventTap".to_string()]
            }
        }

        let mut monitor = MacInputMonitor::new();
        let listener = bind_ipc_listener()?;
        let mut backend = MacBackend {
            vkbd: MacVirtualKeyboard::new(self.config.key_delay_ms),
            layout_mgr: MacLayoutManager::new(),
        };
        self.start_update_checker();
        install_signal_handlers();

        eprintln!("[INFO] retype (Rust v{VERSION}) started on macOS");
        while self.running.load(Ordering::SeqCst) && !GLOBAL_STOP.load(Ordering::SeqCst) {
            let events = monitor.poll(Duration::from_millis(50));
            for ev in events {
                self.handle_event(KeyEvent { code: ev.code, value: ev.value }, &mut backend);
            }
            let lay = backend.current_layout();
            let kbs = backend.keyboard_names();
            self.handle_ipc(&listener, lay, &kbs);
        }
        monitor.close();
        Ok(())
    }

    #[cfg(target_os = "windows")]
    pub fn run(&mut self) -> io::Result<()> {
        use crate::platform_win::{
            WindowsInputMonitor, WindowsLayoutManager, WindowsSingleInstanceLock, WindowsVirtualKeyboard,
        };

        struct WinBackend {
            vkbd: WindowsVirtualKeyboard,
            layout_mgr: WindowsLayoutManager,
        }
        impl PlatformBackend for WinBackend {
            fn current_layout(&mut self) -> Layout {
                self.layout_mgr.get_current_layout().unwrap_or(Layout::Us)
            }
            fn switch_layout(&mut self, target: Layout, timeout_ms: f64) -> bool {
                self.layout_mgr.switch_to(target, None, timeout_ms, 12.0)
            }
            fn forward_raw(&mut self, _code: u16, _value: i32) {
                // WH_KEYBOARD_LL forwards natively
            }
            fn release_all_held(&mut self) -> Vec<u16> {
                Vec::new()
            }
            fn send_backspaces(&mut self, count: usize) {
                self.vkbd.send_backspaces(count);
            }
            fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
                self.vkbd.replay_keystrokes(keys);
            }
            fn replace_batch(
                &mut self,
                backspaces: usize,
                keys: &[KeyStroke],
                trigger: Option<KeyStroke>,
            ) -> Option<bool> {
                if let Some(trig) = trigger {
                    let mut all = Vec::with_capacity(keys.len() + 1);
                    all.extend_from_slice(keys);
                    all.push(trig);
                    Some(self.vkbd.replace_batch(backspaces + 1, &all))
                } else {
                    Some(self.vkbd.replace_batch(backspaces, keys))
                }
            }
            fn supports_batch_replace(&self) -> bool {
                true
            }
            fn notify(&self, _title: &str, message: &str) {
                eprintln!("[NOTIFY] {message}");
            }
            fn keyboard_names(&self) -> Vec<String> {
                vec!["Windows WH_KEYBOARD_LL".to_string()]
            }
        }

        let _lock = WindowsSingleInstanceLock::acquire(None);
        let mut monitor = WindowsInputMonitor::new();
        let mut backend = WinBackend {
            vkbd: WindowsVirtualKeyboard::new(self.config.key_delay_ms),
            layout_mgr: WindowsLayoutManager::new(),
        };
        self.start_update_checker();

        eprintln!("[INFO] retype (Rust v{VERSION}) started on Windows");
        while self.running.load(Ordering::SeqCst) {
            let events = monitor.poll(Duration::from_millis(50));
            for ev in events {
                self.handle_event(KeyEvent { code: ev.code, value: ev.value }, &mut backend);
            }
        }
        monitor.close();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        layout: Layout,
        screen: String,
        layout_switches: usize,
    }

    impl MockBackend {
        fn new(layout: Layout) -> Self {
            Self {
                layout,
                screen: String::new(),
                layout_switches: 0,
            }
        }
    }

    impl PlatformBackend for MockBackend {
        fn current_layout(&mut self) -> Layout {
            self.layout
        }
        fn switch_layout(&mut self, target: Layout, _timeout_ms: f64) -> bool {
            self.layout_switches += 1;
            self.layout = target;
            true
        }
        fn forward_raw(&mut self, code: u16, value: i32) {
            if value != 1 {
                return;
            }
            if code == KEY_BACKSPACE {
                self.screen.pop();
            } else if code == KEY_SPACE {
                self.screen.push(' ');
            } else if let Some((ch, _)) = map_key(code, self.layout) {
                self.screen.push(ch);
            }
        }
        fn release_all_held(&mut self) -> Vec<u16> {
            Vec::new()
        }
        fn send_backspaces(&mut self, count: usize) {
            for _ in 0..count {
                self.screen.pop();
            }
        }
        fn send_keystrokes(&mut self, keys: &[KeyStroke]) {
            self.screen.push_str(&render_keystrokes(keys, self.layout));
        }
        fn notify(&self, _title: &str, _message: &str) {}
        fn keyboard_names(&self) -> Vec<String> {
            vec!["Mock".to_string()]
        }
    }

    fn make_test_daemon() -> RetypeDaemon {
        let mut cfg = Config::default();
        cfg.pre_delete_settle_ms = 0.0;
        cfg.key_delay_ms = 0.0;
        cfg.idle_correction_ms = 500;
        RetypeDaemon::new(cfg).unwrap()
    }

    fn type_text(daemon: &mut RetypeDaemon, backend: &mut MockBackend, text: &str) {
        let keys = string_to_keystrokes(text, Layout::Us).unwrap();
        for ks in keys {
            if ks.shift {
                daemon.handle_event(KeyEvent { code: KEY_LEFTSHIFT, value: 1 }, backend);
            }
            daemon.handle_event(KeyEvent { code: ks.code, value: 1 }, backend);
            daemon.handle_event(KeyEvent { code: ks.code, value: 0 }, backend);
            if ks.shift {
                daemon.handle_event(KeyEvent { code: KEY_LEFTSHIFT, value: 0 }, backend);
            }
        }
    }

    #[test]
    fn context_typo_fix_updates_prev_word_entry_without_over_backspacing() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "go over reported issuesa nd ");
        // #158: `issuesa` is fixed to `issues`; `prev_word_entry` must reflect `issues`
        // (6 chars) so the subsequent `nd ` never over-backspaces into `reported `.
        assert!(
            backend.screen.starts_with("go over reported issues "),
            "Unexpected screen output (over-backspaced?): {:?}",
            backend.screen
        );
    }

    #[test]
    fn idle_switch_ignores_two_letter_prefix_after_open_paren() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        // Type `(ak` (only 2 alphabetic chars after `(`)
        daemon.handle_event(KeyEvent { code: KEY_RIGHTSHIFT, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: 10 /* KEY_9 -> '(' */, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: 10, value: 0 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_RIGHTSHIFT, value: 0 }, &mut backend);
        type_text(&mut daemon, &mut backend, "ak");

        // Simulate idle timeout expiring
        daemon.last_key_at = Some(Instant::now() - Duration::from_secs(2));
        daemon.try_idle_correction(&mut backend);

        // #131: must stay in US layout and NOT switch `(ak` -> `(של`
        assert_eq!(backend.layout, Layout::Us);
    }

    #[test]
    fn ctrl_a_in_hebrew_does_not_switch_layout() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);

        // Pure in-field editing shortcuts (Ctrl+A, Ctrl+C, Ctrl+V, Ctrl+Z) in Hebrew must
        // pass straight through without switching layouts or triggering Super+Space.
        for key in [
            crate::keycodes::KEY_A,
            crate::keycodes::KEY_C,
            crate::keycodes::KEY_V,
            crate::keycodes::KEY_Z,
        ] {
            daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 1 }, &mut backend);
            daemon.handle_event(KeyEvent { code: key, value: 1 }, &mut backend);
            daemon.handle_event(KeyEvent { code: key, value: 0 }, &mut backend);
            daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 0 }, &mut backend);
        }
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.layout_switches, 0);

        // #187/#188: Ctrl+A followed by Backspace clears selection without poisoning word_buf
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: crate::keycodes::KEY_A, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: crate::keycodes::KEY_A, value: 0 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 0 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 0 }, &mut backend);
        assert_eq!(backend.layout, Layout::Il);
        assert_eq!(backend.layout_switches, 0);
        assert!(!daemon.buf_poisoned);

        // Chord shortcut Ctrl+X in Hebrew still switches to US and stays in US for follow-up chord key
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: crate::keycodes::KEY_X, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: crate::keycodes::KEY_X, value: 0 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 0 }, &mut backend);
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.layout_switches, 1);
    }

    #[test]
    fn theroughput_fixes_to_throughput_not_throughout() {
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "if theroughput ");
        assert_eq!(backend.screen, "if throughput ");
    }

    #[test]
    fn ctrl_backspace_clears_prev_word_entry_no_over_backspace() {
        // #210: `solution fro <Ctrl+BS>that ` must NOT trigger trigram `fro that` -> `for that`
        // and over-backspace into `solution `.
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "a solution fro ");
        // Simulate Ctrl+Backspace deleting `fro ` in the editor
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 1 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 0 }, &mut backend);
        daemon.handle_event(KeyEvent { code: KEY_LEFTCTRL, value: 0 }, &mut backend);
        // Simulate what the editor actually did on Ctrl+Backspace (deleted `fro `)
        backend.screen = "a solution ".to_string();
        assert!(daemon.prev_word_entry.is_none());

        type_text(&mut daemon, &mut backend, "that ");
        assert_eq!(backend.screen, "a solution that ");
    }

    #[test]
    fn ambiguous_3char_swap_uses_context_and_never_guesses_blindly() {
        // #221: `do not explain hwo ` must fix to `how`, not `who`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "do not explain hwo ");
        assert_eq!(backend.screen, "do not explain how ");

        // Without context, ambiguous `hwo` stays untouched (zero FP)
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "hwo ");
        assert_eq!(backend2.screen, "hwo ");

        // Ambiguous `onw` (`now` vs `own`) disambiguates cleanly by context
        let mut daemon3 = make_test_daemon();
        let mut backend3 = MockBackend::new(Layout::Us);
        type_text(&mut daemon3, &mut backend3, "on my onw ");
        assert_eq!(backend3.screen, "on my own ");

        let mut daemon4 = make_test_daemon();
        let mut backend4 = MockBackend::new(Layout::Us);
        type_text(&mut daemon4, &mut backend4, "right onw ");
        assert_eq!(backend4.screen, "right now ");

        // Unambiguous 3-char swap still works standalone
        let mut daemon5 = make_test_daemon();
        let mut backend5 = MockBackend::new(Layout::Us);
        type_text(&mut daemon5, &mut backend5, "teh ");
        assert_eq!(backend5.screen, "the ");
    }

    #[test]
    fn seven_char_internal_echo_insertion_fixes_reasoan_with_zero_fp() {
        // #220: `reasoan` -> `reason`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Us);
        type_text(&mut daemon, &mut backend, "a reasoan ");
        assert_eq!(backend.screen, "a reason ");

        // Negative safety: real 7-char OOV dictionary words must stay untouched
        for word in ["moistly ", "slummer "] {
            let mut d = make_test_daemon();
            let mut b = MockBackend::new(Layout::Us);
            type_text(&mut d, &mut b, word);
            assert_eq!(b.screen, word, "false positive on {word:?}");
        }
    }

    #[test]
    fn empty_backspace_poison_still_switches_strong_wrong_layout_word() {
        // #225: extra Backspace on empty buffer must not block `שכאקר` -> `after`
        let mut daemon = make_test_daemon();
        let mut backend = MockBackend::new(Layout::Il);
        type_text(&mut daemon, &mut backend, "i");
        for _ in 0..2 {
            daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 1 }, &mut backend);
            daemon.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 0 }, &mut backend);
        }
        assert!(daemon.buf_poisoned);
        type_text(&mut daemon, &mut backend, "after ");
        assert_eq!(backend.layout, Layout::Us);
        assert_eq!(backend.screen, "after ");

        // Negative safety: poisoned buffer still blocks minor typo correction on suffix edits
        let mut daemon2 = make_test_daemon();
        let mut backend2 = MockBackend::new(Layout::Us);
        type_text(&mut daemon2, &mut backend2, "hello ");
        daemon2.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 1 }, &mut backend2);
        daemon2.handle_event(KeyEvent { code: KEY_BACKSPACE, value: 0 }, &mut backend2);
        assert!(daemon2.buf_poisoned);
        type_text(&mut daemon2, &mut backend2, "teh ");
        assert_eq!(backend2.screen, "helloteh ");
    }
}
