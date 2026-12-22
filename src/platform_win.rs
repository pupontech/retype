//! Windows backend for retype using native Win32 `extern "system"` FFI
//! (`user32` / `kernel32`, zero extra crates).
//!
//! - Global input monitor: `SetWindowsHookExW(WH_KEYBOARD_LL)` on a background
//!   message-loop thread, ignoring injected events (`LLKHF_INJECTED`), plus
//!   polled mouse buttons via `GetAsyncKeyState`.
//! - Active layout & switching: `GetKeyboardLayout` + `PostMessageW(WM_INPUTLANGCHANGEREQUEST)`
//!   targeting the exact HKL directly (no Alt+Shift / Win+Space conflicts).
//! - Key injection: `SendInput` with `INPUT_KEYBOARD` / VK codes.
//! - Single-instance guard: `CreateMutexW` (`Local\RetypeSingleInstanceMutex`).

use std::time::{Duration, Instant};

use crate::keycodes::*;

/// Build the exact ordered `(vk, is_key_up)` sequence for a non-interleavable
/// Windows `SendInput` batch: `backspaces` taps of `VK_BACK`, followed by `keys`
/// with minimal `VK_LSHIFT` press/release transitions.
pub fn build_replace_batch_vks(backspaces: usize, keys: &[KeyStroke]) -> Option<Vec<(u16, bool)>> {
    let bs_vk = evdev_to_vk(KEY_BACKSPACE)?;
    let lshift_vk = evdev_to_vk(KEY_LEFTSHIFT)?;
    let mut seq = Vec::with_capacity(backspaces * 2 + keys.len() * 3 + 1);
    for _ in 0..backspaces {
        seq.push((bs_vk, false));
        seq.push((bs_vk, true));
    }
    let mut shifted = false;
    for ks in keys {
        let vk = evdev_to_vk(ks.code)?;
        if shifted != ks.shift {
            seq.push((lshift_vk, shifted));
            shifted = ks.shift;
        }
        seq.push((vk, false));
        seq.push((vk, true));
    }
    if shifted {
        seq.push((lshift_vk, true));
    }
    Some(seq)
}

/// Named Win32 mutex used to enforce a single desktop Retype instance on Windows.
pub const WINDOWS_SINGLE_INSTANCE_MUTEX: &str = r"Local\RetypeSingleInstanceMutex";

/// Platform-normalized key / pointer event produced by [`WindowsInputMonitor`].
#[derive(Debug, Clone, Copy)]
pub struct WinKeyEvent {
    pub code: u16,
    pub value: i32, // 0 = up, 1 = down
    pub is_pointer: bool,
    pub timestamp: Instant,
}

/// Map a Linux evdev keycode to a Windows Virtual-Key (VK) code.
pub fn evdev_to_vk(evdev_code: u16) -> Option<u16> {
    Some(match evdev_code {
        KEY_ESC => 0x1B,
        KEY_1 => 0x31,
        KEY_2 => 0x32,
        KEY_3 => 0x33,
        KEY_4 => 0x34,
        KEY_5 => 0x35,
        KEY_6 => 0x36,
        KEY_7 => 0x37,
        KEY_8 => 0x38,
        KEY_9 => 0x39,
        KEY_0 => 0x30,
        KEY_MINUS => 0xBD,      // VK_OEM_MINUS
        KEY_EQUAL => 0xBB,      // VK_OEM_PLUS
        KEY_BACKSPACE => 0x08,  // VK_BACK
        KEY_TAB => 0x09,        // VK_TAB
        KEY_Q => 0x51,
        KEY_W => 0x57,
        KEY_E => 0x45,
        KEY_R => 0x52,
        KEY_T => 0x54,
        KEY_Y => 0x59,
        KEY_U => 0x55,
        KEY_I => 0x49,
        KEY_O => 0x4F,
        KEY_P => 0x50,
        KEY_LEFTBRACE => 0xDB,  // VK_OEM_4
        KEY_RIGHTBRACE => 0xDD, // VK_OEM_6
        KEY_ENTER => 0x0D,      // VK_RETURN
        KEY_LEFTCTRL => 0xA2,   // VK_LCONTROL
        KEY_A => 0x41,
        KEY_S => 0x53,
        KEY_D => 0x44,
        KEY_F => 0x46,
        KEY_G => 0x47,
        KEY_H => 0x48,
        KEY_J => 0x4A,
        KEY_K => 0x4B,
        KEY_L => 0x4C,
        KEY_SEMICOLON => 0xBA,  // VK_OEM_1
        KEY_APOSTROPHE => 0xDE, // VK_OEM_7
        KEY_GRAVE => 0xC0,      // VK_OEM_3
        KEY_LEFTSHIFT => 0xA0,  // VK_LSHIFT
        KEY_BACKSLASH => 0xDC,  // VK_OEM_5
        KEY_Z => 0x5A,
        KEY_X => 0x58,
        KEY_C => 0x43,
        KEY_V => 0x56,
        KEY_B => 0x42,
        KEY_N => 0x4E,
        KEY_M => 0x4D,
        KEY_COMMA => 0xBC,      // VK_OEM_COMMA
        KEY_DOT => 0xBE,        // VK_OEM_PERIOD
        KEY_SLASH => 0xBF,      // VK_OEM_2
        KEY_RIGHTSHIFT => 0xA1, // VK_RSHIFT
        KEY_LEFTALT => 0xA4,    // VK_LMENU
        KEY_SPACE => 0x20,      // VK_SPACE
        KEY_CAPSLOCK => 0x14,   // VK_CAPITAL
        KEY_SCROLLLOCK => 0x91, // VK_SCROLL
        KEY_PAUSE => 0x13,      // VK_PAUSE
        KEY_RIGHTCTRL => 0xA3,  // VK_RCONTROL
        KEY_RIGHTALT => 0xA5,   // VK_RMENU
        KEY_HOME => 0x24,
        KEY_UP => 0x26,
        KEY_PAGEUP => 0x21,
        KEY_LEFT => 0x25,
        KEY_RIGHT => 0x27,
        KEY_END => 0x23,
        KEY_DOWN => 0x28,
        KEY_PAGEDOWN => 0x22,
        KEY_INSERT => 0x2D,
        KEY_DELETE => 0x2E,
        KEY_LEFTMETA => 0x5B,   // VK_LWIN
        KEY_RIGHTMETA => 0x5C,  // VK_RWIN
        _ => return None,
    })
}

/// Map a Windows Virtual-Key (VK) code back to a Linux evdev keycode.
pub fn vk_to_evdev(vk: u16) -> Option<u16> {
    Some(match vk {
        0x1B => KEY_ESC,
        0x31 => KEY_1,
        0x32 => KEY_2,
        0x33 => KEY_3,
        0x34 => KEY_4,
        0x35 => KEY_5,
        0x36 => KEY_6,
        0x37 => KEY_7,
        0x38 => KEY_8,
        0x39 => KEY_9,
        0x30 => KEY_0,
        0xBD => KEY_MINUS,
        0xBB => KEY_EQUAL,
        0x08 => KEY_BACKSPACE,
        0x09 => KEY_TAB,
        0x51 => KEY_Q,
        0x57 => KEY_W,
        0x45 => KEY_E,
        0x52 => KEY_R,
        0x54 => KEY_T,
        0x59 => KEY_Y,
        0x55 => KEY_U,
        0x49 => KEY_I,
        0x4F => KEY_O,
        0x50 => KEY_P,
        0xDB => KEY_LEFTBRACE,
        0xDD => KEY_RIGHTBRACE,
        0x0D => KEY_ENTER,
        0xA2 | 0x11 => KEY_LEFTCTRL, // VK_LCONTROL / generic VK_CONTROL
        0x41 => KEY_A,
        0x53 => KEY_S,
        0x44 => KEY_D,
        0x46 => KEY_F,
        0x47 => KEY_G,
        0x48 => KEY_H,
        0x4A => KEY_J,
        0x4B => KEY_K,
        0x4C => KEY_L,
        0xBA => KEY_SEMICOLON,
        0xDE => KEY_APOSTROPHE,
        0xC0 => KEY_GRAVE,
        0xA0 | 0x10 => KEY_LEFTSHIFT, // VK_LSHIFT / generic VK_SHIFT
        0xDC => KEY_BACKSLASH,
        0x5A => KEY_Z,
        0x58 => KEY_X,
        0x43 => KEY_C,
        0x56 => KEY_V,
        0x42 => KEY_B,
        0x4E => KEY_N,
        0x4D => KEY_M,
        0xBC => KEY_COMMA,
        0xBE => KEY_DOT,
        0xBF => KEY_SLASH,
        0xA1 => KEY_RIGHTSHIFT,
        0xA4 | 0x12 => KEY_LEFTALT, // VK_LMENU / generic VK_MENU
        0x20 => KEY_SPACE,
        0x14 => KEY_CAPSLOCK,
        0x91 => KEY_SCROLLLOCK,
        0x13 => KEY_PAUSE,
        0xA3 => KEY_RIGHTCTRL,
        0xA5 => KEY_RIGHTALT,
        0x24 => KEY_HOME,
        0x26 => KEY_UP,
        0x21 => KEY_PAGEUP,
        0x25 => KEY_LEFT,
        0x27 => KEY_RIGHT,
        0x23 => KEY_END,
        0x28 => KEY_DOWN,
        0x22 => KEY_PAGEDOWN,
        0x2D => KEY_INSERT,
        0x2E => KEY_DELETE,
        0x5B => KEY_LEFTMETA,
        0x5C => KEY_RIGHTMETA,
        _ => return None,
    })
}

/// Map a Windows HKL handle (primary LANGID in low 10 bits) to a [`Layout`].
pub fn hkl_to_layout(hkl: usize) -> Option<Layout> {
    match hkl & 0x3FF {
        0x09 => Some(Layout::Us), // LANG_ENGLISH
        0x0D => Some(Layout::Il), // LANG_HEBREW
        _ => None,
    }
}

// ============================================================================
// Windows native implementation (user32 + kernel32 raw FFI)
// ============================================================================

#[cfg(target_os = "windows")]
mod imp {
    use super::*;
    use std::collections::VecDeque;
    use std::ffi::c_void;
    use std::mem;
    use std::ptr;
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread;

    type HWND = *mut c_void;
    type HKL = *mut c_void;
    type HHOOK = *mut c_void;
    type HINSTANCE = *mut c_void;
    type HANDLE = *mut c_void;
    type BOOL = i32;
    type DWORD = u32;
    type UINT = u32;
    type WORD = u16;
    type LONG = i32;
    type SHORT = i16;
    type WPARAM = usize;
    type LPARAM = isize;
    type LRESULT = isize;

    const WH_KEYBOARD_LL: i32 = 13;
    const WM_KEYDOWN: WPARAM = 0x0100;
    const WM_KEYUP: WPARAM = 0x0101;
    const WM_SYSKEYDOWN: WPARAM = 0x0104;
    const WM_SYSKEYUP: WPARAM = 0x0105;
    const WM_QUIT: UINT = 0x0012;
    const WM_INPUTLANGCHANGEREQUEST: UINT = 0x0050;
    const LLKHF_INJECTED: DWORD = 0x10;
    const INPUT_KEYBOARD: DWORD = 1;
    const KEYEVENTF_KEYUP: DWORD = 0x0002;
    const ERROR_ALREADY_EXISTS: DWORD = 183;

    const MOUSE_BUTTON_VKS: [(i32, u16); 3] = [
        (0x01, BTN_LEFT),   // VK_LBUTTON
        (0x02, BTN_RIGHT),  // VK_RBUTTON
        (0x04, BTN_MIDDLE), // VK_MBUTTON
    ];

    type HookProc = unsafe extern "system" fn(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;

    #[repr(C)]
    struct KBDLLHOOKSTRUCT {
        vk_code: DWORD,
        scan_code: DWORD,
        flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MOUSEINPUT {
        dx: LONG,
        dy: LONG,
        mouse_data: DWORD,
        dw_flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct KEYBDINPUT {
        w_vk: WORD,
        w_scan: WORD,
        dw_flags: DWORD,
        time: DWORD,
        dw_extra_info: usize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    union INPUT_UNION {
        mi: MOUSEINPUT,
        ki: KEYBDINPUT,
    }

    #[repr(C)]
    struct INPUT {
        input_type: DWORD,
        u: INPUT_UNION,
    }

    #[repr(C)]
    #[derive(Default)]
    struct POINT {
        x: LONG,
        y: LONG,
    }

    #[repr(C)]
    struct MSG {
        hwnd: HWND,
        message: UINT,
        w_param: WPARAM,
        l_param: LPARAM,
        time: DWORD,
        pt: POINT,
        l_private: DWORD,
    }

    #[link(name = "user32")]
    extern "system" {
        fn GetKeyboardLayoutList(n_buff: i32, lp_list: *mut HKL) -> i32;
        fn GetForegroundWindow() -> HWND;
        fn GetWindowThreadProcessId(hwnd: HWND, lpdw_process_id: *mut DWORD) -> DWORD;
        fn GetKeyboardLayout(id_thread: DWORD) -> HKL;
        fn PostMessageW(hwnd: HWND, msg: UINT, wparam: WPARAM, lparam: LPARAM) -> BOOL;
        fn SetWindowsHookExW(
            id_hook: i32,
            lpfn: HookProc,
            hmod: HINSTANCE,
            dw_thread_id: DWORD,
        ) -> HHOOK;
        fn UnhookWindowsHookEx(hhk: HHOOK) -> BOOL;
        fn CallNextHookEx(hhk: HHOOK, n_code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT;
        fn GetMessageW(
            lp_msg: *mut MSG,
            hwnd: HWND,
            w_msg_filter_min: UINT,
            w_msg_filter_max: UINT,
        ) -> BOOL;
        fn TranslateMessage(lp_msg: *const MSG) -> BOOL;
        fn DispatchMessageW(lp_msg: *const MSG) -> LRESULT;
        fn PostThreadMessageW(
            id_thread: DWORD,
            msg: UINT,
            wparam: WPARAM,
            lparam: LPARAM,
        ) -> BOOL;
        fn GetKeyState(n_virt_key: i32) -> SHORT;
        fn GetAsyncKeyState(v_key: i32) -> SHORT;
        fn SendInput(c_inputs: UINT, p_inputs: *const INPUT, cb_size: i32) -> UINT;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThreadId() -> DWORD;
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: BOOL,
            lp_name: *const u16,
        ) -> HANDLE;
        fn GetLastError() -> DWORD;
        fn CloseHandle(h_object: HANDLE) -> BOOL;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// Named Win32 mutex guard (`CreateMutexW`) preventing duplicate Retype instances.
    pub struct WindowsSingleInstanceLock {
        handle: HANDLE,
    }

    unsafe impl Send for WindowsSingleInstanceLock {}

    impl WindowsSingleInstanceLock {
        /// Acquire the single-instance mutex. Returns `None` if another instance already holds it.
        pub fn acquire(name: Option<&str>) -> Option<Self> {
            let wide = to_wide(name.unwrap_or(WINDOWS_SINGLE_INSTANCE_MUTEX));
            unsafe {
                let handle = CreateMutexW(ptr::null_mut(), 0, wide.as_ptr());
                if handle.is_null() {
                    // Fail open if OS denies mutex creation, matching Python behavior.
                    return Some(Self {
                        handle: ptr::null_mut(),
                    });
                }
                if GetLastError() == ERROR_ALREADY_EXISTS {
                    CloseHandle(handle);
                    return None;
                }
                Some(Self { handle })
            }
        }

        pub fn release(&mut self) {
            if !self.handle.is_null() {
                unsafe { CloseHandle(self.handle) };
                self.handle = ptr::null_mut();
            }
        }
    }

    impl Drop for WindowsSingleInstanceLock {
        fn drop(&mut self) {
            self.release();
        }
    }

    /// Tracks and switches foreground window keyboard layout via Win32 HKL.
    pub struct WindowsLayoutManager;

    impl WindowsLayoutManager {
        pub fn new() -> Self {
            Self
        }

        fn list_hkls(&self) -> Vec<usize> {
            unsafe {
                let count = GetKeyboardLayoutList(0, ptr::null_mut());
                if count <= 0 {
                    return Vec::new();
                }
                let mut buf = vec![ptr::null_mut(); count as usize];
                let got = GetKeyboardLayoutList(count, buf.as_mut_ptr());
                if got <= 0 {
                    return Vec::new();
                }
                buf.into_iter()
                    .take(got as usize)
                    .map(|h| h as usize)
                    .collect()
            }
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            let mut out = Vec::new();
            for hkl in self.list_hkls() {
                if let Some(code) = hkl_to_layout(hkl) {
                    if !out.contains(&code) {
                        out.push(code);
                    }
                }
            }
            out
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            unsafe {
                let hwnd = GetForegroundWindow();
                let tid = if !hwnd.is_null() {
                    GetWindowThreadProcessId(hwnd, ptr::null_mut())
                } else {
                    0
                };
                let hkl = GetKeyboardLayout(tid) as usize;
                hkl_to_layout(hkl)
            }
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "win32_hkl"
        }

        pub fn switch_to(
            &self,
            target_layout: Layout,
            mut pump_fn: Option<&mut dyn FnMut()>,
            timeout_ms: f64,
            settle_ms: f64,
        ) -> bool {
            if self.get_current_layout() == Some(target_layout) {
                return true;
            }
            let target_hkl = self
                .list_hkls()
                .into_iter()
                .find(|&hkl| hkl_to_layout(hkl) == Some(target_layout));
            let Some(target_hkl) = target_hkl else {
                return false;
            };
            let hwnd = unsafe { GetForegroundWindow() };
            if hwnd.is_null() {
                return false;
            }
            unsafe {
                PostMessageW(hwnd, WM_INPUTLANGCHANGEREQUEST, 0, target_hkl as LPARAM);
            }
            let deadline = Instant::now() + Duration::from_secs_f64((timeout_ms / 1000.0).max(0.0));
            while Instant::now() < deadline {
                if let Some(ref mut f) = pump_fn {
                    f();
                }
                thread::sleep(Duration::from_millis(4));
                if self.get_current_layout() == Some(target_layout) {
                    if settle_ms > 0.0 {
                        thread::sleep(Duration::from_secs_f64(settle_ms / 1000.0));
                    }
                    return true;
                }
            }
            self.get_current_layout() == Some(target_layout)
        }
    }

    impl Default for WindowsLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    struct HookShared {
        queue: Mutex<VecDeque<WinKeyEvent>>,
        cv: Condvar,
        hook: AtomicPtr<c_void>,
    }

    // Active low-level keyboard hook target (Win32 WH_KEYBOARD_LL has no user_data parameter).
    static ACTIVE_HOOK: Mutex<Option<Arc<HookShared>>> = Mutex::new(None);

    unsafe extern "system" fn low_level_kbd_proc(
        n_code: i32,
        w_param: WPARAM,
        l_param: LPARAM,
    ) -> LRESULT {
        let mut hhook: HHOOK = ptr::null_mut();
        if let Ok(guard) = ACTIVE_HOOK.lock() {
            if let Some(ref shared) = *guard {
                hhook = shared.hook.load(Ordering::Acquire);
                if n_code >= 0 && l_param != 0 {
                    let kb = &*(l_param as *const KBDLLHOOKSTRUCT);
                    if (kb.flags & LLKHF_INJECTED) == 0 {
                        if let Some(code) = vk_to_evdev(kb.vk_code as u16) {
                            let val = match w_param {
                                WM_KEYDOWN | WM_SYSKEYDOWN => Some(1),
                                WM_KEYUP | WM_SYSKEYUP => Some(0),
                                _ => None,
                            };
                            if let Some(value) = val {
                                let mut q =
                                    shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                                q.push_back(WinKeyEvent {
                                    code,
                                    value,
                                    is_pointer: false,
                                    timestamp: Instant::now(),
                                });
                                shared.cv.notify_one();
                            }
                        }
                    }
                }
            }
        }
        CallNextHookEx(hhook, n_code, w_param, l_param)
    }

    /// Low-level Win32 keyboard hook plus polled mouse clicks, delivering [`WinKeyEvent`]s.
    pub struct WindowsInputMonitor {
        shared: Arc<HookShared>,
        stop: Arc<AtomicBool>,
        thread_id: Arc<AtomicU32>,
        thread: Option<thread::JoinHandle<()>>,
        mouse_down: [bool; 3],
        permission_errors: Vec<String>,
    }

    impl WindowsInputMonitor {
        pub fn new() -> Self {
            let shared = Arc::new(HookShared {
                queue: Mutex::new(VecDeque::new()),
                cv: Condvar::new(),
                hook: AtomicPtr::new(ptr::null_mut()),
            });
            let stop = Arc::new(AtomicBool::new(false));
            let thread_id = Arc::new(AtomicU32::new(0));
            let ready = Arc::new((Mutex::new(false), Condvar::new()));

            {
                let mut slot = ACTIVE_HOOK.lock().unwrap_or_else(|e| e.into_inner());
                *slot = Some(Arc::clone(&shared));
            }

            let shared_bg = Arc::clone(&shared);
            let stop_bg = Arc::clone(&stop);
            let tid_bg = Arc::clone(&thread_id);
            let ready_bg = Arc::clone(&ready);

            let handle = thread::Builder::new()
                .name("retype-win-hook".into())
                .spawn(move || {
                    unsafe {
                        tid_bg.store(GetCurrentThreadId(), Ordering::Release);
                        let h = SetWindowsHookExW(
                            WH_KEYBOARD_LL,
                            low_level_kbd_proc,
                            ptr::null_mut(),
                            0,
                        );
                        shared_bg.hook.store(h, Ordering::Release);
                        {
                            let (lock, cv) = &*ready_bg;
                            *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
                            cv.notify_all();
                        }

                        let mut msg: MSG = mem::zeroed();
                        while !stop_bg.load(Ordering::Acquire) {
                            let ret = GetMessageW(&mut msg, ptr::null_mut(), 0, 0);
                            if ret <= 0 {
                                break;
                            }
                            TranslateMessage(&msg);
                            DispatchMessageW(&msg);
                        }

                        let h = shared_bg.hook.swap(ptr::null_mut(), Ordering::AcqRel);
                        if !h.is_null() {
                            UnhookWindowsHookEx(h);
                        }
                    }
                })
                .ok();

            if handle.is_some() {
                let (lock, cv) = &*ready;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                let _ = cv.wait_timeout_while(guard, Duration::from_millis(500), |done| !*done);
            }

            Self {
                shared,
                stop,
                thread_id,
                thread: handle,
                mouse_down: [false; 3],
                permission_errors: Vec::new(),
            }
        }

        pub fn supports_grab(&self) -> bool {
            false
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            false
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            !self.shared.hook.load(Ordering::Acquire).is_null()
        }

        pub fn grab_keyboards(&self) {}

        pub fn ungrab_keyboards(&self) {}

        pub fn is_capslock_on(&self) -> bool {
            unsafe { (GetKeyState(0x14) & 0x0001) != 0 }
        }

        fn poll_mouse_buttons(&mut self) -> Vec<WinKeyEvent> {
            let mut out = Vec::new();
            for (idx, &(vk, btn)) in MOUSE_BUTTON_VKS.iter().enumerate() {
                let state = unsafe { GetAsyncKeyState(vk) };
                let down = (state as u16 & 0x8000) != 0;
                let tapped = (state as u16 & 0x0001) != 0 && !down;
                if (down && !self.mouse_down[idx]) || tapped {
                    out.push(WinKeyEvent {
                        code: btn,
                        value: 1,
                        is_pointer: true,
                        timestamp: Instant::now(),
                    });
                }
                self.mouse_down[idx] = down;
            }
            out
        }

        pub fn read_nonblocking(&mut self) -> Vec<WinKeyEvent> {
            let mut out: Vec<WinKeyEvent> = {
                let mut q = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                q.drain(..).collect()
            };
            let mouse = self.poll_mouse_buttons();
            if !mouse.is_empty() {
                out.extend(mouse);
                out.sort_by_key(|ev| ev.timestamp);
            }
            out
        }

        pub fn poll(&mut self, timeout: Duration) -> Vec<WinKeyEvent> {
            // Wake at least every 15 ms so polled mouse clicks are noticed while idle.
            let deadline = Instant::now() + timeout;
            loop {
                let out = self.read_nonblocking();
                if !out.is_empty() {
                    return out;
                }
                let now = Instant::now();
                if now >= deadline {
                    return Vec::new();
                }
                let slice = (deadline - now).min(Duration::from_millis(15));
                let guard = self.shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                let _ = self
                    .shared
                    .cv
                    .wait_timeout_while(guard, slice, |q| q.is_empty());
            }
        }

        pub fn close(&mut self) {
            self.stop.store(true, Ordering::Release);
            let tid = self.thread_id.load(Ordering::Acquire);
            if tid != 0 {
                unsafe {
                    PostThreadMessageW(tid, WM_QUIT, 0, 0);
                }
            }
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            if let Ok(mut slot) = ACTIVE_HOOK.lock() {
                if let Some(ref cur) = *slot {
                    if Arc::ptr_eq(cur, &self.shared) {
                        *slot = None;
                    }
                }
            }
        }
    }

    impl Default for WindowsInputMonitor {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Drop for WindowsInputMonitor {
        fn drop(&mut self) {
            self.close();
        }
    }

    /// Win32 `SendInput` keyboard injector.
    pub struct WindowsVirtualKeyboard {
        pub key_delay: Duration,
    }

    impl WindowsVirtualKeyboard {
        pub fn new(key_delay_ms: f64) -> Self {
            Self {
                key_delay: Duration::from_secs_f64((key_delay_ms / 1000.0).max(0.0)),
            }
        }

        fn send_vk(&self, vk: u16, key_up: bool) {
            let inp = INPUT {
                input_type: INPUT_KEYBOARD,
                u: INPUT_UNION {
                    ki: KEYBDINPUT {
                        w_vk: vk,
                        w_scan: 0,
                        dw_flags: if key_up { KEYEVENTF_KEYUP } else { 0 },
                        time: 0,
                        dw_extra_info: 0,
                    },
                },
            };
            unsafe {
                SendInput(1, &inp, mem::size_of::<INPUT>() as i32);
            }
        }

        pub fn tap(&self, evdev_code: u16, delay: Option<Duration>) {
            let Some(vk) = evdev_to_vk(evdev_code) else {
                return;
            };
            let d = delay.unwrap_or(self.key_delay);
            self.send_vk(vk, false);
            if !d.is_zero() {
                thread::sleep(d);
            }
            self.send_vk(vk, true);
            if !d.is_zero() {
                thread::sleep(d);
            }
        }

        /// Send `backspaces` + `keys` as one non-interleavable Win32 `SendInput` sequence
        /// so fast typing cannot interleave letters into the middle of a correction.
        pub fn replace_batch(&self, backspaces: usize, keys: &[KeyStroke]) -> bool {
            let Some(seq) = build_replace_batch_vks(backspaces, keys) else {
                return false;
            };
            if seq.is_empty() {
                return true;
            }
            let inputs: Vec<INPUT> = seq
                .into_iter()
                .map(|(vk, key_up)| INPUT {
                    input_type: INPUT_KEYBOARD,
                    u: INPUT_UNION {
                        ki: KEYBDINPUT {
                            w_vk: vk,
                            w_scan: 0,
                            dw_flags: if key_up { KEYEVENTF_KEYUP } else { 0 },
                            time: 0,
                            dw_extra_info: 0,
                        },
                    },
                })
                .collect();
            let sent = unsafe {
                SendInput(
                    inputs.len() as UINT,
                    inputs.as_ptr(),
                    mem::size_of::<INPUT>() as i32,
                )
            };
            sent as usize == inputs.len()
        }

        pub fn send_backspaces(&self, count: usize) {
            self.replace_batch(count, &[]);
        }

        pub fn send_switch_layout(&self, _method: &str) {
            // Direct HKL switching happens in WindowsLayoutManager::switch_to.
        }

        pub fn replay_keystrokes(&self, keys: &[KeyStroke]) {
            self.replace_batch(0, keys);
        }

        pub fn close(&mut self) {}
    }
}

// ============================================================================
// Non-Windows stubs (so cross-platform code compiles cleanly on Linux / macOS)
// ============================================================================

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::*;

    pub struct WindowsSingleInstanceLock;

    impl WindowsSingleInstanceLock {
        pub fn acquire(_name: Option<&str>) -> Option<Self> {
            Some(Self)
        }

        pub fn release(&mut self) {}
    }

    pub struct WindowsLayoutManager;

    impl WindowsLayoutManager {
        pub fn new() -> Self {
            Self
        }

        pub fn get_sources(&self) -> Vec<Layout> {
            Vec::new()
        }

        pub fn get_current_layout(&self) -> Option<Layout> {
            None
        }

        pub fn preferred_switch_method(&self) -> &'static str {
            "win32_hkl"
        }

        pub fn switch_to(
            &self,
            _target_layout: Layout,
            _pump_fn: Option<&mut dyn FnMut()>,
            _timeout_ms: f64,
            _settle_ms: f64,
        ) -> bool {
            false
        }
    }

    impl Default for WindowsLayoutManager {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct WindowsInputMonitor {
        permission_errors: Vec<String>,
    }

    impl WindowsInputMonitor {
        pub fn new() -> Self {
            Self {
                permission_errors: vec![
                    "WindowsInputMonitor is only supported on Windows".to_string()
                ],
            }
        }

        pub fn supports_grab(&self) -> bool {
            false
        }

        pub fn can_grab_while_keys_held(&self) -> bool {
            false
        }

        pub fn permission_errors(&self) -> &[String] {
            &self.permission_errors
        }

        pub fn has_devices(&self) -> bool {
            false
        }

        pub fn grab_keyboards(&self) {}

        pub fn ungrab_keyboards(&self) {}

        pub fn is_capslock_on(&self) -> bool {
            false
        }

        pub fn read_nonblocking(&mut self) -> Vec<WinKeyEvent> {
            Vec::new()
        }

        pub fn poll(&mut self, _timeout: Duration) -> Vec<WinKeyEvent> {
            Vec::new()
        }

        pub fn close(&mut self) {}
    }

    impl Default for WindowsInputMonitor {
        fn default() -> Self {
            Self::new()
        }
    }

    pub struct WindowsVirtualKeyboard {
        pub key_delay: Duration,
    }

    impl WindowsVirtualKeyboard {
        pub fn new(key_delay_ms: f64) -> Self {
            Self {
                key_delay: Duration::from_secs_f64((key_delay_ms / 1000.0).max(0.0)),
            }
        }

        pub fn tap(&self, _evdev_code: u16, _delay: Option<Duration>) {}

        pub fn replace_batch(&self, _backspaces: usize, _keys: &[KeyStroke]) -> bool {
            false
        }

        pub fn send_backspaces(&self, _count: usize) {}

        pub fn send_switch_layout(&self, _method: &str) {}

        pub fn replay_keystrokes(&self, _keys: &[KeyStroke]) {}

        pub fn close(&mut self) {}
    }
}

pub use imp::{
    WindowsInputMonitor, WindowsLayoutManager, WindowsSingleInstanceLock, WindowsVirtualKeyboard,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vk_roundtrip() {
        for ev in [
            KEY_ESC,
            KEY_A,
            KEY_Z,
            KEY_0,
            KEY_9,
            KEY_SPACE,
            KEY_ENTER,
            KEY_BACKSPACE,
            KEY_LEFTSHIFT,
            KEY_RIGHTSHIFT,
            KEY_LEFTCTRL,
            KEY_RIGHTCTRL,
            KEY_LEFTALT,
            KEY_RIGHTALT,
            KEY_LEFTMETA,
            KEY_RIGHTMETA,
            KEY_SCROLLLOCK,
            KEY_PAUSE,
        ] {
            let vk = evdev_to_vk(ev).expect("evdev key should map to Windows VK");
            assert_eq!(vk_to_evdev(vk), Some(ev));
        }
        // Generic modifier VKs map to left modifiers.
        assert_eq!(vk_to_evdev(0x10), Some(KEY_LEFTSHIFT));
        assert_eq!(vk_to_evdev(0x11), Some(KEY_LEFTCTRL));
        assert_eq!(vk_to_evdev(0x12), Some(KEY_LEFTALT));
    }

    #[test]
    fn hkl_mapping() {
        assert_eq!(hkl_to_layout(0x0409_0409), Some(Layout::Us));
        assert_eq!(hkl_to_layout(0x040D_040D), Some(Layout::Il));
        assert_eq!(hkl_to_layout(0x040C_040C), None); // French
    }

    #[test]
    fn replace_batch_sequence_order_and_shift_transitions() {
        let seq = build_replace_batch_vks(
            1,
            &[KeyStroke::new(KEY_A, true), KeyStroke::new(KEY_SPACE, false)],
        )
        .expect("valid batch");
        let vks: Vec<u16> = seq.iter().map(|&(vk, _)| vk).collect();
        let ups: Vec<bool> = seq.iter().map(|&(_, up)| up).collect();
        assert_eq!(vks, vec![0x08, 0x08, 0xA0, 0x41, 0x41, 0xA0, 0x20, 0x20]);
        assert_eq!(ups, vec![false, true, false, false, true, true, false, true]);
    }
}
