# retype

[![CI](https://github.com/pupontech/retype/actions/workflows/ci.yml/badge.svg)](https://github.com/pupontech/retype/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/pupontech/retype)](https://github.com/pupontech/retype/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Platforms: Linux · macOS · Windows](https://img.shields.io/badge/Platforms-Linux%20%C2%B7%20macOS%20%C2%B7%20Windows-informational)

100% local desktop autocorrect and automatic keyboard language switching.

**Original project:** [uriva/retype](https://github.com/uriva/retype) ([live demo](https://retype.uriv.me)) · **Privacy & trust:** [SECURITY.md](SECURITY.md)

**Works alone or with Cotabby.** Retype needs nothing else. If you also run [Cotabby for Windows](https://github.com/pupontech/cotabby-windows) for writing suggestions, the two don't overlap: Cotabby 0.9.1 or later stops its own typo fixes & layout switching while Retype is running, so each word is fixed once, by Retype.

![retype demo showing instant English-to-Hebrew layout switching (akuo ,usv/ to שלום תודה.), English-only autocorrect (this wroks for yuo to this works for you), and zero false positives on code (const user_id = 42)](docs/demo.gif)

`retype` is a native Rust application that runs 100% locally in the background with sub-millisecond inference (<1 ms worst-case, ~0.5 ms typical, ~260 ms startup with all indexes pre-warmed). It runs small neural models (**`CharGRU-LM` + `TypoMLP` + `ContextGRU-LM` + `wordfreq`**) and works out of the box in two ways:

- **English-only local autocorrect:** If you only have an English keyboard layout installed, `retype` fixes physical keyboard typos, spelling slips, missing spaces, and real-word context errors (`wroks` → `works`, `definately` → `definitely`, `where ware you` → `where are you`) with zero false positives on slang, URLs, and code, without ever switching layouts.
- **Automatic English ↔ Hebrew layout switching:** If you also have Hebrew installed, `retype` detects wrong-layout typing (`us` ↔ `il`) live mid-word, deletes the mistyped characters, switches your OS layout, and replays the exact physical keystrokes, including mid-sentence bilingual switching and multi-word prefix back-correction.

## Security & Privacy

`retype` is MIT open-source and **runs 100% offline during normal typing** (the only network actions are an anonymous once-per-24h read-only version check against this fork's latest GitHub release (`api.github.com/repos/pupontech/retype/releases/latest`), which you can disable anytime with `retype updates off`, an explicit `retype update`, or an explicit issue report when you press the report hotkey or run `retype report`). Recent keystrokes stay strictly in a short in-memory ring buffer and are never written to disk unless you press the report hotkey. Any explicit report snippet is checked offline for personal info before upload, stored **strictly privately in Cloudflare D1** for maintainer triage, and is **never posted to public GitHub issues** (run `retype reporting off` anytime to keep reports 100% local-only). You can test the models completely offline before granting any OS permissions with `retype test "definately wroks teh akuo"`.

See **[SECURITY.md](SECURITY.md)** for full details, including per-OS password-field behavior.

## Features

- **Native Rust, sub-millisecond inference (<1 ms worst-case):**
  - Single ~3 MB static-style binary with zero runtime dependencies. Pre-warms both English and Hebrew `SkipBigramIndex` tables at startup (~260 ms) so there are no mid-typing stalls or GC pauses.
  - Runs pre-trained **Character-level GRU Language Models** (`models/char_lm_{en,he}.npz`), **Physical Keyboard-Aware `TypoMLP`** (`models/typo_mlp_{en,he}.npz`), and **Bilingual BPE `ContextGRU-LM`** (`models/ctx_lm_{en,he}.npz`), paired with compressed `wordfreq` Zipf tables (`models/wordfreq_{en,he}.bin.gz`, ~7.2 MB total).
  - Naturally learns slang, capitalization, layout-specific punctuation (`,`↔`ת`, `.`↔`ץ`, `/`↔`.`, `'`↔`,`, `q`↔`/`, `w`↔`'`), Hebrew final-letter distributions, and typos/OOV names.
- **Live mid-word, bilingual & `@mention` switching:**
  - Switches live mid-word before you even press Space (`כמובן`, `thanks`, `@grok`), intercepts `Enter` before chat apps send, and preserves Hebrew proclitic prefixes like `ש-worker` or `ב-github`.
  - Seamlessly handles bilingual sentences like `אני עובד על github עכשיו` or `I love שלום today`, and back-corrects ambiguous/short prefixes once the next word confirms the switch (`fi kdnrh` → `כן לגמרי`, `דם ן איןמל` → `so i think`).
- **Keyboard shortcuts in Hebrew:**
  - On Linux pass-through mode, `Ctrl+c`, `Ctrl+v`, `Ctrl+x l` (chord shortcuts), `Ctrl+Shift+C`, and `Alt` shortcuts automatically switch to Latin *before* the app sees them — leaving `Super+*`, `AltGr+*`, and navigation/zoom shortcuts untouched.
  - On Windows, `Ctrl` and `Alt` shortcuts do not flip the keyboard layout.
- **Zero-FP neural & contextual typo fixes (opt-out):**
  - Enabled by default (`minor_typo_correction: true`) and toggleable anytime from the taskbar or `retype typos off`. Uses physical keyboard alignment, keystroke overlap timing, and `ContextGRU-LM` to fix rollovers (`wroks` → `works`), omissions (`personal assitance` → `personal assistance`), and real-word context slips (`where ware you` → `where are you`, `humans shoud be` → `humans should be`, `זה מבאמת` → `זה באמת`) without touching slang, code, or real words.
  - Fixes common English misspellings such as `definately` and `recieve` from a built-in list.
- **Taskbar / menu bar icon & customizable keyboard toggle (all OSes):**
  - Native zero-dependency tray icon on **Linux** (GNOME/KDE/Waybar StatusNotifierItem), **macOS** (menu bar `NSStatusBar`), and **Windows** (system tray) to pause or resume, toggle **Switch Hebrew / English Automatically** or **Minor Typo Fixes** separately, pick a keyboard-only toggle key (Double-tap Right/Left Shift, Right/Left Ctrl, Right Alt, Scroll Lock, Pause, or Disabled), or quit cleanly.
- **Fast-typing & rollover safe:**
  - On Linux, single-stream `EVIOCGRAB → uinput` pass-through guarantees zero race conditions even at 200 WPM overlapping rollover.
  - On Windows, Retype holds keys you type while sending a fix (for up to one second) and replays them after it, so fast typing does not land inside a correction. It confirms the keyboard layout switch first, then sends each fix as one `SendInput` batch. If the switch fails or a fix is cancelled, the text and layout stay as they were.
  - On Windows, Retype holds the `Enter` key that ends a word until it checks that word, so a chat app does not send the message before the fix. If `Enter` already reached the app, Retype leaves the word alone so nothing goes out twice.
- **Cross-platform (Linux, macOS, Windows):**
  - **Linux (GNOME Wayland):** Native `evdev` + `uinput` pass-through + live `IBus` (with USB/Bluetooth keyboard hotplugging).
  - **macOS:** Native `CoreGraphics` `CGEventTap` + Carbon `TIS` direct input-source switching (raw FFI, zero extra deps).
  - **Windows:** Native Win32 `WH_KEYBOARD_LL` + `SendInput` + direct `WM_INPUTLANGCHANGEREQUEST` (raw FFI, zero extra deps).

## Install

### Download a prebuilt release (Windows)

Grab the latest build from **[this fork's GitHub Releases](https://github.com/pupontech/retype/releases/latest)**. Releases here are Windows-only; on Linux and macOS, build from source.

- **Windows (64-bit):** Download `Retype-<version>-gui-windows-x64.zip`, extract it, and double-click `retype.exe` (no administrator password required). Keep `retype.exe` and `models/` together.
  - **First-time opening (unsigned early release):** If Windows SmartScreen says **"Windows protected your PC"**, click **More info** → **Run anyway**.

### From source (requires Rust / Cargo)

#### Linux (Ubuntu / GNOME Wayland)
```bash
git clone https://github.com/pupontech/retype.git
cd retype
./install.sh
```
This builds the release binary (`cargo build --release`), links `~/.local/bin/retype`, adds a `70-retype.rules` udev rule (no logout needed, daemon runs unprivileged), and enables `retype.service`.

#### macOS
```bash
git clone https://github.com/pupontech/retype.git
cd retype
./install.sh
retype run
```
Grant Accessibility permission to your terminal in **System Settings → Privacy & Security → Accessibility**. If macOS asks to **Quit & Reopen** Terminal, reopen it and run `retype run` again (keep that Terminal window open or minimized while using it). Make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).

#### Windows
```powershell
git clone https://github.com/pupontech/retype.git
cd retype
cargo build --release
.\target\release\retype.exe run
```
No administrator privileges required.

## Dashboard

Start the daemon with `retype run`. Choose **Open dashboard** from its tray menu or run `retype ui` in another terminal. On Windows, left-click the tray icon to open the dashboard and right-click it for the menu. Opening the dashboard again brings the existing window forward.

The dashboard shows the current keyboard layout, status, session count and lifetime totals. Use **Overview** or **Settings** to toggle **Hebrew / English switching** and **Minor typo fixes** separately, or turn popups on and off; **Settings** also changes the toggle and report keys. When the daemon is offline, preference changes take effect the next time it starts.

**Corrections** holds the 50 most recent fixes in memory. **Clear recent** empties the list and keeps the totals. Numeric counters are saved every five corrections and on orderly shutdown. Issue reports have separate storage.

**Preview popup** shows a sample without changing the counters. Closing the dashboard leaves correction popups and the daemon running. Disable popups in **Overview** or quit Retype from the tray. The dashboard and popups use egui and require a graphical session with OpenGL support.

## Update

Run `retype update --check` to see whether a newer release is out.

### Windows zip
Click the tray icon → **Check for Updates…**, or download the [latest release](https://github.com/pupontech/retype/releases/latest). Quit Retype from the tray and replace the folder with the new one.

### Source builds
```bash
retype update
```
Pulls the latest commits (`git pull --ff-only`) and rebuilds. On Linux it also restarts `retype.service`. On macOS and Windows, quit Retype and start it again to apply the update (on Windows, run `.\target\release\retype.exe update` from the cloned folder).

## CLI Commands

```bash
retype ui                 # Dashboard, settings and recent corrections
retype status             # Live daemon status, layout and counts
retype toggle             # Pause or resume auto-switching (also `retype pause` / `retype resume`)
retype switching on|off   # Turn Hebrew/English layout switching on or off without affecting typo fixes
retype typos off|on       # Opt out of (or re-enable) minor single-char typo fixes
retype hotkey list        # List keyboard-only toggle key options (or set e.g. `retype hotkey double_lshift`)
retype ignore <word>      # Never auto-switch or typo-fix a specific word
retype test "akuo ,usv/"  # Dry-run test model scores offline
retype bench              # Benchmark startup, detection, and typo latency
retype reports            # List saved local issue reports
retype reporting off|on   # Keep issue reports 100% local-only (or re-enable private upload)
retype update --check     # Check for updates (`retype update` upgrades source builds)
retype updates off|on     # Disable or re-enable periodic anonymous update notifications
retype logs               # Follow systemd user service logs (Linux)
retype restart            # Restart systemd user service (Linux)
```

On Windows, Retype ignores keys injected by other software, so it leaves text expanders and password managers alone. If you type through a remote-desktop tool or on-screen keyboard, set `"accept_injected_keys": true` in `%APPDATA%\retype\config.json` and restart Retype.

## Development & Tests

```bash
cargo test --release
```

### Retraining Models & Adding New Layouts

Offline training and export scripts live in `scripts/`. To add another keyboard layout (for example Russian, Arabic, or Ukrainian), add its physical keymap table in `src/keycodes.rs`, register its layout code in `src/config.rs` and the OS layout mappers (`src/linux_io.rs`, `src/platform_mac.rs`, `src/platform_win.rs`), and train its character/typo/context models using the scripts in `scripts/`.

## Uninstall

### Linux
```bash
cd retype
./uninstall.sh          # stops service, removes systemd unit, CLI symlink, and udev rule
./uninstall.sh --purge  # also removes ~/.config/retype
```
Then delete the cloned `retype` folder.

### macOS
Quit **Retype** from the menu bar, then:
```bash
cd retype
./uninstall.sh --purge
```
Optionally revoke Accessibility permission in **System Settings → Privacy & Security → Accessibility**.

### Windows
Quit Retype from the system tray and delete the extracted/cloned folder (plus `%APPDATA%\retype` if you want to remove config).

## Landing Page

The original project's landing page at [retype.uriv.me](https://retype.uriv.me) lives in `site/` and deploys to Cloudflare Workers via `wrangler.jsonc`:

```bash
npx wrangler deploy
```

## License

MIT — see [LICENSE](LICENSE).
