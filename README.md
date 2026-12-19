# retype

100% local desktop autocorrect and automatic keyboard language switching.

**Live demo & docs:** [retype.uriv.me](https://retype.uriv.me) · **Privacy & trust:** [SECURITY.md](SECURITY.md)

![retype demo showing instant English-to-Hebrew layout switching (akuo ,usv/ to שלום תודה.), English-only autocorrect (this wroks for yuo to this works for you), and zero false positives on code (const user_id = 42)](docs/demo.gif)

`retype` runs 100% locally in the background using pure-NumPy neural models (**`CharGRU-LM` + `TypoMLP` + `ContextGRU-LM` + `wordfreq`**). It works out of the box in two ways:

- **English-only local autocorrect:** If you only have an English keyboard layout installed, `retype` fixes physical keyboard typos, spelling slips, missing spaces, and real-word context errors (`wroks` → `works`, `definately` → `definitely`, `where ware you` → `where are you`) with zero false positives on slang, URLs, and code — without ever switching layouts.
- **Automatic English ↔ Hebrew layout switching:** If you also have Hebrew installed, `retype` detects wrong-layout typing (`us` ↔ `il`) live mid-word, deletes the mistyped characters, switches your OS layout, and replays the exact physical keystrokes — including mid-sentence bilingual switching and multi-word prefix back-correction.

## Correction dashboard & popups (this fork)

This fork adds a native GTK4 interface built in the visual language of our Cotabby app (warm charcoal / warm paper palette, serif page titles, soft cards, orange accent and pill switches):

<p align="center">
  <img width="720" alt="Retype dashboard overview with correction counter and recent corrections" src="docs/images/ui-overview.png" />
</p>
<p align="center">
  <img width="420" alt="Corrections history" src="docs/images/ui-corrections.png" />
  <img width="420" alt="Settings" src="docs/images/ui-settings.png" />
</p>

- **Correction dashboard:** run `retype ui`, click the Retype icon in your app grid, or choose **Open Retype…** in the tray menu. It shows whether Retype is active, the all-time correction counter, typo vs layout counts, recent corrections and quick settings (pause/resume, typo fixes, correction popups, toggle/report hotkeys).
- **Live correction feedback:** every applied fix briefly shows a Cotabby-style card with `old → new`, the fix type and the running total — both inside the dashboard and, when Retype runs hidden in the background, on screen. On wlroots compositors (Hyprland, sway, KDE) this is a floating bottom-center layer-shell card; GNOME Wayland does not implement layer-shell, so there Retype sends a transient desktop notification instead of stealing keyboard focus. Turn it off under **Settings → Correction popups**.
- **Correction counters:** all-time, typo and layout-switch counts are persisted in `~/.config/retype/state.json`. The list of recent corrected words stays in memory only and disappears when Retype restarts.
- **Live GNOME tray:** with the AppIndicator extension (`gnome-shell-extension-appindicator`, required and enabled by the Fedora RPM) Retype's StatusNotifierItem appears in the GNOME top bar. Its menu header shows `Active/Paused (layout) · N fixed`, followed by `Last fix: old → new · kind · time`; the tooltip/title update live and a small orange badge appears on the tray icon for ~3 seconds after each correction. If the extension was installed during the current login, log out and back in once so GNOME Shell loads it.

### Fedora installer

The fork builds a native RPM that installs `/usr/bin/retype`, the `/opt/retype` bundle, both systemd user services (`retype.service` and `retype-ui.service`), the udev rule, desktop entry and icons:

```bash
# build (needs rpm-build, gtk4, gtk4-layer-shell, PyInstaller + project deps)
PYTHON_BIN="$PWD/.build-venv/bin/python" PYINSTALLER_BIN="$PWD/.build-venv/bin/pyinstaller" \
  bash packaging/build_linux_rpm.sh

# install the resulting dist/retype-<version>-1.fc<NN>.x86_64.rpm
sudo dnf install ./dist/retype-*.rpm
```

The RPM scriptlets reload udev, enable both services for desktop logins (`systemctl --global enable`) and start/restart them for the invoking desktop user.

## Security & Privacy

`retype` is MIT open-source and **makes zero network calls in the daemon** during normal typing (the only network actions are an explicit `retype update`, or an explicit issue report when you press the report hotkey / run `retype report`). Recent keystrokes stay strictly in a short in-memory ring buffer and are never written to disk unless you press the report hotkey. Any explicit report snippet is checked offline for personal info before upload, stored **strictly privately in Cloudflare D1** for maintainer triage, and is **never posted to public GitHub issues** (run `retype reporting off` anytime to keep reports 100% local-only). You can test the models completely offline before granting any OS permissions with `retype test "definately wroks teh akuo"`.

See **[SECURITY.md](SECURITY.md)** for full details, including honest per-OS password-field behavior.

## Features

- **Local neural language & typing models (pure NumPy, ~1ms):**
  - Pre-trained **Character-level GRU Language Models** (`models/char_lm_{en,he}.npz`), **Physical Keyboard-Aware `TypoMLP`** (`models/typo_mlp_{en,he}.npz`), and **Bilingual BPE `ContextGRU-LM`** (`models/ctx_lm_{en,he}.npz`, ~2.7 MB total).
  - Combined with `wordfreq` real multi-corpus Zipf probabilities (Wikipedia, Reddit, Twitter, OpenSubtitles, News, Books, Web).
  - Naturally learns slang, capitalization, layout-specific punctuation (`,`↔`ת`, `.`↔`ץ`, `/`↔`.`, `'`↔`,`, `q`↔`/`, `w`↔`'`), Hebrew final-letter distributions, and typos/OOV names.
- **Live mid-word, bilingual & `@mention` switching:**
  - Switches live mid-word before you even press Space (`כמובן`, `thanks`, `@grok`), intercepts `Enter` before chat apps send, and preserves Hebrew proclitic prefixes like `ש-worker` or `ב-github`.
  - Seamlessly handles bilingual sentences like `אני עובד על github עכשיו` or `I love שלום today`, and back-corrects ambiguous/short prefixes once the next word confirms the switch (`fi kdnrh` → `כן לגמרי`, `דם ן איןמל` → `so i think`).
- **Keyboard shortcuts in Hebrew:**
  - On Linux pass-through mode, `Ctrl+c`, `Ctrl+v`, `Ctrl+x l` (chord shortcuts), `Ctrl+Shift+C`, and `Alt` shortcuts automatically switch to Latin *before* the app sees them — leaving `Super+*`, `AltGr+*`, and navigation/zoom shortcuts untouched.
- **Zero-FP neural & contextual typo fixes (opt-out):**
  - Enabled by default (`minor_typo_correction: true`) and toggleable anytime from the taskbar or `retype typos off`. Uses physical keyboard alignment, keystroke overlap timing, and `ContextGRU-LM` to fix rollovers (`wroks` → `works`), omissions (`personal assitance` → `personal assistance`), and real-word context slips (`where ware you` → `where are you`, `humans shoud be` → `humans should be`, `זה מבאמת` → `זה באמת`) without touching slang, code, or real words.
- **Taskbar / menu bar icon & customizable keyboard toggle (all OSes):**
  - Native zero-dependency tray icon on **Linux** (GNOME/KDE/Waybar StatusNotifierItem), **macOS** (menu bar `NSStatusBar`), and **Windows** (system tray) to pause/resume, opt out of typo fixes, pick a keyboard-only toggle key (Double-tap Right/Left Shift, Right/Left Ctrl, Right Alt, Scroll Lock, Pause, or Disabled), or quit cleanly.
- **Fast-typing & rollover safe:** Single-stream `EVIOCGRAB → uinput` pass-through on Linux guarantees zero race conditions even at 200 WPM overlapping rollover.
- **Cross-platform (Linux, macOS, Windows):**
  - **Linux (GNOME Wayland):** Native `evdev` + `uinput` pass-through + live `IBus` (with USB/Bluetooth keyboard hotplugging).
  - **macOS:** Native `CoreGraphics` `CGEventTap` + Carbon `TIS` direct input-source switching (`ctypes`, zero extra deps).
  - **Windows:** Native Win32 `WH_KEYBOARD_LL` + `SendInput` + direct `WM_INPUTLANGCHANGEREQUEST` (`ctypes`, zero extra deps).

## Install

### Download an installer (no terminal required)

Grab the latest prebuilt installer from **[GitHub Releases](https://github.com/uriva/retype/releases)**:

- **macOS (Apple Silicon & Intel):** Download `Retype-<version>-macos-arm64.dmg` (Apple Silicon) or `Retype-<version>-macos-x64.dmg` (Intel), open it, and drag **Retype** into **Applications**.
  - **First-time opening (unsigned early release):** Right-click **Retype** in **Applications** and choose **Open** → **Open**. On macOS Sequoia (15+) or if macOS still blocks it, open **System Settings → Privacy & Security**, scroll down to Security, and click **Open Anyway** (fallback if needed: run `xattr -cr /Applications/Retype.app` in Terminal).
  - When Retype launches, enable **Accessibility** permission when prompted (Retype guides you from the menu bar). If you use Hebrew layout switching, make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).
- **Windows (64-bit):** Download `Retype-Setup-<version>-windows-x64.exe` and double-click to install (no administrator password required).
  - **First-time opening (unsigned early release):** If Windows SmartScreen says **"Windows protected your PC"**, click **More info** → **Run anyway**.
- **Linux (Ubuntu / Debian):** Download `retype_<version>_amd64.deb` and double-click to install via Software Center (or run `sudo apt install ./retype_<version>_amd64.deb`). For other Linux distros, use `retype-<version>-linux-x86_64.tar.gz`.
- **Linux (Fedora):** Install the native RPM with `sudo dnf install ./retype-<version>-1.fc<NN>.x86_64.rpm` (or double-click it in Files). To build it from a checkout, see [Fedora installer](#fedora-installer).

### From source (developers)

#### Linux (Ubuntu / GNOME Wayland)
```bash
git clone https://github.com/uriva/retype.git
cd retype
./install.sh
```
This sets up a local Python venv (`numpy` + `wordfreq`), installs `~/.local/bin/retype`, adds a `70-retype.rules` udev rule (no logout needed, daemon runs unprivileged), and enables `retype.service` plus `retype-ui.service` (the hidden dashboard/popup helper).

#### macOS
```bash
git clone https://github.com/uriva/retype.git
cd retype
./install.sh
retype run
```
Grant Accessibility permission to your terminal in **System Settings → Privacy & Security → Accessibility**. If macOS asks to **Quit & Reopen** Terminal, reopen it and run `retype run` again (keep that Terminal window open or minimized while using it). Make sure your Hebrew input source is standard **Hebrew** or **Hebrew - PC** (not Hebrew - QWERTY).

#### Windows
```powershell
git clone https://github.com/uriva/retype.git
cd retype
pip install numpy wordfreq
python -m retype run
```
No administrator privileges required. (Optional: run `pip install -e .` instead of `pip install numpy wordfreq` to install the `retype` command on your `PATH`.)

## Update

### Linux
```bash
retype update
```
Pulls the latest commits via `git pull --ff-only`, syncs dependencies if `pyproject.toml` changed, and automatically restarts `retype.service`. Run `retype update --check` to preview available updates without applying them.

### macOS
```bash
retype update
```
Pulls the latest commits and syncs dependencies if needed. If `retype run` is currently running, restart it (`Ctrl+C` or menu bar → **Quit**, then `retype run`) to apply the update.

### Windows
```powershell
cd retype
python -m retype update
```
(Or simply `retype update` from any folder if installed with `pip install -e .`.) Pulls the latest commits and syncs dependencies if needed; restart your running `python -m retype run` process (`Ctrl+C` or system tray → **Quit**) to apply the update.

## CLI Commands

```bash
retype status             # Live daemon status, toggle key, correction counters, recent fixes
retype ui                 # Open the Retype dashboard (and enable live correction popups)
retype toggle             # Pause or resume auto-switching
retype typos off|on       # Opt out of (or re-enable) minor single-char typo fixes
retype hotkey list        # List keyboard-only toggle key options (or set e.g. `retype hotkey double_lshift`)
retype ignore <word>      # Never auto-switch or typo-fix a specific word
retype test "akuo ,usv/"  # Dry-run test model scores offline
retype update             # Pull the latest version from GitHub (use --check to preview; auto-restarts on Linux)
retype logs               # Follow systemd user service logs (Linux)
retype restart            # Restart systemd user service (Linux)
```

## Development & Tests

```bash
python3 -m unittest discover -s tests -v
```

### Retraining Models & Adding New Layouts

Retrain the pure-NumPy models from scratch:
```bash
pip install torch numpy wordfreq
python3 -m retype.train_model
```

To add another keyboard layout (for example Russian, Arabic, or Ukrainian), add its physical keymap table in `retype/keycodes.py`, register its layout code in `retype/config.py` and the OS layout mappers (`retype/gnome_layout.py`, `retype/platform_mac.py`, `retype/platform_win.py`), and train its character/typo/context models via `python3 -m retype.train_model` using `wordfreq`.

## Uninstall

### Linux
```bash
cd retype
./uninstall.sh          # stops service, removes systemd unit, CLI wrapper, and udev rule
./uninstall.sh --purge  # also removes ~/.config/retype and .runtime-venv
```
Then optionally `rm -rf retype` to remove the cloned repo.

### macOS
```bash
cd retype
./uninstall.sh --purge
```
Optionally revoke Accessibility permission for your terminal in **System Settings → Privacy & Security → Accessibility**, and delete the cloned `retype` folder.

### Windows
Stop `python -m retype run` (`Ctrl+C`), optionally `pip uninstall numpy wordfreq`, and delete the cloned `retype` folder (plus `%USERPROFILE%\.config\retype` if present).

## Landing Page

The minimal landing page at [retype.uriv.me](https://retype.uriv.me) lives in `site/` and deploys to Cloudflare Workers via `wrangler.jsonc`:

```bash
npx wrangler deploy
```

## License

MIT — see [LICENSE](LICENSE).
