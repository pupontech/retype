# Security & Privacy

`retype` runs as a local background keyboard utility, so you should be able to verify exactly what it sees, what it stores, and what it never sends anywhere.

## 1. 100% Offline Normal Typing (Zero Background Network Calls)

- **100% offline inference:** During normal typing, the daemon (`retype/daemon.py`), language detector (`retype/detector.py`), and pure-NumPy neural models (`retype/typo_model.py`, `retype/context_lm.py`, `models/*.npz`) make **zero** HTTP, TCP, or UDP network calls.
- **No background telemetry, no analytics, no cloud fallback:** Nothing you type ever leaves your machine automatically.
- **Local-only IPC:** On Unix systems, the daemon binds a local `AF_UNIX` control socket with owner-only `0o600` permissions (`retype/daemon.py`) strictly for local CLI commands (`retype status`, `retype toggle`, `retype pause`, `retype resume`, `retype reporting off`).
- **Explicit user-triggered & minimal read-only network actions:**
  1. **An issue report** via the report hotkey (**Double-tap Right Ctrl**, or `retype report`), only when explicitly triggered and only after strict local privacy verification passes (details below).
  2. **`retype update`** (`retype/cli.py`), which runs `git pull --ff-only` when you explicitly invoke it.
  3. **Anonymous update check (opt-out):** Once every 24 hours (or when you click **Check for Updates…** in the tray), `retype` performs a single anonymous, read-only `GET https://api.github.com/repos/pupontech/retype/releases/latest` to compare the latest release version locally against your installed version. No current version, OS, machine ID, or typed text is sent. Disable anytime with `retype updates off` (or `RETYPE_NO_UPDATE_CHECK=1`).

## 2. In-Memory Ring Buffer & Explicit Hotkey Issue Reporting

- While running, `retype` keeps a short, rolling **in-memory** buffer (`FlightRecorder` in `retype/reports.py`: capped at 480 raw key events / 80 decisions / 60 seconds) strictly in RAM.
- **No typed text is written to disk** during normal typing. (`~/.config/retype/state.json` stores only a local correction counter, one-time hint flags, and the last update-check timestamp/version.)
- When **you explicitly trigger an issue report** (Double-tap Right Ctrl or `retype report`):
  1. A full local snapshot is appended to `~/.config/retype/reports.jsonl` for your own inspection.
  2. Before any upload is attempted, `retype` extracts only a **bounded sentence snippet** around the recent word/mistake plus a concise summary of recent detector decisions, layout, OS, and app version — **never** the raw 60-second keystroke dump.
  3. A **strict local personal-info verifier** (`retype/pii.py`) checks the snippet completely offline and **refuses upload** (keeping the report local-only) if it detects emails, phone numbers (international or Israeli), credit card numbers, Israeli IDs, SSNs, IP addresses, URLs with query/auth parameters, API keys/JWTs/secrets, user home paths, IBANs, or high-entropy password-like tokens.
  4. Only if local verification passes — and `reporting_enabled` is enabled — is that minimal JSON snippet sent over HTTPS with a 5-second timeout in a background thread (`retype/report_client.py`) to `reports.retype.uriv.me` (open-source in `report-worker/`).
  5. **Strictly private server-side storage (never public):** The intake worker re-verifies the snippet for PII and prompt injection, never stores raw IP addresses (rate limiting uses a salted daily SHA-256 hash), redacts any detected PII to `[REDACTED_PII]`, and stores safe reports **strictly privately inside Cloudflare D1** (`retype-reports`) for private triage. **User-submitted reports are never posted to public GitHub issues** or any public tracker, and any regression tests added to this repository use only clean synthetic examples.
- **Disable uploads anytime:** Run `retype reporting off` (or set `"reporting_enabled": false` in `~/.config/retype/config.json`) to keep all explicit reports 100% local-only. You can also override the destination endpoint via `report_endpoint` in config or the `RETYPE_REPORT_URL` environment variable.

## 3. Honest Password-Field Behavior by OS

Because `retype` operates at the OS keyboard layer, password-field visibility depends on what each OS exposes:

- **macOS (`CoreGraphics` `CGEventTap` + Carbon `TIS`):** Requires Accessibility permission for the terminal/app running `retype`. macOS automatically enables **Secure Event Input** in system password fields and password managers, which blocks `CGEventTap` from seeing keystrokes inside those fields.
- **Linux (`evdev` + `uinput` pass-through):** Runs unprivileged via a `70-retype.rules` udev rule (no root daemon). Because `evdev` reads physical keyboard events below the display server, Linux does not signal when a password field is focused. `retype` leaves random strings, mixed digits/symbols, and code untouched, and you can pause instantly anytime with **Double-tap Right Shift** (or the tray icon).
- **Windows (Win32 `WH_KEYBOARD_LL` + `SendInput`):** Runs with standard user privileges (no admin required). Windows UIPI blocks low-level hooks from observing elevated/UAC windows, though standard non-elevated password fields are visible to the hook. You can pause anytime with **Double-tap Right Shift** or the system tray icon.

## 4. Test Completely Offline Before Granting Permissions

You can test the local models before starting the daemon or granting any OS keyboard permissions:

```bash
retype test "definately wroks teh akuo ,usv/"
```

`retype test` runs the exact same local `CharGRU-LM`, `TypoMLP`, and `wordfreq` detector on the words you pass on the command line, with zero keyboard hooks active.

## 5. Open Source & Auditable

- **MIT licensed** pure Python + NumPy — no obfuscated binaries or closed-source helpers.
- The pre-trained weights in `models/*.npz` (~2.7 MB total) are standard NumPy arrays that can be inspected or retrained from scratch with `python3 -m retype.train_model`.
- To report a security issue, open an issue on [GitHub](https://github.com/uriva/retype/issues) or contact the maintainer directly.
