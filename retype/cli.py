"""Command-line interface for retype."""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

from .config import (
    TOGGLE_HOTKEY_OPTIONS,
    Config,
    add_ignore_word,
    config_dir,
    reports_path,
    toggle_hotkey_label,
)
from .detector import LanguageDetector
from .ipc import send_ipc
from .keycodes import string_to_keystrokes
from .reports import (
    annotate_report,
    clear_reports,
    format_report_detail,
    format_report_summary_line,
    load_reports,
)
from .update_check import DEFAULT_DOWNLOAD_URL, format_update_cli_hint


def _send_ipc(cmd: str) -> Optional[dict]:
    return send_ipc(cmd)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = Config.load()
    if getattr(args, "no_typos", False):
        cfg.minor_typo_correction = False
    if getattr(args, "no_tray", False):
        cfg.tray_enabled = False
    verbose = args.verbose or cfg.verbose
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    from .daemon import RetypeDaemon

    daemon = RetypeDaemon(cfg)
    try:
        daemon.run()
    except (PermissionError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_test(args: argparse.Namespace) -> int:
    cfg = Config.load()
    det = LanguageDetector(min_word_length=cfg.min_word_length)
    words = args.text.split()
    for word in words:
        # Infer layout if not explicitly provided
        layout = args.layout
        if layout is None:
            has_heb = any("\u05d0" <= c <= "\u05ea" for c in word)
            layout = "il" if has_heb else "us"
        keys = string_to_keystrokes(word, layout)
        if keys is None:
            print(f"  {word!r:16s} [{layout}] -> (unmappable chars)")
            continue
        decision = det.detect(keys, layout, cfg.layouts)
        if decision is not None:
            print(
                f"  {word!r:16s} [{decision.from_layout} -> {decision.to_layout}] "
                f"-> {decision.to_text!r} ({decision.reason})"
            )
            continue
        if cfg.minor_typo_correction:
            typo = det.suggest_minor_typo(
                keys, layout, check_other_layout=len(cfg.layouts) >= 2
            )
            if typo is None:
                typo = det.suggest_missing_space_typo(keys, layout)
            if typo is not None:
                print(
                    f"  {word!r:16s} [{layout} typo:{typo.kind}] "
                    f"-> {typo.to_text!r} ({typo.reason})"
                )
                continue
        print(f"  {word!r:16s} [{layout}] -> KEEP")
    return 0


def _cmd_status(_args: argparse.Namespace) -> int:
    resp = _send_ipc("status")
    if resp is None:
        print("retype is NOT running.")
        print("Start with: retype start   (or run in foreground: retype run -v)")
        return 1
    state = "ACTIVE" if resp["enabled"] else "PAUSED"
    typos = "ON" if resp.get("minor_typo_correction", True) else "OFF"
    hotkey = toggle_hotkey_label(str(resp.get("toggle_hotkey", "double_rshift")))
    report_hk = toggle_hotkey_label(str(resp.get("report_hotkey", "double_rctrl")))
    reporting = "ON" if resp.get("reporting_enabled", True) else "OFF (local-only)"
    update_check = "ON" if resp.get("check_updates", True) else "OFF"
    auto_report = "ON (arrow-key edits)" if resp.get("auto_report_on_edit", False) else "OFF"
    report_toast = "ON" if resp.get("report_toast", True) else "OFF"
    auto_toast = "ON" if resp.get("auto_report_toast", True) else "OFF"
    saved_reports = len(load_reports())
    print(f"Status:       {state} (pid {resp['pid']}, uptime {resp['uptime_s']}s)")
    print(f"Layout:       {resp['current_layout']} (sources: {', '.join(resp['gnome_sources'])})")
    print(f"Switch key:   {resp['switch_method']}")
    print(f"Toggle key:   {hotkey}")
    print(f"Report key:   {report_hk} (toast: {report_toast})")
    print(f"Auto-report:  {auto_report} (toast: {auto_toast})")
    print(f"Reporting:    {reporting}")
    print(f"Update check: {update_check}")
    if resp.get("update_available") and resp.get("latest_version"):
        hint = format_update_cli_hint(
            str(resp["latest_version"]),
            current_version=str(resp.get("version") or ""),
            download_url=str(resp.get("latest_download_url") or DEFAULT_DOWNLOAD_URL),
        )
        print(f"Update:       AVAILABLE — {hint}")
    print(f"Typo fixes:   {typos}")
    print(f"Model:        {resp.get('model', 'unknown')}")
    print(f"Keyboards:    {', '.join(resp['keyboards']) or 'none'}")
    print(f"Switches:     {resp['switch_count']}")
    if saved_reports:
        print(f"Reports:      {saved_reports} saved ({reports_path()})")
    if resp["recent_switches"]:
        print("Recent:")
        for sw in resp["recent_switches"][:8]:
            print(
                f"  {sw['time']}  [{sw['from']}->{sw['to']}]  "
                f"{sw['from_text']!r} -> {sw['to_text']!r} ({sw['reason']})"
            )
    return 0


def _cmd_ipc(cmd: str) -> int:
    resp = _send_ipc(cmd)
    if resp is None:
        print(
            "retype daemon is not running.\n"
            "Start with: retype start   (or run in foreground: retype run -v)",
            file=sys.stderr,
        )
        return 1
    state = "ACTIVE" if resp["enabled"] else "PAUSED"
    print(f"retype: {state}")
    return 0


def _cmd_typos(args: argparse.Namespace) -> int:
    enabled = args.state == "on"
    cfg = Config.load()
    cfg.minor_typo_correction = enabled
    cfg.save()
    _send_ipc(f"typos {args.state}")
    print(f"Minor typo fixes: {'ON' if enabled else 'OFF'}")
    return 0


def _cmd_hotkey(args: argparse.Namespace) -> int:
    if args.hotkey == "list":
        cfg = Config.load()
        for hk_id, label in TOGGLE_HOTKEY_OPTIONS:
            mark = "*" if hk_id == cfg.toggle_hotkey else " "
            print(f"  {mark} {hk_id:15s} {label}")
        return 0
    cfg = Config.load()
    cfg.toggle_hotkey = args.hotkey
    cfg.manual_hotkey_enabled = args.hotkey != "none"
    cfg.save()
    _send_ipc(f"hotkey {args.hotkey}")
    print(f"Toggle key set to: {toggle_hotkey_label(args.hotkey)} ({args.hotkey})")
    return 0


def _cmd_report_hotkey(args: argparse.Namespace) -> int:
    if args.hotkey == "list":
        cfg = Config.load()
        for hk_id, label in TOGGLE_HOTKEY_OPTIONS:
            mark = "*" if hk_id == cfg.report_hotkey else " "
            print(f"  {mark} {hk_id:15s} {label}")
        return 0
    cfg = Config.load()
    cfg.report_hotkey = args.hotkey
    cfg.save()
    _send_ipc(f"report_hotkey {args.hotkey}")
    print(f"Report key set to: {toggle_hotkey_label(args.hotkey)} ({args.hotkey})")
    return 0


def _cmd_reporting(args: argparse.Namespace) -> int:
    enabled = args.state == "on"
    cfg = Config.load()
    cfg.reporting_enabled = enabled
    cfg.save()
    _send_ipc(f"reporting {args.state}")
    print(f"Explicit hotkey report upload: {'ON' if enabled else 'OFF (local-only)'}")
    return 0


def _cmd_bool_setting(
    args: argparse.Namespace,
    attr: str,
    ipc_cmd: str,
    label: str,
) -> int:
    enabled = args.state == "on"
    cfg = Config.load()
    setattr(cfg, attr, enabled)
    cfg.save()
    _send_ipc(f"{ipc_cmd} {args.state}")
    print(f"{label}: {'ON' if enabled else 'OFF'}")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    note = " ".join(args.note).strip()
    ipc_cmd = f"report {note}" if note else "report"
    resp = _send_ipc(ipc_cmd)
    if resp is None:
        print("retype daemon is not running.", file=sys.stderr)
        return 1
    rep = resp.get("report") or {}
    rid = rep.get("id", "?")
    summary = rep.get("summary", "")
    print(f"Saved issue #{rid}: {summary}")
    if rep.get("note"):
        print(f"  Note: {rep['note']}")
    upload_status = rep.get("upload_status")
    if upload_status:
        if upload_status == "blocked_pii" and rep.get("pii_reasons"):
            reasons = ", ".join(str(r) for r in rep["pii_reasons"])
            print(f"  Upload: skipped (local privacy check: {reasons})")
        else:
            print(f"  Upload: {upload_status}")
    print(f"  File: {reports_path()}")
    return 0


def _cmd_reports(args: argparse.Namespace) -> int:
    action = getattr(args, "reports_action", None) or "list"
    if action == "list":
        items = load_reports()
        if not items:
            print(f"No saved reports in {reports_path()}")
            return 0
        print(f"Saved reports ({len(items)}) in {reports_path()}:")
        for r in items:
            print(format_report_summary_line(r))
        return 0
    if action == "show":
        items = load_reports()
        if not items:
            print("No saved reports.")
            return 1
        target_id = getattr(args, "id", None)
        if target_id is None:
            chosen = items[-1]
        else:
            chosen = next((r for r in items if r.get("id") == target_id), None)
        if chosen is None:
            print(f"Report #{target_id} not found.", file=sys.stderr)
            return 1
        print(format_report_detail(chosen))
        return 0
    if action == "note":
        note_text = " ".join(args.text).strip()
        target_id = getattr(args, "id", None)
        updated = annotate_report(note_text, report_id=target_id)
        if updated is None:
            print("No matching saved report found.", file=sys.stderr)
            return 1
        print(f"Updated report #{updated['id']} note: {updated['note']!r}")
        return 0
    if action == "clear":
        up_to = getattr(args, "up_to", None)
        removed = clear_reports(up_to_id=up_to)
        if up_to is not None:
            remaining = len(load_reports())
            print(f"Cleared {removed} report(s) up to #{up_to} ({remaining} remaining).")
        else:
            print(f"Cleared {removed} report(s).")
        return 0
    return 1


def _cmd_ignore(args: argparse.Namespace) -> int:
    for w in args.words:
        add_ignore_word(w)
        print(f"Added {w!r} to {config_dir() / 'ignore.txt'}")
    _send_ipc("reload")
    return 0


def _find_repo_dir() -> Optional[Path]:
    """Return the git checkout root containing this retype package, or None."""
    candidate = Path(__file__).resolve().parent.parent
    if (candidate / ".git").exists():
        return candidate
    return None


def _project_dependencies(repo_dir: Path) -> list[str]:
    fallback = ["numpy>=1.24", "wordfreq>=3.0"]
    pyproject = repo_dir / "pyproject.toml"
    if not pyproject.exists():
        return fallback
    try:
        import tomllib

        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        deps = data.get("project", {}).get("dependencies")
        if isinstance(deps, list) and deps and all(isinstance(d, str) for d in deps):
            return deps
    except Exception:
        pass
    return fallback


def _sync_dependencies(repo_dir: Path) -> bool:
    deps = _project_dependencies(repo_dir)
    uv = shutil.which("uv")
    in_venv = sys.prefix != sys.base_prefix
    if uv and in_venv:
        cmd = [uv, "pip", "install", "--python", sys.executable, *deps]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", *deps]
    print("Syncing Python dependencies...")
    res = subprocess.run(cmd, cwd=str(repo_dir))
    if res.returncode != 0:
        print(
            "Warning: failed to sync Python dependencies automatically.\n"
            f"Run manually: {' '.join(cmd)}",
            file=sys.stderr,
        )
        return False
    return True


def _cmd_update(args: argparse.Namespace) -> int:
    repo_dir = _find_repo_dir()
    if repo_dir is None:
        print(
            "Error: retype is not running from a git checkout.\n"
            "Download the latest installer from https://github.com/uriva/retype/releases/latest\n"
            "or update manually by re-cloning https://github.com/uriva/retype.git.",
            file=sys.stderr,
        )
        return 1

    git = shutil.which("git")
    if git is None:
        print("Error: 'git' is required for 'retype update'.", file=sys.stderr)
        return 1

    def _git(*git_args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [git, "-C", str(repo_dir), *git_args],
            capture_output=True,
            text=True,
        )

    br = _git("rev-parse", "--abbrev-ref", "HEAD")
    if br.returncode != 0:
        err = (br.stderr or br.stdout).strip()
        print(f"Error: failed to inspect git repository in {repo_dir}: {err}", file=sys.stderr)
        return 1
    branch = br.stdout.strip()

    head_res = _git("rev-parse", "HEAD")
    if head_res.returncode != 0:
        err = (head_res.stderr or head_res.stdout).strip()
        print(f"Error: failed to read current commit: {err}", file=sys.stderr)
        return 1
    before_full = head_res.stdout.strip()
    before_short = before_full[:7]

    if getattr(args, "check", False):
        fetch = _git("fetch", "--quiet")
        if fetch.returncode != 0:
            err = (fetch.stderr or fetch.stdout).strip()
            print(f"Error: 'git fetch' failed: {err}", file=sys.stderr)
            return 1
        up = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
        if up.returncode != 0:
            print(
                f"Error: no upstream tracking branch configured for {branch!r}.",
                file=sys.stderr,
            )
            return 1
        upstream = up.stdout.strip()
        log_res = _git("log", "--oneline", f"HEAD..{upstream}")
        commits = [ln for ln in log_res.stdout.splitlines() if ln.strip()]
        if not commits:
            print(f"retype is up to date ({branch} @ {before_short}).")
            return 0
        print(f"Update available ({len(commits)} new commit(s) on {upstream}):")
        for ln in commits[:10]:
            print(f"  {ln}")
        if len(commits) > 10:
            print(f"  ... and {len(commits) - 10} more")
        run_hint = "python -m retype update" if sys.platform == "win32" else "retype update"
        print(f"Run '{run_hint}' to update.")
        return 0

    st = _git("status", "--porcelain", "--untracked-files=no")
    if st.returncode == 0 and st.stdout.strip():
        print(
            f"Error: local uncommitted changes in {repo_dir}.\n"
            "Commit or stash them before running 'retype update'.",
            file=sys.stderr,
        )
        return 1

    print(f"Updating retype in {repo_dir} ({branch} @ {before_short})...")
    pull = _git("pull", "--ff-only")
    if pull.returncode != 0:
        err = (pull.stderr or pull.stdout).strip()
        print(f"Error: 'git pull --ff-only' failed:\n{err}", file=sys.stderr)
        return 1

    after_res = _git("rev-parse", "HEAD")
    after_full = after_res.stdout.strip() if after_res.returncode == 0 else before_full
    after_short = after_full[:7]

    if after_full == before_full:
        print(f"retype is already up to date ({branch} @ {after_short}).")
        return 0

    print(f"Updated retype: {before_short} -> {after_short}")
    log_res = _git("log", "--oneline", f"{before_full}..{after_full}")
    commits = [ln for ln in log_res.stdout.splitlines() if ln.strip()]
    for ln in commits[:10]:
        print(f"  {ln}")
    if len(commits) > 10:
        print(f"  ... and {len(commits) - 10} more")

    diff_res = _git("diff", "--name-only", before_full, after_full)
    changed_files = set(diff_res.stdout.splitlines()) if diff_res.returncode == 0 else set()

    if "pyproject.toml" in changed_files:
        _sync_dependencies(repo_dir)

    if getattr(args, "no_restart", False):
        return 0

    if sys.platform.startswith("linux"):
        if shutil.which("systemctl"):
            is_act = subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", "retype.service"]
            )
            if is_act.returncode == 0:
                rc = subprocess.call(["systemctl", "--user", "restart", "retype.service"])
                if rc == 0:
                    print("Restarted retype.service.")
                else:
                    print(
                        "Warning: failed to restart retype.service. Run: retype restart",
                        file=sys.stderr,
                    )
                    return rc
            elif _send_ipc("status") is not None:
                print("Restart your running 'retype run' process to apply the update.")
            else:
                print("Run 'retype start' or 'retype run' to launch the updated version.")
        elif _send_ipc("status") is not None:
            print("Restart your running 'retype run' process to apply the update.")
        else:
            print("Run 'retype run' to launch the updated version.")
        if "install.sh" in changed_files:
            print("Note: install.sh changed; re-run './install.sh' if service or udev rules need updating.")
    elif sys.platform == "darwin":
        if _send_ipc("status") is not None:
            print(
                "Restart your running 'retype run' process "
                "(Ctrl+C or menu bar -> Quit, then 'retype run') to apply the update."
            )
        else:
            print("Run 'retype run' to start the updated version.")
        if "install.sh" in changed_files:
            print("Note: install.sh changed; re-run './install.sh' if CLI setup needs updating.")
    else:
        print(
            "If retype is currently running, restart it "
            "(Ctrl+C or system tray -> Quit, then run 'python -m retype run') to apply the update."
        )

    return 0


def _cmd_systemd(action: str) -> int:
    if not sys.platform.startswith("linux"):
        print(
            f"'retype {action}' manages the Linux systemd service.\n"
            "On macOS/Windows, run in the foreground with: retype run",
            file=sys.stderr,
        )
        return 1
    if action == "logs":
        return subprocess.call(["journalctl", "--user", "-u", "retype.service", "-f", "-n", "40"])
    rc = subprocess.call(["systemctl", "--user", action, "retype.service"])
    if rc == 0 and action in ("start", "restart"):
        print("retype service is running.")
    elif rc == 0 and action == "stop":
        print("retype service stopped.")
    return rc


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 so Hebrew output works on Windows cp1252."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_utf8_stdio()
    from . import __version__

    parser = argparse.ArgumentParser(
        prog="retype",
        description="Automatic keyboard layout switcher (Linux, macOS, Windows).",
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_help = sub.add_parser("help", help="Show help for retype or a specific command")
    p_help.add_argument("topic", nargs="?", help="Command name to show help for")

    p_run = sub.add_parser("run", help="Run the daemon in the foreground")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Verbose debug logging")
    p_run.add_argument("--no-typos", action="store_true", help="Disable minor single-char typo fixes")
    p_run.add_argument("--no-tray", action="store_true", help="Run without taskbar / menu bar icon")

    p_test = sub.add_parser("test", help="Dry-run test the language detector on words")
    p_test.add_argument("text", help="Text to test (quote multiple words)")
    p_test.add_argument("-l", "--layout", choices=["us", "il"], default=None, help="Assume typed under this layout")

    sub.add_parser("status", help="Show running daemon status and recent switches")
    sub.add_parser("toggle", help="Pause or resume auto-switching")
    sub.add_parser("pause", aliases=["disable"], help="Pause auto-switching")
    sub.add_parser("resume", aliases=["activate", "enable"], help="Resume auto-switching")
    sub.add_parser("reload", help="Reload config and custom word lists")

    p_typos = sub.add_parser("typos", help="Enable or disable minor single-char typo fixes (opt-out)")
    p_typos.add_argument("state", choices=["on", "off"], help="Turn minor typo fixes on or off")

    hotkey_choices = [k for k, _ in TOGGLE_HOTKEY_OPTIONS] + ["list"]
    p_hk = sub.add_parser("hotkey", help="Customize the keyboard-only toggle key")
    p_hk.add_argument("hotkey", choices=hotkey_choices, help="Keyboard toggle key ID (or 'list')")

    p_rhk = sub.add_parser("report-hotkey", help="Customize the keyboard-only issue-capture key")
    p_rhk.add_argument("hotkey", choices=hotkey_choices, help="Keyboard report key ID (or 'list')")

    p_rping = sub.add_parser(
        "reporting",
        help="Enable or disable uploading sanitized snippets when you explicitly press the report key",
    )
    p_rping.add_argument("state", choices=["on", "off"], help="Turn explicit report uploads on or off (local-only)")

    p_arep = sub.add_parser(
        "auto-report",
        help="Opt in or out of automatic report capture on arrow-key + Backspace/Delete edits",
    )
    p_arep.add_argument("state", choices=["on", "off"], help="Turn auto-report on or off")

    p_rt = sub.add_parser("report-toast", help="Enable or disable toast notifications for manual report hotkey")
    p_rt.add_argument("state", choices=["on", "off"], help="Turn manual report toast on or off")

    p_at = sub.add_parser("auto-toast", help="Enable or disable toast notifications for automatic arrow-key reports")
    p_at.add_argument("state", choices=["on", "off"], help="Turn auto-report toast on or off")

    p_rep = sub.add_parser("report", help="Capture the last ~20s flight recorder as a local issue report")
    p_rep.add_argument("note", nargs="*", help="Optional note describing the issue")

    p_reps = sub.add_parser("reports", help="List, inspect, annotate, or clear saved local issue reports")
    rep_sub = p_reps.add_subparsers(dest="reports_action")
    rep_sub.add_parser("list", help="List saved issue reports")
    p_rep_show = rep_sub.add_parser("show", help="Show full details of a saved report (default: latest)")
    p_rep_show.add_argument("id", nargs="?", type=int, default=None, help="Report ID (defaults to latest)")
    p_rep_note = rep_sub.add_parser("note", help="Attach a note to the latest (or specified) report")
    p_rep_note.add_argument("text", nargs="+", help="Note text")
    p_rep_note.add_argument("--id", type=int, default=None, help="Report ID (defaults to latest)")
    p_rep_clear = rep_sub.add_parser("clear", help="Delete saved issue reports (all, or --up-to ID)")
    p_rep_clear.add_argument(
        "--up-to",
        type=int,
        default=None,
        help="Only remove reports with ID <= this value (preserves newer reports)",
    )

    p_ign = sub.add_parser("ignore", help="Never auto-switch the given word(s)")
    p_ign.add_argument("words", nargs="+", help="Word(s) to ignore")

    p_upd_chk = sub.add_parser(
        "updates",
        help="Enable or disable periodic anonymous update checks (once every 24h)",
    )
    p_upd_chk.add_argument("state", choices=["on", "off"], help="Turn periodic update checks on or off")

    p_upd = sub.add_parser("update", help="Pull the latest version from GitHub (and restart service on Linux)")
    p_upd.add_argument("--check", action="store_true", help="Check for available updates without modifying files")
    p_upd.add_argument("--no-restart", action="store_true", help="Do not restart the background service after updating")

    sub.add_parser("start", help="Start systemd user service")
    sub.add_parser("stop", help="Stop systemd user service")
    sub.add_parser("restart", help="Restart systemd user service")
    sub.add_parser("logs", help="Follow systemd user service logs")

    args = parser.parse_args(argv)
    cmd = args.command
    if cmd is None:
        parser.print_help()
        return 0
    if cmd == "help":
        topic = getattr(args, "topic", None)
        if topic:
            if topic in sub.choices:
                sub.choices[topic].print_help()
                return 0
            print(f"Unknown command: {topic}", file=sys.stderr)
            parser.print_help(sys.stderr)
            return 2
        parser.print_help()
        return 0
    if cmd == "run":
        return _cmd_run(args)
    if cmd == "test":
        return _cmd_test(args)
    if cmd == "status":
        return _cmd_status(args)
    if cmd in ("toggle", "pause", "disable", "resume", "activate", "enable", "reload"):
        ipc_cmd = {"disable": "pause", "activate": "resume", "enable": "resume"}.get(cmd, cmd)
        return _cmd_ipc(ipc_cmd)
    if cmd == "typos":
        return _cmd_typos(args)
    if cmd == "hotkey":
        return _cmd_hotkey(args)
    if cmd == "report-hotkey":
        return _cmd_report_hotkey(args)
    if cmd == "reporting":
        return _cmd_reporting(args)
    if cmd == "auto-report":
        return _cmd_bool_setting(args, "auto_report_on_edit", "auto_report", "Auto-report on arrow-key edits")
    if cmd == "report-toast":
        return _cmd_bool_setting(args, "report_toast", "report_toast", "Manual report toast")
    if cmd == "auto-toast":
        return _cmd_bool_setting(args, "auto_report_toast", "auto_toast", "Auto-report toast")
    if cmd == "report":
        return _cmd_report(args)
    if cmd == "reports":
        return _cmd_reports(args)
    if cmd == "ignore":
        return _cmd_ignore(args)
    if cmd == "updates":
        return _cmd_bool_setting(args, "check_updates", "updates", "Periodic update check")
    if cmd == "update":
        return _cmd_update(args)
    if cmd in ("start", "stop", "restart", "logs"):
        return _cmd_systemd(cmd)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
