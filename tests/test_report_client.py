"""Tests for local PII verification, contextual sentence extraction, explicit hotkey reporting,
zero background network calls, and the one-time usage report hint."""

from __future__ import annotations

import http.server
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from retype.config import Config, REPORT_HINT_CORRECTION_THRESHOLD, UsageState
from retype.daemon import RetypeDaemon
from retype.detector import LanguageDetector
from retype.input_io import RawKeyEvent
from retype.keycodes import KEY_RIGHTCTRL, KEY_SPACE, string_to_keystrokes
from retype.pii import check_pii, is_safe_to_upload
from retype.report_client import (
    DEFAULT_REPORT_ENDPOINT,
    REPORT_ENV_VAR,
    ReportUploadResult,
    build_report_payload,
    format_update_notification,
    prepare_report_upload,
    resolve_report_endpoint,
    submit_report,
    submit_report_async,
)
from retype.reports import extract_contextual_sentence, summarize_recent_decisions


class FakeLayoutManager:
    def __init__(self, initial: str = "us") -> None:
        self.current = initial
        self.sources = ["us", "il"]

    def get_current_layout(self) -> str:
        return self.current

    def get_sources(self) -> list[str]:
        return list(self.sources)

    def switch_to(self, layout: str, *_args, **_kwargs) -> bool:
        self.current = layout
        return True

    def preferred_switch_method(self) -> str:
        return "fake"


class FakeMonitor:
    is_passthrough = True
    keyboards: list = []
    pointers: list = []
    permission_errors: list = []

    def is_capslock_on(self) -> bool:
        return False

    def poll(self, timeout: float = 0.0):
        return [], False

    def read_nonblocking(self):
        return []

    def flush_pending(self) -> None:
        pass

    def close(self) -> None:
        pass


class FakeVirtualKeyboard:
    def __init__(self) -> None:
        self.ops: list = []

    def forward_raw(self, code: int, value: int) -> None:
        self.ops.append(("raw", code, value))

    def send_backspaces(self, count: int) -> None:
        self.ops.append(("bs", count))

    def send_switch_layout(self, *_args, **_kwargs) -> None:
        self.ops.append(("switch_layout",))

    def type_keystrokes(self, keystrokes) -> None:
        self.ops.append(("type", list(keystrokes)))

    def replay_keystrokes(self, keystrokes) -> None:
        self.ops.append(("replay", list(keystrokes)))

    def release_all_held(self) -> None:
        pass

    def close(self) -> None:
        pass


def _ev(code: int, value: int, timestamp: float) -> RawKeyEvent:
    return RawKeyEvent(code=code, value=value, timestamp=timestamp, is_pointer=False, device_name="fake-kbd")


def _type_word(daemon: RetypeDaemon, word: str, layout: str, t0: float = 100.0) -> float:
    from retype.keycodes import KEY_LEFTSHIFT

    keys = string_to_keystrokes(word, layout)
    assert keys is not None, f"unmappable {word!r} in {layout}"
    evs: list[RawKeyEvent] = []
    t = t0
    for ks in keys:
        if ks.shift:
            evs.append(_ev(KEY_LEFTSHIFT, 1, t))
            t += 0.01
        evs.append(_ev(ks.code, 1, t))
        t += 0.02
        evs.append(_ev(ks.code, 0, t))
        t += 0.01
        if ks.shift:
            evs.append(_ev(KEY_LEFTSHIFT, 0, t))
            t += 0.01
        t += 0.02
    evs.append(_ev(KEY_SPACE, 1, t))
    t += 0.02
    evs.append(_ev(KEY_SPACE, 0, t))
    daemon.process_events(evs)
    return t + 0.05


def _double_tap_rctrl(daemon: RetypeDaemon, t0: float) -> float:
    evs = [
        _ev(KEY_RIGHTCTRL, 1, t0),
        _ev(KEY_RIGHTCTRL, 0, t0 + 0.03),
        _ev(KEY_RIGHTCTRL, 1, t0 + 0.12),
        _ev(KEY_RIGHTCTRL, 0, t0 + 0.15),
    ]
    daemon.process_events(evs)
    return t0 + 0.2


class TestLocalPiiVerifier(unittest.TestCase):
    def test_true_positives_blocked(self) -> None:
        unsafe_samples = [
            ("email", "Please send it to alice.smith@example.com tomorrow"),
            ("email_il", "contact me at user+tag@company.co.il"),
            ("phone_intl", "Call me at +972-54-123-4567 later"),
            ("phone_us", "My number is +1 (415) 555-0199"),
            ("phone_il_mobile", "תתקשר אלי 052-1234567 בערב"),
            ("phone_il_mobile_plain", "my cell is 0541234567"),
            ("phone_il_landline", "office phone 03-5551234"),
            ("credit_card_visa", "card 4532-0151-1283-0366 expires soon"),
            ("credit_card_mc", "pay with 5425 2334 3010 9903"),
            ("israeli_id_ctx", "ת.ז 000000018 לשליחה"),
            ("israeli_id_plain", "number 123456782 here"),
            ("ssn", "my ssn is 123-45-6789"),
            ("ipv4", "ssh into 192.168.1.42 right now"),
            ("ipv6", "server address 2001:db8::1 is down"),
            ("url_query", "open https://app.example.com/reset?token=abc123"),
            ("url_auth", "connect https://admin:secret@example.com/panel"),
            ("api_key_openai", "export OPENAI_KEY=sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz123456"),
            ("api_key_gh", "token ghp_1234567890abcdefghijklmnopqrstuvwxyz"),
            ("api_key_aws", "AKIAIOSFODNN7EXAMPLE"),
            ("jwt", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"),
            ("bearer", "Authorization: Bearer super_secret_token_9911"),
            ("hex_secret", "deadbeef0123456789abcdef0123456789abcdef"),
            ("home_path_mac", "check /Users/uri/Documents/taxes.pdf"),
            ("home_path_linux", "edit /home/alice/.ssh/config"),
            ("home_path_win", r"open C:\Users\Uri\Desktop\passwords.txt"),
            ("iban_il", "transfer to IL620108000000099999999"),
            ("iban_gb", "account GB82 WEST 1234 5698 7654 32"),
            ("high_entropy_password", "my pass is P@ssw0rd!9xQ#2mZ"),
            ("high_entropy_token", "secret kX9$mP2!qL7@vN4#"),
            ("hebrew_password_is", "הסיסמה היא supersecret123"),
            ("hebrew_password_colon", "סיסמה: mypass123"),
        ]
        for label, text in unsafe_samples:
            with self.subTest(label=label, text=text):
                res = check_pii(text)
                self.assertFalse(res["safe"], f"Expected {label} to be blocked: {text!r}")
                self.assertTrue(res["reasons"], f"Expected non-empty reasons for {label}")
                self.assertFalse(is_safe_to_upload(text))

    def test_zero_false_positives_on_everyday_sentences(self) -> None:
        safe_samples = [
            "hello world this is a normal english sentence",
            "I typed akuo instead of שלום by mistake",
            "the word ,usv did not switch back to Hebrew",
            "Let's meet at 10:30 tomorrow in 2026",
            "I bought 3 apples for 15 dollars yesterday",
            "Can we review the pull request before 5pm?",
            "שלום מה נשמע היום בבוקר",
            "אני צריך לכתוב מייל חשוב בעבודה לפני הצהריים",
            "בוא נפגש בשעה 14:30 בתל אביב ליד הרכבת",
            "הקלדתי שלום אבל זה נשאר באנגלית",
            "Check out https://retype.uriv.me for installation docs",
            "See https://github.com/uriva/retype for details",
            "definately wroks teh quick brown fox",
            "order number 12345 arrived on time",
            "Python 3.12 runs smoothly on Ubuntu 24.04",
            "retype switched 'helo' to 'hello' automatically",
        ]
        for text in safe_samples:
            with self.subTest(text=text):
                res = check_pii(text)
                self.assertTrue(
                    res["safe"],
                    f"False positive on safe sentence {text!r}: reasons={res['reasons']}",
                )
                self.assertEqual(res["reasons"], [])


class TestContextualSentenceExtraction(unittest.TestCase):
    def test_extracts_english_hebrew_and_mixed_sentences(self) -> None:
        en_snap = {
            "current_layout": "us",
            "state": {
                "word_chain": [
                    {"layout": "us", "text": "this"},
                    {"layout": "us", "text": "word"},
                    {"layout": "us", "text": "did"},
                ],
                "word_buf_rendered": {"us": "not"},
            },
        }
        self.assertEqual(extract_contextual_sentence(en_snap), "this word did not")

        he_snap = {
            "current_layout": "il",
            "state": {
                "word_chain": [
                    {"layout": "il", "text": "שלום"},
                    {"layout": "il", "text": "מה"},
                ],
                "word_buf_rendered": {"il": "נשמע"},
            },
        }
        self.assertEqual(extract_contextual_sentence(he_snap), "שלום מה נשמע")

        mixed_snap = {
            "current_layout": "us",
            "state": {
                "word_chain": [
                    {"layout": "us", "text": "I"},
                    {"layout": "us", "text": "typed"},
                    {"layout": "us", "text": "akuo"},
                    {"layout": "il", "text": "שלום"},
                ],
                "word_buf_rendered": {},
            },
        }
        self.assertEqual(extract_contextual_sentence(mixed_snap), "I typed akuo שלום")

    def test_bounds_long_sentences_and_summarizes_decisions(self) -> None:
        long_chain = [{"layout": "us", "text": f"word{i}"} for i in range(40)]
        snap = {
            "current_layout": "us",
            "state": {"word_chain": long_chain, "word_buf_rendered": {}},
            "decisions": [
                {"kind": "switch", "from_text": "akuo", "to_text": "שלום", "reason": "lm"},
                {"kind": "keep", "from_text": "hello", "reason": "english"},
            ],
            "events": [{"t_rel": 0.1, "code": 30, "key": "A", "val": 1}],
        }
        sentence = extract_contextual_sentence(snap)
        self.assertLessEqual(len(sentence.split()), 20)
        self.assertLessEqual(len(sentence), 240)
        self.assertTrue(sentence.endswith("word39"))

        summary = summarize_recent_decisions(snap["decisions"])
        self.assertIn("akuo->שלום", summary)
        self.assertIn("switch", summary)
        self.assertIn("keep", summary)
        self.assertIn("hello", summary)

        payload = build_report_payload(snap)
        self.assertEqual(
            set(payload.keys()),
            {
                "app_version",
                "os",
                "layout",
                "sentence",
                "recent_decisions_summary",
                "pii_verified_local",
            },
        )
        self.assertNotIn("schema_version", payload)
        self.assertNotIn("events", payload)
        self.assertNotIn("decisions", payload)
        self.assertTrue(payload["pii_verified_local"])
        self.assertEqual(payload["layout"], "us")

        # Empty or invalid layout falls back to a valid backend layout code
        empty_layout_payload = build_report_payload(
            {"state": {"word_chain": [{"layout": "us", "text": "hello"}], "word_buf_rendered": {}}}
        )
        self.assertEqual(empty_layout_payload["layout"], "unknown")


class TestReportClientUpload(unittest.TestCase):
    def test_endpoint_resolution_order(self) -> None:
        self.assertEqual(DEFAULT_REPORT_ENDPOINT, "https://reports.retype.uriv.me/v1/report")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(REPORT_ENV_VAR, None)
            self.assertEqual(resolve_report_endpoint(""), DEFAULT_REPORT_ENDPOINT)
            self.assertEqual(
                resolve_report_endpoint("https://custom.example/report"),
                "https://custom.example/report",
            )
        with mock.patch.dict(os.environ, {REPORT_ENV_VAR: "https://env.example/report"}):
            self.assertEqual(
                resolve_report_endpoint("https://custom.example/report"),
                "https://env.example/report",
            )

    def test_blocks_pii_with_zero_network_calls(self) -> None:
        snap = {
            "current_layout": "us",
            "state": {
                "word_chain": [
                    {"layout": "us", "text": "email"},
                    {"layout": "us", "text": "uri@example.com"},
                ],
                "word_buf_rendered": {},
            },
            "decisions": [],
        }
        prep = prepare_report_upload(snap, reporting_enabled=True)
        self.assertFalse(prep.should_upload)
        self.assertEqual(prep.status, "blocked_pii")
        self.assertIn("email", prep.pii_reasons)

        # Defense-in-depth: direct submit_report and submit_report_async also refuse
        with mock.patch.object(urllib.request, "urlopen", side_effect=AssertionError("must not call network")):
            res = submit_report(
                {"sentence": "call me at 052-1234567", "recent_decisions_summary": ""},
                endpoint="https://example.invalid/report",
            )
            self.assertFalse(res.uploaded)
            self.assertEqual(res.status, "blocked_pii")

            done_results = []
            th = submit_report_async(
                {"sentence": "token ghp_1234567890abcdefghijklmnopqrstuvwxyz", "recent_decisions_summary": ""},
                endpoint="https://example.invalid/report",
                on_done=done_results.append,
            )
            self.assertIsNone(th)
            self.assertEqual(len(done_results), 1)
            self.assertEqual(done_results[0].status, "blocked_pii")

    def test_reporting_disabled_skips_upload(self) -> None:
        snap = {
            "current_layout": "us",
            "state": {"word_chain": [{"layout": "us", "text": "hello"}], "word_buf_rendered": {}},
            "decisions": [],
        }
        prep = prepare_report_upload(snap, reporting_enabled=False)
        self.assertFalse(prep.should_upload)
        self.assertEqual(prep.status, "disabled")

    def test_decision_summary_metadata_scores_do_not_false_positive_pii(self) -> None:
        snap = {
            "current_layout": "us",
            "state": {
                "word_chain": [
                    {"layout": "us", "text": "it"},
                    {"layout": "us", "text": "reports"},
                    {"layout": "us", "text": "the"},
                    {"layout": "us", "text": "econtextual"},
                ],
                "word_buf_rendered": {},
            },
            "decisions": [
                {
                    "kind": "mid_word_switch",
                    "from_layout": "us",
                    "to_layout": "il",
                    "from_text": "xkhj",
                    "to_text": "סליח",
                    "reason": "mid-word(Δ=+5.40, plm:-6.64->-3.07, z:2.4)",
                },
                {
                    "kind": "keep",
                    "from_layout": "us",
                    "to_layout": "us",
                    "from_text": "prompt2bot",
                    "to_text": "prompt2bot",
                    "reason": "keep",
                },
                {
                    "kind": "typo_fix",
                    "from_layout": "us",
                    "to_layout": "us",
                    "from_text": "teh",
                    "to_text": "the",
                    "reason": "typo:swap(z:3.0->7.7, Δlm:+1.37)",
                },
                {
                    "kind": "typo_fix",
                    "from_layout": "us",
                    "to_layout": "us",
                    "from_text": "plce for",
                    "to_text": "place for",
                    "reason": "typo:ctx(neural-tri, lp:-9.7, gain:+10.3)",
                },
            ],
        }
        prep = prepare_report_upload(snap, reporting_enabled=True)
        self.assertTrue(prep.should_upload, f"Unexpectedly blocked: {prep.status} {prep.pii_reasons}")
        self.assertEqual(prep.status, "ready")

        # Real secrets/passwords inside decision summaries MUST still be blocked
        for bad_summary, expected_reason in (
            ("keep[us]:P@ssw0rd!9xQ#2mZ; keep[us]:hello", "high_entropy_token"),
            ("typo_fix[us]:admin$2026!->admin$2026!(typo:swap(z:0.0->4.0))", "high_entropy_token"),
            ("keep[us]:alice@example.com", "email"),
        ):
            with self.subTest(bad_summary=bad_summary):
                res = submit_report(
                    {"sentence": "hello world", "recent_decisions_summary": bad_summary},
                    endpoint="https://example.invalid/report",
                )
                self.assertFalse(res.uploaded)
                self.assertEqual(res.status, "blocked_pii")
                self.assertIn(expected_reason, res.pii_reasons)

    def test_async_upload_posts_minimal_json_to_local_server(self) -> None:
        received: list[dict] = []

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                received.append(json.loads(raw.decode("utf-8")))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

            def log_message(self, fmt: str, *args) -> None:
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = server.server_address[1]
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        try:
            snap = {
                "current_layout": "us",
                "state": {
                    "word_chain": [
                        {"layout": "us", "text": "hello"},
                        {"layout": "us", "text": "akuo"},
                    ],
                    "word_buf_rendered": {},
                },
                "decisions": [{"kind": "keep", "from_text": "akuo", "reason": "test"}],
            }
            prep = prepare_report_upload(
                snap,
                reporting_enabled=True,
                config_endpoint=f"http://127.0.0.1:{port}/v1/report",
            )
            self.assertTrue(prep.should_upload)
            assert prep.payload is not None

            done = threading.Event()
            results = []

            def _on_done(r) -> None:
                results.append(r)
                done.set()

            th = submit_report_async(
                prep.payload,
                endpoint=prep.endpoint,
                timeout=3.0,
                on_done=_on_done,
            )
            self.assertIsNotNone(th)
            assert th is not None
            self.assertTrue(th.daemon)
            self.assertTrue(done.wait(timeout=3.0))
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].uploaded)
            self.assertEqual(results[0].http_status, 200)
            self.assertEqual(len(received), 1)
            self.assertEqual(
                set(received[0].keys()),
                {
                    "sentence",
                    "layout",
                    "app_version",
                    "os",
                    "recent_decisions_summary",
                    "pii_verified_local",
                },
            )
            self.assertEqual(received[0]["sentence"], "hello akuo")
            self.assertEqual(received[0]["layout"], "us")
            self.assertTrue(received[0]["pii_verified_local"])
            self.assertNotIn("events", received[0])
        finally:
            server.shutdown()
            server.server_close()


class TestDaemonZeroNetworkAndUsageHint(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.detector = LanguageDetector(min_word_length=2)

    def _make_daemon(
        self,
        tmpdir: str,
        *,
        reporting_enabled: bool = True,
        report_uploader=None,
        report_hint_threshold: int = REPORT_HINT_CORRECTION_THRESHOLD,
    ) -> tuple[RetypeDaemon, Path, Path]:
        cfg = Config(reporting_enabled=reporting_enabled)
        reports_file = Path(tmpdir) / "reports.jsonl"
        state_file = Path(tmpdir) / "state.json"
        daemon = RetypeDaemon(
            cfg,
            layout_mgr=FakeLayoutManager("us"),
            detector=self.detector,
            monitor=FakeMonitor(),
            vkbd=FakeVirtualKeyboard(),
            report_uploader=report_uploader,
            usage_state_path=state_file,
            report_hint_threshold=report_hint_threshold,
        )
        daemon._reports_path = reports_file
        return daemon, reports_file, state_file

    def test_zero_network_calls_during_normal_typing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon, _rep_path, _state_path = self._make_daemon(tmpdir)
            with mock.patch.object(
                urllib.request, "urlopen", side_effect=AssertionError("Normal typing must not touch network")
            ):
                t = _type_word(daemon, "hello", "us", t0=10.0)
                t = _type_word(daemon, "world", "us", t0=t)
                # Trigger a real layout switch from wrong-layout Hebrew typed in US
                t = _type_word(daemon, "akuo", "us", t0=t)
                self.assertEqual(daemon.layout_mgr.current, "il")
                self.assertGreaterEqual(daemon._switch_count, 1)

    def test_explicit_hotkey_uploads_safe_and_blocks_pii(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uploaded: list[tuple[dict, str]] = []
            daemon, rep_path, _ = self._make_daemon(
                tmpdir,
                reporting_enabled=True,
                report_uploader=lambda payload, ep: uploaded.append((payload, ep)),
            )
            t = _type_word(daemon, "hello", "us", t0=20.0)
            t = _type_word(daemon, "world", "us", t0=t)
            t = _double_tap_rctrl(daemon, t)

            self.assertEqual(len(uploaded), 1)
            payload, endpoint = uploaded[0]
            self.assertEqual(endpoint, DEFAULT_REPORT_ENDPOINT)
            self.assertEqual(payload["sentence"], "hello world")
            self.assertTrue(payload["pii_verified_local"])
            self.assertTrue(rep_path.is_file())

            # Now capture a report containing an email -> saved locally, NOT uploaded
            daemon._word_chain.clear()
            t = _type_word(daemon, "user@example.com", "us", t0=t + 1.0)
            rep = daemon.capture_issue_report(source="test")
            self.assertEqual(rep["upload_status"], "blocked_pii")
            self.assertIn("email", rep["pii_reasons"])
            self.assertEqual(len(uploaded), 1)  # Still only the first safe report!

    def test_explicit_hotkey_respects_reporting_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            uploaded: list = []
            daemon, rep_path, _ = self._make_daemon(
                tmpdir,
                reporting_enabled=False,
                report_uploader=lambda payload, ep: uploaded.append((payload, ep)),
            )
            _type_word(daemon, "hello", "us", t0=30.0)
            rep = daemon.capture_issue_report(source="test")
            self.assertEqual(rep["upload_status"], "disabled")
            self.assertEqual(uploaded, [])
            self.assertTrue(rep_path.is_file())

    def test_one_time_usage_hint_persists_across_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon, _, state_path = self._make_daemon(tmpdir, report_hint_threshold=3)
            notices: list[tuple[str, int]] = []
            daemon._notify = lambda msg, timeout_ms=1500: notices.append((msg, timeout_ms))

            daemon._record_correction_count()
            daemon._record_correction_count()
            self.assertEqual(notices, [])
            self.assertFalse(daemon._usage_state.report_hint_shown)

            # 3rd correction crosses threshold -> shows hint ONCE and persists state.json
            daemon._record_correction_count()
            self.assertEqual(len(notices), 1)
            self.assertIn("Right Ctrl", notices[0][0])
            self.assertTrue(daemon._usage_state.report_hint_shown)
            self.assertTrue(state_path.is_file())

            persisted = UsageState.load(state_path)
            self.assertTrue(persisted.report_hint_shown)
            self.assertEqual(persisted.correction_count, 3)

            # Subsequent corrections NEVER fire the hint again, but the all-time
            # correction counter keeps growing.
            daemon._record_correction_count()
            daemon._record_correction_count()
            self.assertEqual(len(notices), 1)
            self.assertEqual(daemon._usage_state.correction_count, 5)

            # Fresh daemon instance reading the same state.json NEVER fires again
            daemon2, _, _ = self._make_daemon(tmpdir, report_hint_threshold=3)
            notices2: list[tuple[str, int]] = []
            daemon2._notify = lambda msg, timeout_ms=1500: notices2.append((msg, timeout_ms))
            for _ in range(5):
                daemon2._record_correction_count()
            self.assertEqual(notices2, [])
            self.assertEqual(daemon2._usage_state.correction_count, 8)

    def test_headless_notification_silently_noops(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon, _, _ = self._make_daemon(tmpdir)
            with mock.patch.dict(os.environ, {}, clear=True):
                # Should not raise in headless/CI environments
                daemon._send_notification("test notification")

    def test_outdated_version_http_426_parses_and_prompts_user_to_update(self) -> None:
        class _OutdatedHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                body = json.dumps({
                    "ok": False,
                    "status": "outdated_version",
                    "error": "outdated_version",
                    "current_version": "0.1.0",
                    "latest_version": "0.2.0",
                    "release_url": "https://github.com/uriva/retype/releases/tag/v0.2.0",
                    "download_url": "https://retype.uriv.me",
                    "message": "Please update retype to 0.2.0 before reporting — this issue may already be fixed.",
                }).encode("utf-8")
                self.send_response(426)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), _OutdatedHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1/report"
            res = submit_report(
                {
                    "sentence": "this typo was missed",
                    "layout": "us",
                    "app_version": "0.1.0",
                    "os": "linux",
                    "recent_decisions_summary": "",
                },
                endpoint=endpoint,
                timeout=3.0,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertFalse(res.uploaded)
        self.assertEqual(res.status, "outdated_version")
        self.assertEqual(res.http_status, 426)
        self.assertEqual(res.latest_version, "0.2.0")
        self.assertEqual(res.download_url, "https://retype.uriv.me")

        installer_msg = format_update_notification(res, current_version="0.1.0", frozen=True)
        self.assertIn("0.2.0", installer_msg)
        self.assertIn("https://retype.uriv.me", installer_msg)

        git_msg = format_update_notification(
            res, current_version="0.1.0", frozen=False, platform_str="linux"
        )
        self.assertIn("retype update", git_msg)

        win_git_msg = format_update_notification(
            res, current_version="0.1.0", frozen=False, platform_str="win32"
        )
        self.assertIn("python -m retype update", win_git_msg)

        with tempfile.TemporaryDirectory() as tmpdir:
            notices: list[tuple[str, int]] = []
            daemon, _, _ = self._make_daemon(tmpdir, reporting_enabled=True)
            daemon._notify = lambda msg, timeout_ms=1500: notices.append((msg, timeout_ms))
            daemon._on_report_upload_done(res)
            self.assertEqual(len(notices), 1)
            self.assertIn("0.2.0", notices[0][0])
            self.assertGreaterEqual(notices[0][1], 5000)


if __name__ == "__main__":
    unittest.main()
