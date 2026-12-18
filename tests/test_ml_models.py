"""Regression & zero-FP safety tests for the generalizing ML typo & contextual LM stack:
- Physical keyboard-aware DP aligner & SkipBigramIndex (`retype.keyboard_align`)
- Pillar 1: NoisyChannelTypoEngine + TypoMLP (`retype.typo_model`, `models/typo_mlp_{en,he}.npz`)
- Pillar 2: ContextGRULM + ContextTypoResolver (`retype.context_lm`, `models/ctx_lm_{en,he}.npz`)
"""

from __future__ import annotations

import unittest
from pathlib import Path

from retype.config import Config
from retype.context_lm import ContextGRULM
from retype.daemon import RetypeDaemon
from retype.detector import LanguageDetector
from retype.keycodes import string_to_keystrokes
from retype.keyboard_align import keyboard_align
from tests.test_daemon import SimulatedPassthroughDesktop, _tap_keystrokes


class TestMLModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.det = LanguageDetector(min_word_length=2)

    def test_models_loaded_and_model_info(self) -> None:
        info = self.det.model_info
        self.assertIn("CharGRU-LM", info)
        self.assertIn("TypoMLP(en,he)", info)
        self.assertIn("ContextGRU-LM(en,he)", info)
        self.assertIn("us", self.det._typo_engines)
        self.assertIn("il", self.det._typo_engines)
        self.assertIn("us", self.det._ctx_resolvers)
        self.assertIn("il", self.det._ctx_resolvers)

    def test_keyboard_align_physical_costs(self) -> None:
        # Cross-hand rollover swap is cheaper than far substitution
        al_xh = keyboard_align("pxiel", "pixel", "us")
        self.assertEqual(al_xh.swap_xhand, 1)
        self.assertAlmostEqual(al_xh.cost, 0.42, places=2)

        # Doubly-adjacent Hebrew graze ('מחצחיק' -> 'מצחיק') is very cheap
        al_he = keyboard_align("מחצחיק", "מצחיק", "il")
        self.assertEqual(al_he.ins_dbl_adj, 1)
        self.assertAlmostEqual(al_he.cost, 0.38, places=2)

        # 3-char cyclic rollover ('emila' -> 'email')
        al_rot = keyboard_align("emila", "email", "us")
        self.assertEqual(al_rot.rot3_cnt, 1)
        self.assertAlmostEqual(al_rot.cost, 0.92, places=2)

        # Multi-edit DL=4 ('usbortiidnate' -> 'subordinate') decomposes cleanly
        al_multi = keyboard_align("usbortiidnate", "subordinate", "us")
        self.assertLessEqual(al_multi.cost, 2.3)

    def test_pillar1_typo_mlp_generalization_and_zero_fp_safety(self) -> None:
        eng_en = self.det._typo_engines["us"]
        eng_he = self.det._typo_engines["il"]

        # Positive zero-shot generalization (EN & HE multi-edit and single-edit)
        for typ, exp in [
            ("usbortiidnate", "subordinate"),
            ("unfortuante", "unfortunate"),
            ("comprehesnive", "comprehensive"),
            ("enconmiscs", "economics"),
            ("epxerienmt", "experiment"),
            ("menaingulf", "meaningful"),
            ("usnderstsand", "understand"),
            ("retnetion", "retention"),
        ]:
            pred = eng_en.suggest(typ)
            self.assertIsNotNone(pred, f"Expected Pillar 1 EN fix for {typ!r}")
            self.assertEqual(pred.target, exp)

        for typ, exp in [
            ("מחצחיק", "מצחיק"),
            ("אופטעימיזציה", "אופטימיזציה"),
        ]:
            pred = eng_he.suggest(typ)
            self.assertIsNotNone(pred, f"Expected Pillar 1 HE fix for {typ!r}")
            self.assertEqual(pred.target, exp)

        # Strict negative safety: real words, rare dict words, C/POSIX prefixes,
        # productive morphology, missing-space compounds, filenames, Title/UPPER
        for safe_en in (
            "subordinate", "economics", "wrier", "ctime", "fstat", "fclose",
            "fgets", "epoll", "ebook", "iphone", "justadded", "untested",
            "duckdb", "instantdb", "dmoe", "tewx", "emila",
        ):
            self.assertIsNone(
                eng_en.suggest(safe_en),
                f"False positive Pillar 1 EN fix on {safe_en!r}",
            )

        for safe_det in ("Usbortiidnate", "USBORTIIDNATE", "usbortiidnate.py", "Enconmiscs"):
            self.assertIsNone(
                self.det.suggest_minor_typo(string_to_keystrokes(safe_det, "us"), "us"),
                f"False positive detector ML fix on {safe_det!r}",
            )

        for safe_he in ("מצחיק", "אופטימיזציה", "כוחלכם", "והתפקיד", "שלומך"):
            self.assertIsNone(
                eng_he.suggest(safe_he),
                f"False positive Pillar 1 HE fix on {safe_he!r}",
            )

    def test_pillar2_context_lm_oov_and_trigram_generalization_and_safety(self) -> None:
        # Mode A (OOV + left context): generalizes beyond single-word hardcoded lists
        # (note: 'comcics', 'priavaacyt', and 'thiguoght' were pruned from _EN_CTX_AFTER_PREV)
        for prev_w, typ, exp in [
            ("the", "comcics", "comics"),
            ("a", "comcics", "comics"),
            ("a", "priavaacyt", "privacy"),
            ("i", "thiguoght", "thought"),
            ("we", "thiguoght", "thought"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_w, "us"),
                string_to_keystrokes(typ, "us"),
                "us",
            )
            self.assertIsNotNone(res, f"Expected neural OOV context fix for '{prev_w} {typ}'")
            self.assertEqual(res[0].to_text, exp)
            self.assertFalse(res[1])

        # Hebrew Mode A generalization ('רוצה תשגיד' -> 'שתגיד')
        res_he = self.det.suggest_context_typo(
            string_to_keystrokes("רוצה", "il"),
            string_to_keystrokes("תשגיד", "il"),
            "il",
        )
        self.assertIsNotNone(res_he)
        self.assertEqual(res_he[0].to_text, "שתגיד")
        self.assertFalse(res_he[1])

        # Mode A negative safety: real words, C/POSIX prefixes, Title-Case, punctuated prev, ambiguous 4-5 char
        for prev_w, safe_w in [
            ("other", "wrier"),
            ("calc", "ctime"),
            ("of", "fstat"),
            ("the", "eheader"),
            ("a", "dmoe"),
            ("for", "tewx"),
            ("hi", "emila"),
            ("to", "emila"),
            ("the", "Comcics"),
            ("a", "Priavaacyt"),
            ("we,", "thiguoght"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_w, "us"),
                    string_to_keystrokes(safe_w, "us"),
                    "us",
                ),
                f"False positive Mode A context fix on '{prev_w} {safe_w}'",
            )

        # Mode B (Real-word 3-6 char trigram swaps/grazes) on UNSEEN English & Hebrew phrases
        for p0, p1, p2, exp_p1 in [
            ("where", "ware", "you", "are"),
            ("they", "ware", "going", "are"),
            ("want", "top", "go", "to"),
            ("need", "top", "fix", "to"),
        ]:
            res_t = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(p0, "us"),
                string_to_keystrokes(p1, "us"),
                string_to_keystrokes(p2, "us"),
                "us",
            )
            self.assertIsNotNone(res_t, f"Expected neural trigram fix for '{p0} {p1} {p2}'")
            self.assertEqual(res_t[0].to_text, f"{exp_p1} {p2}")
            self.assertEqual(res_t[1], 1)

        res_he_tri = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("הוא", "il"),
            string_to_keystrokes("במאת", "il"),
            string_to_keystrokes("לא", "il"),
            "il",
        )
        self.assertIsNotNone(res_he_tri)
        self.assertEqual(res_he_tri[0].to_text, "באמת לא")

        # Mode B negative safety: valid English & Hebrew real-word phrases stay untouched
        for p0, p1, p2 in [
            ("kitchen", "ware", "today"),
            ("the", "top", "of"),
            ("on", "top", "of"),
            ("go", "top", "it"),
            ("a", "coed", "dorm"),
            ("need", "ot", "pay"),
            ("where", "Ware", "you"),
            ("where,", "ware", "you"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "us"),
                    string_to_keystrokes(p1, "us"),
                    string_to_keystrokes(p2, "us"),
                    "us",
                ),
                f"False positive Mode B trigram fix on '{p0} {p1} {p2}'",
            )

        for p0, p1, p2 in [
            ("לסיעה", "לש", "הוא"),
            ("לסיעה", "לש", "יש"),
            ("הוא", "לש", "בצק"),
            ("אתם", "תקפידו", "על"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "il"),
                    string_to_keystrokes(p1, "il"),
                    string_to_keystrokes(p2, "il"),
                    "il",
                ),
                f"False positive HE Mode B trigram fix on '{p0} {p1} {p2}'",
            )

    def test_daemon_passthrough_unseen_neural_context_and_safety(self) -> None:
        # Unseen real-word contextual fixes via full daemon replay with multi-word context
        for typed_phrase, expected in [
            ("where ware you", "where are you "),
            ("i want top go", "i want to go "),
            ("we need top fix", "we need to fix "),
            ("we thiguoght: maybe", "we thought: maybe "),
            ("this is enconmiscs", "this is economics "),
            # Safety: real phrases stay untouched
            ("buy kitchen ware today", "buy kitchen ware today "),
            ("at the top of", "at the top of "),
            ("need ot pay", "need ot pay "),
        ]:
            desktop = SimulatedPassthroughDesktop(initial_layout="us")
            cfg = Config(
                enabled=True,
                layouts=["us", "il"],
                min_word_length=2,
                key_delay_ms=0.0,
                pre_delete_settle_ms=0.0,
                switch_settle_ms=0.0,
                switch_timeout_ms=100.0,
            )
            self.det.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.det,
                monitor=desktop,
                vkbd=desktop,
            )
            for w in typed_phrase.split(" "):
                daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(desktop.text, expected, f"Replay mismatch for {typed_phrase!r}")

    def test_ml_leading_echo_hebrew_and_web_noise_context(self) -> None:
        # Leading anticipatory echo alignment fix: single leading echo -> dl_ops=1, ins_echo=1
        al_he = keyboard_align("מבאמת", "באמת", "il")
        self.assertEqual(al_he.dl_ops, 1)
        self.assertEqual(al_he.ins_echo, 1)
        self.assertAlmostEqual(al_he.cost, 0.68, places=2)
        # Never stack two leading anticipatory echoes ('nelines' -> 'lines' stays ins_far=1)
        al_ne = keyboard_align("nelines", "lines", "us")
        self.assertGreater(al_ne.ins_far, 0)

        # Hebrew OOV double-proclitic anticipatory echo resolved by ContextGRU-LM ('איזה מגניב זה מבאמת' -> 'באמת')
        res_he = self.det.suggest_context_typo(
            string_to_keystrokes("זה", "il"),
            string_to_keystrokes("מבאמת", "il"),
            "il",
            prev_context_words=("איזה", "מגניב"),
        )
        self.assertIsNotNone(res_he)
        self.assertEqual(res_he[0].to_text, "באמת")
        self.assertFalse(res_he[1])

        # Safety: real Hebrew מ+ב nouns/forms stay untouched
        for prev_he, word_he in [
            (["אני", "חוזר"], "מברלין"),
            (["זה", "מגיע"], "מבלוג"),
            (["הודעה", "חדשה"], "מבוט"),
            (["הוא", "יצא"], "מבניין"),
            (["התוצאה"], "מבדיקה"),
            (["לקחתי", "כסף"], "מבנק"),
            (["זה", "מגיע"], "מבחוץ"),
        ]:
            self.assertIsNone(
                self.det._ctx_resolvers["il"].resolve_oov(prev_he, word_he),
                f"False positive HE context fix on {prev_he} + {word_he}",
            )

        # English web-noise (0 < cur_z <= 1.9) contextual omission/swap recovery
        for prev_en, typo_en, exp_en in [
            (["or", "for", "personal"], "assitance", "assistance"),
            (["is", "your"], "responsibilty", "responsibility"),
            (["at", "the"], "univeristy", "university"),
            (["are", "very"], "differnt", "different"),
        ]:
            res_en = self.det.suggest_context_typo(
                string_to_keystrokes(prev_en[-1], "us"),
                string_to_keystrokes(typo_en, "us"),
                "us",
                prev_context_words=tuple(prev_en[:-1]),
            )
            self.assertIsNotNone(res_en, f"Expected web-noise ctx fix for {prev_en} + {typo_en!r}")
            self.assertEqual(res_en[0].to_text, exp_en)
            self.assertFalse(res_en[1])

        # Safety: rare real English words & Title/UPPER variants stay untouched
        for prev_s, safe_w in [
            (["for", "personal"], "Assitance"),
            (["for", "personal"], "ASSITANCE"),
            (["the", "wooden"], "mullion"),
            (["a", "political"], "expedience"),
            (["the", "sharp"], "parries"),
            (["for", "his"], "glowers"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s[-1], "us"),
                    string_to_keystrokes(safe_w, "us"),
                    "us",
                    prev_context_words=tuple(prev_s[:-1]),
                ),
                f"False positive web-noise ctx fix on {prev_s} + {safe_w!r}",
            )

        # Mode B trigram web-noise omission recovery ('humans shoud be' -> 'should be', 'he woud come' -> 'would come')
        for prev_t, mid_t, nxt_t, exp_t in [
            (["happened", "that", "humans"], "shoud", "be", "should be"),
            (["i", "think", "we"], "shoud", "go", "should go"),
            (["he", "said", "he"], "woud", "come", "would come"),
            (["if", "you"], "coud", "help", "could help"),
        ]:
            res_t = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(prev_t[-1], "us"),
                string_to_keystrokes(mid_t, "us"),
                string_to_keystrokes(nxt_t, "us"),
                "us",
                prev_context_words=tuple(prev_t[:-1]),
            )
            self.assertIsNotNone(res_t, f"Expected Mode B trigram omit fix on {prev_t[-2:]} {mid_t!r} {nxt_t!r}")
            self.assertEqual(res_t[0].to_text, exp_t)

    def test_ml_leading_echo_en_missing_space_and_ctx_space_shift(self) -> None:
        # Mode A English leading anticipatory-echo recovery ('feed ninto' -> 'into', 'retype is foff' -> 'off')
        for prev_en, typo_en, exp_en in [
            (["one", "thing", "does", "feed"], "ninto", "into"),
            (["off", "if", "retype", "is"], "foff", "off"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_en[-1], "us"),
                string_to_keystrokes(typo_en, "us"),
                "us",
                prev_context_words=tuple(prev_en[:-1]),
            )
            self.assertIsNotNone(res, f"Expected leading-echo ctx fix for {prev_en} + {typo_en!r}")
            self.assertEqual(res[0].to_text, exp_en)
            self.assertFalse(res[1])

        # Safety: C/POSIX/Unix/Title identifiers with leading letters must stay untouched
        for prev_s, safe_w in [
            (["call", "the"], "eheader"),
            (["call", "the"], "fstat"),
            (["use", "the"], "fread"),
            (["run", "the"], "tput"),
            (["run", "the"], "tset"),
            (["run", "the"], "tsort"),
            (["read", "from"], "nlink"),
            (["retype", "is"], "Foff"),
            (["does", "feed"], "Ninto"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s[-1], "us"),
                    string_to_keystrokes(safe_w, "us"),
                    "us",
                    prev_context_words=tuple(prev_s[:-1]),
                ),
                f"False positive leading-echo ctx fix on {prev_s} + {safe_w!r}",
            )

        # Missing-space splits: 'than' compounds and severe 4+ char leading-'a' merges
        for raw_ms, exp_ms in [
            ("ratherthan", "rather than"),
            ("morethan", "more than"),
            ("greaterthan", "greater than"),
            ("otherthan", "other than"),
            ("afew", "a few"),
        ]:
            res_ms = self.det.suggest_missing_space_typo(string_to_keystrokes(raw_ms, "us"), "us")
            self.assertIsNotNone(res_ms, f"Expected missing-space split for {raw_ms!r}")
            self.assertEqual(res_ms.to_text, exp_ms)

        for safe_ms in (
            "Jonathan", "Nathan", "Ethan", "Manthan", "manthan", "Ratherthan",
            "afar", "asleep", "alone", "alive", "ahead", "asee", "Afew", "anew", "away", "awry",
        ):
            self.assertIsNone(
                self.det.suggest_missing_space_typo(string_to_keystrokes(safe_ms, "us"), "us"),
                f"False positive missing-space split on {safe_ms!r}",
            )

        # Mode C contextual space-shift ('when i twas' -> 'when it was') + safety
        res_ss = self.det.suggest_space_shift_typo(
            string_to_keystrokes("i", "us"),
            string_to_keystrokes("twas", "us"),
            "us",
            prev_context_words=("times", "when"),
        )
        self.assertIsNotNone(res_ss)
        self.assertEqual(res_ss.to_text, "it was")

        for prev_ss, w1, w2 in [
            (("when",), "i", "tare"),
            (("so",), "i", "sand"),
            (("don't",), "i", "nit"),
            (("when",), "I", "twas"),
            (("christmas", "eve"), "twas", "the"),
        ]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev_ss,
                ),
                f"False positive contextual space-shift on {prev_ss} + {w1!r} {w2!r}",
            )

        # End-to-end daemon passthrough replay of reported sentences
        for typed_phrase, expected in [
            ("one thing does feed ninto it", "one thing does feed into it "),
            ("it's a symptom ratherthan a core", "it's a symptom rather than a core "),
            (
                "reporting should be off if retype is foff (i accidentally reported afew times when i twas off)",
                "reporting should be off if retype is off (i accidentally reported a few times when it was off) ",
            ),
        ]:
            desktop = SimulatedPassthroughDesktop(initial_layout="us")
            cfg = Config(
                enabled=True,
                layouts=["us", "il"],
                min_word_length=2,
                key_delay_ms=0.0,
                pre_delete_settle_ms=0.0,
                switch_settle_ms=0.0,
                switch_timeout_ms=100.0,
            )
            self.det.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.det,
                monitor=desktop,
                vkbd=desktop,
            )
            for w in typed_phrase.split(" "):
                daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(desktop.text, expected, f"Replay mismatch for {typed_phrase!r}")

    def test_ml_post_swap_graze_webnoise_trigram_he_sofit_and_il_us_switch(self) -> None:
        # 1) Post-swap physical adjacency in keyboard_align ('עכישדו' -> 'עכשיו':
        #    'יש'<->'שי' rollover + adjacent 'ד' graze next to 'ש', not ins_far)
        al_ach = keyboard_align("עכישדו", "עכשיו", "il")
        self.assertEqual(al_ach.dl_ops, 2)
        self.assertEqual(al_ach.swap_xhand, 1)
        self.assertEqual(al_ach.ins_adj, 1)
        self.assertEqual(al_ach.ins_far, 0)
        self.assertLessEqual(al_ach.cost, 1.05)

        # HE Mode A 2-edit swap + adjacent graze recovery
        res_ach = self.det.suggest_context_typo(
            string_to_keystrokes("חברים", "il"),
            string_to_keystrokes("עכישדו", "il"),
            "il",
            prev_context_words=("היי",),
        )
        self.assertIsNotNone(res_ach)
        self.assertEqual(res_ach[0].to_text, "עכשיו")
        self.assertFalse(res_ach[1])

        # 2) SkipBigramIndex balanced retrieval: low-zipf DL=1 neighbors must not starve high-zipf DL=2
        cands_vene = [w for w, _ in self.det._typo_engines["us"].index.retrieve("vene", top_k=14)]
        self.assertIn("even", cands_vene)

        # 3) Mode B bilingual web-noise trigram: EN 2-swap anagram ('vene'->'even') & HE graze ('שלתא'->'שלא')
        res_vene = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("shortcuts", "us"),
            string_to_keystrokes("vene", "us"),
            string_to_keystrokes("if", "us"),
            "us",
            prev_context_words=("you", "hit", "keyboard"),
        )
        self.assertIsNotNone(res_vene)
        self.assertEqual(res_vene[0].to_text, "even if")
        self.assertEqual(res_vene[1], 1)

        res_shelo = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("לך", "il"),
            string_to_keystrokes("שלתא", "il"),
            string_to_keystrokes("תהיה", "il"),
            "il",
            prev_context_words=("מטומטם", "אמרתי"),
        )
        self.assertIsNotNone(res_shelo)
        self.assertEqual(res_shelo[0].to_text, "שלא תהיה")
        self.assertEqual(res_shelo[1], 1)

        # Safety: Title/punctuated/non-matching contexts stay untouched
        for prev_s, p0, p1, p2 in [
            (("you", "hit", "keyboard"), "shortcuts", "Vene", "if"),
            (("you", "hit", "keyboard"), "shortcuts,", "vene", "if"),
            (("visited", "the"), "city", "vene", "in"),
            (("glass",), "ceramic", "frits", "are"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "us"),
                    string_to_keystrokes(p1, "us"),
                    string_to_keystrokes(p2, "us"),
                    "us",
                    prev_context_words=prev_s,
                ),
                f"False positive EN trigram on {prev_s} {p0!r} {p1!r} {p2!r}",
            )

        for prev_h, p0, p1, p2 in [
            (("מטומטם", "אמרתי"), "לך,", "שלתא", "תהיה"),
            (("היא", "כתבה"), "על", "דלתא", "גדולה"),
            (("היא", "אמרה"), "שזה", "מלתא", "טובה"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(p0, "il"),
                    string_to_keystrokes(p1, "il"),
                    string_to_keystrokes(p2, "il"),
                    "il",
                    prev_context_words=prev_h,
                ),
                f"False positive HE trigram on {prev_h} {p0!r} {p1!r} {p2!r}",
            )

        # 4) Hebrew accidental space before standalone final-form sofit letter ('מתק ן' -> 'מתקן')
        for a, b, exp in [("מתק", "ן", "מתקן"), ("שלו", "ם", "שלום"), ("כא", "ן", "כאן"), ("דר", "ך", "דרך")]:
            res_sf = self.det.suggest_space_shift_typo(
                string_to_keystrokes(a, "il"),
                string_to_keystrokes(b, "il"),
                "il",
            )
            self.assertIsNotNone(res_sf, f"Expected HE sofit merge on {a!r} {b!r}")
            self.assertEqual(res_sf.to_text, exp)

        for a, b in [("האות", "ן"), ("האות", "ם"), ("שלום", "ם"), ("כאן", "ן"), ("מתק", "ה")]:
            self.assertIsNone(
                self.det.suggest_space_shift_typo(
                    string_to_keystrokes(a, "il"),
                    string_to_keystrokes(b, "il"),
                    "il",
                ),
                f"False positive HE sofit merge on {a!r} {b!r}",
            )

        # 5) Mid-Hebrew IL -> US switch for clean 6+ char English words ('רקאטפק' -> 'retype', 'שואםד\'ןאבי' -> 'autoswitch')
        for il_raw, en_exp in [("רקאטפק", "retype"), ("שואםד'ןאבי", "autoswitch")]:
            dec = self.det.detect(string_to_keystrokes(il_raw, "il"), "il", ["us", "il"], context_words=2)
            self.assertIsNotNone(dec, f"Expected mid-sentence IL->US switch on {il_raw!r} -> {en_exp!r}")
            self.assertEqual(dec.to_layout, "us")
            self.assertEqual(dec.to_text, en_exp)
        # Safety: valid Hebrew words & plausible OOV Hebrew typos must not switch mid-sentence
        for he_safe in ("חברים", "שגיאות", "וטעויות", "הקלדה", "הקרעק"):
            self.assertIsNone(
                self.det.detect(string_to_keystrokes(he_safe, "il"), "il", ["us", "il"], context_words=2),
                f"False positive mid-sentence IL->US switch on {he_safe!r}",
            )

        # 6) End-to-end daemon passthrough replays of reports #13, #14, #15
        for lay, typed_phrase, expected in [
            ("il", "היי חברים עכישדו מתק ן שגיאות", "היי חברים עכשיו מתקן שגיאות "),
            ("us", "you hit keyboard shortcuts vene if youre on hebrew", "you hit keyboard shortcuts even if youre on hebrew "),
            ("il", "מטומטם אמרתי לך שלתא תהיה בעיה", "מטומטם אמרתי לך שלא תהיה בעיה "),
        ]:
            desktop = SimulatedPassthroughDesktop(initial_layout=lay)
            cfg = Config(
                enabled=True,
                layouts=["us", "il"],
                min_word_length=2,
                key_delay_ms=0.0,
                pre_delete_settle_ms=0.0,
                switch_settle_ms=0.0,
                switch_timeout_ms=100.0,
            )
            self.det.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.det,
                monitor=desktop,
                vkbd=desktop,
            )
            for w in typed_phrase.split(" "):
                daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, lay), trailing_space=True))
            self.assertEqual(desktop.text, expected, f"Replay mismatch for {typed_phrase!r}")

    def test_ml_hebrew_webnoise_single_swap_mode_a(self) -> None:
        """Mode A Hebrew web-noise single adjacent-swap disambiguation (e.g. 'לכום' -> 'כלום')."""
        res_he = self.det._ctx_resolvers["il"]
        for prev, typed, exp in [
            (["ליטרלי", "לא", "מוכן", "לעשות"], "לכום", "כלום"),
            (["הוא", "אמר", "לי"], "אשני", "שאני"),
            (["זה", "אמור"], "הליות", "להיות"),
            (["כל"], "הנאשים", "האנשים"),
            (["המצב", "השתנה"], "בעקובת", "בעקבות"),
        ]:
            sug = res_he.resolve_oov(prev, typed)
            self.assertIsNotNone(sug, f"Expected Mode A HE web-noise swap for {prev} + {typed!r}")
            self.assertEqual(sug.target, exp)

        # Safety: rare real Hebrew words, gershayim/quote tokens, and other-layout words abstain
        for prev, safe in [
            (["זו", "הייתה"], "אמורת"),
            (["כאב"], "שינם"),
            (["האותיות"], "היודים"),
            (["אנרגיה"], "צבורה"),
            (["הבניין", "כולו"], "רושת"),
            (["אני", "לא"], "שעיתי"),
            (["יש", "שלט", "על", "בנין"], "גרנל"),
            (["ששחקו", "את", "ראשי"], "הקמרים"),
            (["הוא", "אמר"], 'אב"ל'),
            (["הוא", "אמר"], "ש'לא"),
        ]:
            self.assertIsNone(
                res_he.resolve_oov(prev, safe),
                f"False positive Mode A HE web-noise swap on {prev} + {safe!r}",
            )
        # Cross-layout safety: high other_layout_zipf must abstain
        self.assertIsNone(
            res_he.resolve_oov(["ליטרלי", "לא", "מוכן", "לעשות"], "לכום", other_layout_zipf=3.0)
        )

    def test_ml_us_uk_spelling_twin_dedup_and_safety(self) -> None:
        """Report #2 (Dec 10 17:15): NoisyChannelTypoEngine must not treat a strictly
        worse-aligned US/UK -ize/-ise spelling twin ('monetisation') as a competing
        lexical candidate against 'monetization', recovering multi-edit typos like
        'moentiatzation' -> 'monetization' while keeping British spellings untouched."""
        from retype.typo_model import is_us_uk_spelling_twin

        self.assertTrue(is_us_uk_spelling_twin("monetization", "monetisation"))
        self.assertTrue(is_us_uk_spelling_twin("personalization", "personalisation"))
        self.assertTrue(is_us_uk_spelling_twin("analyze", "analyse"))
        self.assertFalse(is_us_uk_spelling_twin("devizes", "devises"))  # 3-char stem
        self.assertFalse(is_us_uk_spelling_twin("monetization", "modernization"))

        eng_en = self.det._typo_engines["us"]
        for typ, exp in [
            ("moentiatzation", "monetization"),
            ("personlaiatzation", "personalization"),
            ("standardiatzation", "standardization"),
            ("amortiatzation", "amortization"),
            ("organisatoin", "organisation"),
            ("organziation", "organization"),
        ]:
            pred = eng_en.suggest(typ)
            self.assertIsNotNone(pred, f"Expected Pillar 1 EN fix for {typ!r}")
            self.assertEqual(pred.target, exp)

        # Safety: valid British & American spellings and short distinct words stay untouched
        for safe in (
            "monetisation",
            "monetization",
            "personalisation",
            "standardisation",
            "amortisation",
            "tokenisation",
            "containerisation",
            "organisation",
            "analyse",
            "realise",
            "devises",
            "devizes",
            "analyses",
            "analyzes",
            "modernization",
        ):
            self.assertIsNone(
                eng_en.suggest(safe),
                f"False positive Pillar 1 EN fix on {safe!r}",
            )

    def test_ml_trigram_strong_common_swap_and_safety(self) -> None:
        """Report #12 (Dec 10 18:43): Mode B ContextTypoResolver.resolve_trigram must resolve
        4-6 char single adjacent-key transpositions into common words (zc >= 5.0, zc - zw >= 1.5,
        e.g. 'are you abel to' -> 'able to', 'in the untied states' -> 'united states',
        'can you hera what' -> 'hear what') when both left and right ContextGRU-LM evidence are
        overwhelming, while strictly protecting names, object-control verbs, real verbs/nouns,
        3-char acronyms, Title/UPPER variants, and punctuated boundaries."""
        # Positive generalization cases
        for prev_t, mid_t, nxt_t, exp_t in [
            (["are", "you"], "abel", "to", "able to"),
            (["should", "be"], "abel", "to", "able to"),
            (["has", "been"], "abel", "to", "able to"),
            (["have", "been"], "abel", "to", "able to"),
            (["want", "to", "be"], "abel", "to", "able to"),
            (["can't", "be"], "abel", "to", "able to"),
            (["in", "the"], "untied", "states", "united states"),
            (["under", "the"], "untied", "kingdom", "united kingdom"),
            (["can", "you"], "hera", "what", "hear what"),
            (["do", "you"], "hera", "my", "hear my"),
        ]:
            res_t = self.det.suggest_trigram_context_typo(
                string_to_keystrokes(prev_t[-1], "us"),
                string_to_keystrokes(mid_t, "us"),
                string_to_keystrokes(nxt_t, "us"),
                "us",
                prev_context_words=tuple(prev_t[:-1]),
            )
            self.assertIsNotNone(res_t, f"Expected strong-swap trigram fix for {prev_t} {mid_t!r} {nxt_t!r}")
            self.assertEqual(res_t[0].to_text, exp_t)
            self.assertEqual(res_t[1], 1)

        # Negative safety: names, object-control verbs, real verbs/nouns, acronyms, Title/UPPER, punct
        for prev_s, mid_s, nxt_s in [
            (["she", "has"], "abel", "to"),
            (["he", "has"], "abel", "to"),
            (["i", "have"], "abel", "to"),
            (["we", "asked"], "abel", "to"),
            (["i", "want"], "abel", "to"),
            (["i", "told"], "abel", "to"),
            (["waiting", "for"], "abel", "to"),
            (["was"], "abel", "to"),
            (["is"], "abel", "to"),
            (["cain", "and"], "abel", "were"),
            (["my", "friend"], "abel", "is"),
            (["are", "you"], "abel", "from"),
            (["they"], "sued", "to"),
            (["we"], "sued", "to"),
            (["was"], "sued", "for"),
            (["what"], "dose", "do"),
            (["a"], "dose", "of"),
            (["one"], "acre", "of"),
            (["each"], "acre", "of"),
            (["a"], "bale", "of"),
            (["christian"], "bale", "to"),
            (["he"], "untied", "the"),
            (["the"], "tsar", "of"),
            (["the"], "psat", "is"),
            (["our"], "colo", "in"),
            (["the"], "cra", "is"),
            (["the"], "acr", "is"),
            (["went", "to"], "byu", "for"),
            (["are", "you"], "Abel", "to"),
            (["are", "you"], "ABEL", "to"),
            (["are", "you,"], "abel", "to"),
            (["in", "the"], "Untied", "states"),
            (["can", "you"], "Hera", "what"),
        ]:
            self.assertIsNone(
                self.det.suggest_trigram_context_typo(
                    string_to_keystrokes(prev_s[-1], "us"),
                    string_to_keystrokes(mid_s, "us"),
                    string_to_keystrokes(nxt_s, "us"),
                    "us",
                    prev_context_words=tuple(prev_s[:-1]),
                ),
                f"False positive strong-swap trigram fix on {prev_s} {mid_s!r} {nxt_s!r}",
            )

        # End-to-end daemon passthrough replay of Report #12
        desktop = SimulatedPassthroughDesktop(initial_layout="us")
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        self.det.ignore_words = set()
        daemon = RetypeDaemon(
            config=cfg,
            layout_mgr=desktop,
            detector=self.det,
            monitor=desktop,
            vkbd=desktop,
        )
        for w in "are you abel to track our twitter cmapagins".split(" "):
            daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
        self.assertEqual(desktop.text, "are you able to track our twitter campaigns ")

    def test_ml_leading_mash_rival_guard_and_context_disambiguation(self) -> None:
        """Report #17: cands_ins / cands_ins_mash / cands_ins_lead must respect equal-cost
        adjacent-key leading rivals ('ghold': 'hold' z=5.19 vs 'gold' z=5.17, 'ghave', 'hyour',
        'fgood', 'tgreat', 'fgive', 'rfound', 'hyear', 'swent', 'מנראה', 'הבמקום', 'גדברים'),
        abstaining standalone instead of blindly picking the wrong twin, while Mode A
        ContextTypoResolver resolves unambiguous contexts ('let's ghold' -> 'hold')."""
        # 1) Standalone suggest_minor_typo must abstain on ambiguous EN & HE leading-pair mashes
        for raw_en in (
            "ghold",
            "ghave",
            "hyour",
            "mjust",
            "fgood",
            "tgreat",
            "fgive",
            "rfound",
            "hyear",
            "swent",
            "bgetting",
        ):
            ks = string_to_keystrokes(raw_en, "us")
            self.assertIsNone(
                self.det.suggest_minor_typo(ks, "us"),
                f"Standalone minor typo should abstain on ambiguous leading mash {raw_en!r}",
            )
            self.assertIsNone(
                self.det.suggest_minor_typo(ks, "us", mash_pairs=[(0, 1)]),
                f"Standalone mash minor typo should abstain on ambiguous leading mash {raw_en!r}",
            )

        for raw_he in ("מנראה", "הבמקום", "גדברים", "אעליו", "עכולם", "הבעולם", "הבארץ", "הבזמן"):
            ks_he = string_to_keystrokes(raw_he, "il")
            self.assertIsNone(
                self.det.suggest_minor_typo(ks_he, "il"),
                f"Standalone minor typo should abstain on ambiguous HE leading mash {raw_he!r}",
            )

        # Preserve clear LM-backed leading fix whose cands_ins rival degrades LM ('eright?' -> 'right?')
        dec_er = self.det.suggest_minor_typo(string_to_keystrokes("eright?", "us"), "us")
        self.assertIsNotNone(dec_er)
        self.assertEqual(dec_er.to_text, "right?")

        # 2) Mode A ContextGRU-LM resolves unambiguous leading-pair adjacent mashes
        for prev_s, raw_w, exp_w in [
            (("let's",), "ghold", "hold"),
            (("in",), "hyour", "your"),
            (("to",), "fgive", "give"),
            (("they",), "rfound", "found"),
            (("didn't",), "hyear", "hear"),
            (("i", "am"), "bgetting", "getting"),
        ]:
            res = self.det.suggest_context_typo(
                string_to_keystrokes(prev_s[-1], "us"),
                string_to_keystrokes(raw_w, "us"),
                "us",
                prev_context_words=prev_s[:-1],
            )
            self.assertIsNotNone(res, f"Expected Mode A leading-mash fix on {prev_s} + {raw_w!r}")
            self.assertEqual(res[0].to_text, exp_w)
            self.assertFalse(res[1])

        # 3) Safety: C/POSIX 'ftell', ambiguous contexts, TitleCase, and intentionally skipped tokens stay untouched
        for prev_s, safe_w in [
            (("call",), "ftell"),
            (("use",), "ftell"),
            (("the",), "ftell"),
            (("with",), "ftell"),
            (("return",), "ftell"),
            (("you", "call"), "ftell"),
            (("solid",), "ghold"),
            (("buy", "some"), "ghold"),
            (("we",), "mjust"),
            (("a",), "tgreat"),
            (("he",), "swent"),
            (("eat", "some"), "fgood"),
            (("within", "an"), "hyour"),
            (("let's",), "Ghold"),
            (("have", "the"), "rproxy"),
        ]:
            self.assertIsNone(
                self.det.suggest_context_typo(
                    string_to_keystrokes(prev_s[-1], "us"),
                    string_to_keystrokes(safe_w, "us"),
                    "us",
                    prev_context_words=prev_s[:-1],
                ),
                f"False positive leading-mash ctx fix on {prev_s} + {safe_w!r}",
            )
        self.assertIsNone(
            self.det.suggest_minor_typo(string_to_keystrokes("poylymarket", "us"), "us")
        )

        # 4) End-to-end daemon passthrough replays
        cfg = Config(
            enabled=True,
            layouts=["us", "il"],
            min_word_length=2,
            key_delay_ms=0.0,
            pre_delete_settle_ms=0.0,
            switch_settle_ms=0.0,
            switch_timeout_ms=100.0,
        )
        for typed_phrase, expected in [
            ("let's ghold for bob's cooldown", "let's hold for bob's cooldown "),
            ("in hyour account", "in your account "),
            ("call ftell now", "call ftell now "),
            ("solid ghold ring", "solid ghold ring "),
        ]:
            desktop = SimulatedPassthroughDesktop(initial_layout="us")
            self.det.ignore_words = set()
            daemon = RetypeDaemon(
                config=cfg,
                layout_mgr=desktop,
                detector=self.det,
                monitor=desktop,
                vkbd=desktop,
            )
            for w in typed_phrase.split(" "):
                daemon.process_events(_tap_keystrokes(desktop, string_to_keystrokes(w, "us"), trailing_space=True))
            self.assertEqual(desktop.text, expected, f"Replay mismatch for {typed_phrase!r}")

    def test_ml_and_context_report_triage_fixes_and_zero_fp_safety(self) -> None:
        """Unit checks for dependabot TypoMLP safety, ContextGRU-LM OOV numeric/doubled/7-char
        gates ('6 digigt', 'what weent', 'ones you finshed'), Hebrew 2-char swap trigram
        ('איך אתה עושה את הז היום'), and ContextTypoResolver.resolve_split_1x1_trigram."""
        us_eng = self.det._typo_engines["us"]
        self.assertIsNone(us_eng.suggest("dependabot"))
        self.assertIsNone(us_eng.suggest("dependebot"))

        for prev_words, w1, w2, expected in [
            (("produce", "the"), "6", "digigt", "digit"),
            ((), "what", "weent", "went"),
            (("the", "ones"), "you", "finshed", "finished"),
        ]:
            with self.subTest(mode_a=(prev_words, w1, w2)):
                res = self.det.suggest_context_typo(
                    string_to_keystrokes(w1, "us"),
                    string_to_keystrokes(w2, "us"),
                    "us",
                    prev_context_words=prev_words,
                )
                self.assertIsNotNone(res)
                assert res is not None
                self.assertEqual(res[0].to_text, expected)
                self.assertFalse(res[1])

        for prev_words, w1, w2 in [
            (("port",), "8080", "fstat"),
            (("1",), "2", "digigt"),
            ((), "we,", "thiguoght"),
        ]:
            with self.subTest(neg_mode_a=(prev_words, w1, w2)):
                self.assertIsNone(
                    self.det.suggest_context_typo(
                        string_to_keystrokes(w1, "us"),
                        string_to_keystrokes(w2, "us"),
                        "us",
                        prev_context_words=prev_words,
                    ),
                    f"False positive Mode A fix on {prev_words} + {w1!r} {w2!r}",
                )

        # Hebrew 2-char swap trigram ('איך אתה עושה את הז היום' -> 'זה היום') + protections
        res_he2 = self.det.suggest_trigram_context_typo(
            string_to_keystrokes("את", "il"),
            string_to_keystrokes("הז", "il"),
            string_to_keystrokes("היום", "il"),
            "il",
            prev_context_words=("איך", "אתה", "עושה"),
        )
        self.assertIsNotNone(res_he2)
        assert res_he2 is not None
        self.assertEqual(res_he2[0].to_text, "זה היום")
        self.assertEqual(res_he2[1], 1)

        for p0, p1, p2 in [
            ("לסיעה", "לש", "הוא"),
            ("לסיעה", "לש", "יש"),
            ("הוא", "לש", "בצק"),
            ("בתוך", "תא", "הכלא"),
            ("פנתה", "אל", "הבית"),
        ]:
            with self.subTest(neg_he2=(p0, p1, p2)):
                self.assertIsNone(
                    self.det.suggest_trigram_context_typo(
                        string_to_keystrokes(p0, "il"),
                        string_to_keystrokes(p1, "il"),
                        string_to_keystrokes(p2, "il"),
                        "il",
                    ),
                    f"False positive HE 2-char swap trigram on '{p0} {p1} {p2}'",
                )

        # ContextTypoResolver.resolve_split_1x1_trigram directly
        us_ctx = self.det._ctx_resolvers["us"]
        r1x1 = us_ctx.resolve_split_1x1_trigram(
            ("take", "from", "single", "source"), "o", "f", "truth"
        )
        self.assertIsNotNone(r1x1)
        assert r1x1 is not None
        self.assertEqual(r1x1.target, "of")

        for prev_words, c1, c2, nxt in [
            (("option",), "o", "f", "is"),
            (("plan",), "b", "e", "ready"),
            (("values",), "x", "y", "are"),
            (("for",), "i", "n", "range"),
            (("letter",), "o", "f", "the"),
            (("flag",), "o", "n", "is"),
        ]:
            with self.subTest(neg_1x1=(prev_words, c1, c2, nxt)):
                self.assertIsNone(us_ctx.resolve_split_1x1_trigram(prev_words, c1, c2, nxt))

    def test_ml_reports_126_to_160_and_zero_fp_guards(self) -> None:
        """Regression & zero-FP tests for SkipBigramIndex rot3 recall, resolve_oov guards
        ('metnast', 'neough', 'exprince', 'tlaing', 'campagin'), and resolve_trigram
        ('iss' -> 'is', 'sas' -> 'was', plus Hebrew/English protections)."""
        us_eng = self.det._typo_engines["us"]
        us_ctx = self.det._ctx_resolvers["us"]
        il_ctx = self.det._ctx_resolvers["il"]

        # SkipBigramIndex exact rot3 recall ('stipre' includes 'stripe')
        hits_stipre = [w for w, _ in us_eng.index.retrieve("stipre", top_k=14)]
        self.assertIn("stripe", hits_stipre)

        # resolve_oov positive fixes (#138, #145, #152, #159 + preserved dl_ops >= 3)
        for prev_w, typed_w, exp_w in [
            (("it", "was", "fast"), "neough", "enough"),
            (("ptal", "on", "this", "excruciating"), "exprince", "experience"),
            (("good", "continuation", "after"), "tlaing", "talking"),
            (("should", "have", "a", "twitter"), "campagin", "campaign"),
            (("in", "the"), "enviornment", "environment"),
            (("at", "a"), "restuarant", "restaurant"),
            (("something",), "diffrertn", "different"),
            (("i",), "thiguoght", "thought"),
            (("your",), "priavaacyt", "privacy"),
        ]:
            with self.subTest(oov_pos=(prev_w, typed_w)):
                sug = us_ctx.resolve_oov(prev_w, typed_w)
                self.assertIsNotNone(sug, f"Expected resolve_oov fix for {typed_w!r}")
                assert sug is not None
                self.assertEqual(sug.target, exp_w)

        # resolve_oov negative safety (#146 'metnast', OOV dict words, spurious splits, rare/UK)
        for prev_w, safe_w in [
            (("whatsapp", "groups", "using"), "metnast"),
            (("the",), "hurrays"),
            (("the",), "mousiest"),
            (("the",), "reediest"),
            (("the",), "tsarinas"),
            (("my",), "exboyfriend"),
            (("my",), "exwife"),
            (("yes",), "ofcourse"),
            (("put", "it"), "inthis"),
            (("had",), "tobe"),
            (("a",), "wrier"),
            (("les",), "offres"),
            (("to",), "strategise"),
        ]:
            with self.subTest(oov_neg=(prev_w, safe_w)):
                self.assertIsNone(
                    us_ctx.resolve_oov(prev_w, safe_w),
                    f"False positive resolve_oov on {prev_w} + {safe_w!r}",
                )

        # resolve_trigram EN positive (#141 'iss' -> 'is', #136 'sas' -> 'was') + safety
        for prev_w, w_cur, nxt_w, exp_tri in [
            (("explain", "how"), "iss", "it", "is"),
            (("gemi", "explain", "how"), "iss", "it", "is"),
            (("i", "think", "it"), "iss", "a", "is"),
            (("i", "am"), "inn", "the", "in"),
            (("elaborate", "a", "bit", "what"), "sas", "the", "was"),
        ]:
            with self.subTest(tri_pos=(prev_w, w_cur, nxt_w)):
                sug = us_ctx.resolve_trigram(prev_w, w_cur, nxt_w)
                self.assertIsNotNone(sug, f"Expected trigram fix for {prev_w} {w_cur!r} {nxt_w!r}")
                assert sug is not None
                self.assertEqual(sug.target, exp_tri)

        for prev_w, w_cur, nxt_w in [
            (("this",), "iss", "claim"),
            (("this",), "iss", "so"),
            (("with", "this"), "iss", "so"),
            (("check", "the"), "iss", "claim"),
            (("jwt",), "iss", "claim"),
            (("on", "the"), "iss", "right"),
            (("at", "the"), "inn", "tonight"),
            (("saw", "a"), "bee", "in"),
            (("had", "a"), "wee", "bit"),
            (("it", "is"), "soo", "good"),
            (("the",), "sas", "software"),
            (("a", "web"), "cam", "is"),
            (("the", "cat"), "sat", "down"),
        ]:
            with self.subTest(tri_neg=(prev_w, w_cur, nxt_w)):
                self.assertIsNone(
                    us_ctx.resolve_trigram(prev_w, w_cur, nxt_w),
                    f"False positive resolve_trigram on {prev_w} {w_cur!r} {nxt_w!r}",
                )

        # #135: ambiguous Hebrew 'לכ' ('כל' vs 'לך') stays untouched
        self.assertIsNone(il_ctx.resolve_trigram(("אז", "מה", "את", "עושה"), "לכ", "היום"))

        # 5-6 char EN web-noise single adjacent swaps (positive + dict/FR/DE safety)
        for prev_w, typed_w, exp_w in [
            (("so", "it"), "lokos", "looks"),
            (("make", "sure", "it's"), "goign", "going"),
            (("talk",), "abotu", "about"),
            (("we",), "shoudl", "should"),
            (("it",), "woudl", "would"),
        ]:
            with self.subTest(wn56_pos=(prev_w, typed_w)):
                sug = us_ctx.resolve_oov(prev_w, typed_w)
                self.assertIsNotNone(sug, f"Expected 5-6 char web-noise swap for {prev_w} + {typed_w!r}")
                assert sug is not None
                self.assertEqual(sug.target, exp_w)

        for prev_w, safe_w in [
            (("in", "the"), "thees"),
            (("un", "nouveau"), "membre"),
            (("une", "bonne"), "offre"),
            (("eine",), "satte"),
            (("der",), "satte"),
            (("sehr",), "simpel"),
        ]:
            with self.subTest(wn56_neg=(prev_w, safe_w)):
                self.assertIsNone(
                    us_ctx.resolve_oov(prev_w, safe_w),
                    f"False positive on {prev_w} + {safe_w!r}",
                )

        # 4-char OOV exact-anagram rot3 cyclic rollovers (positive + rollover/foreign safety)
        for prev_w, typed_w, exp_w in [
            (("like", "screens"), "fomr", "from"),
            (("coming",), "fomr", "from"),
            (("work",), "wthi", "with"),
            (("we", "should"), "hvea", "have"),
        ]:
            with self.subTest(rot3_4_pos=(prev_w, typed_w)):
                sug = us_ctx.resolve_oov(prev_w, typed_w)
                self.assertIsNotNone(sug, f"Expected 4-char rot3 fix for {prev_w} + {typed_w!r}")
                assert sug is not None
                self.assertEqual(sug.target, exp_w)

        for prev_w, safe_w in [
            (("bar",), "fomr"),
            (("in", "the"), "fomr"),
            (("in", "the"), "dmoe"),
            (("use", "a"), "dmoe"),
            (("in", "the"), "ptar"),
            (("in", "the"), "akte"),
        ]:
            with self.subTest(rot3_4_neg=(prev_w, safe_w)):
                self.assertIsNone(
                    us_ctx.resolve_oov(prev_w, safe_w),
                    f"False positive 4-char rot3 on {prev_w} + {safe_w!r}",
                )

        # Trigram real-word adjacent-key substitution ('foes' -> 'does') + real-word safety
        for prev_w, w_cur, nxt_w, exp_tri in [
            (("so", "how"), "foes", "he", "does"),
            (("what",), "foes", "it", "does"),
        ]:
            with self.subTest(tri_sub_pos=(prev_w, w_cur, nxt_w)):
                sug = us_ctx.resolve_trigram(prev_w, w_cur, nxt_w)
                self.assertIsNotNone(sug, f"Expected trigram sub for {prev_w} {w_cur!r} {nxt_w!r}")
                assert sug is not None
                self.assertEqual(sug.target, exp_tri)

        for prev_w, w_cur, nxt_w in [
            (("their",), "foes", "in"),
            (("his",), "foes", "were"),
            (("how",), "foes", "fight"),
            (("many",), "foes", "he"),
        ]:
            with self.subTest(tri_sub_neg=(prev_w, w_cur, nxt_w)):
                self.assertIsNone(
                    us_ctx.resolve_trigram(prev_w, w_cur, nxt_w),
                    f"False positive trigram sub on {prev_w} {w_cur!r} {nxt_w!r}",
                )

        # Contextual space-shift web-noise half ('fix it as yo usee' -> 'you see')
        ss_res = us_ctx.resolve_space_shift(("fix", "it", "as"), "yo", "usee")
        self.assertIsNotNone(ss_res)
        assert ss_res is not None
        self.assertEqual((ss_res[0], ss_res[1]), ("you", "see"))

        # Reports #24a (toher -> other) & #21 (necsesdiarly -> necessarily) + negative safety
        sug_toher = us_ctx.resolve_oov(("want", "to", "be", "with"), "toher")
        self.assertIsNotNone(sug_toher)
        assert sug_toher is not None
        self.assertEqual(sug_toher.target, "other")

        for prev_safe_t, tok_safe_t in (
            (("i", "talked"), "toher"),
            (("give", "it"), "toher"),
            (("une", "bonne"), "offre"),
        ):
            with self.subTest(wn56_split_neg=(prev_safe_t, tok_safe_t)):
                self.assertIsNone(us_ctx.resolve_oov(prev_safe_t, tok_safe_t))

        sug_nec = us_ctx.resolve_oov(("some", "scene", "not"), "necsesdiarly")
        self.assertIsNotNone(sug_nec)
        assert sug_nec is not None
        self.assertEqual(sug_nec.target, "necessarily")

        for prev_safe_l, tok_safe_l in (
            (("some", "scene", "not"), "mercenaires"),
            (("it", "is", "not"), "adversaires"),
            (("we", "do", "not"), "dignitaires"),
            (("tldr", "can"), "iconclude"),
            (("when", "we"), "iconclude"),
        ):
            with self.subTest(len11_dl3_neg=(prev_safe_l, tok_safe_l)):
                self.assertIsNone(us_ctx.resolve_oov(prev_safe_l, tok_safe_l))


if __name__ == "__main__":
    unittest.main(verbosity=2)
