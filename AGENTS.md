# retype — Agent Guidelines

## Local Issue Report Triage Workflow

When the user says they captured/added retype reports (triggered via double-tap Right Ctrl, stored in `~/.config/retype/reports.jsonl`):

1. **Inspect reports:**
   - Run `retype reports` and `retype reports show <id>` (or read `~/.config/retype/reports.jsonl`) to inspect the captured raw keystroke timeline, decisions (`keep`, `switch`, `mid_word_switch`, `typo_fix`, etc.), timing stats, and ML trace / `wordfreq` scores.
2. **Fix safely (zero false positives):**
   - Distinguish clean, high-confidence fixes from ambiguous/multi-edit typos that should intentionally stay untouched to avoid false corrections.
   - Add both positive regression tests and negative safety tests in `tests/` (replaying captured sequences when helpful).
3. **Verify:**
   - Run the full test suite:
     ```bash
     .runtime-venv/bin/python -m unittest discover -s tests -v
     ```
4. **Apply & clean up:**
   - Restart the running user daemon so changes take effect immediately:
     ```bash
     retype restart
     ```
   - Clear **only** the processed reports using the highest ID you actually inspected so any newer reports captured while fixing are preserved:
     ```bash
     retype reports clear --up-to <max_inspected_id>
     ```
   - Commit and push changes to `origin/main` when appropriate.

## Typo Rule & Detector Principles

- **Trace the real blocker before adding a rule:** Before writing any new gate, trace the missed word through the existing pipeline (`suggest_minor_typo`, `NoisyChannelTypoEngine`, `ContextTypoResolver.resolve_oov`, and caller-side pre-filters in `retype/detector.py`) with exact scores (`prob`, `split_z`, `char_lm`, `ctx_lp`, `margin`). Prefer fixing an overly blunt caller pre-filter over stacking a parallel rule.
- **Match the mechanism to the signal:** Don't force an orthographic/standalone miss through a context rule when `ContextGRULM` prefers a rival, and don't loosen broad standalone thresholds when the disambiguating signal is contextual.
- **No per-report bespoke gates:** `retype/detector.py` is already very large. Every new branch must express a clean, general error class rather than a narrow patch tuned to one or two reported words. Leaving a rare or borderline typo untouched is strictly better than adding a fragile special case or risking a false positive.
- **Quantitative 0-FP verification:** Sweep any gate or threshold change against English OOV dictionaries (`/usr/share/dict/*`), low-Zipf English words, code/CSV/numeric identifiers, and real words in Latin-script languages (ES, FR, DE, IT, PT) before proposing or shipping.

## CI & Deployment

- **Landing page auto-deploy:** Pushing changes to `site/**`, `worker.js`, or `wrangler.jsonc` on `main` automatically deploys `retype.uriv.me` (with 301 redirect from `autoswitch.uriv.me`) via `.github/workflows/deploy.yml` (`Deploy Site`). Do not run `wrangler deploy` manually or ask the user whether to deploy.
- **Cross-platform CI:** `.github/workflows/ci.yml` runs unit tests on **Linux, macOS, and Windows** on every push to `main` and PR. After pushing, check `gh run list` / `gh run watch` to verify CI is green across all platforms (watch out for OS-specific test assumptions like `/usr/bin/*` paths or `shutil.which` + `sys.platform` mocking on Windows).

## Continuous Simplification

- **Actively simplify as you go:** Every time you touch a file or fix a bug,
  look for opportunities to delete dead code, collapse duplicated logic into
  shared helpers, flatten nesting, and shrink local complexity rather than
  stacking new layers on top of old ones.
- **Fix the root mechanism, not symptoms:** Prefer removing an unnecessary
  abstraction, branch, or special case over adding another defensive patch or
  flag.
- **Net-simpler diffs:** Leave every module you touch cleaner, smaller, and
  easier to read than you found it, without changing unrelated behavior.
