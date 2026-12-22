//! Numerical parity tests verifying Rust ML models match Python NumPy/PyTorch outputs.

use rustc_hash::FxHashSet;
use std::path::PathBuf;

use retype::context_lm::ContextGRULM;
use retype::detector::LanguageDetector;
use retype::keycodes::{string_to_keystrokes, Layout};
use retype::neural_lm::NeuralCharLM;
use retype::typo_model::NoisyChannelTypoEngine;
use retype::wordfreq::WordFreqTable;

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../models")
}

#[test]
fn char_gru_lm_matches_python_reference() {
    let lm = NeuralCharLM::load(&models_dir().join("char_lm_en.npz")).unwrap();
    let cases = [
        ("hello", -2.2687f32),
        ("definately", -1.4851),
        ("characteristcs", -2.4736),
        ("assitant", -2.0525),
        ("thortugh", -2.5043),
    ];
    for (word, expected) in cases {
        let got = lm.mean_log_prob(word);
        assert!(
            (got - expected).abs() < 1e-3,
            "CharGRU-LM mismatch for {word}: got {got:.4}, expected {expected:.4}"
        );
    }
}

#[test]
fn typo_mlp_and_align_match_python_reference() {
    let m = models_dir();
    let wf = WordFreqTable::load(&m.join("wordfreq_en.bin"), "en").unwrap();
    let lm = NeuralCharLM::load(&m.join("char_lm_en.npz")).unwrap();
    let eng = NoisyChannelTypoEngine::build(Layout::Us, &wf, Some(&m.join("typo_mlp_en.npz")));

    let p = eng.predict("characteristcs", wf.zipf("characteristcs"), &lm, 16).unwrap();
    assert_eq!(p.target, "characteristics");
    assert!((p.align.cost - 0.85).abs() < 1e-3, "cost={}", p.align.cost);
    assert!((p.prob - 0.9985).abs() < 5e-3, "prob={}", p.prob);

    let p2 = eng.predict("thortugh", wf.zipf("thortugh"), &lm, 16).unwrap();
    assert_eq!(p2.target, "through");
    assert!((p2.align.cost - 1.00).abs() < 1e-3, "cost={}", p2.align.cost);
    assert!((p2.prob - 0.8895).abs() < 5e-3, "prob={}", p2.prob);
}

#[test]
fn context_gru_lm_matches_python_reference() {
    let ctx = ContextGRULM::load(&models_dir().join("ctx_lm_en.npz"), "en").unwrap();
    let scores = ctx.score_candidates(
        &["where".to_string()],
        &["ware".to_string(), "are".to_string()],
        &["you".to_string()],
    );
    assert_eq!(scores.len(), 2);
    assert!(
        (scores[0] - (-15.0369)).abs() < 2e-2,
        "ware score={}, expected -15.0369",
        scores[0]
    );
    assert!(
        (scores[1] - (-2.6307)).abs() < 2e-2,
        "are score={}, expected -2.6307",
        scores[1]
    );
}

#[test]
fn detector_handles_layout_switches_typos_and_code() {
    let det = LanguageDetector::load(&models_dir(), 2, FxHashSet::default()).unwrap();
    let layouts = [Layout::Us, Layout::Il];

    // US -> IL layout switch
    let ks = string_to_keystrokes("akuo", Layout::Us).unwrap();
    let dec = det.detect(&ks, Layout::Us, &layouts).unwrap();
    assert_eq!(dec.to_layout, Layout::Il);
    assert_eq!(dec.to_text, "שלום");

    // IL -> US layout switch
    let ks_il = string_to_keystrokes("יקךךם", Layout::Il).unwrap();
    let dec_il = det.detect(&ks_il, Layout::Il, &layouts).unwrap();
    assert_eq!(dec_il.to_layout, Layout::Us);
    assert_eq!(dec_il.to_text, "hello");

    // Typo fix
    let ks_t = string_to_keystrokes("characteristcs", Layout::Us).unwrap();
    let td = det.suggest_minor_typo(&ks_t, Layout::Us, &[]).unwrap();
    assert_eq!(td.to_text, "characteristics");

    // 3-char swap
    let ks_teh = string_to_keystrokes("teh", Layout::Us).unwrap();
    let td_teh = det.suggest_minor_typo(&ks_teh, Layout::Us, &[]).unwrap();
    assert_eq!(td_teh.to_text, "the");

    // Zero false positives on code & URLs
    for safe in ["user_id", "camelCase", "https://example.com", "hello"] {
        if let Some(k) = string_to_keystrokes(safe, Layout::Us) {
            assert!(det.detect(&k, Layout::Us, &layouts).is_none(), "false switch on {safe}");
            assert!(det.suggest_minor_typo(&k, Layout::Us, &[]).is_none(), "false typo on {safe}");
        }
    }
}
