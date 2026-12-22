//! Fast, zero-regex local personal-info (PII) and secret verifier.
//!
//! Used strictly on-device before any explicit hotkey issue report can leave the
//! machine. If any personal identifier, credential, path, or secret-like token is
//! detected, upload is refused cleanly and the report remains local-only.

use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use std::net::Ipv6Addr;
use std::str::FromStr;

const PASSWORD_SYMBOLS: &str = "!@#$%^&*+=~`|\\;:<>?";
const STRIP_PUNCT: &[char] = &[
    '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '[', ']', '{', '}', '<', '>',
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PiiCheckResult {
    pub safe: bool,
    pub reasons: Vec<String>,
}

// ---------------------------------------------------------------------------
// Checksum & entropy primitives
// ---------------------------------------------------------------------------

fn luhn_valid(digits: &str) -> bool {
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut total: u32 = 0;
    let parity = digits.len() % 2;
    for (idx, b) in digits.bytes().enumerate() {
        let mut d = (b - b'0') as u32;
        if idx % 2 == parity {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        total += d;
    }
    total % 10 == 0
}

fn israeli_id_valid(digits: &str) -> bool {
    if !(8..=9).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut padded = [0u8; 9];
    let offset = 9 - digits.len();
    for (i, b) in digits.bytes().enumerate() {
        padded[offset + i] = b - b'0';
    }
    let mut total: u32 = 0;
    for (idx, &d) in padded.iter().enumerate() {
        let mut v = (d as u32) * if idx % 2 == 0 { 1 } else { 2 };
        if v > 9 {
            v -= 9;
        }
        total += v;
    }
    total % 10 == 0
}

fn iban_mod97_valid(compact: &str) -> bool {
    let bytes = compact.as_bytes();
    if !(15..=34).contains(&bytes.len()) {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic()
        || !bytes[1].is_ascii_alphabetic()
        || !bytes[2].is_ascii_digit()
        || !bytes[3].is_ascii_digit()
        || !bytes[4..].iter().all(|b| b.is_ascii_alphanumeric())
    {
        return false;
    }
    let bban = &bytes[4..];
    let digit_count = bban.iter().filter(|b| b.is_ascii_digit()).count();
    if digit_count * 2 < bban.len() {
        return false;
    }
    let mut rem: u32 = 0;
    for &b in bban.iter().chain(&bytes[..4]) {
        let up = b.to_ascii_uppercase();
        if up.is_ascii_digit() {
            rem = (rem * 10 + (up - b'0') as u32) % 97;
        } else {
            let val = (up - b'A' + 10) as u32;
            rem = (rem * 100 + val) % 97;
        }
    }
    rem == 1
}

fn shannon_entropy(token: &str) -> f64 {
    if token.is_empty() {
        return 0.0;
    }
    let mut counts: FxHashMap<char, usize> = FxHashMap::default();
    let mut n = 0usize;
    for ch in token.chars() {
        *counts.entry(ch).or_insert(0) += 1;
        n += 1;
    }
    let nf = n as f64;
    let mut ent = 0.0;
    for &c in counts.values() {
        let p = (c as f64) / nf;
        ent -= p * p.log2();
    }
    ent
}

fn digit_letter_transitions(token: &str) -> usize {
    let mut prev: u8 = 0;
    let mut transitions = 0usize;
    for ch in token.chars() {
        let cur = if ch.is_ascii_digit() {
            1
        } else if ch.is_ascii_alphabetic() {
            2
        } else {
            0
        };
        if cur != 0 && prev != 0 && cur != prev {
            transitions += 1;
        }
        if cur != 0 {
            prev = cur;
        }
    }
    transitions
}

fn distinct_byte_count(s: &str) -> usize {
    let mut mask = [false; 256];
    let mut count = 0;
    for &b in s.as_bytes() {
        if !mask[b as usize] {
            mask[b as usize] = true;
            count += 1;
        }
    }
    count
}

// ---------------------------------------------------------------------------
// 1. Email addresses
// ---------------------------------------------------------------------------

#[inline]
fn is_email_local_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'%' | b'+' | b'-')
}

#[inline]
fn is_email_domain_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-')
}

fn has_email(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (at, &b) in bytes.iter().enumerate() {
        if b != b'@' {
            continue;
        }
        // Scan backwards for local part
        let mut start = at;
        while start > 0 && is_email_local_byte(bytes[start - 1]) {
            start -= 1;
        }
        let local_len = at - start;
        if !(1..=64).contains(&local_len) {
            continue;
        }
        // Scan forwards for domain part
        let mut end = at + 1;
        while end < bytes.len() && is_email_domain_byte(bytes[end]) {
            end += 1;
        }
        // Check trailing boundary is not an email local char (e.g. `_`, `%`, `+`)
        if end < bytes.len() && is_email_local_byte(bytes[end]) {
            continue;
        }
        let domain = &bytes[at + 1..end];
        if domain.len() < 4 || domain.len() > 253 {
            continue;
        }
        if let Some(dot) = domain.iter().rposition(|&c| c == b'.') {
            let tld = &domain[dot + 1..];
            if dot >= 1
                && (2..=24).contains(&tld.len())
                && tld.iter().all(|c| c.is_ascii_alphabetic())
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 2. Phone numbers (Israeli mobile/landline/VoIP, +972, NANP, general intl)
// ---------------------------------------------------------------------------

#[inline]
fn is_phone_sep(b: u8) -> bool {
    matches!(b, b'-' | b'.' | b' ' | b'\t')
}

#[inline]
fn prev_is_digit(bytes: &[u8], i: usize) -> bool {
    i > 0 && bytes[i - 1].is_ascii_digit()
}

#[inline]
fn next_is_digit(bytes: &[u8], i: usize) -> bool {
    i < bytes.len() && bytes[i].is_ascii_digit()
}

fn match_digits(bytes: &[u8], pos: usize, count: usize) -> Option<usize> {
    if pos + count > bytes.len() {
        return None;
    }
    if bytes[pos..pos + count].iter().all(|b| b.is_ascii_digit()) {
        Some(pos + count)
    } else {
        None
    }
}

fn skip_opt_sep(bytes: &[u8], pos: usize) -> usize {
    if pos < bytes.len() && is_phone_sep(bytes[pos]) {
        pos + 1
    } else {
        pos
    }
}

fn match_3_4_tail(bytes: &[u8], pos: usize) -> bool {
    let p = skip_opt_sep(bytes, pos);
    let Some(p) = match_digits(bytes, p, 3) else {
        return false;
    };
    let p = skip_opt_sep(bytes, p);
    let Some(p) = match_digits(bytes, p, 4) else {
        return false;
    };
    !next_is_digit(bytes, p)
}

fn has_phone_number(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    for i in 0..n {
        let b = bytes[i];

        // Israeli local: 05X, 0[23489], 07[2-9]
        if b == b'0' && !prev_is_digit(bytes, i) {
            if i + 2 < n && bytes[i + 1] == b'5' && bytes[i + 2].is_ascii_digit() {
                if match_3_4_tail(bytes, i + 3) {
                    return true;
                }
            }
            if i + 1 < n && matches!(bytes[i + 1], b'2' | b'3' | b'4' | b'8' | b'9') {
                if match_3_4_tail(bytes, i + 2) {
                    return true;
                }
            }
            if i + 2 < n && bytes[i + 1] == b'7' && matches!(bytes[i + 2], b'2'..=b'9') {
                if match_3_4_tail(bytes, i + 3) {
                    return true;
                }
            }
            // 00972...
            if bytes[i..].starts_with(b"00972") && match_il_intl_after_972(bytes, i + 5) {
                return true;
            }
        }

        // +972... or general international +<cc>...
        if b == b'+' {
            if !prev_is_digit(bytes, i)
                && bytes[i..].starts_with(b"+972")
                && match_il_intl_after_972(bytes, i + 4)
            {
                return true;
            }
            let prev_word = i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_word && match_general_intl(bytes, i) {
                return true;
            }
        }

        // NANP: (1[-.\s])?((\([2-9]\d{2}\)[-.\s]?)|([2-9]\d{2}[-.\s]))[2-9]\d{2}[-.\s]\d{4}
        if !prev_is_digit(bytes, i) && match_nanp(bytes, i) {
            return true;
        }
    }
    false
}

fn match_il_intl_after_972(bytes: &[u8], pos: usize) -> bool {
    let mut p = skip_opt_sep(bytes, pos);
    if p < bytes.len() && bytes[p] == b'0' {
        p += 1;
    }
    if p >= bytes.len() {
        return false;
    }
    // 5\d | [23489] | 7\d
    if (bytes[p] == b'5' || bytes[p] == b'7')
        && p + 1 < bytes.len()
        && bytes[p + 1].is_ascii_digit()
    {
        if match_3_4_tail(bytes, p + 2) {
            return true;
        }
    }
    if matches!(bytes[p], b'2' | b'3' | b'4' | b'8' | b'9') {
        if match_3_4_tail(bytes, p + 1) {
            return true;
        }
    }
    false
}

fn match_general_intl(bytes: &[u8], start: usize) -> bool {
    let n = bytes.len();
    let p = start + 1;
    if p >= n || !matches!(bytes[p], b'1'..=b'9') {
        return false;
    }
    // Country code: 1..=3 digits
    let mut cc_end = p + 1;
    while cc_end < n && cc_end - p < 3 && bytes[cc_end].is_ascii_digit() {
        cc_end += 1;
    }
    // Try each possible country code length (1..=3)
    for c_len in 1..=(cc_end - p) {
        let mut cur = skip_opt_sep(bytes, p + c_len);
        let mut digits = c_len;
        // Area/first group: (\d{1,4}) or \d{1,4}
        if cur < n && bytes[cur] == b'(' {
            cur += 1;
            let g_start = cur;
            while cur < n && cur - g_start < 4 && bytes[cur].is_ascii_digit() {
                cur += 1;
            }
            if cur == g_start || cur >= n || bytes[cur] != b')' {
                continue;
            }
            digits += cur - g_start;
            cur += 1;
        } else {
            let g_start = cur;
            while cur < n && cur - g_start < 4 && bytes[cur].is_ascii_digit() {
                cur += 1;
            }
            if cur == g_start {
                continue;
            }
            digits += cur - g_start;
        }
        // 1..=4 groups of [-.\s]?\d{2,4}
        let mut groups = 0usize;
        while groups < 4 {
            let next_p = skip_opt_sep(bytes, cur);
            let g_start = next_p;
            let mut g_end = g_start;
            while g_end < n && g_end - g_start < 4 && bytes[g_end].is_ascii_digit() {
                g_end += 1;
            }
            if g_end - g_start < 2 {
                break;
            }
            digits += g_end - g_start;
            cur = g_end;
            groups += 1;
            if (8..=15).contains(&digits) && !next_is_digit(bytes, cur) {
                return true;
            }
        }
    }
    false
}

fn match_nanp(bytes: &[u8], start: usize) -> bool {
    let n = bytes.len();
    let mut p = start;
    // Optional leading "1[-.\s]"
    if p + 1 < n && bytes[p] == b'1' && is_phone_sep(bytes[p + 1]) {
        p += 2;
    }
    if p >= n {
        return false;
    }
    if bytes[p] == b'(' {
        p += 1;
        if p + 3 >= n
            || !matches!(bytes[p], b'2'..=b'9')
            || !bytes[p + 1].is_ascii_digit()
            || !bytes[p + 2].is_ascii_digit()
            || bytes[p + 3] != b')'
        {
            return false;
        }
        p = skip_opt_sep(bytes, p + 4);
    } else {
        if p + 3 >= n
            || !matches!(bytes[p], b'2'..=b'9')
            || !bytes[p + 1].is_ascii_digit()
            || !bytes[p + 2].is_ascii_digit()
            || !is_phone_sep(bytes[p + 3])
        {
            return false;
        }
        p += 4;
    }
    if p + 3 >= n
        || !matches!(bytes[p], b'2'..=b'9')
        || !bytes[p + 1].is_ascii_digit()
        || !bytes[p + 2].is_ascii_digit()
        || !is_phone_sep(bytes[p + 3])
    {
        return false;
    }
    p += 4;
    let Some(end) = match_digits(bytes, p, 4) else {
        return false;
    };
    !next_is_digit(bytes, end)
}

// ---------------------------------------------------------------------------
// 3. Credit cards (grouped or 13-19 digits passing Luhn)
// ---------------------------------------------------------------------------

fn is_cc_sep(b: u8) -> bool {
    b == b'-' || b == b' ' || b == b'\t'
}

fn has_credit_card(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    // Grouped: 4-4-4-3/4 or 4-6-5
    for i in 0..n {
        if !bytes[i].is_ascii_digit() || prev_is_digit(bytes, i) {
            continue;
        }
        if let Some(p1) = match_digits(bytes, i, 4) {
            if p1 < n && is_cc_sep(bytes[p1]) {
                // 4-4-4-3/4
                if let Some(p2) = match_digits(bytes, p1 + 1, 4) {
                    if p2 < n && is_cc_sep(bytes[p2]) {
                        if let Some(p3) = match_digits(bytes, p2 + 1, 4) {
                            if p3 < n && is_cc_sep(bytes[p3]) {
                                if let Some(p4) = match_digits(bytes, p3 + 1, 4) {
                                    if !next_is_digit(bytes, p4) {
                                        return true;
                                    }
                                } else if let Some(p4) = match_digits(bytes, p3 + 1, 3) {
                                    if !next_is_digit(bytes, p4) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                // 4-6-5 (Amex)
                if let Some(p2) = match_digits(bytes, p1 + 1, 6) {
                    if p2 < n && is_cc_sep(bytes[p2]) {
                        if let Some(p3) = match_digits(bytes, p2 + 1, 5) {
                            if !next_is_digit(bytes, p3) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }

    // General candidate: (?<![\dA-Za-z])(?:\d[ -]?){13,19}(?![\dA-Za-z])
    let mut i = 0;
    while i < n {
        if !bytes[i].is_ascii_digit() || (i > 0 && bytes[i - 1].is_ascii_alphanumeric()) {
            i += 1;
            continue;
        }
        let mut digits = String::with_capacity(20);
        let mut j = i;
        while j < n {
            if bytes[j].is_ascii_digit() {
                digits.push(bytes[j] as char);
                j += 1;
                if j < n && (bytes[j] == b' ' || bytes[j] == b'-') {
                    // Only consume separator if followed by a digit
                    if j + 1 < n && bytes[j + 1].is_ascii_digit() {
                        j += 1;
                    } else {
                        break;
                    }
                }
            } else {
                break;
            }
        }
        let trailing_alnum = j < n && bytes[j].is_ascii_alphanumeric();
        if !trailing_alnum
            && (13..=19).contains(&digits.len())
            && distinct_byte_count(&digits) >= 2
            && luhn_valid(&digits)
        {
            return true;
        }
        i = j.max(i + 1);
    }

    false
}

// ---------------------------------------------------------------------------
// 4. Israeli ID (Teudat Zehut)
// ---------------------------------------------------------------------------

fn match_il_id_number_after(s: &str) -> bool {
    let trimmed = s.trim_start();
    let bytes = trimmed.as_bytes();
    let mut digits = 0usize;
    let mut pos = 0usize;
    let mut saw_dash = false;
    while pos < bytes.len() {
        if bytes[pos].is_ascii_digit() {
            digits += 1;
            pos += 1;
        } else if bytes[pos] == b'-' && digits == 8 && !saw_dash {
            saw_dash = true;
            pos += 1;
        } else {
            break;
        }
    }
    if !(8..=9).contains(&digits) || (saw_dash && digits != 9) {
        return false;
    }
    // Must end at a word boundary
    if pos < bytes.len() && (bytes[pos].is_ascii_alphanumeric() || bytes[pos] == b'_') {
        return false;
    }
    true
}

fn has_israeli_id_context(text: &str) -> bool {
    // Check Hebrew prefixes: ת"ז, ת'ז, ת״ז, ת׳ז, ת.ז, תז, תעודת זהות
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    for (ci, &(byte_idx, ch)) in chars.iter().enumerate() {
        if ch == 'ת' {
            // ת["'״׳.]?ז\.?
            let mut k = ci + 1;
            if k < chars.len() && matches!(chars[k].1, '"' | '\'' | '״' | '׳' | '.') {
                k += 1;
            }
            if k < chars.len() && chars[k].1 == 'ז' {
                k += 1;
                if k < chars.len() && chars[k].1 == '.' {
                    k += 1;
                }
                let after = if k < chars.len() {
                    &text[chars[k].0..]
                } else {
                    ""
                };
                if match_il_id_number_after(after) {
                    return true;
                }
            }
            // תעודת\s*זהות
            if text[byte_idx..].starts_with("תעודת") {
                let after_t = &text[byte_idx + "תעודת".len()..];
                let after_ws = after_t.trim_start();
                if let Some(rest) = after_ws.strip_prefix("זהות") {
                    if match_il_id_number_after(rest) {
                        return true;
                    }
                }
            }
        }
    }

    // Check ASCII English prefixes (case-insensitive, word-bounded):
    // tz, teudat zehut, id (number|num|no|#)? followed by optional [:#=-]
    let lower = text.to_ascii_lowercase();
    let lb = lower.as_bytes();
    for i in 0..lb.len() {
        if !lb[i].is_ascii_alphabetic() {
            continue;
        }
        let prev_word = i > 0 && (lb[i - 1].is_ascii_alphanumeric() || lb[i - 1] == b'_');
        if prev_word {
            continue;
        }
        let rest = &lower[i..];
        let matched_after: Option<&str> = if let Some(r) = rest.strip_prefix("tz") {
            Some(r)
        } else if let Some(r) = rest.strip_prefix("teudat") {
            let r_ws = r.trim_start();
            if r_ws.len() < r.len() {
                r_ws.strip_prefix("zehut")
            } else {
                None
            }
        } else if let Some(r) = rest.strip_prefix("id") {
            let r_ws = r.trim_start();
            if let Some(r2) = r_ws
                .strip_prefix("number")
                .or_else(|| r_ws.strip_prefix("num"))
                .or_else(|| r_ws.strip_prefix("no"))
                .or_else(|| r_ws.strip_prefix('#'))
            {
                Some(r2)
            } else {
                Some(r)
            }
        } else {
            None
        };

        if let Some(after_kw) = matched_after {
            // Ensure keyword ended on a non-alphanumeric boundary
            if let Some(first) = after_kw.as_bytes().first() {
                if first.is_ascii_alphanumeric() {
                    continue;
                }
            }
            let after_ws = after_kw.trim_start();
            let after_sep = after_ws
                .strip_prefix([':', '#', '=', '-'])
                .unwrap_or(after_ws);
            if match_il_id_number_after(after_sep) {
                return true;
            }
        }
    }

    false
}

fn has_israeli_id(text: &str) -> bool {
    if has_israeli_id_context(text) {
        return true;
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    for i in 0..n {
        if !bytes[i].is_ascii_digit() || prev_is_digit(bytes, i) {
            continue;
        }
        if let Some(p8) = match_digits(bytes, i, 8) {
            let (end, ninth) = if p8 < n && bytes[p8] == b'-' {
                if p8 + 1 < n && bytes[p8 + 1].is_ascii_digit() {
                    (p8 + 2, bytes[p8 + 1])
                } else {
                    continue;
                }
            } else if p8 < n && bytes[p8].is_ascii_digit() {
                (p8 + 1, bytes[p8])
            } else {
                continue;
            };
            if next_is_digit(bytes, end) {
                continue;
            }
            let mut digits = String::with_capacity(9);
            digits.push_str(std::str::from_utf8(&bytes[i..i + 8]).unwrap_or(""));
            digits.push(ninth as char);
            if digits.len() == 9
                && distinct_byte_count(&digits) >= 3
                && !digits.starts_with("0000")
                && israeli_id_valid(&digits)
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 5. US SSNs
// ---------------------------------------------------------------------------

fn has_ssn(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    // Bare AAA-GG-SSSS
    for i in 0..n {
        if prev_is_digit(bytes, i) || i + 11 > n {
            continue;
        }
        if bytes[i + 3] == b'-'
            && bytes[i + 6] == b'-'
            && bytes[i..i + 3].iter().all(|b| b.is_ascii_digit())
            && bytes[i + 4..i + 6].iter().all(|b| b.is_ascii_digit())
            && bytes[i + 7..i + 11].iter().all(|b| b.is_ascii_digit())
            && !next_is_digit(bytes, i + 11)
        {
            let area = &bytes[i..i + 3];
            let group = &bytes[i + 4..i + 6];
            let serial = &bytes[i + 7..i + 11];
            if area != b"000"
                && area != b"666"
                && area[0] != b'9'
                && group != b"00"
                && serial != b"0000"
            {
                return true;
            }
        }
    }

    // Context-tagged: (ssn|social security( number)?)\s*[:#=-]?\s*\d{3}[\s-]?\d{2}[\s-]?\d{4}
    let lower = text.to_ascii_lowercase();
    let lb = lower.as_bytes();
    for i in 0..lb.len() {
        if !lb[i].is_ascii_alphabetic() {
            continue;
        }
        let prev_word = i > 0 && (lb[i - 1].is_ascii_alphanumeric() || lb[i - 1] == b'_');
        if prev_word {
            continue;
        }
        let rest = &lower[i..];
        let after_kw = if let Some(r) = rest.strip_prefix("ssn") {
            Some(r)
        } else if let Some(r) = rest.strip_prefix("social") {
            let r_ws = r.trim_start();
            if r_ws.len() < r.len() {
                if let Some(r2) = r_ws.strip_prefix("security") {
                    let r2_ws = r2.trim_start();
                    if r2_ws.len() < r2.len() {
                        Some(r2_ws.strip_prefix("number").unwrap_or(r2))
                    } else {
                        Some(r2)
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(after) = after_kw {
            if let Some(first) = after.as_bytes().first() {
                if first.is_ascii_alphanumeric() {
                    continue;
                }
            }
            let s = after.trim_start();
            let s = s.strip_prefix([':', '#', '=', '-']).unwrap_or(s);
            let s = s.trim_start();
            let sb = s.as_bytes();
            if let Some(p1) = match_digits(sb, 0, 3) {
                let p1 = if p1 < sb.len() && matches!(sb[p1], b' ' | b'-' | b'\t') {
                    p1 + 1
                } else {
                    p1
                };
                if let Some(p2) = match_digits(sb, p1, 2) {
                    let p2 = if p2 < sb.len() && matches!(sb[p2], b' ' | b'-' | b'\t') {
                        p2 + 1
                    } else {
                        p2
                    };
                    if let Some(p3) = match_digits(sb, p2, 4) {
                        if p3 >= sb.len()
                            || (!sb[p3].is_ascii_alphanumeric() && sb[p3] != b'_')
                        {
                            return true;
                        }
                    }
                }
            }
        }
    }

    false
}

// ---------------------------------------------------------------------------
// 6. IPv4 and IPv6 addresses
// ---------------------------------------------------------------------------

fn parse_ipv4_octet(bytes: &[u8], start: usize) -> Option<usize> {
    let mut end = start;
    while end < bytes.len() && end - start < 3 && bytes[end].is_ascii_digit() {
        end += 1;
    }
    let len = end - start;
    if len == 0 {
        return None;
    }
    // Match Python regex: (?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d) (no leading zeros like 01 or 001)
    if len > 1 && bytes[start] == b'0' {
        return None;
    }
    let val: u16 = std::str::from_utf8(&bytes[start..end]).ok()?.parse().ok()?;
    if val <= 255 {
        Some(end)
    } else {
        None
    }
}

fn has_ipv4(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();
    for i in 0..n {
        if !bytes[i].is_ascii_digit() {
            continue;
        }
        if i > 0 && (bytes[i - 1].is_ascii_digit() || matches!(bytes[i - 1], b'.' | b'v' | b'V')) {
            continue;
        }
        let Some(p1) = parse_ipv4_octet(bytes, i) else {
            continue;
        };
        if p1 >= n || bytes[p1] != b'.' {
            continue;
        }
        let Some(p2) = parse_ipv4_octet(bytes, p1 + 1) else {
            continue;
        };
        if p2 >= n || bytes[p2] != b'.' {
            continue;
        }
        let Some(p3) = parse_ipv4_octet(bytes, p2 + 1) else {
            continue;
        };
        if p3 >= n || bytes[p3] != b'.' {
            continue;
        }
        let Some(p4) = parse_ipv4_octet(bytes, p3 + 1) else {
            continue;
        };
        if p4 < n && (bytes[p4].is_ascii_digit() || bytes[p4] == b'.') {
            continue;
        }
        return true;
    }
    false
}

fn is_ipv6_token(token: &str) -> bool {
    let mut cleaned = token.trim_matches(&[
        '.', ',', '!', '?', ';', ':', '"', '\'', '(', ')', '{', '}', '<', '>',
    ][..]);
    if cleaned.is_empty() {
        return false;
    }
    if let Some(rest) = cleaned.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            cleaned = &rest[..end];
        } else {
            cleaned = rest;
        }
    }
    cleaned = cleaned.trim_matches(STRIP_PUNCT);
    if cleaned.is_empty() {
        return false;
    }
    if let Some(pct) = cleaned.find('%') {
        cleaned = &cleaned[..pct];
    }
    let colons = cleaned.bytes().filter(|&b| b == b':').count();
    if colons < 2 {
        return false;
    }
    if !cleaned.contains("::") && colons < 3 {
        return false;
    }
    Ipv6Addr::from_str(cleaned).is_ok()
}

// ---------------------------------------------------------------------------
// 7. URLs with query strings, auth credentials, or sensitive fragments
// ---------------------------------------------------------------------------

const URL_SCHEMES: &[&str] = &[
    "https",
    "http",
    "ftps",
    "ftp",
    "wss",
    "ws",
    "postgresql",
    "postgres",
    "mysql",
    "mongodb+srv",
    "mongodb",
    "rediss",
    "redis",
    "amqps",
    "amqp",
];

const SENSITIVE_FRAG_KEYS: &[&str] = &[
    "access_token=",
    "accesstoken=",
    "id_token=",
    "idtoken=",
    "refresh_token=",
    "refreshtoken=",
    "token=",
    "api_key=",
    "apikey=",
    "key=",
    "secret=",
    "auth=",
    "session=",
    "code=",
];

fn has_sensitive_fragment(frag: &str) -> bool {
    let lower = frag.to_ascii_lowercase();
    for part in lower.split(['&', '#']) {
        if SENSITIVE_FRAG_KEYS.iter().any(|k| part.starts_with(k)) {
            return true;
        }
    }
    false
}

fn has_url_with_params_or_auth(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let n = lb.len();

    // Scheme URLs
    let mut pos = 0;
    while let Some(rel) = lower[pos..].find("://") {
        let sep = pos + rel;
        // Check if preceded by a known scheme on a word boundary
        let mut matched_scheme = false;
        for &scheme in URL_SCHEMES {
            if sep >= scheme.len() && &lower[sep - scheme.len()..sep] == scheme {
                let start = sep - scheme.len();
                let prev_word =
                    start > 0 && (lb[start - 1].is_ascii_alphanumeric() || lb[start - 1] == b'_');
                if !prev_word {
                    matched_scheme = true;
                    break;
                }
            }
        }
        if matched_scheme {
            let after = sep + 3;
            let mut end = after;
            while end < n
                && !lb[end].is_ascii_whitespace()
                && !matches!(lb[end], b'<' | b'>' | b'"' | b'\'' | b')' | b']')
            {
                end += 1;
            }
            let raw = text[after..end].trim_end_matches(['.', ',', '!', '?', ';', ':']);
            // Split authority / path / query / fragment
            let (before_frag, frag) = match raw.find('#') {
                Some(idx) => (&raw[..idx], Some(&raw[idx + 1..])),
                None => (raw, None),
            };
            let (before_query, query) = match before_frag.find('?') {
                Some(idx) => (&before_frag[..idx], Some(&before_frag[idx + 1..])),
                None => (before_frag, None),
            };
            let authority = match before_query.find('/') {
                Some(idx) => &before_query[..idx],
                None => before_query,
            };
            if authority.contains('@') {
                return true;
            }
            if let Some(q) = query {
                if !q.is_empty() {
                    return true;
                }
            }
            if let Some(f) = frag {
                if has_sensitive_fragment(f) {
                    return true;
                }
            }
        }
        pos = sep + 3;
    }

    // Bare URL with query: domain.tld/path?query
    for raw_tok in text.split_whitespace() {
        let tok = raw_tok.trim_matches(STRIP_PUNCT);
        if tok.contains("://") {
            continue;
        }
        if let Some(slash) = tok.find('/') {
            let host = &tok[..slash];
            let path_q = &tok[slash + 1..];
            if let Some(q_idx) = path_q.find('?') {
                let query_part = &path_q[q_idx + 1..];
                let query_before_hash = query_part.split('#').next().unwrap_or("");
                if !query_before_hash.is_empty() && is_valid_bare_domain(host) {
                    return true;
                }
            }
        }
    }

    false
}

fn is_valid_bare_domain(host: &str) -> bool {
    let labels: Vec<&str> = host.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    let tld = labels[labels.len() - 1];
    if !(2..=12).contains(&tld.len()) || !tld.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    for &lbl in &labels[..labels.len() - 1] {
        if lbl.is_empty() || lbl.len() > 63 {
            return false;
        }
        let b = lbl.as_bytes();
        if !b[0].is_ascii_alphanumeric() || !b[b.len() - 1].is_ascii_alphanumeric() {
            return false;
        }
        if !b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'-') {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// 8. API keys, JWTs, auth headers, private keys, secret assignments, hex secrets
// ---------------------------------------------------------------------------

fn has_pem_private_key(text: &str) -> bool {
    let mut pos = 0;
    while let Some(rel) = text[pos..].find("-----BEGIN ") {
        let start = pos + rel + "-----BEGIN ".len();
        if let Some(end_rel) = text[start..].find("PRIVATE KEY-----") {
            let mid = &text[start..start + end_rel];
            if mid
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b' ')
            {
                return true;
            }
        }
        pos = start;
    }
    false
}

fn is_word_boundary_before(bytes: &[u8], i: usize) -> bool {
    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_')
}

fn is_word_boundary_after(bytes: &[u8], i: usize) -> bool {
    i >= bytes.len() || !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
}

fn has_token_pattern(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    for i in 0..n {
        if !is_word_boundary_before(bytes, i) {
            continue;
        }
        let rest = &bytes[i..];

        // gh[pousr]_[A-Za-z0-9_]{20,}
        if rest.len() >= 24
            && rest[0] == b'g'
            && rest[1] == b'h'
            && matches!(rest[2], b'p' | b'o' | b'u' | b's' | b'r')
            && rest[3] == b'_'
        {
            let len = rest[4..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
                .count();
            if len >= 20 {
                return true;
            }
        }

        // github_pat_[A-Za-z0-9_]{20,}
        if rest.starts_with(b"github_pat_") {
            let len = rest[11..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
                .count();
            if len >= 20 {
                return true;
            }
        }

        // sk-(?:proj-|ant-)?[A-Za-z0-9\-_]{16,}
        if rest.starts_with(b"sk-") {
            let mut body = &rest[3..];
            if body.starts_with(b"proj-") {
                body = &body[5..];
            } else if body.starts_with(b"ant-") {
                body = &body[4..];
            }
            let len = body
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'-' || **b == b'_')
                .count();
            if len >= 16 {
                return true;
            }
        }

        // (?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}
        if (rest.starts_with(b"sk_live_")
            || rest.starts_with(b"sk_test_")
            || rest.starts_with(b"pk_live_")
            || rest.starts_with(b"pk_test_")
            || rest.starts_with(b"rk_live_")
            || rest.starts_with(b"rk_test_"))
            && rest.len() >= 24
        {
            let len = rest[8..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric())
                .count();
            if len >= 16 && is_word_boundary_after(bytes, i + 8 + len) {
                return true;
            }
        }

        // whsec_[A-Za-z0-9]{16,}
        if rest.starts_with(b"whsec_") {
            let len = rest[6..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric())
                .count();
            if len >= 16 && is_word_boundary_after(bytes, i + 6 + len) {
                return true;
            }
        }

        // AWS access keys: (AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[0-9A-Z]{16}
        if rest.len() >= 20
            && (rest.starts_with(b"AKIA")
                || rest.starts_with(b"ASIA")
                || rest.starts_with(b"AGPA")
                || rest.starts_with(b"AIDA")
                || rest.starts_with(b"AROA")
                || rest.starts_with(b"AIPA")
                || rest.starts_with(b"ANPA")
                || rest.starts_with(b"ANVA"))
            && rest[4..20]
                .iter()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
            && is_word_boundary_after(bytes, i + 20)
        {
            return true;
        }

        // Google API key: AIza[0-9A-Za-z\-_]{30,}
        if rest.starts_with(b"AIza") {
            let len = rest[4..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'-' || **b == b'_')
                .count();
            if len >= 30 {
                return true;
            }
        }

        // Slack tokens: xox[baprs]-[0-9A-Za-z\-]{10,}
        if rest.len() >= 15
            && rest.starts_with(b"xox")
            && matches!(rest[3], b'b' | b'a' | b'p' | b'r' | b's')
            && rest[4] == b'-'
        {
            let len = rest[5..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'-')
                .count();
            if len >= 10 {
                return true;
            }
        }

        // Telegram bot token: \d{8,11}:[A-Za-z0-9_-]{30,}
        if rest[0].is_ascii_digit() {
            let d_len = rest.iter().take_while(|b| b.is_ascii_digit()).count();
            if (8..=11).contains(&d_len) && d_len < rest.len() && rest[d_len] == b':' {
                let t_len = rest[d_len + 1..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_' || **b == b'-')
                    .count();
                if t_len >= 30 {
                    return true;
                }
            }
        }

        // JWT: eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}
        if rest.starts_with(b"eyJ") {
            let p1 = rest[3..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_' || **b == b'-')
                .count();
            if p1 >= 10 && 3 + p1 < rest.len() && rest[3 + p1] == b'.' {
                let s2 = 3 + p1 + 1;
                let p2 = rest[s2..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_' || **b == b'-')
                    .count();
                if p2 >= 10 && s2 + p2 < rest.len() && rest[s2 + p2] == b'.' {
                    let s3 = s2 + p2 + 1;
                    let p3 = rest[s3..]
                        .iter()
                        .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_' || **b == b'-')
                        .count();
                    if p3 >= 10 {
                        return true;
                    }
                }
            }
        }

        // Bearer <12+ chars> (case-insensitive)
        if rest.len() >= 19 && rest[..6].eq_ignore_ascii_case(b"bearer") && rest[6].is_ascii_whitespace() {
            let mut p = 6;
            while p < rest.len() && rest[p].is_ascii_whitespace() {
                p += 1;
            }
            let tok_len = rest[p..]
                .iter()
                .take_while(|b| {
                    b.is_ascii_alphanumeric()
                        || matches!(**b, b'-' | b'.' | b'_' | b'~' | b'+' | b'/')
                })
                .count();
            if tok_len >= 12 {
                return true;
            }
        }
    }

    false
}

const SECRET_ASSIGN_KEYS: &[&str] = &[
    "api_key",
    "api-key",
    "apikey",
    "api_secret",
    "api-secret",
    "apisecret",
    "client_secret",
    "client-secret",
    "clientsecret",
    "access_token",
    "access-token",
    "accesstoken",
    "refresh_token",
    "refresh-token",
    "refreshtoken",
    "auth_token",
    "auth-token",
    "authtoken",
    "secret_key",
    "secret-key",
    "secretkey",
    "private_key",
    "private-key",
    "privatekey",
    "password",
    "passwd",
    "pwd",
];

fn has_secret_assignment_value(after_op: &str) -> bool {
    let s = after_op.trim_start();
    let s = s.strip_prefix(['\'', '"']).unwrap_or(s);
    let val_len = s
        .chars()
        .take_while(|c| !c.is_whitespace() && *c != '\'' && *c != '"')
        .count();
    val_len >= 4
}

fn has_secret_assignment(text: &str) -> bool {
    // English keys
    let lower = text.to_ascii_lowercase();
    let lb = lower.as_bytes();
    for i in 0..lb.len() {
        if !lb[i].is_ascii_alphabetic() || !is_word_boundary_before(lb, i) {
            continue;
        }
        let rest = &lower[i..];
        for &key in SECRET_ASSIGN_KEYS {
            if let Some(after_k) = rest.strip_prefix(key) {
                if let Some(&first) = after_k.as_bytes().first() {
                    if first.is_ascii_alphanumeric() || first == b'_' {
                        continue;
                    }
                }
                let s = after_k.trim_start();
                let after_op = if let Some(r) = s.strip_prefix([':', '=']) {
                    Some(r)
                } else if let Some(r) = s.strip_prefix("is") {
                    if r.starts_with(char::is_whitespace) {
                        Some(r)
                    } else {
                        None
                    }
                } else if let Some(r) = s.strip_prefix("was") {
                    if r.starts_with(char::is_whitespace) {
                        Some(r)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ao) = after_op {
                    if has_secret_assignment_value(ao) {
                        return true;
                    }
                }
            }
        }
    }

    // Hebrew: (?:^|[\s"'(\[])(ה?סיסמה|ה?ססמה)\s*(?:[:=]|היא|is|was)\s*['"]?[^\s'"]{4,}
    let he_keys = ["הסיסמה", "סיסמה", "הססמה", "ססמה"];
    for (byte_idx, _) in text.char_indices() {
        if byte_idx > 0 {
            let prev = text[..byte_idx].chars().next_back().unwrap();
            if !(prev.is_whitespace() || matches!(prev, '"' | '\'' | '(' | '[')) {
                continue;
            }
        }
        let rest = &text[byte_idx..];
        for &hk in &he_keys {
            if let Some(after_k) = rest.strip_prefix(hk) {
                let s = after_k.trim_start();
                let after_op = if let Some(r) = s.strip_prefix([':', '=']) {
                    Some(r)
                } else if let Some(r) = s.strip_prefix("היא") {
                    if r.starts_with(char::is_whitespace) {
                        Some(r)
                    } else {
                        None
                    }
                } else if s.len() >= 3
                    && s.is_char_boundary(2)
                    && s[..2].eq_ignore_ascii_case("is")
                    && s[2..].starts_with(char::is_whitespace)
                {
                    Some(&s[2..])
                } else if s.len() >= 4
                    && s.is_char_boundary(3)
                    && s[..3].eq_ignore_ascii_case("was")
                    && s[3..].starts_with(char::is_whitespace)
                {
                    Some(&s[3..])
                } else {
                    None
                };
                if let Some(ao) = after_op {
                    if has_secret_assignment_value(ao) {
                        return true;
                    }
                }
            }
        }
    }

    false
}

fn has_hex_secret(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        if !bytes[i].is_ascii_hexdigit() || (i > 0 && bytes[i - 1].is_ascii_alphanumeric()) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        let trailing_alnum = i < n && bytes[i].is_ascii_alphanumeric();
        let len = i - start;
        if !trailing_alnum && len >= 32 {
            let slice = &bytes[start..i];
            let has_digit = slice.iter().any(|b| b.is_ascii_digit());
            let has_alpha = slice.iter().any(|b| b.is_ascii_alphabetic());
            if (has_digit && has_alpha) || len >= 40 {
                return true;
            }
        }
    }
    false
}

fn has_secret_or_token(text: &str) -> bool {
    has_pem_private_key(text)
        || has_token_pattern(text)
        || has_secret_assignment(text)
        || has_hex_secret(text)
}

// ---------------------------------------------------------------------------
// 9. User home paths (macOS, Linux, Windows)
// ---------------------------------------------------------------------------

fn has_user_home_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    for i in 0..n {
        // Unix: (?<!\w)/(?:Users|home)/[A-Za-z0-9._-]+
        if bytes[i] == b'/' {
            let prev_word =
                i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            if !prev_word {
                let rest = &bytes[i + 1..];
                let after = if let Some(r) = rest.strip_prefix(b"Users/") {
                    Some(r)
                } else {
                    rest.strip_prefix(b"home/")
                };
                if let Some(a) = after {
                    if let Some(&first) = a.first() {
                        if first.is_ascii_alphanumeric() || matches!(first, b'.' | b'_' | b'-') {
                            return true;
                        }
                    }
                }
            }
        }

        // Windows: (?<![A-Za-z])[A-Za-z]:[/\\]Users[/\\][^/\\\s]+ (case-insensitive)
        if bytes[i].is_ascii_alphabetic()
            && (i == 0 || !bytes[i - 1].is_ascii_alphabetic())
            && i + 9 <= n
            && bytes[i + 1] == b':'
            && matches!(bytes[i + 2], b'/' | b'\\')
            && bytes[i + 3..i + 8].eq_ignore_ascii_case(b"users")
            && matches!(bytes[i + 8], b'/' | b'\\')
        {
            if i + 9 < n {
                let next = bytes[i + 9];
                if !matches!(next, b'/' | b'\\') && !next.is_ascii_whitespace() {
                    return true;
                }
            }
        }
    }

    false
}

// ---------------------------------------------------------------------------
// 10. IBAN candidates (ISO 13616 MOD-97)
// ---------------------------------------------------------------------------

fn has_iban(text: &str) -> bool {
    let bytes = text.as_bytes();
    let n = bytes.len();

    for i in 0..n {
        if i + 15 > n || !is_word_boundary_before(bytes, i) {
            continue;
        }
        if !(bytes[i].is_ascii_alphabetic()
            && bytes[i + 1].is_ascii_alphabetic()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit())
        {
            continue;
        }
        let mut compact = String::with_capacity(34);
        for &b in &bytes[i..i + 4] {
            compact.push(b.to_ascii_uppercase() as char);
        }
        let mut p = i + 4;
        let mut groups = 0usize;
        while p < n && groups < 8 && compact.len() <= 34 {
            let mut next_p = p;
            if bytes[next_p] == b' ' || bytes[next_p] == b'-' {
                next_p += 1;
            }
            let g_start = next_p;
            while next_p < n && next_p - g_start < 4 && bytes[next_p].is_ascii_alphanumeric() {
                next_p += 1;
            }
            let g_len = next_p - g_start;
            if g_len < 2 {
                break;
            }
            for &b in &bytes[g_start..next_p] {
                compact.push(b.to_ascii_uppercase() as char);
            }
            p = next_p;
            groups += 1;
            if groups >= 3
                && (15..=34).contains(&compact.len())
                && is_word_boundary_after(bytes, p)
                && iban_mod97_valid(&compact)
            {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// 11. High-entropy password / secret tokens
// ---------------------------------------------------------------------------

fn is_high_entropy_secret_token(raw_token: &str) -> bool {
    let tok = raw_token.trim_matches(STRIP_PUNCT);
    if tok.len() < 8 || !tok.is_ascii() {
        return false;
    }

    // Inspect path segments of plain URLs individually so clean URLs stay safe
    // while URLs containing random high-entropy invite/reset tokens are blocked.
    if let Some(scheme_sep) = tok.find("://") {
        let after_scheme = &tok[scheme_sep + 3..];
        if let Some(path_start) = after_scheme.find('/') {
            let path_and_more = &after_scheme[path_start + 1..];
            let path_only = path_and_more
                .split(['?', '#'])
                .next()
                .unwrap_or("");
            for seg in path_only.split('/') {
                if !seg.is_empty() && is_high_entropy_secret_token(seg) {
                    return true;
                }
            }
        }
        return false;
    }

    let has_lower = tok.bytes().any(|b| b.is_ascii_lowercase());
    let has_upper = tok.bytes().any(|b| b.is_ascii_uppercase());
    let has_digit = tok.bytes().any(|b| b.is_ascii_digit());
    let has_special = tok.chars().any(|c| PASSWORD_SYMBOLS.contains(c));
    let classes = (has_lower as u8) + (has_upper as u8) + (has_digit as u8) + (has_special as u8);
    if classes < 2 {
        return false;
    }

    let entropy = shannon_entropy(tok);

    // Rule A: classic 4-class password (e.g. P@ssw0rd!, K9$mP2#x)
    if tok.len() >= 8 && classes == 4 && entropy >= 2.7 {
        return true;
    }

    // Rule B: 3-class password containing a genuine password symbol
    if tok.len() >= 10 && classes >= 3 && has_special && entropy >= 3.1 {
        return true;
    }

    // Rule C: 3-class mixed-case + digits random token
    let transitions = digit_letter_transitions(tok);
    if tok.len() >= 12
        && has_lower
        && has_upper
        && has_digit
        && transitions >= 3
        && entropy >= 3.4
    {
        return true;
    }

    // Rule D: long random alphanumeric secret/token (16+ chars with interleaved digits)
    if tok.len() >= 16
        && has_digit
        && (has_lower || has_upper)
        && transitions >= 4
        && entropy >= 3.5
    {
        return true;
    }

    false
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Run strict local personal-info & secret checks on `text`.
pub fn check_pii(text: &str, check_high_entropy: bool) -> PiiCheckResult {
    if text.is_empty() {
        return PiiCheckResult {
            safe: true,
            reasons: Vec::new(),
        };
    }

    let mut reasons = Vec::new();

    if has_email(text) {
        reasons.push("email".to_string());
    }
    if has_phone_number(text) {
        reasons.push("phone_number".to_string());
    }
    if has_credit_card(text) {
        reasons.push("credit_card".to_string());
    }
    if has_israeli_id(text) {
        reasons.push("israeli_id".to_string());
    }
    if has_ssn(text) {
        reasons.push("ssn".to_string());
    }

    let mut has_ip = has_ipv4(text);
    if !has_ip && text.contains(':') {
        for raw_tok in text.split_whitespace() {
            if is_ipv6_token(raw_tok) {
                has_ip = true;
                break;
            }
        }
    }
    if has_ip {
        reasons.push("ip_address".to_string());
    }

    if has_url_with_params_or_auth(text) {
        reasons.push("url_with_params_or_auth".to_string());
    }
    if has_secret_or_token(text) {
        reasons.push("secret_or_token".to_string());
    }
    if has_user_home_path(text) {
        reasons.push("user_home_path".to_string());
    }
    if has_iban(text) {
        reasons.push("iban".to_string());
    }

    if check_high_entropy {
        for raw_tok in text.split_whitespace() {
            if is_high_entropy_secret_token(raw_tok) {
                reasons.push("high_entropy_token".to_string());
                break;
            }
        }
    }

    PiiCheckResult {
        safe: reasons.is_empty(),
        reasons,
    }
}

fn strip_decision_prefix(item: &str) -> &str {
    // Match ^[a-z_]+\[[a-z0-9_>-]+\]: (case-insensitive)
    let bytes = item.as_bytes();
    let mut i = 0;
    while i < bytes.len() && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
        i += 1;
    }
    if i == 0 || i >= bytes.len() || bytes[i] != b'[' {
        return item;
    }
    i += 1;
    let inner_start = i;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'>' | b'-'))
    {
        i += 1;
    }
    if i == inner_start || i + 1 >= bytes.len() || bytes[i] != b']' || bytes[i + 1] != b':' {
        return item;
    }
    &item[i + 2..]
}

fn is_decision_reason_start(inner: &str) -> bool {
    let bytes = inner.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    let mut i = 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
        i += 1;
    }
    i == bytes.len() || matches!(bytes[i], b':' | b'(')
}

fn strip_trailing_decision_reason(item: &str) -> &str {
    if !item.ends_with(')') {
        return item;
    }
    let mut depth = 0i32;
    let mut open_idx: Option<usize> = None;
    for (idx, ch) in item.char_indices().rev() {
        if ch == ')' {
            depth += 1;
        } else if ch == '(' {
            depth -= 1;
            if depth == 0 {
                open_idx = Some(idx);
                break;
            }
        }
    }
    let Some(oi) = open_idx else {
        return item;
    };
    if oi == 0 {
        return item;
    }
    let inner = item[oi + 1..item.len() - 1].trim();
    if is_decision_reason_start(inner) {
        &item[..oi]
    } else {
        item
    }
}

fn extract_decision_summary_user_tokens(summary: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    for raw_item in summary.split(';') {
        let item = raw_item.trim();
        if item.is_empty() {
            continue;
        }
        let item = strip_decision_prefix(item);
        let item = strip_trailing_decision_reason(item);
        for part in item.replace("->", " ").split_whitespace() {
            if !part.is_empty() {
                tokens.push(part.to_string());
            }
        }
    }
    tokens
}

/// Check `recent_decisions_summary` for PII/secrets without false-positiving on
/// retype's own numeric detector traces (e.g. `typo_fix[us]:teh->the(typo:swap(z:3.0->7.7))`).
pub fn check_decision_summary_pii(summary: &str) -> PiiCheckResult {
    if summary.is_empty() {
        return PiiCheckResult {
            safe: true,
            reasons: Vec::new(),
        };
    }
    let mut res = check_pii(summary, false);
    for tok in extract_decision_summary_user_tokens(summary) {
        if is_high_entropy_secret_token(&tok) {
            if !res.reasons.iter().any(|r| r == "high_entropy_token") {
                res.reasons.push("high_entropy_token".to_string());
            }
            break;
        }
    }
    res.safe = res.reasons.is_empty();
    res
}

/// Run `check_pii` across multiple text fields and combine deduplicated reasons.
pub fn check_texts_pii<'a, I>(texts: I) -> PiiCheckResult
where
    I: IntoIterator<Item = &'a str>,
{
    let mut combined = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    for t in texts {
        if t.is_empty() {
            continue;
        }
        let res = check_pii(t, true);
        for reason in res.reasons {
            if seen.insert(reason.clone()) {
                combined.push(reason);
            }
        }
    }
    PiiCheckResult {
        safe: combined.is_empty(),
        reasons: combined,
    }
}

/// Return `true` only when `check_pii(text, true)` reports zero PII/secret findings.
pub fn is_safe_to_upload(text: &str) -> bool {
    check_pii(text, true).safe
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clean_prose_and_hebrew_safe() {
        assert!(is_safe_to_upload("hello world, this is a normal sentence!"));
        assert!(is_safe_to_upload("שלום עולם, מה נשמע היום?"));
        assert!(is_safe_to_upload("Hey @grok check v1.2.3.4 on https://github.com/uriva/retype"));
        assert!(is_safe_to_upload("MacBookPro2026 and iPhone15Pro are great"));
    }

    #[test]
    fn test_email() {
        let res = check_pii("contact me at alice.smith+tag@example.co.il please", true);
        assert!(!res.safe);
        assert!(res.reasons.contains(&"email".to_string()));
    }

    #[test]
    fn test_phone_numbers() {
        assert!(check_pii("call 054-123-4567", true)
            .reasons
            .contains(&"phone_number".to_string()));
        assert!(check_pii("office 03-555-1234", true)
            .reasons
            .contains(&"phone_number".to_string()));
        assert!(check_pii("+972 52 123 4567", true)
            .reasons
            .contains(&"phone_number".to_string()));
        assert!(check_pii("US (415) 555-2671", true)
            .reasons
            .contains(&"phone_number".to_string()));
        assert!(check_pii("UK +44 20 7946 0958", true)
            .reasons
            .contains(&"phone_number".to_string()));
    }

    #[test]
    fn test_credit_card() {
        assert!(check_pii("card 4111-1111-1111-1111", true)
            .reasons
            .contains(&"credit_card".to_string()));
        // Valid Luhn 16-digit without separators
        assert!(check_pii("pay 4532015112830366", true)
            .reasons
            .contains(&"credit_card".to_string()));
    }

    #[test]
    fn test_israeli_id() {
        // Valid Teudat Zehut checksum: 123456782
        assert!(israeli_id_valid("123456782"));
        assert!(check_pii("my number is 123456782", true)
            .reasons
            .contains(&"israeli_id".to_string()));
        assert!(check_pii("ת\"ז 12345678", true)
            .reasons
            .contains(&"israeli_id".to_string()));
        assert!(check_pii("TZ: 98765432", true)
            .reasons
            .contains(&"israeli_id".to_string()));
    }

    #[test]
    fn test_ssn() {
        assert!(check_pii("123-45-6789", true)
            .reasons
            .contains(&"ssn".to_string()));
        assert!(!check_pii("000-45-6789", true)
            .reasons
            .contains(&"ssn".to_string()));
        assert!(check_pii("SSN: 123456789", true)
            .reasons
            .contains(&"ssn".to_string()));
    }

    #[test]
    fn test_ip_addresses() {
        assert!(check_pii("server at 192.168.1.42", true)
            .reasons
            .contains(&"ip_address".to_string()));
        assert!(!check_pii("version v1.2.3.4", true)
            .reasons
            .contains(&"ip_address".to_string()));
        assert!(check_pii("ipv6 [2001:db8::1]:8080", true)
            .reasons
            .contains(&"ip_address".to_string()));
    }

    #[test]
    fn test_urls_with_params_or_auth() {
        assert!(check_pii("https://user:pass@example.com/db", true)
            .reasons
            .contains(&"url_with_params_or_auth".to_string()));
        assert!(check_pii("https://example.com/reset?token=abc", true)
            .reasons
            .contains(&"url_with_params_or_auth".to_string()));
        assert!(check_pii("https://example.com/cb#access_token=xyz", true)
            .reasons
            .contains(&"url_with_params_or_auth".to_string()));
        assert!(check_pii("example.com/search?q=secret", true)
            .reasons
            .contains(&"url_with_params_or_auth".to_string()));
        assert!(is_safe_to_upload("https://example.com/docs/intro"));
    }

    #[test]
    fn test_secrets_and_tokens() {
        assert!(check_pii("ghp_abcdefghijklmnopqrstuvwxyz123456", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("AKIAIOSFODNN7EXAMPLE", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("password = mysecretpass", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("הסיסמה היא סודית123", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("Bearer abcdefghijklmnop", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
        assert!(check_pii("deadbeef0123456789abcdef01234567", true)
            .reasons
            .contains(&"secret_or_token".to_string()));
    }

    #[test]
    fn test_home_paths_and_iban() {
        assert!(check_pii("opened /home/alice/notes.txt", true)
            .reasons
            .contains(&"user_home_path".to_string()));
        assert!(check_pii(r"C:\Users\Bob\Desktop\file.txt", true)
            .reasons
            .contains(&"user_home_path".to_string()));
        assert!(check_pii("IBAN DE89 3704 0044 0532 0130 00", true)
            .reasons
            .contains(&"iban".to_string()));
    }

    #[test]
    fn test_high_entropy_and_decision_summary() {
        assert!(check_pii("my pw is P@ssw0rd!", true)
            .reasons
            .contains(&"high_entropy_token".to_string()));
        // Detector trace in decision summary should NOT false-positive
        let clean_summary = "typo_fix[us]:teh->the(typo:swap(z:3.0->7.7, dlm:+1.37)); keep[us]:world";
        assert!(check_decision_summary_pii(clean_summary).safe);
        // Real password inside decision summary SHOULD be caught
        let dirty_summary = "keep[us]:P@ssw0rd!(keep:ok)";
        assert!(!check_decision_summary_pii(dirty_summary).safe);
    }
}
