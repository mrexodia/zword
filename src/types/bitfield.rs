//! Read-time bitfield read/write synthesis for [`super::present`].
//!
//! Compilers lower C/C++ bitfield reads and writes to storage-unit loads and
//! stores wrapped in shift, rotate (`__rotate_left32`/`__rotate_left64` for
//! PowerPC `rlwinm`/`rlwimi`), and mask read-modify-write sequences. Once
//! struct-pointer resolution has named the base pointer (`this`, `p`, ...),
//! this pass recognizes those exact bit-span patterns and rewrites them to
//! `base->bitfield` reads and `base->bitfield = value;` assignments using
//! [`super::layout::bitfield_at`] / [`super::layout::bitfield_for_mask`].
//!
//! Unmasked raw loads/stores of a bitfield storage word (with no bit-span
//! selection) are left untouched.

use super::c::Resolver;
use super::layout::{self, PathStep};
use super::model::{Abi, Ty, TypeDef};

/// One struct-pointer variable visible on the current function's rendered lines.
pub(crate) struct StructPtr {
    pub shown: String,
    pub pointee: Ty,
    pub def: TypeDef,
    pub element: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RawDeref {
    base: String,
    offset: u64,
    bits: u32,
    access_size: u64,
}

/// Attempts to rewrite bitfield writes (`LHS = RMW;`) and/or bitfield reads
/// (`__rotate_left32(D, r) & m`, `(D >> s) & m`, `(D & m) >> s`, `D & m`,
/// `D >> s`) on one rendered line (without leading indentation).
///
/// Returns `Some((rewritten, used_pointees))` only when at least one exact
/// bitfield match succeeded.
pub(crate) fn rewrite_line(
    trimmed: &str,
    ptrs: &[StructPtr],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(String, Vec<Ty>)> {
    if ptrs.is_empty() || !trimmed.contains("*(") {
        return None;
    }
    let mut used = Vec::new();
    let mut text = trimmed.to_owned();
    let mut changed = false;

    if let Some((rewritten, ty)) = rewrite_write_statement(&text, ptrs, abi, resolver) {
        text = rewritten;
        used.push(ty);
        changed = true;
    }

    // Rewrite bitfield read expressions (also cleans RHS of a rewritten write
    // when copying one bitfield into another, e.g. `a->f1 = b->f2;`).
    for _ in 0..8 {
        if let Some((rewritten, ty)) = rewrite_one_read(&text, ptrs, abi, resolver) {
            text = rewritten;
            used.push(ty);
            changed = true;
        } else {
            break;
        }
    }

    changed.then_some((text, used))
}

/// Formats `base->a.b` or `base[k].a.b` for a resolved bitfield path.
fn format_member(base: &str, ptr: &StructPtr, access_offset: u64, path: &[PathStep]) -> String {
    let index = access_offset / ptr.element;
    let mut out = if index > 0 {
        format!("{base}[{index}]")
    } else {
        base.to_owned()
    };
    for (i, step) in path.iter().enumerate() {
        match step {
            PathStep::Field(name) => {
                out.push_str(if i == 0 && index == 0 { "->" } else { "." });
                out.push_str(name);
            }
            PathStep::Index(k) => {
                out.push('[');
                out.push_str(&k.to_string());
                out.push(']');
            }
        }
    }
    out
}

fn lookup_bitfield(
    deref: &RawDeref,
    shift: u32,
    width: u32,
    ptrs: &[StructPtr],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(String, Ty)> {
    let ptr = ptrs.iter().find(|p| p.shown == deref.base)?;
    if ptr.element == 0 {
        return None;
    }
    let within = deref.offset % ptr.element;
    let (path, _) = layout::bitfield_at(
        &ptr.def,
        within,
        deref.access_size,
        shift,
        width,
        abi,
        resolver,
    )?;
    let member = format_member(&deref.base, ptr, deref.offset, &path);
    Some((member, ptr.pointee.clone()))
}

fn lookup_bitfield_mask(
    deref: &RawDeref,
    mask: u64,
    ptrs: &[StructPtr],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(String, Ty, u32, u32)> {
    let (shift, width) = layout::contiguous_bit_range(mask)?;
    let (member, ty) = lookup_bitfield(deref, shift, width, ptrs, abi, resolver)?;
    Some((member, ty, shift, width))
}

fn full_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Parses an integer literal (`0x...` or decimal).
fn parse_int(s: &str) -> Option<u64> {
    let s = strip_parens(s.trim()).trim();
    let s = s.trim_end_matches(['u', 'U', 'l', 'L']);
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
        s.parse::<u64>().ok()
    } else {
        None
    }
}

fn format_int(v: u64) -> String {
    if v < 10 {
        v.to_string()
    } else {
        format!("0x{v:x}")
    }
}

/// Strips redundant outer balanced parentheses: `((a + b))` -> `a + b`.
fn strip_parens(mut s: &str) -> &str {
    loop {
        s = s.trim();
        if !(s.starts_with('(') && s.ends_with(')')) {
            return s;
        }
        let mut depth = 0i32;
        let mut wraps_all = true;
        for (i, b) in s.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 && i + 1 < s.len() {
                        wraps_all = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        if wraps_all && depth == 0 {
            s = &s[1..s.len() - 1];
        } else {
            return s;
        }
    }
}

/// Strips a single leading C scalar cast like `(uint64_t)` / `(uint32_t)` / `(int32_t)`.
fn strip_scalar_cast(s: &str) -> &str {
    let s = strip_parens(s);
    for prefix in [
        "(uint64_t)",
        "(int64_t)",
        "(uint32_t)",
        "(int32_t)",
        "(uint16_t)",
        "(int16_t)",
        "(uint8_t)",
        "(int8_t)",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    s
}

/// Splits `s` at a top-level (paren-depth 0) binary operator token `op`
/// (avoiding `||`, `&&`, `==`, `!=`, `<=`, `>=`, `<<`, `>>` false matches).
fn split_top_level<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0i32;
    let mut i = 0usize;
    while i + op_bytes.len() <= bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ if depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes => {
                // Guard single-char operators against doubled/assignment forms.
                if op_bytes.len() == 1 {
                    let prev = i.checked_sub(1).map(|p| bytes[p]);
                    let next = bytes.get(i + 1).copied();
                    let ch = op_bytes[0];
                    if prev == Some(ch) || next == Some(ch) || next == Some(b'=') {
                        i += 1;
                        continue;
                    }
                    if ch == b'=' && matches!(prev, Some(b'!' | b'<' | b'>' | b'=')) {
                        i += 1;
                        continue;
                    }
                }
                return Some((s[..i].trim(), s[i + op_bytes.len()..].trim()));
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Splits `s` at the *last* top-level occurrence of `op` (for left-associative
/// operators like `&` or `>>`).
fn rsplit_top_level<'a>(s: &'a str, op: &str) -> Option<(&'a str, &'a str)> {
    let bytes = s.as_bytes();
    let op_bytes = op.as_bytes();
    let mut depth = 0i32;
    let mut last = None;
    let mut i = 0usize;
    while i + op_bytes.len() <= bytes.len() {
        match bytes[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ if depth == 0 && &bytes[i..i + op_bytes.len()] == op_bytes => {
                let valid = if op_bytes.len() == 1 {
                    let prev = i.checked_sub(1).map(|p| bytes[p]);
                    let next = bytes.get(i + 1).copied();
                    let ch = op_bytes[0];
                    prev != Some(ch) && next != Some(ch) && next != Some(b'=')
                } else {
                    true
                };
                if valid {
                    last = Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    last.map(|pos| (s[..pos].trim(), s[pos + op_bytes.len()..].trim()))
}

/// Parses a raw struct pointer dereference expression:
/// - `*(uintN_t*)((char*)base + off)`
/// - `*(uintN_t*)(base + off)`
/// - `*(uintN_t*)base`
/// (and `intN_t*` signed equivalents).
fn parse_raw_deref(expr: &str) -> Option<RawDeref> {
    let s = strip_parens(expr);
    let rest = s.strip_prefix("*(")?;
    let (bits, after_type) = [
        ("uint8_t*)", 8u32),
        ("int8_t*)", 8),
        ("uint16_t*)", 16),
        ("int16_t*)", 16),
        ("uint32_t*)", 32),
        ("int32_t*)", 32),
        ("uint64_t*)", 64),
        ("int64_t*)", 64),
    ]
    .into_iter()
    .find_map(|(pfx, bits)| rest.strip_prefix(pfx).map(|r| (bits, r.trim())))?;

    let inner = strip_parens(after_type);
    let (base, offset) = if let Some((left, right)) = split_top_level(inner, "+") {
        let base_str = strip_parens(left);
        let base_str = base_str
            .strip_prefix("(char*)")
            .or_else(|| base_str.strip_prefix("(uint8_t*)"))
            .map_or(base_str, str::trim);
        let base_str = strip_parens(base_str);
        if !is_ident(base_str) {
            return None;
        }
        let off = parse_int(right)?;
        (base_str.to_owned(), off)
    } else {
        let base_str = inner
            .strip_prefix("(char*)")
            .or_else(|| inner.strip_prefix("(uint8_t*)"))
            .map_or(inner, str::trim);
        let base_str = strip_parens(base_str);
        if !is_ident(base_str) {
            return None;
        }
        (base_str.to_owned(), 0)
    };

    Some(RawDeref {
        base,
        offset,
        bits,
        access_size: u64::from(bits / 8),
    })
}

fn is_ident(s: &str) -> bool {
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// Checks if `expr` is `deref & mask` (possibly with redundant nested masks like
/// `((deref & 1) & 1)` or widening casts like `(uint64_t)deref & mask`) and
/// returns the effective bitmask.
fn match_masked_deref(expr: &str, target: &RawDeref) -> Option<u64> {
    let s = strip_parens(expr);
    let (left, right) = rsplit_top_level(s, "&")?;
    let mask = parse_int(right)?;
    let left_clean = strip_scalar_cast(left);
    if let Some(d) = parse_raw_deref(left_clean)
        && d == *target
    {
        return Some(mask);
    }
    // Nested mask: `((deref & m1) & m2)` -> `m1 & m2`.
    if let Some(inner_mask) = match_masked_deref(left_clean, target) {
        return Some(inner_mask & mask);
    }
    None
}

/// Parses `__rotate_left32(arg, rot)` or `__rotate_left64(arg, rot)`.
fn parse_rotate_left(expr: &str) -> Option<(u32, &str, u32)> {
    let s = strip_parens(expr);
    let (rot_bits, rest) = if let Some(r) = s.strip_prefix("__rotate_left32(") {
        (32u32, r)
    } else if let Some(r) = s.strip_prefix("__rotate_left64(") {
        (64u32, r)
    } else {
        return None;
    };
    let inner = rest.strip_suffix(')')?;
    let (arg, rot_str) = rsplit_top_level(inner, ",")?;
    let rot = u32::try_from(parse_int(rot_str)?).ok()?;
    Some((rot_bits, arg.trim(), rot))
}

/// Strips a redundant low-bit mask `(val & low_mask)` or leading width cast on
/// the value being assigned into a `width`-bit field.
fn clean_assigned_value(expr: &str, width: u32) -> String {
    let mut s = strip_parens(expr);
    let low_mask = full_mask(width);
    if let Some((left, right)) = rsplit_top_level(s, "&")
        && parse_int(right) == Some(low_mask)
    {
        s = strip_parens(left);
    }
    // Strip harmless cast like `(uint32_t)clamp` when wrapping a simple identifier.
    let uncast = strip_scalar_cast(s);
    if is_ident(uncast) {
        return uncast.to_owned();
    }
    s.to_owned()
}

/// Extracts the logical source value being inserted into bits `[shift, shift + width)`
/// (`field_mask`) of a `bits`-wide storage unit.
fn extract_inserted_value(
    val_side: &str,
    bits: u32,
    field_mask: u64,
    shift: u32,
    width: u32,
) -> Option<String> {
    let s = strip_parens(val_side);
    let full = full_mask(bits);

    // 1. Constant literal (e.g. `0x10` into bit 4 -> `1`).
    if let Some(c) = parse_int(s) {
        if (c & !field_mask) == 0 {
            return Some(format_int(c >> shift));
        }
        return None;
    }

    // 2. Masked expression `inner & m` where `(m & full) == field_mask`.
    if let Some((left, right)) = rsplit_top_level(s, "&")
        && let Some(m) = parse_int(right)
        && (m & full) == field_mask
    {
        let inner = strip_parens(left);
        // 2a. PowerPC `rlwimi`: `__rotate_left32(X, shift) & field_mask`
        if let Some((rot_bits, arg, rot)) = parse_rotate_left(inner)
            && (rot % rot_bits) == shift
        {
            return Some(clean_assigned_value(arg, width));
        }
        // 2b. `(X << shift) & field_mask`
        if let Some((arg, sh_str)) = rsplit_top_level(inner, "<<")
            && parse_int(sh_str) == Some(u64::from(shift))
        {
            return Some(clean_assigned_value(arg, width));
        }
        // 2c. `shift == 0`: `X & field_mask` (e.g. `(clamp & 1)`)
        if shift == 0 {
            return Some(clean_assigned_value(inner, width));
        }
    }

    // 3. Unmasked left shift `X << shift` when the bitfield reaches the MSB of the unit.
    if shift > 0
        && shift + width == bits
        && let Some((arg, sh_str)) = rsplit_top_level(s, "<<")
        && parse_int(sh_str) == Some(u64::from(shift))
    {
        return Some(clean_assigned_value(arg, width));
    }

    None
}

/// Rewrites a bitfield write statement `<lhs> = <rhs>;` into `base->field = val;`.
fn rewrite_write_statement(
    trimmed: &str,
    ptrs: &[StructPtr],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(String, Ty)> {
    let body = trimmed.strip_suffix(';')?;
    let (lhs_str, rhs_str) = split_top_level(body, "=")?;
    let lhs = parse_raw_deref(lhs_str)?;
    let full = full_mask(lhs.bits);
    let rhs = strip_parens(rhs_str);

    // Case W1: `LHS = (LHS & keep) | val` or `LHS = val | (LHS & keep)`
    if let Some((left, right)) = split_top_level(rhs, "|") {
        let matched = if let Some(keep) = match_masked_deref(left, &lhs) {
            Some((keep, right))
        } else if let Some(keep) = match_masked_deref(right, &lhs) {
            Some((keep, left))
        } else {
            None
        };
        if let Some((keep, val_side)) = matched {
            let field_mask = full & !(keep & full);
            if let Some((member, ty, shift, width)) =
                lookup_bitfield_mask(&lhs, field_mask, ptrs, abi, resolver)
                && let Some(val) =
                    extract_inserted_value(val_side, lhs.bits, field_mask, shift, width)
            {
                return Some((format!("{member} = {val};"), ty));
            }
        }
        // Case W3: `LHS = LHS | const_mask` (setting all bits of a field, e.g. 1-bit flag = 1)
        let set_const = if parse_raw_deref(strip_scalar_cast(left)) == Some(lhs.clone()) {
            parse_int(right)
        } else if parse_raw_deref(strip_scalar_cast(right)) == Some(lhs.clone()) {
            parse_int(left)
        } else {
            None
        };
        if let Some(c) = set_const {
            let field_mask = c & full;
            if let Some((member, ty, shift, _)) =
                lookup_bitfield_mask(&lhs, field_mask, ptrs, abi, resolver)
            {
                return Some((
                    format!("{member} = {};", format_int(field_mask >> shift)),
                    ty,
                ));
            }
        }
    }

    // Case W2: `LHS = LHS & keep` (clearing a single bitfield to 0)
    if let Some(keep) = match_masked_deref(rhs, &lhs) {
        let field_mask = full & !(keep & full);
        if let Some((member, ty, _, _)) =
            lookup_bitfield_mask(&lhs, field_mask, ptrs, abi, resolver)
        {
            return Some((format!("{member} = 0;"), ty));
        }
    }

    None
}

/// Finds the byte span `[start, end)` of the first bitfield read expression in
/// `text` and returns the text with that subexpression replaced by `base->field`.
fn rewrite_one_read(
    text: &str,
    ptrs: &[StructPtr],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(String, Ty)> {
    // Pattern R1: `__rotate_left32(<deref>, r) & mask` / `__rotate_left64(<deref>, r) & mask`
    for (prefix, rot_bits) in [("__rotate_left32(", 32u32), ("__rotate_left64(", 64u32)] {
        let mut search_from = 0usize;
        while let Some(rel) = text[search_from..].find(prefix) {
            let start = search_from + rel;
            let open_paren = start + prefix.len() - 1;
            let Some(close_paren) = matching_paren(text, open_paren) else {
                break;
            };
            let call = &text[start..=close_paren];
            if let Some((_, arg, rot)) = parse_rotate_left(call)
                && let Some(deref) = parse_raw_deref(strip_scalar_cast(arg))
                && let Some((mask, end_after_mask)) = trailing_bitand_const(text, close_paren + 1)
                && let Some((0, width)) = layout::contiguous_bit_range(mask)
            {
                let shift = (rot_bits - (rot % rot_bits)) % rot_bits;
                if shift + width <= deref.bits
                    && let Some((member, ty)) =
                        lookup_bitfield(&deref, shift, width, ptrs, abi, resolver)
                {
                    let (rep_start, rep_end) = expand_enclosing_parens(text, start, end_after_mask);
                    let mut out = String::with_capacity(text.len());
                    out.push_str(&text[..rep_start]);
                    out.push_str(&member);
                    out.push_str(&text[rep_end..]);
                    return Some((out, ty));
                }
            }
            search_from = close_paren + 1;
        }
    }

    // Scan each `*(uintN_t*)...` dereference occurrence for shift/mask extractors.
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find("*(") {
        let deref_start = search_from + rel;
        let Some((deref_end, deref)) = scan_deref_at(text, deref_start) else {
            search_from = deref_start + 2;
            continue;
        };
        // Include an immediate enclosing cast like `(uint64_t)*(uint32_t*)...`
        // or `(uint32_t)*(uint8_t*)...` when wrapped in parens/ops.
        let (expr_start, expr_end) = expand_leading_scalar_cast(text, deref_start, deref_end);
        let (p_start, p_end) = expand_enclosing_parens(text, expr_start, expr_end);

        // Pattern R2: `(<deref> >> s) & m`
        if let Some((shift, after_sh)) = trailing_rshift_const(text, p_end) {
            let (sh_start, sh_end) = expand_enclosing_parens(text, p_start, after_sh);
            if let Some((mask, after_mask)) = trailing_bitand_const(text, sh_end)
                && let Some((0, width)) = layout::contiguous_bit_range(mask)
                && shift + width <= deref.bits
                && let Some((member, ty)) =
                    lookup_bitfield(&deref, shift, width, ptrs, abi, resolver)
            {
                let (rep_start, rep_end) = expand_enclosing_parens(text, sh_start, after_mask);
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..rep_start]);
                out.push_str(&member);
                out.push_str(&text[rep_end..]);
                return Some((out, ty));
            }
            // Pattern R6: `<deref> >> s` (top bits `[s, deref.bits)` with no `&`)
            if shift > 0
                && shift < deref.bits
                && !next_is_op(text, sh_end, "&")
                && !next_is_op(text, sh_end, ">>")
                && !next_is_op(text, sh_end, "<<")
                && safe_prefix_for_expr(text, p_start)
                && let Some((member, ty)) =
                    lookup_bitfield(&deref, shift, deref.bits - shift, ptrs, abi, resolver)
            {
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..p_start]);
                out.push_str(&member);
                out.push_str(&text[after_sh..]);
                return Some((out, ty));
            }
        }

        // Pattern R3 / R4 / R5: `(<deref> & m) >> s`, `<deref> & m` (low bits), or
        // `(<deref> & single_bit_mask) == 0` / `!= 0`.
        if let Some((mask, after_mask)) = trailing_bitand_const(text, p_end) {
            let (m_start, m_end) = expand_enclosing_parens(text, p_start, after_mask);
            // Pattern R3: `(<deref> & m) >> s`
            if let Some((shift, after_sh)) = trailing_rshift_const(text, m_end)
                && let Some((m_shift, width)) = layout::contiguous_bit_range(mask)
                && m_shift == shift
                && shift + width <= deref.bits
                && let Some((member, ty)) =
                    lookup_bitfield(&deref, shift, width, ptrs, abi, resolver)
            {
                let (rep_start, rep_end) = expand_enclosing_parens(text, m_start, after_sh);
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..rep_start]);
                out.push_str(&member);
                out.push_str(&text[rep_end..]);
                return Some((out, ty));
            }
            // Pattern R4: `<deref> & m` starting at bit 0 (and `< full_mask`)
            let full = full_mask(deref.bits);
            if mask != 0
                && (mask & full) < full
                && let Some((0, width)) = layout::contiguous_bit_range(mask & full)
                && !next_is_op(text, m_end, ">>")
                && !next_is_op(text, m_end, "<<")
                && !next_is_op(text, m_end, "&")
                && safe_prefix_for_expr(text, p_start)
                && let Some((member, ty)) = lookup_bitfield(&deref, 0, width, ptrs, abi, resolver)
            {
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..p_start]);
                out.push_str(&member);
                out.push_str(&text[after_mask..]);
                return Some((out, ty));
            }
            // Pattern R5: `(<deref> & single_bit) == 0` / `!= 0`
            if (mask & full).count_ones() == 1
                && (next_is_zero_cmp(text, m_end))
                && safe_prefix_for_expr(text, p_start)
                && let Some((shift, 1)) = layout::contiguous_bit_range(mask & full)
                && let Some((member, ty)) = lookup_bitfield(&deref, shift, 1, ptrs, abi, resolver)
            {
                let mut out = String::with_capacity(text.len());
                out.push_str(&text[..m_start]);
                out.push_str(&member);
                out.push_str(&text[m_end..]);
                return Some((out, ty));
            }
        }

        search_from = deref_end;
    }

    None
}

fn matching_paren(s: &str, open: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(open) != Some(&b'(') {
        return None;
    }
    let mut depth = 0i32;
    for (i, &b) in bytes.iter().enumerate().skip(open) {
        match b {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

/// Scans a raw dereference starting at `start` (`*(`), returning `(end_byte, RawDeref)`.
fn scan_deref_at(text: &str, start: usize) -> Option<(usize, RawDeref)> {
    let rest = text.get(start..)?.strip_prefix("*(")?;
    let pfx_len = [
        "uint8_t*)",
        "int8_t*)",
        "uint16_t*)",
        "int16_t*)",
        "uint32_t*)",
        "int32_t*)",
        "uint64_t*)",
        "int64_t*)",
    ]
    .into_iter()
    .find(|pfx| rest.starts_with(pfx))?
    .len();
    let after_type_pos = start + 2 + pfx_len;
    let after_type = text.get(after_type_pos..)?;
    let end = if after_type.starts_with('(') {
        matching_paren(text, after_type_pos)? + 1
    } else {
        let ident_len = after_type
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
            .count();
        if ident_len == 0 {
            return None;
        }
        after_type_pos + ident_len
    };
    let deref = parse_raw_deref(&text[start..end])?;
    Some((end, deref))
}

fn expand_leading_scalar_cast(text: &str, start: usize, end: usize) -> (usize, usize) {
    let before = &text[..start];
    for cast in [
        "(uint64_t)",
        "(int64_t)",
        "(uint32_t)",
        "(int32_t)",
        "(uint16_t)",
        "(int16_t)",
        "(uint8_t)",
        "(int8_t)",
    ] {
        if before.ends_with(cast) {
            return (start - cast.len(), end);
        }
    }
    (start, end)
}

fn expand_enclosing_parens(text: &str, mut start: usize, mut end: usize) -> (usize, usize) {
    let bytes = text.as_bytes();
    while start > 0 && end < bytes.len() && bytes[start - 1] == b'(' && bytes[end] == b')' {
        // Don't swallow a function call's `(` (e.g. `foo(expr)`).
        if start >= 2 && (bytes[start - 2].is_ascii_alphanumeric() || bytes[start - 2] == b'_') {
            break;
        }
        start -= 1;
        end += 1;
    }
    (start, end)
}

fn trailing_bitand_const(text: &str, pos: usize) -> Option<(u64, usize)> {
    let rest = text.get(pos..)?;
    let ws = rest.len() - rest.trim_start().len();
    let after_ws = &rest[ws..];
    if !after_ws.starts_with('&') || after_ws.starts_with("&&") || after_ws.starts_with("&=") {
        return None;
    }
    let after_op = &after_ws[1..];
    let ws2 = after_op.len() - after_op.trim_start().len();
    let num_start = pos + ws + 1 + ws2;
    let num_str = &text[num_start..];
    let len = num_str
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric())
        .count();
    if len == 0 {
        return None;
    }
    let val = parse_int(&num_str[..len])?;
    Some((val, num_start + len))
}

fn trailing_rshift_const(text: &str, pos: usize) -> Option<(u32, usize)> {
    let rest = text.get(pos..)?;
    let ws = rest.len() - rest.trim_start().len();
    let after_ws = &rest[ws..];
    if !after_ws.starts_with(">>") || after_ws.starts_with(">>=") {
        return None;
    }
    let after_op = &after_ws[2..];
    let ws2 = after_op.len() - after_op.trim_start().len();
    let num_start = pos + ws + 2 + ws2;
    let num_str = &text[num_start..];
    let len = num_str
        .bytes()
        .take_while(|b| b.is_ascii_alphanumeric())
        .count();
    if len == 0 {
        return None;
    }
    let val = u32::try_from(parse_int(&num_str[..len])?).ok()?;
    Some((val, num_start + len))
}

fn next_is_op(text: &str, pos: usize, op: &str) -> bool {
    text.get(pos..)
        .map(str::trim_start)
        .is_some_and(|s| s.starts_with(op))
}

fn next_is_zero_cmp(text: &str, pos: usize) -> bool {
    let Some(s) = text.get(pos..).map(str::trim_start) else {
        return false;
    };
    for op in ["== 0", "!= 0"] {
        if let Some(rest) = s.strip_prefix(op)
            && !rest
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return true;
        }
    }
    false
}

/// Ensures the expression at `start` is not directly preceded by a tighter
/// binary/unary operator (like `~`, `+`, `-`, `*`, `/`, `<<`, `>>`, `&`)
/// whose operand would be mis-parsed if replaced without parens.
fn safe_prefix_for_expr(text: &str, start: usize) -> bool {
    let before = text[..start].trim_end();
    let Some(last) = before.bytes().last() else {
        return true;
    };
    matches!(
        last,
        b'=' | b'(' | b',' | b'?' | b':' | b'|' | b';' | b'{' | b' '
    ) || before.ends_with("return")
        || before.ends_with("&&")
        || before.ends_with("||")
        || before.ends_with("==")
        || before.ends_with("!=")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::model::{DefKind, Encoding, Field};
    use std::collections::HashMap;

    #[derive(Default)]
    struct MapResolver(HashMap<(DefKind, String), TypeDef>);
    impl Resolver for MapResolver {
        fn lookup(&self, kind: DefKind, name: &str) -> Option<TypeDef> {
            self.0.get(&(kind, name.to_owned())).cloned()
        }
    }

    fn be_struct() -> (Vec<StructPtr>, MapResolver) {
        let mut def = TypeDef::new(DefKind::Struct, "Param");
        def.size = Some(12);
        def.align = Some(4);
        def.fields = vec![
            Field {
                name: "m_delayTime".into(),
                ty: Ty::Base {
                    name: "uint32_t".into(),
                    size: 4,
                    encoding: Encoding::Unsigned,
                },
                offset: 8,
                bits: Some((1, 31)),
            },
            Field {
                name: "m_isClamp".into(),
                ty: Ty::Base {
                    name: "bool".into(),
                    size: 1,
                    encoding: Encoding::Unsigned,
                },
                offset: 11,
                bits: Some((0, 1)),
            },
            Field {
                name: "m_flag".into(),
                ty: Ty::Base {
                    name: "uint8_t".into(),
                    size: 1,
                    encoding: Encoding::Unsigned,
                },
                offset: 0,
                bits: Some((4, 1)),
            },
        ];
        let mut r = MapResolver::default();
        r.0.insert((DefKind::Struct, "Param".into()), def.clone());
        let ptrs = vec![StructPtr {
            shown: "this".into(),
            pointee: Ty::Named {
                kind: DefKind::Struct,
                name: "Param".into(),
            },
            def,
            element: 12,
        }];
        (ptrs, r)
    }

    #[test]
    fn rewrites_ppc_rlwimi_and_byte_bitfield_writes() {
        let (ptrs, r) = be_struct();
        let line1 = "*(uint32_t*)((char*)this + 8) = (__rotate_left32(delayTime, 1) & 0xfffffffe) | ((*(uint32_t*)((char*)this + 8) & 1) & 1);";
        let (out1, _) = rewrite_line(line1, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out1, "this->m_delayTime = delayTime;");

        let line2 = "*(uint8_t*)((char*)this + 0xb) = (*(uint8_t*)((char*)this + 0xb) & 0xfe) | (clamp & 1);";
        let (out2, _) = rewrite_line(line2, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out2, "this->m_isClamp = clamp;");

        // Clear to 0 and set to 1
        let line3 = "*(uint8_t*)((char*)this + 0xb) = *(uint8_t*)((char*)this + 0xb) & 0xfe;";
        let (out3, _) = rewrite_line(line3, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out3, "this->m_isClamp = 0;");

        let line4 = "*(uint8_t*)((char*)this + 0xb) = *(uint8_t*)((char*)this + 0xb) | 1;";
        let (out4, _) = rewrite_line(line4, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out4, "this->m_isClamp = 1;");
    }

    #[test]
    fn rewrites_bitfield_reads_and_leaves_unmasked_storage_alone() {
        let (ptrs, r) = be_struct();
        let read1 = "uint32_t v1 = __rotate_left32((uint32_t)*(uint8_t*)this, 0x1c) & 1;";
        let (out1, _) = rewrite_line(read1, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out1, "uint32_t v1 = this->m_flag;");

        let read2 = "uint32_t v2 = *(uint32_t*)((char*)this + 8) >> 1;";
        let (out2, _) = rewrite_line(read2, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out2, "uint32_t v2 = this->m_delayTime;");

        let read3 = "if ((*(uint8_t*)this & 0x10) != 0) {";
        let (out3, _) = rewrite_line(read3, &ptrs, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(out3, "if (this->m_flag != 0) {");

        // Unmasked whole storage word read stays untouched.
        let raw = "uint32_t v4 = *(uint32_t*)((char*)this + 8);";
        assert!(rewrite_line(raw, &ptrs, &Abi::CELL_PPU_ILP32, &r).is_none());
    }
}
