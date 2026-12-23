//! Sizes, alignment and struct/union/bitfield layout under an ABI.
//!
//! Rules (checked against clang's record-layout dumps and GCC, see the
//! tests): natural alignment per [`Abi`]; a member goes at the next multiple
//! of min(its alignment, pack); a struct is aligned to its largest member
//! alignment (capped by pack) and its size rounded up to it. Bitfields follow
//! GCC (System V, AAPCS, Apple) or MSVC (`win64`, `win32-x86`) allocation.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use crate::types::c::{Resolver, render};
use crate::types::model::{Abi, DefKind, Encoding, MAX_TYPE_DEPTH, Ty, TypeDef};

/// The largest struct, union or variable accepted (4 GiB).
pub const MAX_OBJECT_SIZE: u64 = 1 << 32;

/// Typedef chains and nested aggregates followed at most this deep.
const MAX_RESOLVE_DEPTH: usize = MAX_TYPE_DEPTH;
/// Members [`member_at`] looks at for one lookup. A lookup follows the one
/// member that contains the offset at each level, and every member of a
/// union; with file-supplied offsets every field of every level can
/// overlap, and k overlapping fields over the depth limit are k^32 paths.
/// Real lookups visit tens of members (the widest Windows unions a few
/// hundred); past this many the lookup ends as [`MemberLookupCut`], which
/// [`member_at`] reports as no member (callers show the plain offset).
pub const MAX_MEMBER_STEPS: u32 = 4096;

/// A member lookup that was given up at `MAX_MEMBER_STEPS`: neither a
/// member nor proof that there is none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberLookupCut;

/// Per-field attributes the model has no place for (`aligned(n)`, `packed`
/// on one member); used by the parser when it lays out what it read.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FieldAttr {
    pub align: Option<u32>,
    pub packed: bool,
    /// `align` is a `#pragma pack` value that capped a larger `aligned(n)`
    /// (GCC, outside Windows). It still counts toward the struct's
    /// alignment, but a bitfield is not moved to a multiple of it.
    pub align_capped: bool,
}

/// A step of a member access path: `.name` or `[index]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathStep {
    Field(String),
    Index(u64),
}

/// The Windows ABIs, which use MSVC bitfield allocation.
pub fn is_windows(abi: &Abi) -> bool {
    matches!(abi.name, "win64" | "win32-x86") || abi.name.starts_with("win")
}

/// AAPCS (32 and 64-bit Linux ARM): unnamed and zero-width bitfields count
/// toward the struct alignment.
fn unnamed_bitfields_align(abi: &Abi) -> bool {
    abi.name.starts_with("aapcs")
}

fn base_align(name: &str, size: u32, abi: &Abi) -> u32 {
    if name == "long double" {
        return abi.long_double.1.max(1);
    }
    match size {
        0 => 1,
        1 | 2 | 4 => size,
        8 => abi.align_8.max(1),
        16 => 16,
        _ => {
            // Odd sizes (a producer's 3-byte or 12-byte base type): the
            // largest power of two that divides the size, at most 16.
            let p = 1u32 << size.trailing_zeros().min(4);
            p.min(16)
        }
    }
}

fn named_text(kind: DefKind, name: &str) -> String {
    match kind {
        DefKind::Typedef => name.to_string(),
        k => format!("{} {}", k.keyword(), name),
    }
}

/// Size and alignment of a type under the ABI, resolving names through the
/// resolver (bounded depth; None when unknown, incomplete, void or a
/// function).
pub fn size_align(ty: &Ty, abi: &Abi, resolver: &dyn Resolver) -> Option<(u64, u32)> {
    size_align_checked(ty, abi, resolver, 0).ok()
}

/// [`size_align`] with the reason when there is no size.
pub fn size_align_checked(
    ty: &Ty,
    abi: &Abi,
    r: &dyn Resolver,
    depth: usize,
) -> Result<(u64, u32), String> {
    if depth > MAX_RESOLVE_DEPTH {
        return Err("type is nested too deeply (or a typedef refers to itself)".into());
    }
    match ty {
        Ty::Void => Err("'void' has no size".into()),
        Ty::Base { name, size, .. } => Ok((*size as u64, base_align(name, *size, abi))),
        Ty::Named { kind, name } => {
            let missing = || {
                format!(
                    "'{}' is not defined; define it earlier or refer to it through a pointer",
                    named_text(*kind, name)
                )
            };
            if *kind == DefKind::Typedef {
                let def = r.lookup(*kind, name).ok_or_else(missing)?;
                return match &def.target {
                    Some(t) => size_align_checked(t, abi, r, depth + 1),
                    None => Err(format!("typedef '{name}' has no target type")),
                };
            }
            let (size, align, declaration_only) = r.layout_of(*kind, name).ok_or_else(missing)?;
            if declaration_only {
                return Err(format!(
                    "'{}' is only declared, not defined; define it earlier or refer to it through a pointer",
                    named_text(*kind, name)
                ));
            }
            match size {
                Some(s) => Ok((s, align.unwrap_or(1).max(1))),
                None => Err(format!("'{}' has no known size", named_text(*kind, name))),
            }
        }
        Ty::Pointer { size, .. } => Ok((*size as u64, (*size).max(1))),
        Ty::Array { of, count } => {
            let (es, ea) = size_align_checked(of, abi, r, depth + 1)?;
            match count {
                None => Ok((0, ea)),
                Some(n) => match es.checked_mul(*n) {
                    Some(s) if s <= MAX_OBJECT_SIZE => Ok((s, ea)),
                    _ => Err(format!(
                        "array of {n} elements of {es} bytes is larger than 4 GiB"
                    )),
                },
            }
        }
        Ty::Function(_) => Err("a function type has no size; use a pointer to it".into()),
        Ty::Qualified { ty, .. } => size_align_checked(ty, abi, r, depth + 1),
        Ty::Unknown { size: Some(n), .. } => Ok((*n, 1)),
        Ty::Unknown { size: None, .. } => Err("an unknown type of unknown size has no size".into()),
    }
}

/// Size and alignment of an integer type (base integer, `_Bool`, enum, or a
/// typedef or qualified form of one), for bitfields and enum underlying types.
pub fn int_size_align(ty: &Ty, abi: &Abi, r: &dyn Resolver) -> Option<(u64, u32)> {
    let mut t = ty.clone();
    for _ in 0..=MAX_RESOLVE_DEPTH {
        match t {
            Ty::Base {
                ref name,
                size,
                encoding,
            } => {
                return match encoding {
                    Encoding::Float | Encoding::Other => None,
                    _ if size == 0 => None,
                    _ => Some((size as u64, base_align(name, size, abi))),
                };
            }
            Ty::Qualified { ty, .. } => t = *ty,
            Ty::Named {
                kind: DefKind::Typedef,
                ref name,
            } => t = r.lookup(DefKind::Typedef, name)?.target?,
            Ty::Named {
                kind: DefKind::Enum,
                ref name,
            } => {
                let d = r.lookup(DefKind::Enum, name)?;
                let s = d.size.filter(|s| *s > 0)?;
                return Some((s, d.align.unwrap_or(4).max(1)));
            }
            _ => return None,
        }
    }
    None
}

/// Fill size, align and field offsets/bits of a struct or union definition
/// whose fields are in declaration order (a bitfield has `bits: Some((_,
/// width))`). An enum gets its size (4, 8 for GCC when a value needs it, or
/// its underlying type's). A typedef or a declaration is left as it is.
pub fn lay_out(
    def: &mut TypeDef,
    abi: &Abi,
    resolver: &dyn Resolver,
    pack: Option<u32>,
) -> Result<(), String> {
    lay_out_ext(def, abi, resolver, pack, &[], None)
}

fn align_up(v: u64, a: u64) -> Option<u64> {
    if a <= 1 {
        return Some(v);
    }
    v.checked_add(a - 1).map(|x| x / a * a)
}

fn too_big(name: &str) -> String {
    format!("'{name}' is larger than 4 GiB")
}

/// [`lay_out`] with per-field attributes (indexed like `def.fields`; missing
/// entries mean none) and a declared alignment for the whole definition.
pub fn lay_out_ext(
    def: &mut TypeDef,
    abi: &Abi,
    r: &dyn Resolver,
    pack: Option<u32>,
    attrs: &[FieldAttr],
    declared_align: Option<u32>,
) -> Result<(), String> {
    if def.declaration_only {
        return Ok(());
    }
    match def.kind {
        DefKind::Typedef => Ok(()),
        DefKind::Enum => {
            let (s, a) = match &def.target {
                Some(t) => int_size_align(t, abi, r).ok_or_else(|| {
                    format!(
                        "the underlying type of enum '{}' is not an integer type",
                        def.name
                    )
                })?,
                None => {
                    let fits32 = def
                        .enumerators
                        .iter()
                        .all(|(_, v)| *v >= i32::MIN as i64 && *v <= i32::MAX as i64)
                        || def
                            .enumerators
                            .iter()
                            .all(|(_, v)| *v >= 0 && *v <= u32::MAX as i64);
                    if fits32 || is_windows(abi) {
                        (4, 4)
                    } else {
                        (8, abi.align_8)
                    }
                }
            };
            def.size = Some(s);
            def.align = Some(a);
            Ok(())
        }
        DefKind::Struct => lay_out_struct(def, abi, r, pack, attrs, declared_align),
        DefKind::Union => lay_out_union(def, abi, r, pack, attrs, declared_align),
    }
}

fn shown(name: &str) -> &str {
    if name.is_empty() { "(unnamed)" } else { name }
}

/// Effective alignment of a member: natural, 1 when packed, capped by
/// pack, raised by an `aligned(n)` attribute.
fn effective_align(natural: u32, attr: FieldAttr, pack: Option<u32>) -> u32 {
    let mut a = if attr.packed { 1 } else { natural.max(1) };
    if let Some(p) = pack {
        a = a.min(p.max(1));
    }
    if let Some(x) = attr.align {
        a = a.max(x);
    }
    a
}

fn field_size(
    f_name: &str,
    ty: &Ty,
    abi: &Abi,
    r: &dyn Resolver,
    last: bool,
    kind: DefKind,
) -> Result<(u64, u32), String> {
    if let Ty::Array { of, count: None } = ty {
        if !last && kind == DefKind::Struct {
            return Err(format!(
                "flexible array member '{}' must be the last member",
                shown(f_name)
            ));
        }
        let (_, a) = size_align_checked(of, abi, r, 1)
            .map_err(|m| format!("field '{}' has an incomplete type: {m}", shown(f_name)))?;
        return Ok((0, a));
    }
    size_align_checked(ty, abi, r, 0).map_err(|m| {
        format!(
            "field '{}' ({}) has an incomplete type: {m}",
            shown(f_name),
            render(ty, "")
        )
    })
}

fn bitfield_unit(
    f_name: &str,
    ty: &Ty,
    width: u32,
    abi: &Abi,
    r: &dyn Resolver,
) -> Result<(u64, u32), String> {
    let (s, a) = int_size_align(ty, abi, r).ok_or_else(|| {
        format!(
            "bitfield '{}' must have an integer or enum type",
            shown(f_name)
        )
    })?;
    if width as u64 > s * 8 {
        return Err(format!(
            "bitfield '{}' is {width} bits wide but its type has only {} bits",
            shown(f_name),
            s * 8
        ));
    }
    if width == 0 && !f_name.is_empty() {
        return Err(format!(
            "bitfield '{f_name}' has zero width; only unnamed bitfields may be ': 0'"
        ));
    }
    Ok((s, a))
}

fn lay_out_struct(
    def: &mut TypeDef,
    abi: &Abi,
    r: &dyn Resolver,
    pack: Option<u32>,
    attrs: &[FieldAttr],
    declared_align: Option<u32>,
) -> Result<(), String> {
    let msvc = is_windows(abi);
    let aapcs = unnamed_bitfields_align(abi);
    let name = def.name.clone();
    let n = def.fields.len();
    let mut bit: u64 = 0;
    let mut max_align: u32 = 1;
    // MSVC: the open storage unit (byte offset, size in bytes, bits used).
    let mut unit: Option<(u64, u64, u64)> = None;
    let limit_bits = MAX_OBJECT_SIZE * 8;
    for i in 0..n {
        let attr = attrs.get(i).copied().unwrap_or_default();
        let (f_name, f_ty, f_bits) = {
            let f = &def.fields[i];
            (f.name.clone(), f.ty.clone(), f.bits)
        };
        if let Some((_, w)) = f_bits {
            let (s, a) = bitfield_unit(&f_name, &f_ty, w, abi, r)?;
            // GCC ignores `packed` on a bitfield while a pack value is in
            // force: its alignment is min(natural, pack) (gcc 13, clang 18).
            let attr_b = if !msvc && pack.is_some() {
                FieldAttr {
                    packed: false,
                    ..attr
                }
            } else {
                attr
            };
            let eff = effective_align(a, attr_b, pack);
            let w64 = w as u64;
            let (offset, bit_in_unit);
            if msvc {
                if w == 0 {
                    if let Some((uo, us, _)) = unit.take() {
                        bit = (uo + us) * 8;
                        bit = align_up(bit, eff as u64 * 8).ok_or_else(|| too_big(&name))?;
                        max_align = max_align.max(eff);
                    }
                    def.fields[i].offset = bit / 8;
                    def.fields[i].bits = Some((0, 0));
                    continue;
                }
                match unit {
                    Some((uo, us, used)) if us == s && used + w64 <= s * 8 => {
                        offset = uo;
                        bit_in_unit = used;
                        unit = Some((uo, us, used + w64));
                    }
                    _ => {
                        if let Some((uo, us, _)) = unit.take() {
                            bit = (uo + us) * 8;
                        }
                        let off =
                            align_up(bit.div_ceil(8), eff as u64).ok_or_else(|| too_big(&name))?;
                        unit = Some((off, s, w64));
                        offset = off;
                        bit_in_unit = 0;
                        bit = off * 8;
                        max_align = max_align.max(eff);
                    }
                }
            } else {
                if w == 0 {
                    // GCC aligns to the type's natural alignment even under
                    // a pack value (and AAPCS counts it, uncapped).
                    let a = a.max(attr.align.unwrap_or(1));
                    bit = align_up(bit, a as u64 * 8).ok_or_else(|| too_big(&name))?;
                    if aapcs {
                        max_align = max_align.max(a);
                    }
                    def.fields[i].offset = bit / 8;
                    def.fields[i].bits = Some((0, 0));
                    continue;
                }
                // Under a pack value or `packed`, GCC lets a bitfield
                // straddle its type's alignment boundary.
                let packed = pack.is_some() || attr_b.packed;
                if !packed && (bit % (a as u64 * 8)) + w64 > s * 8 {
                    bit = align_up(bit, eff as u64 * 8).ok_or_else(|| too_big(&name))?;
                } else if let Some(x) = attr.align.filter(|_| !attr.align_capped) {
                    // `aligned(n)` moves the field to a multiple of n, also
                    // when n is below the type's alignment; not when a pack
                    // value below n is in force.
                    bit = align_up(bit, x as u64 * 8).ok_or_else(|| too_big(&name))?;
                }
                // The storage unit: aligned to the type size when the field
                // fits in it, else the byte holding its first bit.
                let mut uo = bit / (s * 8) * s;
                if bit - uo * 8 + w64 > s * 8 {
                    uo = bit / 8;
                }
                offset = uo;
                bit_in_unit = bit - uo * 8;
                bit += w64;
                if !f_name.is_empty() || aapcs {
                    max_align = max_align.max(eff);
                }
            }
            if bit > limit_bits || offset > MAX_OBJECT_SIZE {
                return Err(too_big(&name));
            }
            def.fields[i].offset = offset;
            def.fields[i].bits = Some((bit_in_unit as u32, w));
            continue;
        }
        if let Some((uo, us, _)) = unit.take() {
            bit = (uo + us) * 8;
        }
        let (sz, a) = field_size(&f_name, &f_ty, abi, r, i + 1 == n, DefKind::Struct)?;
        let eff = effective_align(a, attr, pack);
        let off = align_up(bit.div_ceil(8), eff as u64).ok_or_else(|| too_big(&name))?;
        let end = off
            .checked_add(sz)
            .filter(|e| *e <= MAX_OBJECT_SIZE)
            .ok_or_else(|| too_big(&name))?;
        def.fields[i].offset = off;
        def.fields[i].bits = None;
        bit = end * 8;
        max_align = max_align.max(eff);
    }
    if let Some((uo, us, _)) = unit.take() {
        bit = (uo + us) * 8;
    }
    if let Some(d) = declared_align {
        max_align = max_align.max(d);
    }
    let mut size = bit.div_ceil(8);
    if msvc && n == 0 {
        // clang's MSVC-compatible C layout gives an empty struct 4 bytes.
        size = 4;
    }
    let size = align_up(size, max_align as u64)
        .filter(|s| *s <= MAX_OBJECT_SIZE)
        .ok_or_else(|| too_big(&name))?;
    def.size = Some(size);
    def.align = Some(max_align);
    Ok(())
}

fn lay_out_union(
    def: &mut TypeDef,
    abi: &Abi,
    r: &dyn Resolver,
    pack: Option<u32>,
    attrs: &[FieldAttr],
    declared_align: Option<u32>,
) -> Result<(), String> {
    let msvc = is_windows(abi);
    let aapcs = unnamed_bitfields_align(abi);
    let name = def.name.clone();
    let n = def.fields.len();
    let mut max_size: u64 = 0;
    let mut max_align: u32 = 1;
    let mut after_bitfield = false;
    for i in 0..n {
        let attr = attrs.get(i).copied().unwrap_or_default();
        let (f_name, f_ty, f_bits) = {
            let f = &def.fields[i];
            (f.name.clone(), f.ty.clone(), f.bits)
        };
        def.fields[i].offset = 0;
        if let Some((_, w)) = f_bits {
            let (s, a) = bitfield_unit(&f_name, &f_ty, w, abi, r)?;
            let attr_b = if !msvc && pack.is_some() {
                FieldAttr {
                    packed: false,
                    ..attr
                }
            } else {
                attr
            };
            let eff = effective_align(a, attr_b, pack);
            def.fields[i].bits = Some((0, w));
            if msvc {
                // MSVC ignores bitfield alignment in unions, and a zero-width
                // bitfield unless it follows one with a width.
                if w > 0 || after_bitfield {
                    max_size = max_size.max(s);
                }
                after_bitfield = w > 0;
            } else {
                if w > 0 {
                    max_size = max_size.max((w as u64).div_ceil(8));
                }
                if w == 0 && aapcs {
                    // As in a struct: not capped by a pack value.
                    max_align = max_align.max(a).max(attr.align.unwrap_or(1));
                } else if !f_name.is_empty() || aapcs {
                    max_align = max_align.max(eff);
                }
            }
            continue;
        }
        after_bitfield = false;
        let (sz, a) = field_size(&f_name, &f_ty, abi, r, true, DefKind::Union)?;
        let eff = effective_align(a, attr, pack);
        def.fields[i].bits = None;
        max_size = max_size.max(sz);
        max_align = max_align.max(eff);
    }
    if let Some(d) = declared_align {
        max_align = max_align.max(d);
    }
    let size = align_up(max_size, max_align as u64)
        .filter(|s| *s <= MAX_OBJECT_SIZE)
        .ok_or_else(|| too_big(&name))?;
    def.size = Some(size);
    def.align = Some(max_align);
    Ok(())
}

/// The array a type is (through typedefs and qualifiers).
fn array_of(ty: &Ty, r: &dyn Resolver) -> Option<(Ty, Option<u64>)> {
    let mut t = ty.clone();
    for _ in 0..=MAX_RESOLVE_DEPTH {
        match t {
            Ty::Qualified { ty, .. } => t = *ty,
            Ty::Named {
                kind: DefKind::Typedef,
                ref name,
            } => t = r.lookup(DefKind::Typedef, name)?.target?,
            Ty::Array { of, count } => return Some((*of, count)),
            _ => return None,
        }
    }
    None
}

/// The member reached at exactly `offset` with exactly `size` bytes,
/// descending into nested structs, unions and arrays: the access path (an
/// anonymous member adds no step) and the member's type. The deepest exact
/// match wins (`a.b.c` over `a.b` when both start there with that size);
/// in a union the first member that matches. None when nothing matches
/// exactly (an offset inside a member, a different size, a bitfield).
pub fn member_at(
    def: &TypeDef,
    offset: u64,
    size: u64,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(Vec<PathStep>, Ty)> {
    member_at_checked(def, offset, size, abi, resolver)
        .ok()
        .flatten()
}

/// If `mask` is a single non-empty contiguous run of 1-bits (`[shift, shift + width)`),
/// returns `Some((shift, width))`.
pub fn contiguous_bit_range(mask: u64) -> Option<(u32, u32)> {
    if mask == 0 {
        return None;
    }
    let shift = mask.trailing_zeros();
    let shifted = mask >> shift;
    let width = shifted.count_ones();
    if width == 64 || shifted == ((1u64 << width) - 1) {
        Some((shift, width))
    } else {
        None
    }
}

/// The bitfield in `def` reached by an `access_size`-byte load/store at
/// `access_offset` whose value occupies bits `[shift, shift + width)` (LSB
/// numbered) of the integer read/written by that access.
///
/// Handles both little-endian and big-endian storage layouts, nested structs,
/// unions, and fixed arrays, as well as narrower/wider enclosing accesses
/// (e.g. a 1-byte load of the low byte of a 32-bit bitfield storage unit or
/// a 4-byte load spanning a 1-byte `bool` bitfield).
pub fn bitfield_at(
    def: &TypeDef,
    access_offset: u64,
    access_size: u64,
    shift: u32,
    width: u32,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(Vec<PathStep>, Ty)> {
    if !matches!(access_size, 1 | 2 | 4 | 8) || width == 0 {
        return None;
    }
    let access_bits = (access_size as u32) * 8;
    if shift.checked_add(width)? > access_bits {
        return None;
    }
    // Convert the accessed bit span into a global bit range `[target_start, target_end)`
    // relative to the start of `def`:
    // - little-endian: LSB-first global bit index (`byte * 8 + lsb`)
    // - big-endian:    MSB-first global bit index (`byte * 8 + msb`)
    let (target_start, target_end) = if abi.big_endian {
        let access_end_bit = access_offset.checked_add(access_size)?.checked_mul(8)?;
        let end = access_end_bit.checked_sub(u64::from(shift))?;
        let start = end.checked_sub(u64::from(width))?;
        (start, end)
    } else {
        let start = access_offset
            .checked_mul(8)?
            .checked_add(u64::from(shift))?;
        let end = start.checked_add(u64::from(width))?;
        (start, end)
    };
    let mut search = BitfieldSearch {
        access_offset,
        access_size,
        target_start,
        target_end,
        abi,
        r: resolver,
        steps: MAX_MEMBER_STEPS,
        defs: HashMap::new(),
    };
    let mut path = Vec::new();
    let ty = search.in_def(def, 0, 0, &mut path)?;
    (!path.is_empty()).then_some((path, ty))
}

/// [`bitfield_at`] taking a contiguous bitmask within the `access_size`-byte
/// integer loaded/stored at `access_offset`.
pub fn bitfield_for_mask(
    def: &TypeDef,
    access_offset: u64,
    access_size: u64,
    mask: u64,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Option<(Vec<PathStep>, Ty)> {
    let (shift, width) = contiguous_bit_range(mask)?;
    bitfield_at(def, access_offset, access_size, shift, width, abi, resolver)
}

struct BitfieldSearch<'a> {
    access_offset: u64,
    access_size: u64,
    target_start: u64,
    target_end: u64,
    abi: &'a Abi,
    r: &'a dyn Resolver,
    steps: u32,
    defs: HashMap<(DefKind, String), Option<Rc<TypeDef>>>,
}

impl BitfieldSearch<'_> {
    fn in_def(
        &mut self,
        def: &TypeDef,
        base_byte: u64,
        depth: usize,
        path: &mut Vec<PathStep>,
    ) -> Option<Ty> {
        if depth > MAX_RESOLVE_DEPTH {
            return None;
        }
        if def.declaration_only || !matches!(def.kind, DefKind::Struct | DefKind::Union) {
            return None;
        }
        let access_end = self.access_offset.checked_add(self.access_size)?;
        for f in &def.fields {
            if self.steps == 0 {
                return None;
            }
            self.steps -= 1;
            let field_byte = base_byte.checked_add(f.offset)?;
            if let Some((lsb, width)) = f.bits {
                if width == 0 || f.name.is_empty() {
                    continue;
                }
                let (unit_size, _) = size_align(&f.ty, self.abi, self.r)?;
                if unit_size == 0 || unit_size > 8 {
                    continue;
                }
                let unit_bits = unit_size * 8;
                let (f_start, f_end) = if self.abi.big_endian {
                    let end = field_byte
                        .checked_mul(8)?
                        .checked_add(unit_bits)?
                        .checked_sub(u64::from(lsb))?;
                    let start = end.checked_sub(u64::from(width))?;
                    (start, end)
                } else {
                    let start = field_byte.checked_mul(8)?.checked_add(u64::from(lsb))?;
                    let end = start.checked_add(u64::from(width))?;
                    (start, end)
                };
                if f_start == self.target_start && f_end == self.target_end {
                    path.push(PathStep::Field(f.name.clone()));
                    return Some(f.ty.clone());
                }
                continue;
            }
            // Non-bitfield field: recurse into nested structs/unions/arrays that
            // overlap `[access_offset, access_end)`.
            if field_byte >= access_end {
                continue;
            }
            let flexible = matches!(f.ty, Ty::Array { count: None, .. });
            if !flexible {
                let Some((fs, _)) = size_align(&f.ty, self.abi, self.r) else {
                    continue;
                };
                if field_byte.saturating_add(fs) <= self.access_offset {
                    continue;
                }
            }
            let pushed = !f.name.is_empty();
            if pushed {
                path.push(PathStep::Field(f.name.clone()));
            }
            if let Some(t) = self.in_ty(&f.ty, field_byte, depth + 1, path) {
                return Some(t);
            }
            if pushed {
                path.pop();
            }
        }
        None
    }

    fn aggregate(&mut self, ty: &Ty) -> Option<Rc<TypeDef>> {
        let mut t = ty.clone();
        for _ in 0..=MAX_RESOLVE_DEPTH {
            match t {
                Ty::Qualified { ty, .. } => t = *ty,
                Ty::Named {
                    kind: DefKind::Typedef,
                    ref name,
                } => t = self.r.lookup(DefKind::Typedef, name)?.target?,
                Ty::Named { kind, name } if matches!(kind, DefKind::Struct | DefKind::Union) => {
                    let key = (kind, name);
                    return match self.defs.get(&key) {
                        Some(def) => def.clone(),
                        None => {
                            let def = self
                                .r
                                .lookup(kind, &key.1)
                                .filter(|d| !d.declaration_only)
                                .map(Rc::new);
                            self.defs.insert(key, def.clone());
                            def
                        }
                    };
                }
                _ => return None,
            }
        }
        None
    }

    fn in_ty(
        &mut self,
        ty: &Ty,
        base_byte: u64,
        depth: usize,
        path: &mut Vec<PathStep>,
    ) -> Option<Ty> {
        if depth > MAX_RESOLVE_DEPTH || self.steps == 0 {
            return None;
        }
        if let Some(def) = self.aggregate(ty)
            && let Some(t) = self.in_def(&def, base_byte, depth + 1, path)
        {
            return Some(t);
        }
        if let Some((of, count)) = array_of(ty, self.r)
            && let Some((es, _)) = size_align(&of, self.abi, self.r)
            && es > 0
            && self.access_offset >= base_byte
        {
            let rel = self.access_offset - base_byte;
            let idx = rel / es;
            let elem_start = base_byte.checked_add(idx.checked_mul(es)?)?;
            let access_end = self.access_offset.checked_add(self.access_size)?;
            if count.is_none_or(|n| idx < n) && access_end <= elem_start.saturating_add(es) {
                path.push(PathStep::Index(idx));
                if let Some(t) = self.in_ty(&of, elem_start, depth + 1, path) {
                    return Some(t);
                }
                path.pop();
            }
        }
        None
    }
}

/// [`member_at`], telling a lookup that found no member (`Ok(None)`) from
/// one that was given up because the type's members overlap too much to
/// search (`Err`).
pub fn member_at_checked(
    def: &TypeDef,
    offset: u64,
    size: u64,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> Result<Option<(Vec<PathStep>, Ty)>, MemberLookupCut> {
    let mut search = Search {
        size,
        abi,
        r: resolver,
        active_arms: None,
        steps: MAX_MEMBER_STEPS,
        defs: HashMap::new(),
        failed: HashSet::new(),
        depth_cut: false,
    };
    let mut path = Vec::new();
    match search.in_def(def, offset, 0, &mut path) {
        Some(ty) => Ok(Some((path, ty))),
        None if search.steps == 0 => Err(MemberLookupCut),
        None => Ok(None),
    }
}

/// [`member_at_checked`] constrained to specific active union arms
/// (`union_def_name -> arm_field_name`). When `size == 0`, returns the member
/// starting at `offset` (returning arrays directly rather than indexing `[0]`).
pub fn member_at_with_arms(
    def: &TypeDef,
    offset: u64,
    size: u64,
    abi: &Abi,
    resolver: &dyn Resolver,
    active_arms: &HashMap<String, String>,
) -> Result<Option<(Vec<PathStep>, Ty)>, MemberLookupCut> {
    let mut search = Search {
        size,
        abi,
        r: resolver,
        active_arms: (!active_arms.is_empty()).then_some(active_arms),
        steps: MAX_MEMBER_STEPS,
        defs: HashMap::new(),
        failed: HashSet::new(),
        depth_cut: false,
    };
    let mut path = Vec::new();
    match search.in_def(def, offset, 0, &mut path) {
        Some(ty) => Ok(Some((path, ty))),
        None if search.steps == 0 => Err(MemberLookupCut),
        None => Ok(None),
    }
}

/// Finds the deepest member in `def` (following `active_arms` on unions) whose
/// byte span contains `[offset, offset + size)`. Returns the path to that
/// member, its type, and the byte offset inside it. Useful when a compiler
/// emits a widened access (e.g. `uint64_t` store) into a `char[N]` array field.
pub fn member_containing_with_arms(
    def: &TypeDef,
    offset: u64,
    size: u64,
    abi: &Abi,
    resolver: &dyn Resolver,
    active_arms: &HashMap<String, String>,
) -> Option<(Vec<PathStep>, Ty, u64)> {
    if size == 0 {
        return None;
    }
    let mut path = Vec::new();
    let mut cur_def = def.clone();
    let mut rem = offset;
    for _ in 0..=MAX_RESOLVE_DEPTH {
        if cur_def.declaration_only || !matches!(cur_def.kind, DefKind::Struct | DefKind::Union) {
            return None;
        }
        let selected_arm = (cur_def.kind == DefKind::Union)
            .then(|| active_arms.get(&cur_def.name).map(String::as_str))
            .flatten();
        if cur_def.kind == DefKind::Union && selected_arm.is_none() && cur_def.fields.len() > 1 {
            return None;
        }
        let field = cur_def.fields.iter().find(|f| {
            if let Some(arm) = selected_arm
                && f.name != arm
            {
                return false;
            }
            if f.bits.is_some() || rem < f.offset {
                return false;
            }
            let Some((fs, _)) = size_align(&f.ty, abi, resolver) else {
                return false;
            };
            let rel = rem - f.offset;
            rel.checked_add(size).is_some_and(|end| end <= fs)
        })?;
        if !field.name.is_empty() {
            path.push(PathStep::Field(field.name.clone()));
        }
        rem -= field.offset;
        // Resolve typedefs/qualifiers on `field.ty`.
        let mut fty = field.ty.clone();
        for _ in 0..=MAX_RESOLVE_DEPTH {
            match fty {
                Ty::Qualified { ty, .. } => fty = *ty,
                Ty::Named {
                    kind: DefKind::Typedef,
                    ref name,
                } => {
                    let Some(t) = resolver
                        .lookup(DefKind::Typedef, name)
                        .and_then(|d| d.target)
                    else {
                        break;
                    };
                    fty = t;
                }
                _ => break,
            }
        }
        if let Ty::Named { kind, ref name } = fty
            && matches!(kind, DefKind::Struct | DefKind::Union)
            && let Some(next_def) = resolver.lookup(kind, name).filter(|d| !d.declaration_only)
        {
            cur_def = next_def;
            continue;
        }
        return (!path.is_empty()).then_some((path, fty, rem));
    }
    None
}

/// State of one [`member_at_checked`] lookup.
///
/// Two memos keep a lookup linear in the distinct aggregates it reaches:
/// each named struct or union is resolved (cloned out of the resolver) once,
/// and a (struct or union, offset) pair whose search found nothing is not
/// searched again — in a union of k identical unions, the first member's
/// failure answers the other k - 1. A failure is remembered only when no
/// part of its search was cut by the depth limit or the step budget, since
/// those depend on where the pair was reached. The step budget still bounds
/// what the memos do not catch (k distinct overlapping aggregates a level).
struct Search<'a> {
    size: u64,
    abi: &'a Abi,
    r: &'a dyn Resolver,
    /// Optional active arm per union definition name (`union_name -> field_name`).
    active_arms: Option<&'a HashMap<String, String>>,
    /// Members left to look at (`MAX_MEMBER_STEPS`).
    steps: u32,
    defs: HashMap<(DefKind, String), Option<Rc<TypeDef>>>,
    failed: HashSet<(DefKind, String, u64)>,
    /// The depth limit refused part of the current search.
    depth_cut: bool,
}

impl Search<'_> {
    fn in_def(
        &mut self,
        def: &TypeDef,
        offset: u64,
        depth: usize,
        path: &mut Vec<PathStep>,
    ) -> Option<Ty> {
        if depth > MAX_RESOLVE_DEPTH {
            self.depth_cut = true;
            return None;
        }
        if def.declaration_only || !matches!(def.kind, DefKind::Struct | DefKind::Union) {
            return None;
        }
        let selected_arm = (def.kind == DefKind::Union)
            .then(|| {
                self.active_arms
                    .and_then(|arms| arms.get(&def.name).map(String::as_str))
            })
            .flatten();
        for f in &def.fields {
            if let Some(arm) = selected_arm
                && f.name != arm
            {
                continue;
            }
            if self.steps == 0 {
                return None;
            }
            self.steps -= 1;
            if f.bits.is_some() || offset < f.offset {
                continue;
            }
            let rel = offset - f.offset;
            let flexible = matches!(f.ty, Ty::Array { count: None, .. });
            if !flexible {
                let Some((fs, _)) = size_align(&f.ty, self.abi, self.r) else {
                    continue;
                };
                if rel >= fs {
                    continue;
                }
            }
            let pushed = !f.name.is_empty();
            if pushed {
                path.push(PathStep::Field(f.name.clone()));
            }
            if let Some(t) = self.in_ty(&f.ty, rel, depth + 1, path) {
                return Some(t);
            }
            if pushed {
                path.pop();
            }
        }
        None
    }

    /// The struct or union `ty` names (through typedefs and qualifiers),
    /// resolved once per lookup.
    fn aggregate(&mut self, ty: &Ty) -> Option<((DefKind, String), Rc<TypeDef>)> {
        let mut t = ty.clone();
        for _ in 0..=MAX_RESOLVE_DEPTH {
            match t {
                Ty::Qualified { ty, .. } => t = *ty,
                Ty::Named {
                    kind: DefKind::Typedef,
                    ref name,
                } => t = self.r.lookup(DefKind::Typedef, name)?.target?,
                Ty::Named { kind, name } if matches!(kind, DefKind::Struct | DefKind::Union) => {
                    let key = (kind, name);
                    let def = match self.defs.get(&key) {
                        Some(def) => def.clone(),
                        None => {
                            let def = self
                                .r
                                .lookup(kind, &key.1)
                                .filter(|d| !d.declaration_only)
                                .map(Rc::new);
                            self.defs.insert(key.clone(), def.clone());
                            def
                        }
                    };
                    return def.map(|def| (key, def));
                }
                _ => return None,
            }
        }
        None
    }

    fn in_ty(&mut self, ty: &Ty, rel: u64, depth: usize, path: &mut Vec<PathStep>) -> Option<Ty> {
        if depth > MAX_RESOLVE_DEPTH {
            self.depth_cut = true;
            return None;
        }
        if self.steps == 0 {
            return None;
        }
        if let Some(((kind, name), def)) = self.aggregate(ty) {
            let key = (kind, name, rel);
            if !self.failed.contains(&key) {
                let outer_cut = std::mem::replace(&mut self.depth_cut, false);
                if let Some(t) = self.in_def(&def, rel, depth + 1, path) {
                    return Some(t);
                }
                if !self.depth_cut && self.steps != 0 {
                    self.failed.insert(key);
                }
                self.depth_cut |= outer_cut;
            }
        }
        if let Some((of, count)) = array_of(ty, self.r)
            && let Some((es, _)) = size_align(&of, self.abi, self.r)
            && es > 0
        {
            if self.size == 0 && rel == 0 {
                return Some(ty.clone());
            }
            let idx = rel / es;
            if count.is_none_or(|c| idx < c) {
                path.push(PathStep::Index(idx));
                if let Some(t) = self.in_ty(&of, rel - idx * es, depth + 1, path) {
                    return Some(t);
                }
                path.pop();
            }
        }
        if rel == 0
            && let Some((ts, _)) = size_align(ty, self.abi, self.r)
            && (ts == self.size || (self.size == 0 && ts > 0))
        {
            return Some(ty.clone());
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::c::{NoTypes, ParseOptions, parse};
    use crate::types::model::{Encoding, Field};

    // The structs below were laid out by clang 18.1.3
    // (`-Xclang -fdump-record-layouts -fsyntax-only`) for x86_64-linux-gnu,
    // aarch64-linux-gnu, arm-linux-gnueabihf, i686-linux-gnu,
    // arm64-apple-darwin, x86_64-pc-windows-msvc and i686-pc-windows-msvc,
    // and the System V x86-64 sizes and alignments also by gcc 13
    // (sizeof/_Alignof); the expected numbers are theirs.
    const BITFIELDS: &str = r#"
struct b1 { char a; int b:3; int c:5; };
struct b2 { char a; short b:4; int c:20; char d; };
struct b3 { int a:3; int :0; int b:2; };
struct b4 { char a:3; int b:30; long long c:40; };
struct b5 { unsigned a:31; unsigned b:2; };
struct b6 { char a; long long b:3; };
struct b7 { char a; int :3; char b; };
struct b8 { char a; char :0; char b; };
struct b9 { short a:1; char b:1; short c:1; };
union u1 { int a:3; char b; };
union u2 { long long a:3; char b; };
#pragma pack(push,1)
struct p1 { char a; int b; short c; };
struct p2 { char a; int b:30; int c:4; };
#pragma pack(pop)
#pragma pack(push,2)
struct p6 { char a; int b:20; int c:20; double d; };
#pragma pack(pop)
struct p4 { char a; double d; long long e; };
struct p5 { char a; long double d; };
struct f1 { int n; char data[]; };
struct n1 { char a; struct { short s; long long q; } in; char z; };
struct bz1 { char a; int :0; char b; };
struct bz2 { char a:4; int :0; char b; };
struct bz3 { char a; long long :0; char b; };
struct bb { _Bool x:1; unsigned char y:2; unsigned long z:5; };
struct b10 { char a; int b:7; int c:26; };
struct q1 { int a; char c:8; long long b:30; };
struct q2 { int a; char c:8; long long b:60; };
struct q4 { char a; short b:9; short c:9; };
enum big { BIG = 0x100000000LL };
struct q5 { char a; enum big e; };
struct q8 { char a; unsigned char b:3; unsigned short c:9; };
#pragma pack(push,1)
struct r1 { char a:3; int b:31; };
#pragma pack(pop)
#pragma pack(push,2)
struct r3 { char a:3; int b:31; };
#pragma pack(pop)
struct r4 { char a; int b:3 __attribute__((packed)); int c:31; };
struct e0 {};
"#;

    const GCC_ONLY: &str = r#"
struct __attribute__((packed)) p3 { char a; int b:30; int c:4; };
struct a1 { char a; int b __attribute__((aligned(8))); };
struct __attribute__((aligned(16))) a2 { int x; };
struct a3 { char a; int b __attribute__((packed)); };
"#;

    type Expect<'a> = (&'a str, u64, u32, &'a [(&'a str, u64)]);

    fn lay(text: &str, abi: Abi) -> Vec<TypeDef> {
        match parse(text, &abi, &NoTypes, ParseOptions::default()) {
            Ok(p) => p.types,
            Err(e) => panic!("{}: {:?}", abi.name, e),
        }
    }

    fn field<'a>(d: &'a TypeDef, name: &str) -> &'a Field {
        d.fields
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{}.{name}", d.name))
    }

    /// Absolute bit position of a field (byte offset * 8 + bit in unit).
    fn bit(d: &TypeDef, name: &str) -> u64 {
        let f = field(d, name);
        f.offset * 8 + f.bits.map_or(0, |b| b.0 as u64)
    }

    /// `expect`: (struct, size, align, [(field, absolute bit position)]).
    fn check(defs: &[TypeDef], abi: &str, expect: &[Expect<'_>]) {
        for (name, size, align, fields) in expect {
            let d = defs
                .iter()
                .find(|d| d.name == *name)
                .unwrap_or_else(|| panic!("{abi}: no {name}"));
            assert_eq!(
                (d.size, d.align),
                (Some(*size), Some(*align)),
                "{abi}: {name} size/align"
            );
            for (f, b) in fields.iter() {
                assert_eq!(bit(d, f), *b, "{abi}: {name}.{f} bit position");
            }
        }
    }

    fn defs_named(defs: &[TypeDef], name: &str) -> TypeDef {
        defs.iter().find(|d| d.name == name).cloned().unwrap()
    }

    // System V x86-64 (gcc and clang agree); the base for the other
    // non-Windows ABIs, which override some entries.
    const SYSV_X86_64: &[Expect<'static>] = &[
        ("b1", 4, 4, &[("a", 0), ("b", 8), ("c", 11)]),
        ("b2", 8, 4, &[("b", 8), ("c", 12), ("d", 32)]),
        ("b3", 8, 4, &[("a", 0), ("b", 32)]),
        ("b4", 16, 8, &[("a", 0), ("b", 32), ("c", 64)]),
        ("b5", 8, 4, &[("a", 0), ("b", 32)]),
        ("b6", 8, 8, &[("b", 8)]),
        ("b7", 3, 1, &[("b", 16)]),
        ("b8", 2, 1, &[("b", 8)]),
        ("b9", 2, 2, &[("a", 0), ("b", 1), ("c", 2)]),
        ("u1", 4, 4, &[]),
        ("u2", 8, 8, &[]),
        ("p1", 7, 1, &[("b", 8), ("c", 40)]),
        ("p2", 6, 1, &[("b", 8), ("c", 38)]),
        ("p6", 14, 2, &[("b", 8), ("c", 28), ("d", 48)]),
        ("p4", 24, 8, &[("d", 64), ("e", 128)]),
        ("p5", 32, 16, &[("d", 128)]),
        ("f1", 4, 4, &[("data", 32)]),
        ("n1", 32, 8, &[("in", 64), ("z", 192)]),
        ("bz1", 5, 1, &[("b", 32)]),
        ("bz2", 5, 1, &[("b", 32)]),
        ("bz3", 9, 1, &[("b", 64)]),
        ("bb", 8, 8, &[("x", 0), ("y", 1), ("z", 3)]),
        ("b10", 8, 4, &[("b", 8), ("c", 32)]),
        ("q1", 16, 8, &[("c", 32), ("b", 64)]),
        ("q2", 16, 8, &[("b", 64)]),
        ("q4", 6, 2, &[("b", 16), ("c", 32)]),
        ("q5", 16, 8, &[("e", 64)]),
        ("q8", 4, 2, &[("b", 8), ("c", 16)]),
        ("r1", 5, 1, &[("b", 3)]),
        ("r3", 6, 2, &[("b", 3)]),
        ("r4", 8, 4, &[("b", 8), ("c", 32)]),
        ("e0", 0, 1, &[]),
    ];

    #[test]
    fn sysv_x86_64_matches_gcc_and_clang() {
        let defs = lay(BITFIELDS, Abi::SYSV_X86_64);
        check(&defs, "sysv-x86_64", SYSV_X86_64);
        // The storage unit of a bitfield is aligned to its type size when
        // the field fits in it: b1.c is in the int at 0, bits 11..15.
        let b1 = defs_named(&defs, "b1");
        assert_eq!(
            (field(&b1, "c").offset, field(&b1, "c").bits),
            (0, Some((11, 5)))
        );
        // A packed field straddling its unit is placed at the byte holding
        // its first bit (clang: p2.b at 1:0-29, p2.c at 4:6-9).
        let p2 = defs_named(&defs, "p2");
        assert_eq!(
            (field(&p2, "b").offset, field(&p2, "b").bits),
            (1, Some((0, 30)))
        );
        assert_eq!(
            (field(&p2, "c").offset, field(&p2, "c").bits),
            (4, Some((6, 4)))
        );
        let defs = lay(GCC_ONLY, Abi::SYSV_X86_64);
        check(
            &defs,
            "sysv-x86_64",
            &[
                ("p3", 6, 1, &[("b", 8), ("c", 38)]),
                ("a1", 16, 8, &[("b", 64)]),
                ("a2", 16, 16, &[]),
                ("a3", 5, 1, &[("b", 8)]),
            ],
        );
    }

    #[test]
    fn gcc_bitfields_under_pragma_pack() {
        // gcc 13 x86-64 (sizeof/_Alignof and byte images of the bitfields),
        // clang 18 agreeing: under any pack value bitfields may straddle,
        // `packed` is ignored for bitfields, and `: 0` aligns to the type's
        // natural alignment.
        let text = r#"
#pragma pack(push, 8)
struct s108 { unsigned char m0; int m1 : 6; _Bool m2; short m3; long long m4 : 19; long long m5 : 50; };
#pragma pack(pop)
#pragma pack(push, 4)
struct s113 { signed char m0 : 1; unsigned int m1 : 11; _Bool m2; short m3 : 14; char z; };
union __attribute__((packed)) u4 { int a : 5; char b; };
struct __attribute__((packed)) u5 { char c; int a : 5; };
struct __attribute__((packed)) u6 { char c; int a; };
#pragma pack(pop)
#pragma pack(push, 2)
struct u7 { char c; int a : 5; };
union u8 { int a : 5; char b; };
#pragma pack(pop)
#pragma pack(push, 1)
struct s246 { char m0; short : 0; int m2[4]; float m3; unsigned int m4 : 22; };
struct s104 { unsigned short : 0; int last; };
#pragma pack(pop)
"#;
        let defs = lay(text, Abi::SYSV_X86_64);
        check(
            &defs,
            "sysv-x86_64",
            &[
                ("s108", 16, 8, &[("m3", 32), ("m4", 48), ("m5", 67)]),
                ("s113", 8, 4, &[("m3", 24), ("z", 40)]),
                ("u4", 4, 4, &[]),
                ("u5", 4, 4, &[("a", 8)]),
                ("u6", 5, 1, &[("a", 8)]),
                ("u7", 2, 2, &[("a", 8)]),
                ("u8", 2, 2, &[]),
                ("s246", 25, 1, &[("m2", 16), ("m4", 176)]),
                ("s104", 4, 1, &[]),
            ],
        );
        // clang aarch64-linux-gnu: the zero-width field also aligns the
        // struct (uncapped by the pack value).
        let defs = lay(text, Abi::AAPCS64);
        check(
            &defs,
            "aapcs64",
            &[
                ("s246", 26, 2, &[("m2", 16), ("m4", 176)]),
                ("s104", 4, 2, &[]),
            ],
        );
    }

    #[test]
    fn pragma_pack_caps_aligned_members() {
        // gcc 15 and clang 21 x86-64: a pack value caps `aligned` on a
        // member, but not on the whole struct; `packed` alone does not cap.
        // clang x86_64-pc-windows-msvc: the member's alignment wins.
        let text = r#"
#pragma pack(push, 1)
struct k1 { char a; int b __attribute__((aligned(4))); };
union k2 { char a; int b __attribute__((aligned(4))); };
struct k3 { char a; int b; } __attribute__((aligned(8)));
#pragma pack(pop)
#pragma pack(push, 2)
struct k4 { char a; int b __attribute__((aligned(8))); };
#pragma pack(pop)
struct __attribute__((packed)) k5 { char a; int b __attribute__((aligned(4))); };
"#;
        check(
            &lay(text, Abi::SYSV_X86_64),
            "sysv-x86_64",
            &[
                ("k1", 5, 1, &[("b", 8)]),
                ("k2", 4, 1, &[]),
                ("k3", 8, 8, &[("b", 8)]),
                ("k4", 6, 2, &[("b", 16)]),
                ("k5", 8, 4, &[("b", 32)]),
            ],
        );
        check(
            &lay(text, Abi::WIN64),
            "win64",
            &[
                ("k1", 8, 4, &[("b", 32)]),
                ("k2", 4, 4, &[]),
                ("k3", 8, 8, &[("b", 8)]),
                ("k4", 16, 8, &[("b", 64)]),
            ],
        );
    }

    #[test]
    fn attributes_on_bitfields_place_the_field() {
        // gcc 15 and clang 21 x86-64, clang aarch64-linux-gnu: `aligned(n)`
        // places a bitfield at a multiple of n even below its type's
        // alignment, `packed` lets a char bitfield straddle its byte, and
        // `: 0` honours `aligned` above its type's alignment, uncapped by a
        // pack value.
        let text = r#"
struct m1 { char a; int b : 1 __attribute__((aligned(1))); };
struct m2 { char a; long long b : 1 __attribute__((aligned(2))); };
struct m3 { char a : 2; char b : 7 __attribute__((packed)); };
struct m4 { char a; char : 0 __attribute__((aligned(4))); char b; };
#pragma pack(push, 1)
struct m5 { char a; char : 0 __attribute__((aligned(4))); char b; };
#pragma pack(pop)
"#;
        let placed: &[Expect<'_>] = &[
            ("m1", 4, 4, &[("b", 8)]),
            ("m2", 8, 8, &[("b", 16)]),
            ("m3", 2, 1, &[("b", 2)]),
        ];
        let defs = lay(text, Abi::SYSV_X86_64);
        check(&defs, "sysv-x86_64", placed);
        check(
            &defs,
            "sysv-x86_64",
            &[("m4", 5, 1, &[("b", 32)]), ("m5", 5, 1, &[("b", 32)])],
        );
        let defs = lay(text, Abi::AAPCS64);
        check(&defs, "aapcs64", placed);
        check(
            &defs,
            "aapcs64",
            &[("m4", 8, 4, &[("b", 32)]), ("m5", 8, 4, &[("b", 32)])],
        );
    }

    #[test]
    fn zero_width_bitfields_in_unions() {
        // clang 21 for each target, gcc 15 agreeing on x86-64: AAPCS aligns
        // the union to the type, uncapped by a pack value; MSVC counts the
        // type's size only after a bitfield with a width.
        let text = r#"
#pragma pack(push, 1)
union w1 { short : 0; char b; };
#pragma pack(pop)
union w2 { char a : 1; int : 0; char b; };
union w3 { int : 0; char b; };
"#;
        let sysv: &[Expect<'_>] = &[("w1", 1, 1, &[]), ("w2", 1, 1, &[]), ("w3", 1, 1, &[])];
        check(&lay(text, Abi::SYSV_X86_64), "sysv-x86_64", sysv);
        let aapcs: &[Expect<'_>] = &[("w1", 2, 2, &[]), ("w2", 4, 4, &[]), ("w3", 4, 4, &[])];
        check(&lay(text, Abi::AAPCS64), "aapcs64", aapcs);
        check(&lay(text, Abi::AAPCS32), "aapcs32", aapcs);
        let msvc: &[Expect<'_>] = &[("w2", 4, 1, &[]), ("w3", 1, 1, &[])];
        check(&lay(text, Abi::WIN64), "win64", msvc);
        check(&lay(text, Abi::WIN32_X86), "win32-x86", msvc);
    }

    #[test]
    fn pragma_pack_below_a_bitfields_aligned_does_not_move_it() {
        // clang 21 record layouts for x86_64-linux-gnu, aarch64-linux-gnu,
        // arm-linux-gnueabihf and both MSVC targets. Outside Windows, an
        // `aligned(n)` on a bitfield above the pack value still aligns the
        // struct to the pack value, but the field is not moved for it; at
        // or below the pack value it moves the field. MSVC lets n win.
        let text = r#"
#pragma pack(push, 2)
struct q1 { char a; int b : 4 __attribute__((aligned(8))); };
union q6 { char a; char b : 4 __attribute__((aligned(8))); };
#pragma pack(pop)
#pragma pack(push, 1)
struct q2 { char a : 3; int b : 30 __attribute__((aligned(4))); };
#pragma pack(pop)
#pragma pack(push, 4)
struct q3 { char a; char b : 4 __attribute__((aligned(8))); };
struct q4 { char a; char : 4 __attribute__((aligned(8))); char c; };
struct q5 { char a; char b : 4 __attribute__((aligned(4))); };
struct __attribute__((packed)) q7 { char a; char b : 4 __attribute__((aligned(8))); };
#pragma pack(pop)
"#;
        let gcc: &[Expect<'_>] = &[
            ("q1", 2, 2, &[("b", 8)]),
            ("q2", 5, 1, &[("b", 3)]),
            ("q3", 4, 4, &[("b", 8)]),
            ("q5", 8, 4, &[("b", 32)]),
            ("q6", 2, 2, &[]),
            ("q7", 4, 4, &[("b", 8)]),
        ];
        let defs = lay(text, Abi::SYSV_X86_64);
        check(&defs, "sysv-x86_64", gcc);
        check(&defs, "sysv-x86_64", &[("q4", 3, 1, &[("c", 16)])]);
        for abi in [Abi::AAPCS64, Abi::AAPCS32] {
            let defs = lay(text, abi);
            check(&defs, abi.name, gcc);
            // AAPCS counts the unnamed bitfield's capped alignment.
            check(&defs, abi.name, &[("q4", 4, 4, &[("c", 16)])]);
        }
        let msvc: &[Expect<'_>] = &[
            ("q1", 16, 8, &[("b", 64)]),
            ("q2", 8, 4, &[("b", 32)]),
            ("q3", 16, 8, &[("b", 64)]),
            ("q4", 16, 8, &[("c", 72)]),
            ("q5", 8, 4, &[("b", 32)]),
            ("q6", 1, 1, &[]),
            ("q7", 16, 8, &[("b", 64)]),
        ];
        check(&lay(text, Abi::WIN64), "win64", msvc);
        check(&lay(text, Abi::WIN32_X86), "win32-x86", msvc);
    }

    #[test]
    fn attributed_members_and_zero_width_fields_match_clang() {
        // clang 21 record layouts for x86_64-linux-gnu, aarch64-linux-gnu,
        // arm-linux-gnueabihf and both MSVC targets: straddling bitfields
        // with `aligned` below the type, `packed` bitfields wider than a
        // byte, `packed` with `aligned`, `aligned` members under a pack value
        // with and without a `packed` struct, and zero-width bitfields with
        // `aligned` in structs and unions.
        let text = r#"
struct s1 { short a : 15; int b : 20 __attribute__((aligned(1))); };
struct s3 { char a : 3; int b : 30 __attribute__((packed)); };
struct s4 { char a : 3; int b : 30 __attribute__((packed, aligned(2))); };
#pragma pack(push, 2)
struct __attribute__((packed)) s7 { char a; int b __attribute__((aligned(8))); };
union s24 { char a; int b __attribute__((aligned(8))); };
#pragma pack(pop)
#pragma pack(push, 4)
struct s8 { char a; long long b __attribute__((aligned(16))); };
#pragma pack(pop)
union s9 { char a; int : 0 __attribute__((aligned(8))); };
#pragma pack(push, 1)
union s10 { char a; int : 0 __attribute__((aligned(8))); };
#pragma pack(pop)
union s11 { char a : 1; int : 0; short : 0; char b; };
union s12 { int : 0; char a : 1; int : 0; };
struct s13 { char a; short : 0 __attribute__((aligned(1))); char b; };
struct s14 { char a; int b : 7 __attribute__((aligned(1))); int c : 30; };
struct s15 { long long a : 50; int b : 8 __attribute__((aligned(1))); };
struct s16 { char a; char b : 4 __attribute__((aligned(4))); };
struct s17 { int a : 1; int b : 1 __attribute__((aligned(2))); int c : 1 __attribute__((aligned(1))); };
#pragma pack(push, 2)
struct s19 { char a; char : 0 __attribute__((aligned(8))); char b; };
#pragma pack(pop)
union s20 { char a : 1; long long : 0; };
union s21 { short a : 3; char : 0; };
struct __attribute__((packed)) s22 { char a; int b : 4 __attribute__((aligned(2))); };
union s23 { char a; int b : 3 __attribute__((aligned(8))); };
struct s25 { char a : 4; short b : 12 __attribute__((packed)); char c; };
"#;
        let gcc: &[Expect<'_>] = &[
            ("s1", 8, 4, &[("b", 32)]),
            ("s3", 5, 1, &[("b", 3)]),
            ("s4", 6, 2, &[("b", 16)]),
            ("s7", 6, 2, &[("b", 16)]),
            ("s8", 12, 4, &[("b", 32)]),
            ("s14", 8, 4, &[("b", 8), ("c", 32)]),
            ("s15", 8, 8, &[("b", 56)]),
            ("s16", 8, 4, &[("b", 32)]),
            ("s17", 4, 4, &[("b", 16), ("c", 24)]),
            ("s21", 2, 2, &[]),
            ("s22", 4, 2, &[("b", 16)]),
            ("s23", 8, 8, &[]),
            ("s24", 4, 2, &[]),
            ("s25", 3, 1, &[("b", 4), ("c", 16)]),
        ];
        let defs = lay(text, Abi::SYSV_X86_64);
        check(&defs, "sysv-x86_64", gcc);
        check(
            &defs,
            "sysv-x86_64",
            &[
                ("s9", 1, 1, &[]),
                ("s10", 1, 1, &[]),
                ("s11", 1, 1, &[]),
                ("s12", 1, 1, &[]),
                ("s13", 3, 1, &[("b", 16)]),
                ("s19", 9, 1, &[("b", 64)]),
                ("s20", 1, 1, &[]),
            ],
        );
        for abi in [Abi::AAPCS64, Abi::AAPCS32] {
            let defs = lay(text, abi);
            check(&defs, abi.name, gcc);
            check(
                &defs,
                abi.name,
                &[
                    ("s9", 8, 8, &[]),
                    ("s10", 8, 8, &[]),
                    ("s11", 4, 4, &[]),
                    ("s12", 4, 4, &[]),
                    ("s13", 4, 2, &[("b", 16)]),
                    ("s19", 16, 8, &[("b", 64)]),
                    ("s20", 8, 8, &[]),
                ],
            );
        }
        let msvc: &[Expect<'_>] = &[
            ("s1", 8, 4, &[("b", 32)]),
            ("s3", 5, 1, &[("b", 8)]),
            ("s4", 6, 2, &[("b", 16)]),
            ("s7", 16, 8, &[("b", 64)]),
            ("s8", 32, 16, &[("b", 128)]),
            ("s9", 1, 1, &[]),
            ("s10", 1, 1, &[]),
            ("s11", 4, 1, &[]),
            ("s12", 4, 1, &[]),
            ("s13", 2, 1, &[("b", 8)]),
            ("s14", 12, 4, &[("b", 32), ("c", 64)]),
            ("s15", 16, 8, &[("b", 64)]),
            ("s16", 8, 4, &[("b", 32)]),
            ("s17", 4, 4, &[("b", 1), ("c", 2)]),
            ("s19", 2, 1, &[("b", 8)]),
            ("s20", 8, 1, &[]),
            ("s21", 2, 1, &[]),
            ("s22", 6, 2, &[("b", 16)]),
            ("s23", 4, 1, &[]),
            ("s24", 8, 8, &[]),
            ("s25", 4, 1, &[("b", 8), ("c", 24)]),
        ];
        check(&lay(text, Abi::WIN64), "win64", msvc);
        check(&lay(text, Abi::WIN32_X86), "win32-x86", msvc);
    }

    #[test]
    fn aapcs_unnamed_bitfields_align_the_struct() {
        // clang aarch64-linux-gnu and arm-linux-gnueabihf.
        let over: &[Expect<'_>] = &[
            ("b7", 4, 4, &[("b", 16)]),
            ("bz1", 8, 4, &[("b", 32)]),
            ("bz2", 8, 4, &[("b", 32)]),
            ("bz3", 16, 8, &[("b", 64)]),
        ];
        let defs = lay(BITFIELDS, Abi::AAPCS64);
        let base: Vec<Expect<'_>> = SYSV_X86_64
            .iter()
            .filter(|e| !over.iter().any(|o| o.0 == e.0))
            .copied()
            .collect();
        check(&defs, "aapcs64", &base);
        check(&defs, "aapcs64", over);
        // arm32: as aarch64 except bb (unsigned long is 4 bytes) and the
        // 8-byte long double.
        let defs = lay(BITFIELDS, Abi::AAPCS32);
        check(&defs, "aapcs32", over);
        check(
            &defs,
            "aapcs32",
            &[("bb", 4, 4, &[("z", 3)]), ("p5", 16, 8, &[("d", 64)])],
        );
    }

    #[test]
    fn apple_arm64_follows_sysv_bitfields() {
        // clang arm64-apple-darwin: as x86-64 except long double (8 bytes).
        let defs = lay(BITFIELDS, Abi::APPLE_ARM64);
        let base: Vec<Expect<'_>> = SYSV_X86_64
            .iter()
            .filter(|e| e.0 != "p5")
            .copied()
            .collect();
        check(&defs, "apple-arm64", &base);
        check(&defs, "apple-arm64", &[("p5", 16, 8, &[("d", 64)])]);
    }

    #[test]
    fn sysv_i386_aligns_8_byte_types_to_4() {
        // clang i686-linux-gnu.
        let defs = lay(BITFIELDS, Abi::SYSV_I386);
        check(
            &defs,
            "sysv-i386",
            &[
                ("b4", 16, 4, &[("c", 64)]),
                ("b6", 4, 4, &[("b", 8)]),
                ("u2", 4, 4, &[]),
                ("p4", 20, 4, &[("d", 32), ("e", 96)]),
                ("p5", 16, 4, &[("d", 32)]),
                ("n1", 20, 4, &[("in", 32), ("z", 128)]),
                ("bz3", 5, 1, &[("b", 32)]),
                ("bb", 4, 4, &[("z", 3)]),
                ("q1", 12, 4, &[("c", 32), ("b", 40)]),
                ("q2", 16, 4, &[("b", 64)]),
                ("q5", 12, 4, &[("e", 32)]),
                ("b1", 4, 4, &[("c", 11)]),
            ],
        );
        let q1 = defs_named(&defs, "q1");
        assert_eq!(
            (field(&q1, "b").offset, field(&q1, "b").bits),
            (5, Some((0, 30)))
        );
    }

    const MSVC: &[Expect<'static>] = &[
        ("b1", 8, 4, &[("b", 32), ("c", 35)]),
        ("b2", 12, 4, &[("b", 16), ("c", 32), ("d", 64)]),
        ("b3", 8, 4, &[("b", 32)]),
        ("b4", 16, 8, &[("a", 0), ("b", 32), ("c", 64)]),
        ("b5", 8, 4, &[("b", 32)]),
        ("b6", 16, 8, &[("b", 64)]),
        ("b7", 12, 4, &[("b", 64)]),
        ("b8", 2, 1, &[("b", 8)]),
        ("b9", 6, 2, &[("a", 0), ("b", 16), ("c", 32)]),
        ("u1", 4, 1, &[]),
        ("u2", 8, 1, &[]),
        ("p1", 7, 1, &[("b", 8), ("c", 40)]),
        ("p2", 9, 1, &[("b", 8), ("c", 40)]),
        ("p6", 18, 2, &[("b", 16), ("c", 48), ("d", 80)]),
        ("p4", 24, 8, &[("d", 64), ("e", 128)]),
        ("p5", 16, 8, &[("d", 64)]),
        ("f1", 4, 4, &[("data", 32)]),
        ("n1", 32, 8, &[("in", 64), ("z", 192)]),
        ("bz1", 2, 1, &[("b", 8)]),
        ("bz2", 8, 4, &[("b", 32)]),
        ("bz3", 2, 1, &[("b", 8)]),
        ("bb", 8, 4, &[("x", 0), ("y", 1), ("z", 32)]),
        ("b10", 12, 4, &[("b", 32), ("c", 64)]),
        ("q1", 16, 8, &[("c", 32), ("b", 64)]),
        ("q4", 6, 2, &[("b", 16), ("c", 32)]),
        ("q5", 8, 4, &[("e", 32)]),
        ("q8", 4, 2, &[("b", 8), ("c", 16)]),
        ("r1", 5, 1, &[("b", 8)]),
        ("r3", 6, 2, &[("b", 16)]),
        ("r4", 12, 4, &[("b", 8), ("c", 64)]),
        ("e0", 4, 1, &[]),
    ];

    #[test]
    fn msvc_bitfields_match_clang_ms_layout() {
        // clang x86_64-pc-windows-msvc and i686-pc-windows-msvc gave the
        // same layouts for all of these.
        for abi in [Abi::WIN64, Abi::WIN32_X86] {
            let defs = lay(BITFIELDS, abi);
            check(&defs, abi.name, MSVC);
            let p2 = defs_named(&defs, "p2");
            assert_eq!(
                (field(&p2, "c").offset, field(&p2, "c").bits),
                (5, Some((0, 4)))
            );
        }
    }

    struct Defs<'a>(&'a [TypeDef]);
    impl Resolver for Defs<'_> {
        fn lookup(&self, kind: DefKind, name: &str) -> Option<TypeDef> {
            self.0
                .iter()
                .find(|d| d.kind == kind && d.name == name)
                .cloned()
        }
    }

    #[test]
    fn lay_out_recomputes_the_parser_layout() {
        for abi in [Abi::SYSV_X86_64, Abi::WIN64, Abi::AAPCS64, Abi::SYSV_I386] {
            let defs = lay(BITFIELDS, abi);
            let local = Defs(&defs);
            for d in defs
                .iter()
                .filter(|d| matches!(d.kind, DefKind::Struct | DefKind::Union))
            {
                // r4 carries a member attribute the model cannot hold.
                if d.name == "r4" {
                    continue;
                }
                let mut again = d.clone();
                again.size = None;
                again.align = None;
                for f in &mut again.fields {
                    f.offset = 0;
                    if let Some((_, w)) = f.bits {
                        f.bits = Some((0, w));
                    }
                }
                lay_out(&mut again, &abi, &local, d.pack).unwrap();
                assert_eq!(&again, d, "{}: {}", abi.name, d.name);
            }
        }
    }

    #[test]
    fn sizes_of_types() {
        let abi = Abi::SYSV_X86_64;
        let int = Ty::Base {
            name: "int".into(),
            size: 4,
            encoding: Encoding::Signed,
        };
        assert_eq!(size_align(&int, &abi, &NoTypes), Some((4, 4)));
        let arr = Ty::Array {
            of: Box::new(int.clone()),
            count: Some(10),
        };
        assert_eq!(size_align(&arr, &abi, &NoTypes), Some((40, 4)));
        let huge = Ty::Array {
            of: Box::new(int.clone()),
            count: Some(u64::MAX),
        };
        assert_eq!(size_align(&huge, &abi, &NoTypes), None);
        assert!(
            size_align_checked(&huge, &abi, &NoTypes, 0)
                .unwrap_err()
                .contains("4 GiB")
        );
        assert_eq!(size_align(&Ty::Void, &abi, &NoTypes), None);
        let unknown = Ty::Named {
            kind: DefKind::Struct,
            name: "nope".into(),
        };
        assert_eq!(size_align(&unknown, &abi, &NoTypes), None);
        let p = Ty::Pointer {
            to: Box::new(unknown),
            size: 4,
            reference: false,
        };
        assert_eq!(size_align(&p, &Abi::SYSV_I386, &NoTypes), Some((4, 4)));
        let ld = Ty::Base {
            name: "long double".into(),
            size: 12,
            encoding: Encoding::Float,
        };
        assert_eq!(size_align(&ld, &Abi::SYSV_I386, &NoTypes), Some((12, 4)));
        // A typedef cycle is cut by the depth bound.
        struct Cycle;
        impl Resolver for Cycle {
            fn lookup(&self, kind: DefKind, name: &str) -> Option<TypeDef> {
                let mut d = TypeDef::new(kind, name);
                d.target = Some(Ty::Named {
                    kind: DefKind::Typedef,
                    name: name.into(),
                });
                Some(d)
            }
        }
        let t = Ty::Named {
            kind: DefKind::Typedef,
            name: "loop".into(),
        };
        assert_eq!(size_align(&t, &abi, &Cycle), None);
        assert_eq!(int_size_align(&t, &abi, &Cycle), None);
        let mut d = TypeDef::new(DefKind::Struct, "s");
        d.fields.push(Field {
            name: "x".into(),
            ty: t.clone(),
            offset: 0,
            bits: None,
        });
        assert!(lay_out(&mut d, &abi, &Cycle, None).is_err());
    }

    #[test]
    fn layout_errors() {
        let abi = Abi::SYSV_X86_64;
        let err = |t: &str| {
            parse(t, &abi, &NoTypes, ParseOptions::default()).unwrap_err()[0]
                .message
                .clone()
        };
        let m = err("struct s { struct conn c; };");
        assert!(m.contains("struct conn"), "{m}");
        assert!(err("struct s { int a[]; int b; };").contains("flexible array"));
        assert!(err("struct s { int a : 33; };").contains("33 bits"));
        assert!(err("struct s { double d : 3; };").contains("integer"));
        assert!(err("struct s { int x : 0; };").contains("zero width"));
        assert!(
            err("struct s { char a[0x80000000]; char b[0x80000000]; char c; };").contains("4 GiB")
        );
        assert!(err("struct s { struct s inner; };").contains("struct s"));
    }

    const NESTED: &str = r#"
struct pt { int x; int y; };
struct inner { short s; long long q; struct pt pts[3]; };
union u { int i; float f; char bytes[4]; };
struct outer {
    char tag;
    struct inner in;
    union u un;
    struct { int lo; int hi; };
    unsigned flags : 3;
    char name[16];
    struct inner *next;
};
"#;

    #[test]
    fn member_at_finds_exact_members() {
        let abi = Abi::SYSV_X86_64;
        let defs = lay(NESTED, abi);
        let r = Defs(&defs);
        let outer = defs_named(&defs, "outer");
        let path = |off: u64, size: u64| -> Option<String> {
            member_at(&outer, off, size, &abi, &r).map(|(p, _)| {
                p.iter()
                    .map(|s| match s {
                        PathStep::Field(n) => format!(".{n}"),
                        PathStep::Index(i) => format!("[{i}]"),
                    })
                    .collect::<String>()
            })
        };
        // in at 8 (s 8, q 16, pts 24..48); un at 48; the anonymous struct at
        // 52 (lo 52, hi 56); flags in the unit at 60 (bits 0..2); name at 61
        // (the byte after the bitfield); next at 80.
        assert_eq!(path(0, 1).as_deref(), Some(".tag"));
        assert_eq!(path(8, 2).as_deref(), Some(".in.s"));
        assert_eq!(path(16, 8).as_deref(), Some(".in.q"));
        assert_eq!(path(24, 4).as_deref(), Some(".in.pts[0].x"));
        assert_eq!(path(44, 4).as_deref(), Some(".in.pts[2].y"));
        assert_eq!(path(40, 8).as_deref(), Some(".in.pts[2]"));
        assert_eq!(path(48, 4).as_deref(), Some(".un.i"));
        assert_eq!(path(49, 1).as_deref(), Some(".un.bytes[1]"));
        assert_eq!(path(52, 4).as_deref(), Some(".lo"));
        assert_eq!(path(56, 4).as_deref(), Some(".hi"));
        assert_eq!(path(61, 1).as_deref(), Some(".name[0]"));
        assert_eq!(path(67, 1).as_deref(), Some(".name[6]"));
        assert_eq!(path(61, 16).as_deref(), Some(".name"));
        assert_eq!(path(80, 8).as_deref(), Some(".next"));
        // Not exact: inside q, a size that differs, the bitfield, past the end.
        assert_eq!(path(18, 4), None);
        assert_eq!(path(0, 4), None);
        assert_eq!(path(60, 4), None);
        assert_eq!(path(88, 8), None);
        let (_, ty) = member_at(&outer, 80, 8, &abi, &r).unwrap();
        assert!(matches!(ty, Ty::Pointer { .. }));
        // A union prefers its first member that matches.
        let u = defs_named(&defs, "u");
        let (p, ty) = member_at(&u, 0, 4, &abi, &r).unwrap();
        assert_eq!(p, vec![PathStep::Field("i".into())]);
        assert!(matches!(ty, Ty::Base { ref name, .. } if name == "int"));
    }

    // ---- security review 2026-12-02 ----

    /// [`Defs`] counting the definitions it hands out.
    struct Counting<'a>(Defs<'a>, std::cell::Cell<usize>);
    impl Resolver for Counting<'_> {
        fn lookup(&self, kind: DefKind, name: &str) -> Option<TypeDef> {
            self.1.set(self.1.get() + 1);
            self.0.lookup(kind, name)
        }
    }

    /// `levels` unions, each with `width` members of the union below; the
    /// bottom one has `width` ints.
    fn union_bomb(levels: usize, width: usize) -> String {
        let members = |ty: &str| {
            (0..width)
                .map(|i| format!("{ty} m{i};"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut source = format!("union n0 {{ {} }};\n", members("int"));
        for level in 1..levels {
            let inner = format!("union n{}", level - 1);
            source.push_str(&format!("union n{level} {{ {} }};\n", members(&inner)));
        }
        source
    }

    /// Remaining-surface review H1 (first review M6): `member_at` tried
    /// every member that covers the offset at every level, so unions of
    /// unions were k^levels paths when nothing matched (8 x 8 here: 16.7
    /// million leaves, each resolving its union again). A (union, offset)
    /// whose search found nothing is now remembered for the lookup, and
    /// each union is resolved once: the same lookup resolves a few dozen
    /// definitions.
    #[test]
    fn member_at_is_linear_in_nested_identical_unions() {
        let abi = Abi::SYSV_X86_64;
        let defs = lay(&union_bomb(8, 8), abi);
        let r = Counting(Defs(&defs), std::cell::Cell::new(0));
        let top = defs_named(&defs, "n7");
        // No member is 2 bytes: every path is tried.
        assert_eq!(member_at_checked(&top, 0, 2, &abi, &r), Ok(None));
        let lookups = r.1.get();
        assert!(lookups < 2_000, "{lookups} definitions resolved");
        // A match on the first path is still found, at any depth.
        let (path, _) = member_at(&top, 0, 4, &abi, &r).unwrap();
        assert_eq!(path.len(), 8);
        assert!(
            path.iter()
                .all(|step| *step == PathStep::Field("m0".into()))
        );
    }

    /// Where the memo cannot answer (the depth limit cut the search below,
    /// so a failure is not proof), the step budget ends the lookup, and the
    /// result says it was given up, not that there is no member. Twenty
    /// levels of two-member unions pass the depth limit: 2^16 paths before.
    #[test]
    fn bitfield_at_resolves_big_endian_and_little_endian_and_nested() {
        // Big-endian struct with 31-bit + 1-bit packed fields at offset 8 (size 12).
        let mut inner = TypeDef::new(DefKind::Struct, "PackedBe");
        inner.size = Some(12);
        inner.align = Some(4);
        inner.fields = vec![
            Field {
                name: "level".into(),
                ty: Ty::Base {
                    name: "uint8_t".into(),
                    size: 1,
                    encoding: Encoding::Unsigned,
                },
                offset: 0,
                bits: None,
            },
            Field {
                name: "delay".into(),
                ty: Ty::Base {
                    name: "uint32_t".into(),
                    size: 4,
                    encoding: Encoding::Unsigned,
                },
                offset: 8,
                bits: Some((1, 31)),
            },
            Field {
                name: "clamp".into(),
                ty: Ty::Base {
                    name: "bool".into(),
                    size: 1,
                    encoding: Encoding::Unsigned,
                },
                offset: 11,
                bits: Some((0, 1)),
            },
        ];
        let mut outer = TypeDef::new(DefKind::Struct, "OuterBe");
        outer.size = Some(0x80);
        outer.align = Some(4);
        outer.fields = vec![Field {
            name: "lod".into(),
            ty: Ty::Named {
                kind: DefKind::Struct,
                name: "PackedBe".into(),
            },
            offset: 0x68,
            bits: None,
        }];

        // Little-endian struct: 3-bit low field + 5-bit next field at offset 0.
        let mut le = TypeDef::new(DefKind::Struct, "PackedLe");
        le.size = Some(4);
        le.align = Some(4);
        le.fields = vec![
            Field {
                name: "kind".into(),
                ty: Ty::Base {
                    name: "uint32_t".into(),
                    size: 4,
                    encoding: Encoding::Unsigned,
                },
                offset: 0,
                bits: Some((0, 3)),
            },
            Field {
                name: "flags".into(),
                ty: Ty::Base {
                    name: "uint32_t".into(),
                    size: 4,
                    encoding: Encoding::Unsigned,
                },
                offset: 0,
                bits: Some((3, 5)),
            },
        ];

        let all = vec![inner.clone(), outer.clone(), le.clone()];
        let r = Defs(&all);

        // 4-byte access at +8, mask 0xffff_fffe -> delay
        let (path, _) =
            bitfield_for_mask(&inner, 8, 4, 0xffff_fffe, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("delay".into())]);
        // 1-byte access at +11, mask 0x01 -> clamp
        let (path, _) = bitfield_for_mask(&inner, 11, 1, 0x01, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("clamp".into())]);
        // Enclosing 4-byte access at +8, mask 0x01 -> clamp
        let (path, _) = bitfield_for_mask(&inner, 8, 4, 0x01, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("clamp".into())]);
        // Nested struct access at +0x70 (0x68 + 8), mask 0xffff_fffe -> lod.delay
        let (path, _) =
            bitfield_for_mask(&outer, 0x70, 4, 0xffff_fffe, &Abi::CELL_PPU_ILP32, &r).unwrap();
        assert_eq!(
            path,
            vec![
                PathStep::Field("lod".into()),
                PathStep::Field("delay".into())
            ]
        );
        // Non-matching mask returns None.
        assert!(bitfield_for_mask(&inner, 8, 4, 0x0f, &Abi::CELL_PPU_ILP32, &r).is_none());

        let (path, _) = bitfield_for_mask(&le, 0, 4, 0x07, &Abi::SYSV_X86_64, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("kind".into())]);
        let (path, _) = bitfield_for_mask(&le, 0, 4, 0xf8, &Abi::SYSV_X86_64, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("flags".into())]);
        // Narrower 1-byte LE access at offset 0 also resolves `flags` at shift 3, width 5.
        let (path, _) = bitfield_at(&le, 0, 1, 3, 5, &Abi::SYSV_X86_64, &r).unwrap();
        assert_eq!(path, vec![PathStep::Field("flags".into())]);
    }

    #[test]
    fn member_at_gives_up_past_the_step_budget() {
        let abi = Abi::SYSV_X86_64;
        let defs = lay(&union_bomb(20, 2), abi);
        let r = Counting(Defs(&defs), std::cell::Cell::new(0));
        let top = defs_named(&defs, "n19");
        let started = std::time::Instant::now();
        assert_eq!(
            member_at_checked(&top, 0, 2, &abi, &r),
            Err(MemberLookupCut)
        );
        assert_eq!(member_at(&top, 0, 2, &abi, &r), None);
        let lookups = r.1.get();
        assert!(
            lookups < 20 * MAX_MEMBER_STEPS as usize,
            "{lookups} definitions resolved"
        );
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "{:?}",
            started.elapsed()
        );
        // A shallow union of the same shape is searched to the end.
        let small = defs_named(&defs, "n3");
        assert_eq!(member_at_checked(&small, 0, 2, &abi, &r), Ok(None));
    }
}
