//! DWARF debug-info reader: functions (with parameters, locals and their
//! simple locations), struct, union, class, enum and typedef definitions and
//! globals, from units of DWARF versions 2 to 5.
//!
//! Every byte is untrusted. All reads are checked, every count and every
//! recursion is bounded, and a malformed unit is skipped with a problem while
//! the reader goes on with the next one. The caller hands in the sections
//! already decompressed and reads build IDs itself.
//!
//! The reader is two-phase per unit: one pass over the unit's DIEs collects
//! raw functions, definitions and globals with type references as DIE
//! offsets; then the references are resolved lazily (random access to the
//! referenced DIE, memoised by offset) into [`Ty`] values, anonymous
//! definitions are merged by content and named definitions deduplicated
//! across units.

use crate::types::model::{
    CompileUnit, DebugInfo, DebugLimits, DefKind, Encoding, Field, Function, Global, Location,
    MAX_MEMBERS, MAX_NAME_BYTES, MAX_TYPE_DEPTH, Signature, Ty, TypeDef, Variable,
};
use std::collections::HashMap;

/// DWARF sections of one ELF (or separate debug file), already decompressed
/// by the caller. Absent = None.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sections<'a> {
    pub info: Option<&'a [u8]>,
    pub abbrev: Option<&'a [u8]>,
    pub str: Option<&'a [u8]>,
    pub line_str: Option<&'a [u8]>,
    pub str_offsets: Option<&'a [u8]>,
    pub addr: Option<&'a [u8]>,
    pub ranges: Option<&'a [u8]>,
    pub rnglists: Option<&'a [u8]>,
    /// DWARF 4 `.debug_types`.
    pub types: Option<&'a [u8]>,
    /// `.debug_line` (for CU source-file tables and `DW_AT_decl_file`).
    pub line: Option<&'a [u8]>,
    /// DWARF 2–4 `.debug_loc` location lists.
    pub loc: Option<&'a [u8]>,
}

/// The target architecture, for register names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X86_64,
    X86,
    Aarch64,
    Arm,
    PowerPc64,
    PowerPc32,
    Other,
}

const PPC_R: [&str; 32] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15", "r16", "r17", "r18", "r19", "r20", "r21", "r22", "r23", "r24", "r25", "r26", "r27",
    "r28", "r29", "r30", "r31",
];
const PPC_F: [&str; 32] = [
    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12", "f13", "f14",
    "f15", "f16", "f17", "f18", "f19", "f20", "f21", "f22", "f23", "f24", "f25", "f26", "f27",
    "f28", "f29", "f30", "f31",
];
const PPC_V: [&str; 32] = [
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];
const PPC_CR: [&str; 8] = ["cr0", "cr1", "cr2", "cr3", "cr4", "cr5", "cr6", "cr7"];

const X86_64_REGS: [&str; 33] = [
    "rax", "rdx", "rcx", "rbx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15", "rip", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8",
    "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
];
const X86_REGS: [&str; 9] = [
    "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "eip",
];
const X86_XMM: [&str; 8] = [
    "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7",
];
const AARCH64_X: [&str; 32] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14",
    "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27",
    "x28", "x29", "x30", "sp",
];
const AARCH64_V: [&str; 32] = [
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];
const ARM_R: [&str; 16] = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11", "r12", "r13", "r14",
    "r15",
];
const ARM_D: [&str; 32] = [
    "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12", "d13", "d14",
    "d15", "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23", "d24", "d25", "d26", "d27",
    "d28", "d29", "d30", "d31",
];

/// Register name for a DWARF register number.
pub fn register_name(arch: Arch, number: u16) -> Option<&'static str> {
    let n = number as usize;
    match arch {
        Arch::X86_64 => X86_64_REGS.get(n).copied(),
        Arch::X86 => match n {
            0..=8 => X86_REGS.get(n).copied(),
            21..=28 => X86_XMM.get(n - 21).copied(),
            _ => None,
        },
        Arch::Aarch64 => match n {
            0..=31 => AARCH64_X.get(n).copied(),
            64..=95 => AARCH64_V.get(n - 64).copied(),
            _ => None,
        },
        Arch::Arm => match n {
            0..=15 => ARM_R.get(n).copied(),
            256..=287 => ARM_D.get(n - 256).copied(),
            _ => None,
        },
        Arch::PowerPc64 | Arch::PowerPc32 => match n {
            0..=31 => PPC_R.get(n).copied(),
            32..=63 => PPC_F.get(n - 32).copied(),
            64 => Some("cr"),
            65 => Some("lr"),
            66 => Some("ctr"),
            68..=75 => PPC_CR.get(n - 68).copied(),
            76 => Some("xer"),
            77..=108 => PPC_V.get(n - 77).copied(),
            109 => Some("vrsave"),
            1124..=1155 => PPC_V.get(n - 1124).copied(),
            _ => None,
        },
        Arch::Other => None,
    }
}

// ---------------------------------------------------------------------------
// Constants

const MAX_NESTING: usize = 256;
const MAX_ABBREV_ATTRS: usize = 256;
const MAX_ABBREVS_PER_TABLE: usize = 1 << 20;
const MAX_RANGES: usize = 4096;
const MAX_CHAIN: usize = 8;
const MAX_DUPLICATE_DEFS: usize = 64;
const MAX_SIGNATURES: usize = 1 << 22;
const MAX_CHILDREN: usize = MAX_MEMBERS;
/// Nodes of one type expression.
const MAX_TY_NODES: usize = 1024;
/// Raw definitions, functions and globals collected from one unit before
/// they are resolved and merged: the caller's item limit, and at least
/// 65,536 so that a small limit keeps choosing among a whole unit as
/// before. The DIE limit (50 million by default) was the only bound, and a
/// compressed `.debug_info` of one-byte structure DIEs reached it at about
/// 136 bytes of vector a DIE. A unit over this is cut there, counted as
/// truncated, and the next unit is read.
fn max_unit_items(limits: &DebugLimits) -> usize {
    limits.max_items.max(1 << 16)
}

/// Nodes of a type expression.
fn ty_nodes(t: &Ty) -> usize {
    1 + match t {
        Ty::Pointer { to, .. } => ty_nodes(to),
        Ty::Array { of, .. } => ty_nodes(of),
        Ty::Qualified { ty, .. } => ty_nodes(ty),
        Ty::Function(sig) => {
            sig.ret.as_ref().map_or(0, ty_nodes)
                + sig.params.iter().map(|p| ty_nodes(&p.1)).sum::<usize>()
        }
        Ty::Void | Ty::Base { .. } | Ty::Named { .. } | Ty::Unknown { .. } => 0,
    }
}

mod tag {
    pub const ARRAY_TYPE: u16 = 0x01;
    pub const CLASS_TYPE: u16 = 0x02;
    pub const ENUMERATION_TYPE: u16 = 0x04;
    pub const FORMAL_PARAMETER: u16 = 0x05;
    pub const LEXICAL_BLOCK: u16 = 0x0b;
    pub const MEMBER: u16 = 0x0d;
    pub const POINTER_TYPE: u16 = 0x0f;
    pub const REFERENCE_TYPE: u16 = 0x10;
    pub const COMPILE_UNIT: u16 = 0x11;
    pub const STRUCTURE_TYPE: u16 = 0x13;
    pub const SUBROUTINE_TYPE: u16 = 0x15;
    pub const TYPEDEF: u16 = 0x16;
    pub const UNION_TYPE: u16 = 0x17;
    pub const UNSPECIFIED_PARAMETERS: u16 = 0x18;
    pub const INHERITANCE: u16 = 0x1c;
    #[allow(dead_code)]
    pub const INLINED_SUBROUTINE: u16 = 0x1d;
    pub const PTR_TO_MEMBER_TYPE: u16 = 0x1f;
    pub const SUBRANGE_TYPE: u16 = 0x21;
    pub const BASE_TYPE: u16 = 0x24;
    pub const CONST_TYPE: u16 = 0x26;
    pub const ENUMERATOR: u16 = 0x28;
    pub const SUBPROGRAM: u16 = 0x2e;
    pub const TEMPLATE_TYPE_PARAMETER: u16 = 0x2f;
    pub const VARIABLE: u16 = 0x34;
    pub const VOLATILE_TYPE: u16 = 0x35;
    pub const RESTRICT_TYPE: u16 = 0x37;
    pub const NAMESPACE: u16 = 0x39;
    pub const UNSPECIFIED_TYPE: u16 = 0x3b;
    pub const PARTIAL_UNIT: u16 = 0x3c;
    pub const TYPE_UNIT: u16 = 0x41;
    pub const RVALUE_REFERENCE_TYPE: u16 = 0x42;
    pub const ATOMIC_TYPE: u16 = 0x47;
    pub const IMMUTABLE_TYPE: u16 = 0x4b;
}

mod at {
    pub const LOCATION: u16 = 0x02;
    pub const NAME: u16 = 0x03;
    pub const BYTE_SIZE: u16 = 0x0b;
    pub const BIT_OFFSET: u16 = 0x0c;
    pub const BIT_SIZE: u16 = 0x0d;
    pub const STMT_LIST: u16 = 0x10;
    pub const LOW_PC: u16 = 0x11;
    pub const HIGH_PC: u16 = 0x12;
    pub const COMP_DIR: u16 = 0x1b;
    pub const CONST_VALUE: u16 = 0x1c;
    pub const CONTAINING_TYPE: u16 = 0x1d;
    pub const LOWER_BOUND: u16 = 0x22;
    pub const PRODUCER: u16 = 0x25;
    pub const UPPER_BOUND: u16 = 0x2f;
    pub const ABSTRACT_ORIGIN: u16 = 0x31;
    pub const CALLING_CONVENTION: u16 = 0x36;
    pub const COUNT: u16 = 0x37;
    pub const DATA_MEMBER_LOCATION: u16 = 0x38;
    pub const DECL_FILE: u16 = 0x3a;
    pub const DECL_LINE: u16 = 0x3b;
    pub const DECLARATION: u16 = 0x3c;
    pub const ENCODING: u16 = 0x3e;
    pub const EXTERNAL: u16 = 0x3f;
    pub const FRAME_BASE: u16 = 0x40;
    pub const SPECIFICATION: u16 = 0x47;
    pub const TYPE: u16 = 0x49;
    pub const VIRTUALITY: u16 = 0x4c;
    pub const VTABLE_ELEM_LOCATION: u16 = 0x4d;
    pub const ENTRY_PC: u16 = 0x52;
    pub const RANGES: u16 = 0x55;
    pub const DATA_BIT_OFFSET: u16 = 0x6b;
    pub const LINKAGE_NAME: u16 = 0x6e;
    pub const SIGNATURE: u16 = 0x69;
    pub const STR_OFFSETS_BASE: u16 = 0x72;
    pub const ADDR_BASE: u16 = 0x73;
    pub const RNGLISTS_BASE: u16 = 0x74;
    pub const DWO_NAME: u16 = 0x76;
    pub const ALIGNMENT: u16 = 0x88;
    pub const MIPS_LINKAGE_NAME: u16 = 0x2007;
    pub const GNU_VECTOR: u16 = 0x2107;
    pub const GNU_DWO_NAME: u16 = 0x2130;
    pub const GNU_RANGES_BASE: u16 = 0x2132;
    pub const GNU_ADDR_BASE: u16 = 0x2133;
}

mod form {
    pub const ADDR: u16 = 0x01;
    pub const BLOCK2: u16 = 0x03;
    pub const BLOCK4: u16 = 0x04;
    pub const DATA2: u16 = 0x05;
    pub const DATA4: u16 = 0x06;
    pub const DATA8: u16 = 0x07;
    pub const STRING: u16 = 0x08;
    pub const BLOCK: u16 = 0x09;
    pub const BLOCK1: u16 = 0x0a;
    pub const DATA1: u16 = 0x0b;
    pub const FLAG: u16 = 0x0c;
    pub const SDATA: u16 = 0x0d;
    pub const STRP: u16 = 0x0e;
    pub const UDATA: u16 = 0x0f;
    pub const REF_ADDR: u16 = 0x10;
    pub const REF1: u16 = 0x11;
    pub const REF2: u16 = 0x12;
    pub const REF4: u16 = 0x13;
    pub const REF8: u16 = 0x14;
    pub const REF_UDATA: u16 = 0x15;
    pub const INDIRECT: u16 = 0x16;
    pub const SEC_OFFSET: u16 = 0x17;
    pub const EXPRLOC: u16 = 0x18;
    pub const FLAG_PRESENT: u16 = 0x19;
    pub const STRX: u16 = 0x1a;
    pub const ADDRX: u16 = 0x1b;
    pub const REF_SUP4: u16 = 0x1c;
    pub const STRP_SUP: u16 = 0x1d;
    pub const DATA16: u16 = 0x1e;
    pub const LINE_STRP: u16 = 0x1f;
    pub const REF_SIG8: u16 = 0x20;
    pub const IMPLICIT_CONST: u16 = 0x21;
    pub const LOCLISTX: u16 = 0x22;
    pub const RNGLISTX: u16 = 0x23;
    pub const REF_SUP8: u16 = 0x24;
    pub const STRX1: u16 = 0x25;
    pub const STRX2: u16 = 0x26;
    pub const STRX3: u16 = 0x27;
    pub const STRX4: u16 = 0x28;
    pub const ADDRX1: u16 = 0x29;
    pub const ADDRX2: u16 = 0x2a;
    pub const ADDRX3: u16 = 0x2b;
    pub const ADDRX4: u16 = 0x2c;
    pub const GNU_ADDR_INDEX: u16 = 0x1f01;
    pub const GNU_STR_INDEX: u16 = 0x1f02;
    pub const GNU_REF_ALT: u16 = 0x1f20;
    pub const GNU_STRP_ALT: u16 = 0x1f21;
}

mod op {
    pub const ADDR: u8 = 0x03;
    pub const PLUS_UCONST: u8 = 0x23;
    pub const REG0: u8 = 0x50;
    pub const REG31: u8 = 0x6f;
    pub const BREG0: u8 = 0x70;
    pub const BREG31: u8 = 0x8f;
    pub const REGX: u8 = 0x90;
    pub const FBREG: u8 = 0x91;
    pub const BREGX: u8 = 0x92;
    pub const CALL_FRAME_CFA: u8 = 0x9c;
    pub const ADDRX: u8 = 0xa1;
    pub const GNU_ADDR_INDEX: u8 = 0xfb;
}

// ---------------------------------------------------------------------------
// Byte reader

type R<T> = Result<T, &'static str>;

#[derive(Clone, Copy)]
struct Rd<'a> {
    buf: &'a [u8],
    pos: usize,
    le: bool,
}

impl<'a> Rd<'a> {
    fn new(buf: &'a [u8], pos: usize, le: bool) -> Self {
        Rd { buf, pos, le }
    }
    fn take(&mut self, n: usize) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or("length overflow")?;
        let s = self.buf.get(self.pos..end).ok_or("read past the end")?;
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }
    fn un(&mut self, n: usize) -> R<u64> {
        let s = self.take(n)?;
        let mut v: u64 = 0;
        if self.le {
            for (i, b) in s.iter().enumerate() {
                v |= (*b as u64) << (8 * i);
            }
        } else {
            for b in s {
                v = (v << 8) | *b as u64;
            }
        }
        Ok(v)
    }
    fn u16(&mut self) -> R<u16> {
        Ok(self.un(2)? as u16)
    }
    fn u32(&mut self) -> R<u32> {
        Ok(self.un(4)? as u32)
    }
    fn u64(&mut self) -> R<u64> {
        self.un(8)
    }
    fn uleb(&mut self) -> R<u64> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.u8()?;
            let low = (b & 0x7f) as u64;
            if i == 9 && low > 1 {
                return Err("LEB128 overflow");
            }
            v |= low << (7 * i);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("LEB128 too long")
    }
    fn sleb(&mut self) -> R<i64> {
        let mut v: i64 = 0;
        let mut shift = 0u32;
        for i in 0..10 {
            let b = self.u8()?;
            let low = (b & 0x7f) as i64;
            if i == 9 && !(low == 0 || low == 0x7f) {
                return Err("LEB128 overflow");
            }
            v |= low.wrapping_shl(shift);
            shift += 7;
            if b & 0x80 == 0 {
                if shift < 64 && b & 0x40 != 0 {
                    v |= (-1i64).wrapping_shl(shift);
                }
                return Ok(v);
            }
        }
        Err("LEB128 too long")
    }
    fn offset(&mut self, dwarf64: bool) -> R<u64> {
        if dwarf64 {
            self.u64()
        } else {
            Ok(self.u32()? as u64)
        }
    }
    fn cstr(&mut self) -> R<&'a [u8]> {
        let rest = self.buf.get(self.pos..).ok_or("read past the end")?;
        let n = rest
            .iter()
            .position(|b| *b == 0)
            .ok_or("unterminated string")?;
        let s = &rest[..n];
        self.pos += n + 1;
        Ok(s)
    }
    fn at_end(&self) -> bool {
        self.pos >= self.buf.len()
    }
}

fn cstr_at(sec: Option<&[u8]>, off: u64) -> Option<&[u8]> {
    let sec = sec?;
    let off = usize::try_from(off).ok()?;
    let rest = sec.get(off..)?;
    let n = rest.iter().position(|b| *b == 0)?;
    rest.get(..n)
}

/// Lossy UTF-8, cut at [`MAX_NAME_BYTES`] on a character boundary.
fn name_string(bytes: &[u8]) -> String {
    let b = if bytes.len() > MAX_NAME_BYTES * 4 {
        &bytes[..MAX_NAME_BYTES * 4]
    } else {
        bytes
    };
    let mut s = String::from_utf8_lossy(b).into_owned();
    cut_name(&mut s);
    s
}

fn cut_name(s: &mut String) {
    if s.len() > MAX_NAME_BYTES {
        let mut n = MAX_NAME_BYTES;
        while n > 0 && !s.is_char_boundary(n) {
            n -= 1;
        }
        s.truncate(n);
    }
}

// ---------------------------------------------------------------------------
// Units and abbreviations

const SECT_INFO: u8 = 0;
const SECT_TYPES: u8 = 1;

/// A DIE by section and absolute offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct DieRef {
    sect: u8,
    off: u64,
}

#[derive(Debug, Clone, Copy)]
struct Unit {
    sect: u8,
    off: u64,
    end: usize,
    die_start: usize,
    version: u16,
    unit_type: u8,
    addr_size: u8,
    dwarf64: bool,
    abbrev: usize,
    str_offsets_base: Option<u64>,
    addr_base: Option<u64>,
    rnglists_base: Option<u64>,
    base_addr: Option<u64>,
    type_die: Option<u64>,
    signature: Option<u64>,
    /// The header and root were read; DIEs can be parsed.
    ok: bool,
}

impl Unit {
    /// A type or partial unit: other units refer into it, so its qualified
    /// names are kept for the whole read.
    fn shared(&self) -> bool {
        self.type_die.is_some() || self.unit_type == UT_PARTIAL
    }
}

const UT_COMPILE: u8 = 1;
const UT_TYPE: u8 = 2;
const UT_PARTIAL: u8 = 3;
const UT_SKELETON: u8 = 4;
const UT_SPLIT_COMPILE: u8 = 5;
const UT_SPLIT_TYPE: u8 = 6;

#[derive(Debug, Clone, Copy)]
struct AttrSpec {
    name: u16,
    form: u16,
    implicit: i64,
}

#[derive(Debug, Clone, Copy)]
struct Abbrev {
    tag: u16,
    children: bool,
    start: u32,
    len: u32,
}

#[derive(Debug, Default)]
struct AbbrevTable {
    list: Vec<Abbrev>,
    specs: Vec<AttrSpec>,
    /// code -> index + 1 (0: none), when the codes are dense.
    dense: Vec<u32>,
    sparse: HashMap<u64, u32>,
}

impl AbbrevTable {
    fn get(&self, code: u64) -> Option<&Abbrev> {
        let dense = usize::try_from(code).ok().and_then(|c| self.dense.get(c));
        let i = match dense {
            Some(i) => *i,
            None => *self.sparse.get(&code)?,
        };
        if i == 0 {
            None
        } else {
            self.list.get(i as usize - 1)
        }
    }

    fn parse(sec: &[u8], off: u64, le: bool) -> R<AbbrevTable> {
        let off = usize::try_from(off).map_err(|_| "abbreviation offset out of range")?;
        if off >= sec.len() {
            return Err("abbreviation offset past the end");
        }
        let mut r = Rd::new(sec, off, le);
        let mut t = AbbrevTable::default();
        let mut codes: Vec<u64> = Vec::new();
        loop {
            let code = r.uleb()?;
            if code == 0 {
                break;
            }
            if t.list.len() >= MAX_ABBREVS_PER_TABLE {
                return Err("too many abbreviations");
            }
            let tg = r.uleb()?;
            let children = r.u8()? != 0;
            let start = t.specs.len();
            let mut n = 0usize;
            loop {
                let name = r.uleb()?;
                let fm = r.uleb()?;
                if name == 0 && fm == 0 {
                    break;
                }
                n += 1;
                if n > MAX_ABBREV_ATTRS {
                    return Err("too many attributes in an abbreviation");
                }
                let implicit = if fm == form::IMPLICIT_CONST as u64 {
                    r.sleb()?
                } else {
                    0
                };
                t.specs.push(AttrSpec {
                    name: u16::try_from(name).unwrap_or(0xffff),
                    form: u16::try_from(fm).map_err(|_| "unknown attribute form")?,
                    implicit,
                });
            }
            t.list.push(Abbrev {
                tag: u16::try_from(tg).unwrap_or(0xffff),
                children,
                start: start as u32,
                len: n as u32,
            });
            codes.push(code);
        }
        let max = codes.iter().copied().max().unwrap_or(0);
        if max <= (4 * codes.len() as u64 + 64) && max < (1 << 22) {
            t.dense = vec![0u32; max as usize + 1];
            for (i, c) in codes.iter().enumerate() {
                if t.dense[*c as usize] == 0 {
                    t.dense[*c as usize] = i as u32 + 1;
                }
            }
        } else {
            for (i, c) in codes.iter().enumerate() {
                t.sparse.entry(*c).or_insert(i as u32 + 1);
            }
        }
        Ok(t)
    }
}

#[derive(Debug, Clone, Copy)]
enum Val<'a> {
    U(u64),
    S(i64),
    Addr(u64),
    AddrX(u64),
    Str(&'a [u8]),
    StrX(u64),
    Ref(DieRef),
    Sig(u64),
    Block(&'a [u8]),
    Flag(bool),
    SecOff(u64),
    LocX(#[allow(dead_code)] u64),
    RngX(u64),
    /// A form whose value lives elsewhere (supplementary file) or is not
    /// used (data16).
    Unavailable,
}

#[derive(Debug, Clone, Copy)]
struct Attr<'a> {
    name: u16,
    form: u16,
    val: Val<'a>,
}

struct Die<'a> {
    tag: u16,
    children: bool,
    next: usize,
    attrs: Vec<Attr<'a>>,
}

/// Parse a DWARF `DW_AT_vtable_elem_location` attribute into its zero-based
/// vtable slot index.
fn vtable_slot_of(attrs: &[Attr<'_>], le: bool) -> Option<u64> {
    match &find(attrs, at::VTABLE_ELEM_LOCATION)?.val {
        Val::U(v) => Some(*v),
        Val::S(v) => u64::try_from(*v).ok(),
        Val::Block(b) => {
            let mut r = Rd::new(b, 0, le);
            match r.u8().ok()? {
                0x10 => r.uleb().ok(),                                     // DW_OP_constu
                0x11 => r.sleb().ok().and_then(|v| u64::try_from(v).ok()), // DW_OP_consts
                0x08 => r.u8().ok().map(u64::from),                        // DW_OP_const1u
                0x0a => r.u16().ok().map(u64::from),                       // DW_OP_const2u
                0x0c => r.u32().ok().map(u64::from),                       // DW_OP_const4u
                0x0e => r.u64().ok(),                                      // DW_OP_const8u
                op @ 0x30..=0x4f => Some(u64::from(op - 0x30)),            // DW_OP_lit0..31
                _ => None,
            }
        }
        _ => None,
    }
}

fn find<'b, 'a>(attrs: &'b [Attr<'a>], name: u16) -> Option<&'b Attr<'a>> {
    attrs.iter().find(|a| a.name == name)
}

fn has_flag(attrs: &[Attr], name: u16) -> bool {
    match find(attrs, name).map(|a| a.val) {
        Some(Val::Flag(b)) => b,
        Some(Val::U(v)) => v != 0,
        _ => false,
    }
}

fn ref_of(attrs: &[Attr], name: u16) -> Option<RefOrSig> {
    match find(attrs, name)?.val {
        Val::Ref(r) => Some(RefOrSig::Ref(r)),
        Val::Sig(s) => Some(RefOrSig::Sig(s)),
        // A reference into a supplementary file (DW_FORM_ref_sup*,
        // DW_FORM_GNU_ref_alt) or of a class this reader does not follow.
        _ => Some(RefOrSig::Missing),
    }
}

#[derive(Debug, Clone, Copy)]
enum RefOrSig {
    Ref(DieRef),
    Sig(u64),
    Missing,
}

/// A constant attribute as unsigned.
fn const_u(a: &Attr) -> Option<u64> {
    match a.val {
        Val::U(v) => Some(v),
        Val::S(v) => u64::try_from(v).ok(),
        _ => None,
    }
}

/// A constant attribute as signed: dataN is sign-extended from its size.
fn const_s_ext(a: &Attr) -> Option<i64> {
    match a.val {
        Val::S(v) => Some(v),
        Val::U(v) => Some(match a.form {
            form::DATA1 => v as u8 as i8 as i64,
            form::DATA2 => v as u16 as i16 as i64,
            form::DATA4 => v as u32 as i32 as i64,
            _ => v as i64,
        }),
        _ => None,
    }
}

/// Immutable view of the input: sections, units, abbreviation tables and
/// the type signature map.
struct Reader<'a> {
    s: Sections<'a>,
    le: bool,
    arch: Arch,
    units: Vec<Unit>,
    /// Indices into `units` per section, ordered by offset.
    by_sect: [Vec<usize>; 2],
    tables: Vec<AbbrevTable>,
    sigs: HashMap<u64, DieRef>,
}

impl<'a> Reader<'a> {
    fn sect(&self, s: u8) -> &'a [u8] {
        let v = if s == SECT_INFO {
            self.s.info
        } else {
            self.s.types
        };
        v.unwrap_or(&[])
    }

    fn unit_of(&self, r: DieRef) -> Option<&Unit> {
        let list = self.by_sect.get(r.sect as usize)?;
        let i = list.partition_point(|&ui| self.units[ui].off <= r.off);
        if i == 0 {
            return None;
        }
        let u = self.units.get(*list.get(i - 1)?)?;
        if u.ok && (r.off as usize) >= u.die_start && (r.off as usize) < u.end {
            Some(u)
        } else {
            None
        }
    }

    fn read_form(
        &self,
        u: &Unit,
        r: &mut Rd<'a>,
        fm: u16,
        implicit: i64,
        indirect: bool,
    ) -> R<Val<'a>> {
        let os = u.dwarf64;
        Ok(match fm {
            form::ADDR => Val::Addr(r.un(u.addr_size as usize)?),
            form::BLOCK1 => {
                let n = r.u8()? as usize;
                Val::Block(r.take(n)?)
            }
            form::BLOCK2 => {
                let n = r.u16()? as usize;
                Val::Block(r.take(n)?)
            }
            form::BLOCK4 => {
                let n = r.u32()? as usize;
                Val::Block(r.take(n)?)
            }
            form::BLOCK | form::EXPRLOC => {
                let n = usize::try_from(r.uleb()?).map_err(|_| "block too long")?;
                Val::Block(r.take(n)?)
            }
            form::DATA1 => Val::U(r.u8()? as u64),
            form::DATA2 => Val::U(r.u16()? as u64),
            form::DATA4 => Val::U(r.u32()? as u64),
            form::DATA8 => Val::U(r.u64()?),
            form::DATA16 => {
                r.take(16)?;
                Val::Unavailable
            }
            form::SDATA => Val::S(r.sleb()?),
            form::UDATA => Val::U(r.uleb()?),
            form::IMPLICIT_CONST => Val::S(implicit),
            form::STRING => Val::Str(r.cstr()?),
            form::STRP => match cstr_at(self.s.str, r.offset(os)?) {
                Some(s) => Val::Str(s),
                None => Val::Unavailable,
            },
            form::LINE_STRP => match cstr_at(self.s.line_str, r.offset(os)?) {
                Some(s) => Val::Str(s),
                None => Val::Unavailable,
            },
            form::STRP_SUP | form::GNU_STRP_ALT => {
                r.offset(os)?;
                Val::Unavailable
            }
            form::STRX | form::GNU_STR_INDEX => Val::StrX(r.uleb()?),
            form::STRX1 => Val::StrX(r.u8()? as u64),
            form::STRX2 => Val::StrX(r.u16()? as u64),
            form::STRX3 => Val::StrX(r.un(3)?),
            form::STRX4 => Val::StrX(r.u32()? as u64),
            form::ADDRX | form::GNU_ADDR_INDEX => Val::AddrX(r.uleb()?),
            form::ADDRX1 => Val::AddrX(r.u8()? as u64),
            form::ADDRX2 => Val::AddrX(r.u16()? as u64),
            form::ADDRX3 => Val::AddrX(r.un(3)?),
            form::ADDRX4 => Val::AddrX(r.u32()? as u64),
            form::FLAG => Val::Flag(r.u8()? != 0),
            form::FLAG_PRESENT => Val::Flag(true),
            form::REF1 | form::REF2 | form::REF4 | form::REF8 | form::REF_UDATA => {
                let v = match fm {
                    form::REF1 => r.u8()? as u64,
                    form::REF2 => r.u16()? as u64,
                    form::REF4 => r.u32()? as u64,
                    form::REF8 => r.u64()?,
                    _ => r.uleb()?,
                };
                match u.off.checked_add(v) {
                    Some(off) => Val::Ref(DieRef { sect: u.sect, off }),
                    None => Val::Unavailable,
                }
            }
            form::REF_ADDR => {
                let v = if u.version <= 2 {
                    r.un(u.addr_size as usize)?
                } else {
                    r.offset(os)?
                };
                Val::Ref(DieRef {
                    sect: SECT_INFO,
                    off: v,
                })
            }
            form::REF_SIG8 => Val::Sig(r.u64()?),
            form::REF_SUP4 => {
                r.u32()?;
                Val::Unavailable
            }
            form::REF_SUP8 => {
                r.u64()?;
                Val::Unavailable
            }
            form::GNU_REF_ALT => {
                r.offset(os)?;
                Val::Unavailable
            }
            form::SEC_OFFSET => Val::SecOff(r.offset(os)?),
            form::LOCLISTX => Val::LocX(r.uleb()?),
            form::RNGLISTX => Val::RngX(r.uleb()?),
            form::INDIRECT => {
                if indirect {
                    return Err("nested DW_FORM_indirect");
                }
                let f = u16::try_from(r.uleb()?).map_err(|_| "unknown attribute form")?;
                if f == form::IMPLICIT_CONST {
                    return Err("DW_FORM_implicit_const through DW_FORM_indirect");
                }
                return self.read_form(u, r, f, 0, true);
            }
            _ => return Err("unknown attribute form"),
        })
    }

    /// Parse one DIE at `pos` into `out`. `Ok(None)` is a null entry
    /// (`next` in the second tuple slot).
    fn parse_die(
        &self,
        u: &Unit,
        pos: usize,
        out: &mut Vec<Attr<'a>>,
    ) -> R<(Option<(u16, bool)>, usize)> {
        out.clear();
        let sec = self.sect(u.sect);
        let body = sec.get(..u.end).ok_or("unit past the end")?;
        let mut r = Rd::new(body, pos, self.le);
        let code = r.uleb()?;
        if code == 0 {
            return Ok((None, r.pos));
        }
        let t = self.tables.get(u.abbrev).ok_or("no abbreviation table")?;
        let ab = t.get(code).ok_or("unknown abbreviation code")?;
        let start = ab.start as usize;
        let specs = t
            .specs
            .get(start..start + ab.len as usize)
            .ok_or("bad abbreviation")?;
        for sp in specs {
            let val = self.read_form(u, &mut r, sp.form, sp.implicit, false)?;
            out.push(Attr {
                name: sp.name,
                form: sp.form,
                val,
            });
        }
        Ok((Some((ab.tag, ab.children)), r.pos))
    }

    fn die_at(&self, d: DieRef) -> Option<(Unit, Die<'a>)> {
        let u = *self.unit_of(d)?;
        let mut attrs = Vec::new();
        let (h, next) = self.parse_die(&u, d.off as usize, &mut attrs).ok()?;
        let (tag, children) = h?;
        Some((
            u,
            Die {
                tag,
                children,
                next,
                attrs,
            },
        ))
    }

    fn resolve_ref(&self, r: RefOrSig) -> Option<DieRef> {
        match r {
            RefOrSig::Ref(d) => Some(d),
            RefOrSig::Sig(s) => self.sigs.get(&s).copied(),
            RefOrSig::Missing => None,
        }
    }

    /// Skip the children of a DIE whose children start at `pos`; returns
    /// the position after the terminating null entry.
    fn skip_children(&self, u: &Unit, mut pos: usize, budget: &mut usize) -> Option<usize> {
        let mut depth = 1usize;
        let mut attrs = Vec::new();
        while depth > 0 {
            if *budget == 0 {
                return None;
            }
            *budget -= 1;
            let (h, next) = self.parse_die(u, pos, &mut attrs).ok()?;
            if next <= pos {
                return None;
            }
            pos = next;
            match h {
                None => depth -= 1,
                Some((_, true)) => {
                    depth += 1;
                    if depth > MAX_NESTING {
                        return None;
                    }
                }
                Some(_) => {}
            }
        }
        Some(pos)
    }

    /// The direct children of a DIE (bounded).
    fn children(&self, u: &Unit, die: &Die<'a>) -> Vec<(DieRef, Die<'a>)> {
        self.children_counted(u, die, &mut 0)
    }

    /// [`Self::children`], adding the DIEs it parsed or skipped to `parsed`
    /// (up to `MAX_CHILDREN` x 17 for one call), for callers that charge
    /// the work to a budget.
    fn children_counted(
        &self,
        u: &Unit,
        die: &Die<'a>,
        parsed: &mut usize,
    ) -> Vec<(DieRef, Die<'a>)> {
        let mut out = Vec::new();
        if !die.children {
            return out;
        }
        let mut pos = die.next;
        const SKIP_BUDGET: usize = MAX_CHILDREN * 16;
        let mut budget = SKIP_BUDGET;
        while out.len() < MAX_CHILDREN {
            *parsed += 1;
            let mut attrs = Vec::new();
            let Ok((h, next)) = self.parse_die(u, pos, &mut attrs) else {
                break;
            };
            if next <= pos {
                break;
            }
            let Some((tag, children)) = h else { break };
            let here = DieRef {
                sect: u.sect,
                off: pos as u64,
            };
            let mut after = next;
            if children {
                match self.skip_children(u, next, &mut budget) {
                    Some(p) => after = p,
                    None => {
                        out.push((
                            here,
                            Die {
                                tag,
                                children,
                                next,
                                attrs,
                            },
                        ));
                        break;
                    }
                }
            }
            out.push((
                here,
                Die {
                    tag,
                    children,
                    next,
                    attrs,
                },
            ));
            pos = after;
        }
        *parsed += SKIP_BUDGET - budget.min(SKIP_BUDGET);
        out
    }

    fn string(&self, u: &Unit, v: Val<'a>) -> Option<&'a [u8]> {
        match v {
            Val::Str(s) => Some(s),
            Val::StrX(i) => {
                let sec = self.s.str_offsets?;
                let os: u64 = if u.dwarf64 { 8 } else { 4 };
                let base = u.str_offsets_base.unwrap_or(if u.dwarf64 { 16 } else { 8 });
                let off = base.checked_add(i.checked_mul(os)?)?;
                let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
                let so = r.offset(u.dwarf64).ok()?;
                cstr_at(self.s.str, so)
            }
            _ => None,
        }
    }

    fn name(&self, u: &Unit, attrs: &[Attr<'a>], at_name: u16) -> Option<String> {
        let a = find(attrs, at_name)?;
        self.string(u, a.val).map(name_string)
    }

    fn addr_index(&self, u: &Unit, i: u64) -> Option<u64> {
        let sec = self.s.addr?;
        let base = u.addr_base.unwrap_or(if u.dwarf64 { 16 } else { 8 });
        let off = base.checked_add(i.checked_mul(u.addr_size as u64)?)?;
        let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
        r.un(u.addr_size as usize).ok()
    }

    fn address(&self, u: &Unit, v: Val<'a>) -> Option<u64> {
        match v {
            Val::Addr(a) => Some(a),
            Val::AddrX(i) => self.addr_index(u, i),
            _ => None,
        }
    }

    /// The code range of a DIE: its entry and one past the end of the
    /// contiguous range holding the entry. None when it has no code.
    fn code_range(&self, u: &Unit, attrs: &[Attr<'a>]) -> Option<(u64, Option<u64>)> {
        if let Some(lo) = find(attrs, at::LOW_PC) {
            let low = self.address(u, lo.val)?;
            let high = find(attrs, at::HIGH_PC).and_then(|h| match h.val {
                Val::Addr(_) | Val::AddrX(_) => self.address(u, h.val),
                Val::U(v) => low.checked_add(v),
                Val::S(v) => u64::try_from(v).ok().and_then(|v| low.checked_add(v)),
                _ => None,
            });
            return Some((low, high));
        }
        // Non-contiguous code (GCC's hot/cold split): the entry is
        // DW_AT_entry_pc when given, else the start of the first range listed
        // (as GDB takes it: GCC lists the entry range first, and the cold
        // part usually lies at a lower address).
        let ra = find(attrs, at::RANGES)?;
        let list = self.ranges(u, ra)?;
        let mut nonempty = list.into_iter().filter(|(a, b)| b > a);
        let entry = find(attrs, at::ENTRY_PC).and_then(|e| match e.val {
            Val::Addr(_) | Val::AddrX(_) => self.address(u, e.val),
            _ => None,
        });
        let first = nonempty.next()?;
        if let Some(e) = entry {
            if let Some((_, hi)) = std::iter::once(first)
                .chain(nonempty)
                .find(|(a, b)| *a <= e && e < *b)
            {
                return Some((e, Some(hi)));
            }
        }
        Some((first.0, Some(first.1)))
    }

    fn ranges(&self, u: &Unit, a: &Attr<'a>) -> Option<Vec<(u64, u64)>> {
        if u.version >= 5 {
            let sec = self.s.rnglists?;
            let off = match a.val {
                Val::SecOff(o) => o,
                Val::U(o) if a.form == form::DATA4 || a.form == form::DATA8 => o,
                Val::RngX(i) => {
                    let base = u.rnglists_base.unwrap_or(if u.dwarf64 { 20 } else { 12 });
                    let os: u64 = if u.dwarf64 { 8 } else { 4 };
                    let at = base.checked_add(i.checked_mul(os)?)?;
                    let mut r = Rd::new(sec, usize::try_from(at).ok()?, self.le);
                    base.checked_add(r.offset(u.dwarf64).ok()?)?
                }
                _ => return None,
            };
            self.rnglist(u, sec, off)
        } else {
            let sec = self.s.ranges?;
            let off = match a.val {
                Val::SecOff(o) | Val::U(o) => o,
                _ => return None,
            };
            let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
            let n = u.addr_size as usize;
            let max = if n >= 8 {
                u64::MAX
            } else {
                (1u64 << (8 * n)) - 1
            };
            let mut base = u.base_addr.unwrap_or(0);
            let mut out = Vec::new();
            for _ in 0..MAX_RANGES {
                let a = r.un(n).ok()?;
                let b = r.un(n).ok()?;
                if a == 0 && b == 0 {
                    break;
                }
                if a == max {
                    base = b;
                    continue;
                }
                out.push((base.wrapping_add(a), base.wrapping_add(b)));
            }
            Some(out)
        }
    }

    fn rnglist(&self, u: &Unit, sec: &'a [u8], off: u64) -> Option<Vec<(u64, u64)>> {
        let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
        let n = u.addr_size as usize;
        let mut base = u.base_addr.unwrap_or(0);
        let mut out = Vec::new();
        for _ in 0..MAX_RANGES {
            let kind = r.u8().ok()?;
            match kind {
                0 => break,
                1 => base = self.addr_index(u, r.uleb().ok()?)?,
                2 => {
                    let a = self.addr_index(u, r.uleb().ok()?)?;
                    let b = self.addr_index(u, r.uleb().ok()?)?;
                    out.push((a, b));
                }
                3 => {
                    let a = self.addr_index(u, r.uleb().ok()?)?;
                    let l = r.uleb().ok()?;
                    out.push((a, a.wrapping_add(l)));
                }
                4 => {
                    let a = r.uleb().ok()?;
                    let b = r.uleb().ok()?;
                    out.push((base.wrapping_add(a), base.wrapping_add(b)));
                }
                5 => base = r.un(n).ok()?,
                6 => {
                    let a = r.un(n).ok()?;
                    let b = r.un(n).ok()?;
                    out.push((a, b));
                }
                7 => {
                    let a = r.un(n).ok()?;
                    let l = r.uleb().ok()?;
                    out.push((a, a.wrapping_add(l)));
                }
                _ => return None,
            }
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Locations

#[derive(Debug, Clone)]
enum FrameBase {
    Reg(String, i64),
    Cfa,
    Unknown,
}

fn op_name(op: u8) -> String {
    let s = match op {
        0x03 => "DW_OP_addr",
        0x06 => "DW_OP_deref",
        0x08 => "DW_OP_const1u",
        0x09 => "DW_OP_const1s",
        0x0a => "DW_OP_const2u",
        0x0b => "DW_OP_const2s",
        0x0c => "DW_OP_const4u",
        0x0d => "DW_OP_const4s",
        0x0e => "DW_OP_const8u",
        0x0f => "DW_OP_const8s",
        0x10 => "DW_OP_constu",
        0x11 => "DW_OP_consts",
        0x12 => "DW_OP_dup",
        0x23 => "DW_OP_plus_uconst",
        0x30..=0x4f => "DW_OP_lit",
        0x50..=0x6f => "DW_OP_reg",
        0x70..=0x8f => "DW_OP_breg",
        0x90 => "DW_OP_regx",
        0x91 => "DW_OP_fbreg",
        0x92 => "DW_OP_bregx",
        0x93 => "DW_OP_piece",
        0x96 => "DW_OP_nop",
        0x9c => "DW_OP_call_frame_cfa",
        0x9d => "DW_OP_bit_piece",
        0x9e => "DW_OP_implicit_value",
        0x9f => "DW_OP_stack_value",
        0xa0 | 0xf2 => "DW_OP_implicit_pointer",
        0xa1 => "DW_OP_addrx",
        0xa2 => "DW_OP_constx",
        0xa3 | 0xf3 => "DW_OP_entry_value",
        0xe0 => "DW_OP_GNU_push_tls_address",
        0x9b => "DW_OP_form_tls_address",
        0xfb => "DW_OP_GNU_addr_index",
        _ => return format!("DW_OP_0x{op:02x}"),
    };
    s.to_string()
}

fn reg_loc(arch: Arch, n: u64) -> String {
    match u16::try_from(n).ok().and_then(|n| register_name(arch, n)) {
        Some(s) => s.to_string(),
        None => format!("dwarf_reg{n}"),
    }
}

fn frame_base(rd: &Reader, attrs: &[Attr]) -> FrameBase {
    let Some(a) = find(attrs, at::FRAME_BASE) else {
        return FrameBase::Unknown;
    };
    let Val::Block(b) = a.val else {
        return FrameBase::Unknown;
    };
    let mut r = Rd::new(b, 0, rd.le);
    let Ok(o) = r.u8() else {
        return FrameBase::Unknown;
    };
    let fb = match o {
        op::REG0..=op::REG31 => FrameBase::Reg(reg_loc(rd.arch, (o - op::REG0) as u64), 0),
        op::REGX => match r.uleb() {
            Ok(n) => FrameBase::Reg(reg_loc(rd.arch, n), 0),
            Err(_) => FrameBase::Unknown,
        },
        op::BREG0..=op::BREG31 => match r.sleb() {
            Ok(off) => FrameBase::Reg(reg_loc(rd.arch, (o - op::BREG0) as u64), off),
            Err(_) => FrameBase::Unknown,
        },
        op::BREGX => match (r.uleb(), r.sleb()) {
            (Ok(n), Ok(off)) => FrameBase::Reg(reg_loc(rd.arch, n), off),
            _ => FrameBase::Unknown,
        },
        op::CALL_FRAME_CFA => FrameBase::Cfa,
        _ => FrameBase::Unknown,
    };
    if r.at_end() { fb } else { FrameBase::Unknown }
}

fn decode_location_expr(rd: &Reader, u: &Unit, b: &[u8], fb: &FrameBase) -> Location {
    if b.is_empty() {
        return Location::None;
    }
    let mut r = Rd::new(b, 0, rd.le);
    let Ok(o) = r.u8() else { return Location::None };
    let complex = || Location::Complex {
        what: format!("{} expression", op_name(o)),
    };
    let loc = match o {
        op::REG0..=op::REG31 => Location::Register {
            name: reg_loc(rd.arch, (o - op::REG0) as u64),
        },
        op::REGX => match r.uleb() {
            Ok(n) => Location::Register {
                name: reg_loc(rd.arch, n),
            },
            Err(_) => return complex(),
        },
        op::FBREG => match (r.sleb(), fb) {
            (Ok(off), FrameBase::Reg(reg, add)) => match off.checked_add(*add) {
                Some(offset) => Location::Frame {
                    base: reg.clone(),
                    offset,
                },
                None => return complex(),
            },
            (Ok(off), FrameBase::Cfa) => Location::Frame {
                base: "cfa".into(),
                offset: off,
            },
            (Ok(_), FrameBase::Unknown) => {
                return Location::Complex {
                    what: "DW_OP_fbreg with a complex frame base".into(),
                };
            }
            _ => return complex(),
        },
        op::BREG0..=op::BREG31 => match r.sleb() {
            Ok(offset) => Location::Frame {
                base: reg_loc(rd.arch, (o - op::BREG0) as u64),
                offset,
            },
            Err(_) => return complex(),
        },
        op::BREGX => match (r.uleb(), r.sleb()) {
            (Ok(n), Ok(offset)) => Location::Frame {
                base: reg_loc(rd.arch, n),
                offset,
            },
            _ => return complex(),
        },
        op::ADDR => match r.un(u.addr_size as usize) {
            Ok(address) => Location::Static { address },
            Err(_) => return complex(),
        },
        op::ADDRX | op::GNU_ADDR_INDEX => match r.uleb().ok().and_then(|i| rd.addr_index(u, i)) {
            Some(address) => Location::Static { address },
            None => return complex(),
        },
        _ => return complex(),
    };
    if r.at_end() { loc } else { complex() }
}

fn location_from_debug_loc(
    rd: &Reader,
    u: &Unit,
    sec_off: u64,
    fb: &FrameBase,
    func_low: Option<u64>,
    is_param: bool,
) -> Location {
    const MAX_LOC_ENTRIES: usize = 256;
    let Some(sec) = rd.s.loc else {
        return Location::Complex {
            what: "location list".into(),
        };
    };
    let Ok(off) = usize::try_from(sec_off) else {
        return Location::Complex {
            what: "location list".into(),
        };
    };
    let addr_sz = usize::from(u.addr_size);
    if !(addr_sz == 4 || addr_sz == 8) || off >= sec.len() {
        return Location::Complex {
            what: "location list".into(),
        };
    }
    let end_marker = if addr_sz == 8 {
        u64::MAX
    } else {
        u64::from(u32::MAX)
    };
    let mut r = Rd::new(sec, off, rd.le);
    let mut base = u.base_addr.unwrap_or(0);
    let mut entry_reg: Option<Location> = None;
    let mut first_reg: Option<Location> = None;
    let mut frame_loc: Option<Location> = None;
    let mut frame_conflict = false;
    let mut static_loc: Option<Location> = None;

    for _ in 0..MAX_LOC_ENTRIES {
        let (Ok(start), Ok(end)) = (r.un(addr_sz), r.un(addr_sz)) else {
            break;
        };
        if start == 0 && end == 0 {
            break;
        }
        if start == end_marker {
            base = end;
            continue;
        }
        let Ok(len) = r.u16() else {
            break;
        };
        let Ok(expr) = r.take(usize::from(len)) else {
            break;
        };
        let loc = decode_location_expr(rd, u, expr, fb);
        let abs_start = base.wrapping_add(start);
        let abs_end = base.wrapping_add(end);
        match &loc {
            Location::Register { .. } if is_param => {
                if first_reg.is_none() {
                    first_reg = Some(loc.clone());
                }
                if entry_reg.is_none()
                    && let Some(fl) = func_low
                    && ((abs_start <= fl && fl < abs_end)
                        || (abs_start >= fl && abs_start <= fl.saturating_add(0x40)))
                {
                    entry_reg = Some(loc);
                }
            }
            Location::Frame { .. } => match &frame_loc {
                None => frame_loc = Some(loc),
                Some(prev) if prev != &loc => frame_conflict = true,
                _ => {}
            },
            Location::Static { .. } => {
                if static_loc.is_none() {
                    static_loc = Some(loc);
                }
            }
            _ => {}
        }
    }

    if is_param {
        if let Some(reg) = entry_reg {
            return reg;
        }
        if !frame_conflict && let Some(fl) = frame_loc {
            return fl;
        }
        // Only fall back to `first_reg` when no function entry was given.
        if func_low.is_none()
            && let Some(reg) = first_reg
        {
            return reg;
        }
    } else {
        if !frame_conflict && let Some(fl) = frame_loc {
            return fl;
        }
        if let Some(sl) = static_loc {
            return sl;
        }
    }
    Location::Complex {
        what: "location list".into(),
    }
}

fn location(
    rd: &Reader,
    u: &Unit,
    attrs: &[Attr],
    fb: &FrameBase,
    func_low: Option<u64>,
    is_param: bool,
) -> Location {
    let Some(a) = find(attrs, at::LOCATION) else {
        return Location::None;
    };
    match a.val {
        Val::Block(b) => decode_location_expr(rd, u, b, fb),
        Val::SecOff(off) => location_from_debug_loc(rd, u, off, fb, func_low, is_param),
        Val::U(off) if u.version < 4 && (a.form == form::DATA4 || a.form == form::DATA8) => {
            location_from_debug_loc(rd, u, off, fb, func_low, is_param)
        }
        Val::LocX(_) => Location::Complex {
            what: "location list".into(),
        },
        _ => Location::Complex {
            what: "unreadable location".into(),
        },
    }
}

// ---------------------------------------------------------------------------
// Raw items of one unit

struct RawVar {
    name: Option<String>,
    ty: Option<RefOrSig>,
    origin: Option<DieRef>,
    loc: Location,
}

struct RawFunc {
    name: Option<String>,
    linkage: Option<String>,
    chain: Option<DieRef>,
    ret: Option<RefOrSig>,
    low: u64,
    high: Option<u64>,
    external: bool,
    cc: Option<String>,
    variadic: bool,
    params: Vec<RawVar>,
    locals: Vec<RawVar>,
    frame_base: FrameBase,
    vars_cut: bool,
    decl_file: Option<u64>,
    decl_line: Option<u32>,
}

enum Bits {
    None,
    /// DWARF 4+: bit offset from the start of the containing entity.
    DataBit {
        offset: u64,
        size: u32,
    },
    /// DWARF 2/3: byte offset of the storage unit, its size and the bit
    /// offset counted from its most significant bit.
    Old {
        unit: u64,
        byte_size: Option<u64>,
        bit_offset: i64,
        size: u32,
    },
}

struct RawField {
    name: String,
    ty: Option<RefOrSig>,
    offset: u64,
    bits: Bits,
}

struct RawDef {
    kind: DefKind,
    name: String,
    anonymous: bool,
    size: Option<u64>,
    align: Option<u32>,
    decl: bool,
    fields: Vec<RawField>,
    enumerators: Vec<(String, Attr<'static>)>,
    virtual_bases: Vec<Option<RefOrSig>>,
    target: Option<RefOrSig>,
    cut: bool,
    decl_file: Option<u64>,
    decl_line: Option<u32>,
}

struct RawGlobal {
    name: Option<String>,
    linkage: Option<String>,
    chain: Option<DieRef>,
    ty: Option<RefOrSig>,
    address: u64,
    decl_file: Option<u64>,
    decl_line: Option<u32>,
}

#[derive(Clone, Copy)]
struct Frame {
    restore: usize,
    func: Option<usize>,
    direct: bool,
    def: Option<usize>,
    top: bool,
}

fn kind_word(kind: DefKind) -> &'static str {
    match kind {
        DefKind::Struct => "struct",
        DefKind::Union => "union",
        DefKind::Enum => "enum",
        DefKind::Typedef => "typedef",
    }
}

fn anon_name(kind: DefKind, d: DieRef) -> String {
    if d.sect == SECT_TYPES {
        format!("__anon_{}_t{:x}", kind_word(kind), d.off)
    } else {
        format!("__anon_{}_{:x}", kind_word(kind), d.off)
    }
}

fn def_kind(t: u16) -> Option<DefKind> {
    match t {
        tag::STRUCTURE_TYPE | tag::CLASS_TYPE => Some(DefKind::Struct),
        tag::UNION_TYPE => Some(DefKind::Union),
        tag::ENUMERATION_TYPE => Some(DefKind::Enum),
        tag::TYPEDEF => Some(DefKind::Typedef),
        _ => None,
    }
}

fn calling_convention(v: u64) -> Option<String> {
    let s = match v {
        1 => return None,
        2 => "program",
        3 => "nocall",
        4 => "pass_by_reference",
        5 => "pass_by_value",
        0x40 => "renesas_sh",
        0x41 => "fastcall",
        0xb0 => "safecall",
        0xb1 => "stdcall",
        0xb2 => "pascal",
        0xb3 => "fastcall",
        0xb4 => "msreturn",
        0xb5 => "thiscall",
        0xb6 => "fastcall",
        0xc0 => "vectorcall",
        0xc1 => "win64",
        0xc2 => "sysv",
        0xc3 => "aapcs",
        0xc4 => "aapcs_vfp",
        0xc5 => "intel_ocl_bicc",
        0xc6 => "spir_function",
        0xc7 => "opencl_kernel",
        0xc8 => "swift",
        0xc9 => "preserve_most",
        0xca => "preserve_all",
        0xcb => "regcall",
        _ => return Some(format!("dw_cc_0x{v:x}")),
    };
    Some(s.to_string())
}

// ---------------------------------------------------------------------------
// The reader state

struct Ctx<'a, 'l> {
    rd: Reader<'a>,
    limits: &'l DebugLimits,
    out: DebugInfo,
    records: usize,
    stop: bool,
    /// Qualified names of DIEs inside namespaces and classes.
    scope_names: HashMap<DieRef, String>,
    /// The same for type units (kept for the whole read).
    scope_names_types: HashMap<DieRef, String>,
    /// Resolved types by DIE, with their node counts.
    memo: HashMap<DieRef, (Ty, usize)>,
    ty_nodes: usize,
    unit_ty_budget: usize,
    unit_ty_cut: bool,
    visiting: Vec<DieRef>,
    cuts: usize,
    prefix: String,
    // per unit raw items
    funcs: Vec<RawFunc>,
    defs: Vec<RawDef>,
    globals: Vec<RawGlobal>,
    // current compile-unit metadata & `.debug_line` file table (1-based index -> path)
    cu_info: Option<CompileUnit>,
    cu_files: Vec<String>,
    // merging
    def_index: HashMap<(DefKind, String), Vec<usize>>,
    anon_index: HashMap<String, String>,
    seen_funcs: HashMap<(u64, String), ()>,
    seen_globals: HashMap<(u64, String), ()>,
    items_full: bool,
}

/// Read DWARF debug information.
pub fn read(
    sections: &Sections,
    little_endian: bool,
    arch: Arch,
    limits: &DebugLimits,
) -> DebugInfo {
    let mut out = DebugInfo {
        format: "dwarf",
        ..Default::default()
    };
    let max = limits.max_section_bytes;
    let mut s = *sections;
    let cut = |name: &str, v: &mut Option<&[u8]>, out: &mut DebugInfo| {
        if let Some(b) = *v {
            if b.len() > max {
                *v = Some(&b[..max]);
                out.truncated = true;
                out.problem(format!(
                    "{name} is larger than the section bound ({max} bytes); only its start was read"
                ));
            }
        }
    };
    cut(".debug_info", &mut s.info, &mut out);
    cut(".debug_abbrev", &mut s.abbrev, &mut out);
    cut(".debug_str", &mut s.str, &mut out);
    cut(".debug_line_str", &mut s.line_str, &mut out);
    cut(".debug_str_offsets", &mut s.str_offsets, &mut out);
    cut(".debug_addr", &mut s.addr, &mut out);
    cut(".debug_ranges", &mut s.ranges, &mut out);
    cut(".debug_rnglists", &mut s.rnglists, &mut out);
    cut(".debug_types", &mut s.types, &mut out);
    cut(".debug_line", &mut s.line, &mut out);

    if s.info.is_none() && s.types.is_none() {
        out.problem("no .debug_info section");
        return out;
    }
    if s.abbrev.is_none() {
        out.problem("no .debug_abbrev section");
        return out;
    }
    let rd = Reader {
        s,
        le: little_endian,
        arch,
        units: Vec::new(),
        by_sect: [Vec::new(), Vec::new()],
        tables: Vec::new(),
        sigs: HashMap::new(),
    };
    let mut cx = Ctx {
        rd,
        limits,
        out,
        records: 0,
        stop: false,
        scope_names: HashMap::new(),
        scope_names_types: HashMap::new(),
        memo: HashMap::new(),
        ty_nodes: 0,
        unit_ty_budget: 0,
        unit_ty_cut: false,
        visiting: Vec::new(),
        cuts: 0,
        prefix: String::new(),
        funcs: Vec::new(),
        defs: Vec::new(),
        globals: Vec::new(),
        cu_info: None,
        cu_files: Vec::new(),
        def_index: HashMap::new(),
        anon_index: HashMap::new(),
        seen_funcs: HashMap::new(),
        seen_globals: HashMap::new(),
        items_full: false,
    };
    cx.read_headers(SECT_TYPES);
    cx.read_headers(SECT_INFO);
    cx.read_roots();
    // Type units first, so that their scope names are known when compile
    // units refer to them by signature.
    let order: Vec<usize> = {
        let mut t: Vec<usize> = Vec::new();
        let mut c: Vec<usize> = Vec::new();
        for (i, u) in cx.rd.units.iter().enumerate() {
            if !u.ok {
                continue;
            }
            if u.shared() { t.push(i) } else { c.push(i) }
        }
        t.extend(c);
        t
    };
    // A first walk over the type and partial units only learns their names:
    // one such unit refers to another's types.
    for &ui in &order {
        if cx.stop || !cx.rd.units[ui].shared() {
            break;
        }
        let u = cx.rd.units[ui];
        cx.prefix.clear();
        let _ = cx.walk(&u);
        cx.funcs.clear();
        cx.defs.clear();
        cx.globals.clear();
    }
    for ui in order {
        if cx.stop {
            break;
        }
        cx.unit(ui);
    }
    cx.out
}

impl<'a, 'l> Ctx<'a, 'l> {
    fn sect_name(s: u8) -> &'static str {
        if s == SECT_INFO {
            ".debug_info"
        } else {
            ".debug_types"
        }
    }

    fn unit_problem(&mut self, sect: u8, off: u64, why: &str) {
        self.out.problem(format!(
            "unit at 0x{off:x} in {}: {why}",
            Self::sect_name(sect)
        ));
    }

    fn read_headers(&mut self, sect: u8) {
        let buf = self.rd.sect(sect);
        let mut pos = 0usize;
        let mut abbrev_cache: HashMap<u64, Option<usize>> = HashMap::new();
        while pos < buf.len() {
            if self.rd.units.len() >= self.limits.max_records {
                self.out.truncated = true;
                self.out.problem("too many units");
                break;
            }
            let start = pos;
            let mut r = Rd::new(buf, pos, self.rd.le);
            let Ok(len32) = r.u32() else {
                self.out.truncated = true;
                self.unit_problem(sect, start as u64, "truncated unit length");
                break;
            };
            let (dwarf64, len) = if len32 == 0xffff_ffff {
                match r.u64() {
                    Ok(l) => (true, l),
                    Err(_) => {
                        self.out.truncated = true;
                        self.unit_problem(sect, start as u64, "truncated unit length");
                        break;
                    }
                }
            } else if len32 >= 0xffff_fff0 {
                self.out.truncated = true;
                self.out.units_failed += 1;
                self.unit_problem(sect, start as u64, "reserved unit length");
                break;
            } else {
                (false, len32 as u64)
            };
            let end = match usize::try_from(len).ok().and_then(|l| r.pos.checked_add(l)) {
                Some(e) if e <= buf.len() => e,
                _ => {
                    self.out.truncated = true;
                    self.out.units_failed += 1;
                    self.unit_problem(
                        sect,
                        start as u64,
                        "unit length past the end of the section",
                    );
                    break;
                }
            };
            pos = end;
            if len == 0 {
                continue;
            }
            let mut u = Unit {
                sect,
                off: start as u64,
                end,
                die_start: end,
                version: 0,
                unit_type: UT_COMPILE,
                addr_size: 8,
                dwarf64,
                abbrev: usize::MAX,
                str_offsets_base: None,
                addr_base: None,
                rnglists_base: None,
                base_addr: None,
                type_die: None,
                signature: None,
                ok: false,
            };
            let mut hr = Rd::new(&buf[..end], r.pos, self.rd.le);
            let res: R<u64> = (|| {
                u.version = hr.u16()?;
                if !(2..=5).contains(&u.version) {
                    return Err("unsupported DWARF version");
                }
                let abbrev_off;
                if u.version >= 5 {
                    u.unit_type = hr.u8()?;
                    u.addr_size = hr.u8()?;
                    abbrev_off = hr.offset(dwarf64)?;
                    match u.unit_type {
                        UT_COMPILE | UT_PARTIAL => {}
                        UT_TYPE | UT_SPLIT_TYPE => {
                            u.signature = Some(hr.u64()?);
                            let to = hr.offset(dwarf64)?;
                            u.type_die = Some(u.off.checked_add(to).ok_or("type offset overflow")?);
                        }
                        UT_SKELETON | UT_SPLIT_COMPILE => {
                            hr.u64()?;
                        }
                        _ => return Err("unknown unit type"),
                    }
                } else {
                    abbrev_off = hr.offset(dwarf64)?;
                    u.addr_size = hr.u8()?;
                    if sect == SECT_TYPES {
                        u.unit_type = UT_TYPE;
                        u.signature = Some(hr.u64()?);
                        let to = hr.offset(dwarf64)?;
                        u.type_die = Some(u.off.checked_add(to).ok_or("type offset overflow")?);
                    }
                }
                if !matches!(u.addr_size, 1 | 2 | 4 | 8) {
                    return Err("bad address size");
                }
                Ok(abbrev_off)
            })();
            let abbrev_off = match res {
                Ok(a) => a,
                Err(e) => {
                    self.out.units_failed += 1;
                    self.unit_problem(sect, start as u64, e);
                    continue;
                }
            };
            u.die_start = hr.pos;
            if self.rd.units.len() > 0 || true {
                if u.version > self.out.version as u16 {
                    self.out.version = u.version as u32;
                }
            }
            if matches!(u.unit_type, UT_SKELETON | UT_SPLIT_COMPILE | UT_SPLIT_TYPE) {
                self.out.units += 1;
                self.unit_problem(
                    sect,
                    u.off,
                    "split DWARF unit: its content (in a .dwo file) is not read",
                );
                continue;
            }
            let ti = match abbrev_cache.get(&abbrev_off) {
                Some(t) => *t,
                None => {
                    let t = match AbbrevTable::parse(
                        self.rd.s.abbrev.unwrap_or(&[]),
                        abbrev_off,
                        self.rd.le,
                    ) {
                        Ok(t) => {
                            self.rd.tables.push(t);
                            Some(self.rd.tables.len() - 1)
                        }
                        Err(e) => {
                            self.unit_problem(
                                sect,
                                u.off,
                                &format!("abbreviation table at 0x{abbrev_off:x}: {e}"),
                            );
                            None
                        }
                    };
                    abbrev_cache.insert(abbrev_off, t);
                    t
                }
            };
            let Some(ti) = ti else {
                self.out.units_failed += 1;
                continue;
            };
            u.abbrev = ti;
            u.ok = true;
            if let (Some(sig), Some(td)) = (u.signature, u.type_die) {
                if self.rd.sigs.len() < MAX_SIGNATURES {
                    self.rd.sigs.entry(sig).or_insert(DieRef { sect, off: td });
                }
            }
            self.rd.by_sect[sect as usize].push(self.rd.units.len());
            self.rd.units.push(u);
        }
    }

    /// Read each unit's root DIE for the bases used to resolve indexed
    /// strings, addresses and ranges.
    fn read_roots(&mut self) {
        let mut attrs = Vec::new();
        for i in 0..self.rd.units.len() {
            let u = self.rd.units[i];
            if !u.ok {
                continue;
            }
            let (h, _) = match self.rd.parse_die(&u, u.die_start, &mut attrs) {
                Ok(x) => x,
                Err(e) => {
                    self.rd.units[i].ok = false;
                    self.out.units_failed += 1;
                    self.unit_problem(u.sect, u.off, &format!("root DIE: {e}"));
                    continue;
                }
            };
            let Some((root_tag, _)) = h else {
                // An empty unit.
                continue;
            };
            let get_off = |n: u16| {
                find(&attrs, n).and_then(|a| match a.val {
                    Val::SecOff(v) | Val::U(v) => Some(v),
                    _ => None,
                })
            };
            let mut m = u;
            if root_tag == tag::PARTIAL_UNIT {
                m.unit_type = UT_PARTIAL;
            }
            m.str_offsets_base = get_off(at::STR_OFFSETS_BASE);
            m.addr_base = get_off(at::ADDR_BASE).or_else(|| get_off(at::GNU_ADDR_BASE));
            m.rnglists_base = get_off(at::RNGLISTS_BASE).or_else(|| get_off(at::GNU_RANGES_BASE));
            if let Some(lo) = find(&attrs, at::LOW_PC) {
                m.base_addr = self.rd.address(&m, lo.val);
            }
            self.rd.units[i] = m;
        }
    }

    fn unit(&mut self, ui: usize) {
        let u = self.rd.units[ui];
        self.funcs.clear();
        self.defs.clear();
        self.globals.clear();
        self.cu_info = None;
        self.cu_files.clear();
        self.scope_names.clear();
        self.memo.clear();
        self.unit_ty_budget = (u.end - u.die_start)
            .saturating_mul(16)
            .saturating_add(1 << 16);
        self.unit_ty_cut = false;
        self.prefix.clear();
        self.out.units += 1;
        if let Err(e) = self.walk(&u) {
            self.out.units_failed += 1;
            self.unit_problem(u.sect, u.off, &format!("{e}; the DIEs before it were kept"));
        }
        self.resolve_unit(&u);
    }

    fn walk(&mut self, u: &Unit) -> Result<(), String> {
        let mut pos = u.die_start;
        let mut stack: Vec<Frame> = Vec::new();
        let mut attrs: Vec<Attr<'a>> = Vec::new();
        let root_frame = Frame {
            restore: 0,
            func: None,
            direct: false,
            def: None,
            top: true,
        };
        let mut first = true;
        while pos < u.end {
            if self.defs.len() + self.funcs.len() + self.globals.len()
                >= max_unit_items(&self.limits)
            {
                self.out.truncated = true;
                self.unit_problem(
                    u.sect,
                    u.off,
                    &format!(
                        "more than {} definitions, functions and globals in one unit; the \
                         rest of the unit was not read",
                        max_unit_items(&self.limits)
                    ),
                );
                return Ok(());
            }
            self.records += 1;
            if self.records > self.limits.max_records {
                if !self.stop {
                    self.out.truncated = true;
                    self.out.problem(format!(
                        "DIE bound ({}) reached; the rest was not read",
                        self.limits.max_records
                    ));
                }
                self.stop = true;
                return Ok(());
            }
            let here = pos;
            let (h, next) = self
                .rd
                .parse_die(u, pos, &mut attrs)
                .map_err(|e| format!("DIE at 0x{here:x}: {e}"))?;
            if next <= pos {
                return Err(format!("DIE at 0x{here:x}: no progress"));
            }
            pos = next;
            let Some((tg, children)) = h else {
                if let Some(f) = stack.pop() {
                    self.prefix.truncate(f.restore);
                    if stack.is_empty() {
                        // The root's children are done.
                        return Ok(());
                    }
                }
                continue;
            };
            let parent = stack.last().copied().unwrap_or(root_frame);
            let d = DieRef {
                sect: u.sect,
                off: here as u64,
            };
            if first {
                first = false;
                if find(&attrs, at::DWO_NAME).is_some() || find(&attrs, at::GNU_DWO_NAME).is_some()
                {
                    self.unit_problem(
                        u.sect,
                        u.off,
                        "split DWARF skeleton: its content (in a .dwo file) is not read",
                    );
                }
            }
            let frame = self.die(u, d, tg, &attrs, parent);
            if children {
                if stack.len() >= MAX_NESTING {
                    return Err(format!(
                        "DIE at 0x{here:x}: nesting deeper than {MAX_NESTING}"
                    ));
                }
                stack.push(frame);
            } else {
                self.prefix.truncate(frame.restore);
                if stack.is_empty() {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn qualified(&self, own: &str) -> String {
        let mut s = String::with_capacity(self.prefix.len() + own.len());
        s.push_str(&self.prefix);
        s.push_str(own);
        cut_name(&mut s);
        s
    }

    fn note_scope(&mut self, d: DieRef, u: &Unit, qualified: &str) {
        if self.prefix.is_empty() {
            return;
        }
        self.note_scope_always(d, u, qualified);
    }

    fn note_scope_always(&mut self, d: DieRef, u: &Unit, qualified: &str) {
        if u.shared() {
            self.scope_names_types.insert(d, qualified.to_string());
        } else {
            self.scope_names.insert(d, qualified.to_string());
        }
    }

    fn push_prefix(&mut self, part: &str) {
        self.prefix.push_str(part);
        self.prefix.push_str("::");
        if self.prefix.len() > MAX_NAME_BYTES * 4 {
            let mut n = MAX_NAME_BYTES * 4;
            while n > 0 && !self.prefix.is_char_boundary(n) {
                n -= 1;
            }
            self.prefix.truncate(n);
        }
    }

    /// Handle one DIE; returns the frame for its children.
    fn die(&mut self, u: &Unit, d: DieRef, tg: u16, attrs: &[Attr<'a>], parent: Frame) -> Frame {
        let restore = self.prefix.len();
        let mut frame = Frame {
            restore,
            func: None,
            direct: false,
            def: None,
            top: false,
        };
        match tg {
            tag::COMPILE_UNIT | tag::PARTIAL_UNIT | tag::TYPE_UNIT => {
                frame.top = true;
                if tg == tag::COMPILE_UNIT {
                    let name = self.rd.name(u, attrs, at::NAME).unwrap_or_default();
                    let comp_dir = self.rd.name(u, attrs, at::COMP_DIR);
                    let producer = self.rd.name(u, attrs, at::PRODUCER);
                    let (low_pc, high_pc) = match self.rd.code_range(u, attrs) {
                        Some((lo, hi)) => (Some(lo), hi),
                        None => (None, None),
                    };
                    let stmt_list = find(attrs, at::STMT_LIST).and_then(|a| match a.val {
                        Val::SecOff(v) | Val::U(v) => Some(v as usize),
                        _ => None,
                    });
                    self.cu_files = stmt_list
                        .and_then(|off| {
                            self.rd.s.line.map(|sec| {
                                parse_line_files(sec, off, self.rd.le, comp_dir.as_deref())
                            })
                        })
                        .unwrap_or_default();
                    self.cu_info = Some(CompileUnit {
                        name,
                        comp_dir,
                        producer,
                        low_pc,
                        high_pc,
                        source_files: self.cu_files.clone(),
                        functions: Vec::new(),
                        types: Vec::new(),
                    });
                }
            }
            tag::NAMESPACE => {
                let n = self
                    .rd
                    .name(u, attrs, at::NAME)
                    .unwrap_or_else(|| "(anonymous namespace)".into());
                self.push_prefix(&n);
                frame.top = true;
            }
            tag::STRUCTURE_TYPE
            | tag::CLASS_TYPE
            | tag::UNION_TYPE
            | tag::ENUMERATION_TYPE
            | tag::TYPEDEF => {
                let kind = def_kind(tg).unwrap_or(DefKind::Struct);
                let mut own = self.rd.name(u, attrs, at::NAME);
                if let Some(s) = ref_of(attrs, at::SIGNATURE) {
                    // A declaration standing for a type unit's definition;
                    // it may carry member function declarations.
                    if own.is_none() {
                        own = self
                            .rd
                            .resolve_ref(s)
                            .and_then(|t| self.rd.die_at(t))
                            .and_then(|(tu, td)| self.rd.name(&tu, &td.attrs, at::NAME));
                    }
                    if let Some(n) = &own {
                        let q = self.qualified(n);
                        self.note_scope(d, u, &q);
                        self.push_prefix(n);
                    }
                    return frame;
                }
                // A definition completing a declaration elsewhere (GCC type
                // units put it outside the declaration's namespace).
                let spec_name = ref_of(attrs, at::SPECIFICATION)
                    .and_then(|r| self.rd.resolve_ref(r))
                    .and_then(|s| self.scope_name(s).cloned());
                let (name, anonymous) = match (&spec_name, &own) {
                    (Some(q), _) => (q.clone(), false),
                    (None, Some(n)) => (self.qualified(n), false),
                    (None, None) => (anon_name(kind, d), true),
                };
                if spec_name.is_some() {
                    self.note_scope_always(d, u, &name);
                } else if !anonymous {
                    self.note_scope(d, u, &name);
                }
                let decl = has_flag(attrs, at::DECLARATION);
                let size = find(attrs, at::BYTE_SIZE).and_then(const_u);
                let align = find(attrs, at::ALIGNMENT)
                    .and_then(const_u)
                    .and_then(|a| u32::try_from(a).ok());
                let target = if kind == DefKind::Typedef || kind == DefKind::Enum {
                    ref_of(attrs, at::TYPE)
                } else {
                    None
                };
                if kind == DefKind::Typedef && anonymous {
                    return frame;
                }
                self.defs.push(RawDef {
                    kind,
                    name,
                    anonymous,
                    size: if kind == DefKind::Typedef || decl {
                        None
                    } else {
                        size
                    },
                    align,
                    decl,
                    fields: Vec::new(),
                    enumerators: Vec::new(),
                    virtual_bases: Vec::new(),
                    target,
                    cut: false,
                    decl_file: find(attrs, at::DECL_FILE).and_then(const_u),
                    decl_line: find(attrs, at::DECL_LINE)
                        .and_then(const_u)
                        .and_then(|v| u32::try_from(v).ok()),
                });
                if kind != DefKind::Typedef {
                    frame.def = Some(self.defs.len() - 1);
                }
                let rest = spec_name
                    .as_deref()
                    .and_then(|q| q.strip_prefix(self.prefix.as_str()).map(str::to_string));
                if let Some(r) = rest.filter(|r| !r.is_empty()) {
                    self.push_prefix(&r);
                } else if let Some(n) = &own {
                    self.push_prefix(n);
                }
            }
            tag::MEMBER | tag::INHERITANCE => {
                if tg == tag::MEMBER
                    && (has_flag(attrs, at::EXTERNAL) || has_flag(attrs, at::DECLARATION))
                {
                    // A C++ static data member (DWARF 4).
                    if let Some(n) = self.rd.name(u, attrs, at::NAME) {
                        let q = self.qualified(&n);
                        self.note_scope(d, u, &q);
                    }
                    return frame;
                }
                let Some(di) = parent.def else { return frame };
                let mut complex_loc = false;
                let offset = match find(attrs, at::DATA_MEMBER_LOCATION) {
                    None => 0,
                    Some(a) => match a.val {
                        Val::U(v) => v,
                        Val::S(v) => v as u64,
                        Val::Block(b) => {
                            let mut r = Rd::new(b, 0, self.rd.le);
                            match r.u8() {
                                Ok(op::PLUS_UCONST) => match r.uleb() {
                                    Ok(v) if r.at_end() => v,
                                    _ => {
                                        complex_loc = true;
                                        0
                                    }
                                },
                                _ => {
                                    complex_loc = true;
                                    0
                                }
                            }
                        }
                        _ => 0,
                    },
                };
                if tg == tag::INHERITANCE
                    && (complex_loc
                        || find(attrs, at::VIRTUALITY)
                            .and_then(const_u)
                            .is_some_and(|v| v != 0))
                {
                    let def = &mut self.defs[di];
                    if def.virtual_bases.len() < MAX_MEMBERS {
                        def.virtual_bases.push(ref_of(attrs, at::TYPE));
                    }
                    return frame;
                }
                let bit_size = find(attrs, at::BIT_SIZE)
                    .and_then(const_u)
                    .and_then(|v| u32::try_from(v).ok());
                let bits = match bit_size {
                    None => Bits::None,
                    Some(size) => {
                        if let Some(dbo) = find(attrs, at::DATA_BIT_OFFSET).and_then(const_u) {
                            Bits::DataBit { offset: dbo, size }
                        } else if let Some(bo) = find(attrs, at::BIT_OFFSET).and_then(const_s_ext) {
                            Bits::Old {
                                unit: offset,
                                byte_size: find(attrs, at::BYTE_SIZE).and_then(const_u),
                                bit_offset: bo,
                                size,
                            }
                        } else {
                            Bits::DataBit {
                                offset: offset.saturating_mul(8),
                                size,
                            }
                        }
                    }
                };
                let name = if tg == tag::INHERITANCE {
                    let def = &self.defs[di];
                    let n = def
                        .fields
                        .iter()
                        .filter(|f| f.name.starts_with("__base_"))
                        .count();
                    format!("__base_{n}")
                } else {
                    self.rd.name(u, attrs, at::NAME).unwrap_or_default()
                };
                let ty = ref_of(attrs, at::TYPE);
                let def = &mut self.defs[di];
                if def.fields.len() >= MAX_MEMBERS {
                    def.cut = true;
                } else {
                    def.fields.push(RawField {
                        name,
                        ty,
                        offset,
                        bits,
                    });
                }
            }
            tag::ENUMERATOR => {
                let Some(di) = parent.def else { return frame };
                let name = self.rd.name(u, attrs, at::NAME).unwrap_or_default();
                let v = find(attrs, at::CONST_VALUE).copied();
                let def = &mut self.defs[di];
                if def.fields.len() + def.enumerators.len() >= MAX_MEMBERS {
                    def.cut = true;
                } else {
                    let a = match v {
                        Some(Attr {
                            name,
                            form,
                            val: Val::U(x),
                        }) => Attr {
                            name,
                            form,
                            val: Val::U(x),
                        },
                        Some(Attr {
                            name,
                            form,
                            val: Val::S(x),
                        }) => Attr {
                            name,
                            form,
                            val: Val::S(x),
                        },
                        _ => Attr {
                            name: 0,
                            form: 0,
                            val: Val::Unavailable,
                        },
                    };
                    def.enumerators.push((name, a));
                }
            }
            tag::SUBPROGRAM => {
                let own = self.rd.name(u, attrs, at::NAME);
                let range = self.rd.code_range(u, attrs);
                let tomb = |a: u64| {
                    let m = if u.addr_size >= 8 {
                        u64::MAX
                    } else {
                        (1u64 << (8 * u.addr_size as u32)) - 1
                    };
                    a == m || a == m - 1
                };
                match range {
                    Some((low, high)) if !tomb(low) && !has_flag(attrs, at::DECLARATION) => {
                        let name = own.as_ref().map(|n| self.qualified(n));
                        if let Some(n) = &name {
                            self.note_scope(d, u, n);
                        }
                        let linkage = self
                            .rd
                            .name(u, attrs, at::LINKAGE_NAME)
                            .or_else(|| self.rd.name(u, attrs, at::MIPS_LINKAGE_NAME));
                        let chain = match ref_of(attrs, at::SPECIFICATION)
                            .or_else(|| ref_of(attrs, at::ABSTRACT_ORIGIN))
                        {
                            Some(r) => self.rd.resolve_ref(r),
                            None => None,
                        };
                        let cc = find(attrs, at::CALLING_CONVENTION)
                            .and_then(const_u)
                            .and_then(calling_convention);
                        self.funcs.push(RawFunc {
                            name,
                            linkage,
                            chain,
                            ret: ref_of(attrs, at::TYPE),
                            low,
                            high,
                            external: has_flag(attrs, at::EXTERNAL),
                            cc,
                            variadic: false,
                            params: Vec::new(),
                            locals: Vec::new(),
                            frame_base: frame_base(&self.rd, attrs),
                            vars_cut: false,
                            decl_file: find(attrs, at::DECL_FILE).and_then(const_u),
                            decl_line: find(attrs, at::DECL_LINE)
                                .and_then(const_u)
                                .and_then(|v| u32::try_from(v).ok()),
                        });
                        frame.func = Some(self.funcs.len() - 1);
                        frame.direct = true;
                    }
                    _ => {
                        if let Some(n) = &own {
                            let q = self.qualified(n);
                            self.note_scope(d, u, &q);
                            if let Some(di) = parent.def
                                && let Some(slot) = vtable_slot_of(attrs, self.rd.le)
                            {
                                let class_name = self.defs[di].name.clone();
                                if !class_name.is_empty() && !n.is_empty() {
                                    self.out
                                        .vtable_methods
                                        .entry((class_name, slot))
                                        .or_insert_with(|| n.clone());
                                }
                            }
                        }
                    }
                }
            }
            tag::LEXICAL_BLOCK => {
                frame.func = parent.func;
            }
            tag::FORMAL_PARAMETER | tag::VARIABLE => {
                if let Some(fi) = parent.func {
                    if tg == tag::FORMAL_PARAMETER && !parent.direct {
                        return frame;
                    }
                    let fb = self.funcs[fi].frame_base.clone();
                    let func_low = Some(self.funcs[fi].low);
                    let loc = location(
                        &self.rd,
                        u,
                        attrs,
                        &fb,
                        func_low,
                        tg == tag::FORMAL_PARAMETER,
                    );
                    let origin =
                        ref_of(attrs, at::ABSTRACT_ORIGIN).and_then(|r| self.rd.resolve_ref(r));
                    let v = RawVar {
                        name: self.rd.name(u, attrs, at::NAME),
                        ty: ref_of(attrs, at::TYPE),
                        origin,
                        loc,
                    };
                    let max = self.limits.max_variables_per_function;
                    let f = &mut self.funcs[fi];
                    if f.params.len() + f.locals.len() >= max {
                        f.vars_cut = true;
                    } else if tg == tag::FORMAL_PARAMETER {
                        f.params.push(v);
                    } else {
                        f.locals.push(v);
                    }
                } else if tg == tag::VARIABLE {
                    let own = self.rd.name(u, attrs, at::NAME);
                    let q = own.as_ref().map(|n| self.qualified(n));
                    if let Some(q) = &q {
                        self.note_scope(d, u, q);
                    }
                    if !parent.top || has_flag(attrs, at::DECLARATION) {
                        return frame;
                    }
                    let address =
                        match location(&self.rd, u, attrs, &FrameBase::Unknown, None, false) {
                            Location::Static { address } => address,
                            _ => return frame,
                        };
                    let chain = ref_of(attrs, at::SPECIFICATION)
                        .or_else(|| ref_of(attrs, at::ABSTRACT_ORIGIN))
                        .and_then(|r| self.rd.resolve_ref(r));
                    let linkage = self
                        .rd
                        .name(u, attrs, at::LINKAGE_NAME)
                        .or_else(|| self.rd.name(u, attrs, at::MIPS_LINKAGE_NAME));
                    self.globals.push(RawGlobal {
                        name: q,
                        linkage,
                        chain,
                        ty: ref_of(attrs, at::TYPE),
                        address,
                        decl_file: find(attrs, at::DECL_FILE).and_then(const_u),
                        decl_line: find(attrs, at::DECL_LINE)
                            .and_then(const_u)
                            .and_then(|v| u32::try_from(v).ok()),
                    });
                }
            }
            tag::UNSPECIFIED_PARAMETERS => {
                if let (Some(fi), true) = (parent.func, parent.direct) {
                    self.funcs[fi].variadic = true;
                }
            }
            _ => {}
        }
        frame
    }

    // -----------------------------------------------------------------------
    // Type resolution

    fn scope_name(&self, d: DieRef) -> Option<&String> {
        self.scope_names
            .get(&d)
            .or_else(|| self.scope_names_types.get(&d))
    }

    fn ty_opt(&mut self, r: Option<RefOrSig>, depth: usize) -> Ty {
        if depth == 0 {
            // A new type expression.
            self.ty_nodes = 0;
        }
        match r {
            None => Ty::Void,
            Some(r) => match self.rd.resolve_ref(r) {
                Some(d) => self.ty_at(d, depth),
                None => {
                    self.cuts += 1;
                    let reason = match r {
                        RefOrSig::Sig(_) => "type signature not found",
                        _ => "type reference into a supplementary file or of an unread form",
                    };
                    Ty::Unknown {
                        reason: reason.into(),
                        size: None,
                    }
                }
            },
        }
    }

    fn ty_at(&mut self, d: DieRef, depth: usize) -> Ty {
        if depth > MAX_TYPE_DEPTH {
            self.cuts += 1;
            return Ty::Unknown {
                reason: "type nesting too deep".into(),
                size: None,
            };
        }
        // Type expressions share subtrees (a function type whose parameters
        // are function types ...): bound the nodes of one expression and of
        // one unit so that sharing cannot blow up when expanded.
        let budget_left = self
            .unit_ty_budget
            .min(MAX_TY_NODES.saturating_sub(self.ty_nodes));
        if let Some((t, n)) = self.memo.get(&d) {
            if *n <= budget_left {
                self.ty_nodes += n;
                self.unit_ty_budget -= n;
                return t.clone();
            }
        }
        if budget_left == 0 || self.memo.contains_key(&d) {
            self.cuts += 1;
            if self.unit_ty_budget == 0 && !self.unit_ty_cut {
                self.unit_ty_cut = true;
                self.out
                    .problem("type node bound of a unit reached; later types are Unknown");
            }
            return Ty::Unknown {
                reason: "type too large".into(),
                size: None,
            };
        }
        self.ty_nodes += 1;
        self.unit_ty_budget -= 1;
        if self.visiting.contains(&d) {
            self.cuts += 1;
            return Ty::Unknown {
                reason: "type reference cycle".into(),
                size: None,
            };
        }
        let Some((u, die)) = self.rd.die_at(d) else {
            return Ty::Unknown {
                reason: format!("unreadable type reference 0x{:x}", d.off),
                size: None,
            };
        };
        self.visiting.push(d);
        let c0 = self.cuts;
        let t = self.build_ty(d, &u, &die, depth);
        self.visiting.pop();
        if self.cuts == c0 {
            let n = ty_nodes(&t);
            self.memo.insert(d, (t.clone(), n));
        }
        t
    }

    fn build_ty(&mut self, d: DieRef, u: &Unit, die: &Die<'a>, depth: usize) -> Ty {
        let a = &die.attrs;
        let size = find(a, at::BYTE_SIZE).and_then(const_u);
        let inner = ref_of(a, at::TYPE);
        match die.tag {
            tag::BASE_TYPE => {
                let name = self.rd.name(u, a, at::NAME).unwrap_or_default();
                let size = size
                    .or_else(|| {
                        find(a, at::BIT_SIZE)
                            .and_then(const_u)
                            .map(|b| b.div_ceil(8))
                    })
                    .unwrap_or(0);
                let encoding = match find(a, at::ENCODING).and_then(const_u) {
                    Some(1) | Some(7) | Some(0x10) => Encoding::Unsigned,
                    Some(2) => Encoding::Bool,
                    Some(4) => Encoding::Float,
                    Some(5) => Encoding::Signed,
                    Some(6) => Encoding::SignedChar,
                    Some(8) => Encoding::UnsignedChar,
                    _ => Encoding::Other,
                };
                Ty::Base {
                    name,
                    size: u32::try_from(size).unwrap_or(u32::MAX),
                    encoding,
                }
            }
            tag::POINTER_TYPE | tag::REFERENCE_TYPE | tag::RVALUE_REFERENCE_TYPE => {
                let to = self.ty_opt(inner, depth + 1);
                Ty::Pointer {
                    to: Box::new(to),
                    size: size
                        .and_then(|s| u32::try_from(s).ok())
                        .unwrap_or(u.addr_size as u32),
                    reference: die.tag != tag::POINTER_TYPE,
                }
            }
            tag::CONST_TYPE | tag::VOLATILE_TYPE => {
                let t = self.ty_opt(inner, depth + 1);
                let (c, v) = (die.tag == tag::CONST_TYPE, die.tag == tag::VOLATILE_TYPE);
                match t {
                    Ty::Qualified {
                        ty,
                        is_const,
                        is_volatile,
                    } => Ty::Qualified {
                        ty,
                        is_const: is_const || c,
                        is_volatile: is_volatile || v,
                    },
                    t => Ty::Qualified {
                        ty: Box::new(t),
                        is_const: c,
                        is_volatile: v,
                    },
                }
            }
            tag::RESTRICT_TYPE | tag::ATOMIC_TYPE | tag::IMMUTABLE_TYPE => {
                self.ty_opt(inner, depth + 1)
            }
            tag::STRUCTURE_TYPE
            | tag::CLASS_TYPE
            | tag::UNION_TYPE
            | tag::ENUMERATION_TYPE
            | tag::TYPEDEF => {
                if let Some(s) = ref_of(a, at::SIGNATURE) {
                    return self.ty_opt(Some(s), depth + 1);
                }
                let kind = def_kind(die.tag).unwrap_or(DefKind::Struct);
                let name = match self.scope_name(d) {
                    Some(n) => n.clone(),
                    None => match self.rd.name(u, a, at::NAME) {
                        Some(n) => n,
                        None => anon_name(kind, d),
                    },
                };
                Ty::Named { kind, name }
            }
            tag::ARRAY_TYPE => {
                let elem = self.ty_opt(inner, depth + 1);
                let mut counts: Vec<Option<u64>> = Vec::new();
                for (_, c) in self.type_children(u, die) {
                    if c.tag != tag::SUBRANGE_TYPE {
                        continue;
                    }
                    counts.push(subrange_count(&c.attrs));
                    if counts.len() > MAX_TYPE_DEPTH {
                        break;
                    }
                }
                if counts.is_empty() {
                    counts.push(None);
                }
                if depth + counts.len() > MAX_TYPE_DEPTH + 1 {
                    self.cuts += 1;
                    return Ty::Unknown {
                        reason: "array nesting too deep".into(),
                        size,
                    };
                }
                if has_flag(a, at::GNU_VECTOR) {
                    let elem_size = self.type_size(inner, depth + 1);
                    let total = size
                        .or_else(|| {
                            counts
                                .first()
                                .copied()
                                .flatten()
                                .zip(elem_size)
                                .map(|(n, e)| n.saturating_mul(e))
                        })
                        .unwrap_or(16);
                    let elem_name = crate::types::c::render(&elem, "");
                    return Ty::Base {
                        name: format!("__vector {elem_name}"),
                        size: u32::try_from(total).unwrap_or(16),
                        encoding: Encoding::Other,
                    };
                }
                let mut t = elem;
                for c in counts.into_iter().rev() {
                    t = Ty::Array {
                        of: Box::new(t),
                        count: c,
                    };
                }
                t
            }
            tag::SUBROUTINE_TYPE => {
                let ret = match inner {
                    None => None,
                    Some(_) => Some(self.ty_opt(inner, depth + 1)),
                };
                let mut sig = Signature {
                    ret,
                    params: Vec::new(),
                    variadic: false,
                    calling_convention: find(a, at::CALLING_CONVENTION)
                        .and_then(const_u)
                        .and_then(calling_convention),
                };
                for (_, c) in self.type_children(u, die) {
                    match c.tag {
                        tag::FORMAL_PARAMETER => {
                            let n = self.rd.name(u, &c.attrs, at::NAME).unwrap_or_default();
                            let t = self.ty_opt(ref_of(&c.attrs, at::TYPE), depth + 1);
                            sig.params.push((n, t));
                        }
                        tag::UNSPECIFIED_PARAMETERS => sig.variadic = true,
                        _ => {}
                    }
                }
                Ty::Function(Box::new(sig))
            }
            tag::PTR_TO_MEMBER_TYPE => {
                let class_ty =
                    ref_of(a, at::CONTAINING_TYPE).map(|r| self.ty_opt(Some(r), depth + 1));
                let member_ty = inner.map(|r| self.ty_opt(Some(r), depth + 1));
                let reason = match (class_ty, member_ty) {
                    (Some(c), Some(m)) => format!(
                        "pointer to member ({} {}::*)",
                        crate::types::c::render(&m, ""),
                        crate::types::c::render(&c, "")
                    ),
                    _ => "pointer to member".into(),
                };
                Ty::Unknown {
                    reason,
                    size: size.or(Some(u.addr_size as u64)),
                }
            }
            tag::TEMPLATE_TYPE_PARAMETER => self.ty_opt(inner, depth + 1),
            tag::UNSPECIFIED_TYPE => {
                let name = self.rd.name(u, a, at::NAME).unwrap_or_default();
                if name == "decltype(nullptr)" || name == "nullptr_t" || name == "std::nullptr_t" {
                    Ty::Base {
                        name,
                        size: size.map(|s| s as u32).unwrap_or(u.addr_size as u32),
                        encoding: Encoding::Unsigned,
                    }
                } else {
                    Ty::Unknown {
                        reason: format!("unspecified type {name}"),
                        size,
                    }
                }
            }
            t => Ty::Unknown {
                reason: format!("DWARF tag 0x{t:x}"),
                size,
            },
        }
    }

    /// The children of a type DIE, with the DIEs parsed for them charged to
    /// the unit's type budget.
    ///
    /// A type whose expansion was cut (depth, cycle, budget) is not kept in
    /// the memo, because the cut depends on where it was reached, so every
    /// reference expands it again. The expansion costs one budget unit a
    /// node, but an array or subroutine type also walks its children: up to
    /// 4,096 of them and 65,536 skipped descendants for that one unit. With
    /// the walk charged, the DIEs parsed for types in a unit stay within
    /// its budget (16 per unit byte plus 65,536) and one last walk.
    fn type_children(&mut self, u: &Unit, die: &Die<'a>) -> Vec<(DieRef, Die<'a>)> {
        let mut parsed = 0usize;
        let children = self.rd.children_counted(u, die, &mut parsed);
        self.unit_ty_budget = self.unit_ty_budget.saturating_sub(parsed);
        children
    }

    /// The byte size of a type DIE, through typedefs and qualifiers.
    fn type_size(&self, r: Option<RefOrSig>, depth: usize) -> Option<u64> {
        if depth > MAX_TYPE_DEPTH {
            return None;
        }
        let d = self.rd.resolve_ref(r?)?;
        let (_, die) = self.rd.die_at(d)?;
        if let Some(s) = find(&die.attrs, at::BYTE_SIZE).and_then(const_u) {
            return Some(s);
        }
        if let Some(s) = ref_of(&die.attrs, at::SIGNATURE) {
            return self.type_size(Some(s), depth + 1);
        }
        match die.tag {
            tag::TYPEDEF
            | tag::CONST_TYPE
            | tag::VOLATILE_TYPE
            | tag::RESTRICT_TYPE
            | tag::ATOMIC_TYPE => self.type_size(ref_of(&die.attrs, at::TYPE), depth + 1),
            _ => None,
        }
    }

    /// Whether a type is a signed integer, through typedefs and qualifiers.
    fn type_signed(&self, r: Option<RefOrSig>, depth: usize) -> Option<bool> {
        if depth > MAX_TYPE_DEPTH {
            return None;
        }
        let d = self.rd.resolve_ref(r?)?;
        let (_, die) = self.rd.die_at(d)?;
        match die.tag {
            tag::BASE_TYPE => match find(&die.attrs, at::ENCODING).and_then(const_u) {
                Some(5) | Some(6) => Some(true),
                Some(_) => Some(false),
                None => None,
            },
            tag::TYPEDEF | tag::CONST_TYPE | tag::VOLATILE_TYPE => {
                self.type_signed(ref_of(&die.attrs, at::TYPE), depth + 1)
            }
            _ => None,
        }
    }

    // -----------------------------------------------------------------------
    // Resolution and merging of one unit

    fn chain_info(&mut self, start: Option<DieRef>) -> ChainInfo {
        let mut ci = ChainInfo::default();
        let mut cur = start;
        for _ in 0..MAX_CHAIN {
            let Some(d) = cur else { break };
            let Some((u, die)) = self.rd.die_at(d) else {
                break;
            };
            if ci.name.is_none() {
                ci.name = match self.scope_name(d) {
                    Some(n) => Some(n.clone()),
                    None => self.rd.name(&u, &die.attrs, at::NAME),
                };
            }
            if ci.linkage.is_none() {
                ci.linkage = self
                    .rd
                    .name(&u, &die.attrs, at::LINKAGE_NAME)
                    .or_else(|| self.rd.name(&u, &die.attrs, at::MIPS_LINKAGE_NAME));
            }
            if ci.ty.is_none() {
                ci.ty = ref_of(&die.attrs, at::TYPE);
            }
            ci.external |= has_flag(&die.attrs, at::EXTERNAL);
            if ci.cc.is_none() {
                ci.cc = find(&die.attrs, at::CALLING_CONVENTION)
                    .and_then(const_u)
                    .and_then(calling_convention);
            }
            if die.children && !ci.variadic {
                ci.variadic = self
                    .rd
                    .children(&u, &die)
                    .iter()
                    .any(|(_, c)| c.tag == tag::UNSPECIFIED_PARAMETERS);
            }
            cur = ref_of(&die.attrs, at::SPECIFICATION)
                .or_else(|| ref_of(&die.attrs, at::ABSTRACT_ORIGIN))
                .and_then(|r| self.rd.resolve_ref(r));
        }
        ci
    }

    fn var(&mut self, v: RawVar) -> Variable {
        let mut name = v.name;
        let mut ty_ref = v.ty;
        if (name.is_none() || ty_ref.is_none()) && v.origin.is_some() {
            let ci = self.chain_info(v.origin);
            if name.is_none() {
                name = ci.name;
            }
            if ty_ref.is_none() {
                ty_ref = ci.ty;
            }
        }
        let ty = self.ty_opt(ty_ref, 0);
        Variable {
            name: name.unwrap_or_default(),
            ty,
            location: v.loc,
        }
    }

    fn resolve_unit(&mut self, u: &Unit) {
        let defs = std::mem::take(&mut self.defs);
        let funcs = std::mem::take(&mut self.funcs);
        let globals = std::mem::take(&mut self.globals);

        // Definitions.
        let mut resolved: Vec<TypeDef> = Vec::with_capacity(defs.len());
        for rd in defs {
            if rd.cut {
                self.out.problem(format!(
                    "{} {}: more than {MAX_MEMBERS} members; the rest were cut",
                    kind_word(rd.kind),
                    rd.name
                ));
            }
            let mut td = TypeDef::new(rd.kind, rd.name);
            td.anonymous = rd.anonymous;
            td.size = rd.size;
            td.align = rd.align;
            td.declaration_only = rd.decl;
            if rd.kind == DefKind::Typedef || rd.kind == DefKind::Enum {
                if rd.target.is_some() || rd.kind == DefKind::Typedef {
                    td.target = Some(self.ty_opt(rd.target, 0));
                }
            }
            let signed = if rd.kind == DefKind::Enum {
                self.type_signed(rd.target, 0)
            } else {
                None
            };
            for (n, a) in rd.enumerators {
                let v = match a.val {
                    Val::S(x) => x,
                    Val::U(x) => match (a.form, signed) {
                        (form::DATA1 | form::DATA2 | form::DATA4 | form::DATA8, Some(true)) => {
                            const_s_ext(&a).unwrap_or(x as i64)
                        }
                        _ => x as i64,
                    },
                    _ => 0,
                };
                td.enumerators.push((n, v));
            }
            for f in rd.fields {
                let ty = self.ty_opt(f.ty, 0);
                let (offset, bits) = match f.bits {
                    Bits::None => (f.offset, None),
                    Bits::DataBit { offset, size } => {
                        let unit = self.type_size(f.ty, 0);
                        place_bits(offset as i128, size, unit)
                    }
                    Bits::Old {
                        unit,
                        byte_size,
                        bit_offset,
                        size,
                    } => {
                        let bs = byte_size.or_else(|| self.type_size(f.ty, 0));
                        match bs {
                            Some(bs) if !self.rd.le && bs > 0 && bs <= 16 => {
                                // Big-endian DWARF 2/3: `bit_offset` counts from the MSB
                                // of the `bs`-byte storage unit starting at `unit`. Keep
                                // `unit` exact so unaligned/packed big-endian units are
                                // never rounded down to a different word boundary.
                                let ub = bs as i128 * 8;
                                let lsb = ub - bit_offset as i128 - size as i128;
                                if lsb >= 0 && lsb + size as i128 <= ub {
                                    (unit, Some((lsb as u32, size)))
                                } else {
                                    place_bits(unit as i128 * 8 + lsb, size, Some(bs))
                                }
                            }
                            Some(bs) => {
                                let total = unit as i128 * 8 + bs as i128 * 8
                                    - bit_offset as i128
                                    - size as i128;
                                place_bits(total, size, Some(bs))
                            }
                            None => (unit, Some((0, size))),
                        }
                    }
                };
                td.fields.push(Field {
                    name: f.name,
                    ty,
                    offset,
                    bits,
                });
            }
            for vb in rd.virtual_bases {
                let vb_ty = self.ty_opt(vb, 0);
                td.virtual_bases.push(crate::types::c::render(&vb_ty, ""));
            }
            td.source_file = self.resolve_decl_file(rd.decl_file);
            td.decl_line = rd.decl_line;
            td.compile_unit = self.cu_name();
            resolved.push(td);
        }

        // Functions.
        let mut out_funcs: Vec<Function> = Vec::with_capacity(funcs.len());
        for f in funcs {
            let ci = if f.chain.is_some() {
                self.chain_info(f.chain)
            } else {
                ChainInfo::default()
            };
            let linkage = f.linkage.or(ci.linkage);
            let name = f
                .name
                .or(ci.name)
                .or_else(|| linkage.clone())
                .unwrap_or_else(|| format!("__anon_func_{:x}", f.low));
            let ret_ref = f.ret.or(ci.ty);
            let ret = match ret_ref {
                None => None,
                Some(_) => Some(self.ty_opt(ret_ref, 0)),
            };
            if f.vars_cut {
                self.out.problem(format!(
                    "function {name}: more than {} variables; the rest were cut",
                    self.limits.max_variables_per_function
                ));
            }
            let params: Vec<Variable> = f.params.into_iter().map(|v| self.var(v)).collect();
            let locals: Vec<Variable> = f.locals.into_iter().map(|v| self.var(v)).collect();
            let signature = Signature {
                ret,
                params: params
                    .iter()
                    .map(|p| (p.name.clone(), p.ty.clone()))
                    .collect(),
                variadic: f.variadic || ci.variadic,
                calling_convention: f.cc.or(ci.cc),
            };
            let linkage_name = linkage.filter(|l| *l != name);
            out_funcs.push(Function {
                name,
                linkage_name,
                low: f.low,
                high: f.high,
                signature,
                params,
                locals,
                external: f.external || ci.external,
                source_file: self.resolve_decl_file(f.decl_file),
                decl_line: f.decl_line,
                compile_unit: self.cu_name(),
            });
        }

        // Globals.
        let mut out_globals: Vec<Global> = Vec::with_capacity(globals.len());
        for g in globals {
            let ci = if g.chain.is_some() {
                self.chain_info(g.chain)
            } else {
                ChainInfo::default()
            };
            let linkage = g.linkage.or(ci.linkage);
            let Some(name) = g.name.or(ci.name).or_else(|| linkage.clone()) else {
                continue;
            };
            let ty_ref = g.ty.or(ci.ty);
            let ty = self.ty_opt(ty_ref, 0);
            let linkage_name = linkage.filter(|l| *l != name);
            out_globals.push(Global {
                name,
                linkage_name,
                address: g.address,
                ty,
                source_file: self.resolve_decl_file(g.decl_file),
                decl_line: g.decl_line,
                compile_unit: self.cu_name(),
            });
        }

        // Merge anonymous definitions with identical ones of earlier units
        // (their names hold DIE offsets, so each unit has its own). One
        // anonymous type may refer to another, so repeat until no more
        // merge, innermost (latest) first.
        let mut rename: HashMap<String, String> = HashMap::new();
        let mut drop = vec![false; resolved.len()];
        let anon: Vec<usize> = (0..resolved.len())
            .filter(|&i| resolved[i].anonymous)
            .collect();
        let anon_key = |td: &TypeDef| {
            let mut k = td.clone();
            k.name.clear();
            k.compile_unit = None;
            k.source_file = None;
            k.decl_line = None;
            format!("{k:?}")
        };
        for _ in 0..MAX_TYPE_DEPTH {
            let mut changed = false;
            for &i in anon.iter().rev() {
                if drop[i] {
                    continue;
                }
                rename_def(&mut resolved[i], &rename);
                if let Some(existing) = self.anon_index.get(&anon_key(&resolved[i])) {
                    if *existing != resolved[i].name {
                        rename.insert(resolved[i].name.clone(), existing.clone());
                        drop[i] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        for &i in anon.iter().rev() {
            if drop[i] {
                continue;
            }
            rename_def(&mut resolved[i], &rename);
            let key = anon_key(&resolved[i]);
            match self.anon_index.get(&key) {
                Some(existing) if *existing != resolved[i].name => {
                    rename.insert(resolved[i].name.clone(), existing.clone());
                    drop[i] = true;
                }
                Some(_) => {}
                None => {
                    self.anon_index.insert(key, resolved[i].name.clone());
                }
            }
        }
        if !rename.is_empty() {
            for (i, td) in resolved.iter_mut().enumerate() {
                if !drop[i] {
                    rename_def(td, &rename);
                }
            }
            for f in &mut out_funcs {
                if let Some(r) = &mut f.signature.ret {
                    rename_ty(r, &rename);
                }
                for p in &mut f.signature.params {
                    rename_ty(&mut p.1, &rename);
                }
                for v in f.params.iter_mut().chain(f.locals.iter_mut()) {
                    rename_ty(&mut v.ty, &rename);
                }
            }
            for g in &mut out_globals {
                rename_ty(&mut g.ty, &rename);
            }
        }

        let mut cu_types = Vec::new();
        let mut cu_renames: HashMap<(DefKind, String), String> = HashMap::new();
        for (i, td) in resolved.into_iter().enumerate() {
            if drop[i] {
                continue;
            }
            let orig_kind = td.kind;
            let orig_name = td.name.clone();
            let track_cu = !td.anonymous && !td.declaration_only;
            let (final_name, _) = self.add_def(td, u);
            if track_cu {
                cu_types.push(final_name.clone());
            }
            if final_name != orig_name {
                cu_renames.insert((orig_kind, orig_name), final_name);
            }
        }
        if !cu_renames.is_empty() {
            for f in &mut out_funcs {
                if let Some(r) = &mut f.signature.ret {
                    rename_ty_by_kind(r, &cu_renames);
                }
                for p in &mut f.signature.params {
                    rename_ty_by_kind(&mut p.1, &cu_renames);
                }
                for v in f.params.iter_mut().chain(f.locals.iter_mut()) {
                    rename_ty_by_kind(&mut v.ty, &cu_renames);
                }
            }
            for g in &mut out_globals {
                rename_ty_by_kind(&mut g.ty, &cu_renames);
            }
        }
        let mut cu_funcs = Vec::new();
        for f in out_funcs {
            if self
                .seen_funcs
                .insert((f.low, f.name.clone()), ())
                .is_some()
            {
                continue;
            }
            if !self.room() {
                break;
            }
            cu_funcs.push(f.low);
            self.out.functions.push(f);
        }
        for g in out_globals {
            if self
                .seen_globals
                .insert((g.address, g.name.clone()), ())
                .is_some()
            {
                continue;
            }
            if !self.room() {
                break;
            }
            self.out.globals.push(g);
        }
        if let Some(mut cu) = self.cu_info.take() {
            cu.functions = cu_funcs;
            cu.types = cu_types;
            self.out.compile_units.push(cu);
        }
    }

    fn cu_name(&self) -> Option<String> {
        self.cu_info
            .as_ref()
            .filter(|cu| !cu.name.is_empty())
            .map(|cu| cu.name.clone())
    }

    fn resolve_decl_file(&self, file_index: Option<u64>) -> Option<String> {
        let idx = file_index.and_then(|v| usize::try_from(v).ok())?;
        if idx == 0 {
            return None;
        }
        self.cu_files.get(idx - 1).cloned()
    }

    fn room(&mut self) -> bool {
        let n = self.out.types.len() + self.out.functions.len() + self.out.globals.len();
        if n >= self.limits.max_items {
            if !self.items_full {
                self.items_full = true;
                self.out.truncated = true;
                self.out.problem(format!(
                    "item bound ({}) reached; later items were not kept",
                    self.limits.max_items
                ));
            }
            self.stop = true;
            return false;
        }
        true
    }

    /// Adds or merges `td` into the global type table.
    ///
    /// Returns `(canonical_name, Some(pushed_index))` if a new entry was
    /// inserted, or `(canonical_name, None)` if merged/deduplicated into an
    /// existing entry. Across DWARF v2 compilation units, compilers frequently
    /// emit partial or empty stubs (with `DW_AT_byte_size` set but no
    /// `DW_AT_declaration` flag and only base classes or zero members); we
    /// merge those in place so the richest complete definition always wins the
    /// canonical name.
    fn add_def(&mut self, td: TypeDef, u: &Unit) -> (String, Option<usize>) {
        let key = (td.kind, td.name.clone());
        let Some(list) = self.def_index.get(&key) else {
            if !self.room() {
                return (td.name, None);
            }
            let name = td.name.clone();
            let idx = self.out.types.len();
            self.def_index.insert(key, vec![idx]);
            self.out.types.push(td);
            return (name, Some(idx));
        };
        if td.declaration_only {
            let existing = list
                .first()
                .map(|&i| self.out.types[i].name.clone())
                .unwrap_or(td.name);
            return (existing, None);
        }
        if let Some(&i) = list.iter().find(|&&i| same_def(&self.out.types[i], &td)) {
            return (self.out.types[i].name.clone(), None);
        }
        // If an existing definition is already strictly richer (e.g. full class
        // vs an empty or base-only partial stub emitted by another CU), keep
        // the richer existing definition under its canonical name.
        if let Some(&i) = list
            .iter()
            .find(|&&i| def_subsumes(&self.out.types[i], &td))
        {
            return (self.out.types[i].name.clone(), None);
        }
        // If `td` is strictly richer than an existing declaration or partial
        // stub, upgrade the existing slot in place so all references to the
        // canonical name see the complete layout.
        if let Some(&i) = list
            .iter()
            .find(|&&i| self.out.types[i].declaration_only || def_subsumes(&td, &self.out.types[i]))
        {
            let existing = &self.out.types[i];
            let name = existing.name.clone();
            let source_file = td.source_file.or_else(|| existing.source_file.clone());
            let decl_line = td.decl_line.or(existing.decl_line);
            self.out.types[i] = TypeDef {
                name: name.clone(),
                source_file,
                decl_line,
                ..td
            };
            return (name, Some(i));
        }
        let n = list.len();
        if n >= MAX_DUPLICATE_DEFS {
            self.out.problem(format!(
                "{} {}: more than {MAX_DUPLICATE_DEFS} different definitions; the one in the unit at 0x{:x} was dropped",
                kind_word(td.kind),
                td.name,
                u.off
            ));
            return (td.name, None);
        }
        if !self.room() {
            return (td.name, None);
        }
        let new_name = format!("{}#{}", td.name, n + 1);
        self.out.problem(format!(
            "{} {} is defined differently in the unit at 0x{:x}; kept as {new_name}",
            kind_word(td.kind),
            td.name,
            u.off
        ));
        let idx = self.out.types.len();
        if let Some(list) = self.def_index.get_mut(&key) {
            list.push(idx);
        }
        self.out.types.push(TypeDef {
            name: new_name.clone(),
            ..td
        });
        (new_name, Some(idx))
    }
}

#[derive(Default)]
struct ChainInfo {
    name: Option<String>,
    linkage: Option<String>,
    ty: Option<RefOrSig>,
    external: bool,
    cc: Option<String>,
    variadic: bool,
}

fn subrange_count(a: &[Attr]) -> Option<u64> {
    if let Some(c) = find(a, at::COUNT) {
        return match c.val {
            Val::U(v) => Some(v),
            Val::S(v) => u64::try_from(v).ok(),
            _ => None,
        };
    }
    let ub = find(a, at::UPPER_BOUND)?;
    let ub: i128 = match ub.val {
        Val::S(v) => v as i128,
        Val::U(v) => {
            let all = match ub.form {
                form::DATA1 => 0xff,
                form::DATA2 => 0xffff,
                form::DATA4 => 0xffff_ffff,
                _ => u64::MAX,
            };
            if v == all { -1 } else { v as i128 }
        }
        _ => return None,
    };
    let lb: i128 = find(a, at::LOWER_BOUND)
        .and_then(|l| match l.val {
            Val::S(v) => Some(v as i128),
            Val::U(v) => Some(v as i128),
            _ => None,
        })
        .unwrap_or(0);
    let n = ub - lb + 1;
    if n < 0 {
        Some(0)
    } else {
        u64::try_from(n).ok()
    }
}

/// Parses the directory and file tables of one DWARF 2–4 `.debug_line` program
/// header starting at `offset`. Returns 0-based entries corresponding to
/// 1-based `DW_AT_decl_file` indices.
fn parse_line_files(sec: &[u8], offset: usize, le: bool, comp_dir: Option<&str>) -> Vec<String> {
    const MAX_LINE_FILES: usize = 8192;
    if offset >= sec.len() {
        return Vec::new();
    }
    let mut r = Rd::new(sec, offset, le);
    let Ok(first) = r.u32() else {
        return Vec::new();
    };
    let dwarf64 = first == 0xffff_ffff;
    let Ok(unit_len) = (if dwarf64 {
        r.u64()
    } else {
        Ok(u64::from(first))
    }) else {
        return Vec::new();
    };
    let unit_end = r.pos.saturating_add(unit_len as usize).min(sec.len());
    let Ok(version) = r.u16() else {
        return Vec::new();
    };
    if !(2..=4).contains(&version) {
        return Vec::new();
    }
    let Ok(header_len) = r.offset(dwarf64) else {
        return Vec::new();
    };
    let header_end = r.pos.saturating_add(header_len as usize).min(unit_end);
    // min_insn_len, [max_ops_per_insn], default_is_stmt, line_base, line_range, opcode_base
    if r.u8().is_err() {
        return Vec::new();
    }
    if version >= 4 && r.u8().is_err() {
        return Vec::new();
    }
    if r.u8().is_err() || r.u8().is_err() || r.u8().is_err() {
        return Vec::new();
    }
    let Ok(opcode_base) = r.u8() else {
        return Vec::new();
    };
    let std_ops = usize::from(opcode_base.saturating_sub(1));
    if r.pos.saturating_add(std_ops) > header_end {
        return Vec::new();
    }
    r.pos += std_ops;

    let mut dirs: Vec<String> = Vec::new();
    while r.pos < header_end {
        let Ok(bytes) = r.cstr() else {
            return Vec::new();
        };
        if bytes.is_empty() {
            break;
        }
        if dirs.len() < MAX_LINE_FILES {
            dirs.push(String::from_utf8_lossy(bytes).into_owned());
        }
    }

    let is_abs = |p: &str| {
        p.starts_with('/')
            || p.starts_with('\\')
            || (p.len() >= 3
                && p.as_bytes()[0].is_ascii_alphabetic()
                && p.as_bytes()[1] == b':'
                && matches!(p.as_bytes()[2], b'/' | b'\\'))
    };
    let mut files: Vec<String> = Vec::new();
    while r.pos < header_end && files.len() < MAX_LINE_FILES {
        let Ok(bytes) = r.cstr() else {
            break;
        };
        if bytes.is_empty() {
            break;
        }
        let Ok(dir_idx) = r.uleb() else {
            break;
        };
        if r.uleb().is_err() || r.uleb().is_err() {
            break;
        }
        let name = String::from_utf8_lossy(bytes);
        let full = if is_abs(&name) {
            name.into_owned()
        } else {
            let dir = if dir_idx == 0 {
                comp_dir
            } else {
                dirs.get(dir_idx as usize - 1).map(String::as_str)
            };
            match dir {
                Some(d) if !d.is_empty() => {
                    let sep = if d.ends_with('/') || d.ends_with('\\') {
                        ""
                    } else {
                        "/"
                    };
                    format!("{d}{sep}{name}")
                }
                _ => name.into_owned(),
            }
        };
        files.push(full);
    }
    files
}

/// Place a bitfield given its absolute bit offset (LSB-relative within
/// little-endian storage): the storage unit of `unit` bytes that holds it,
/// or the containing byte when it does not fit one.
fn place_bits(total: i128, size: u32, unit: Option<u64>) -> (u64, Option<(u32, u32)>) {
    if total < 0 {
        return (0, Some((0, size)));
    }
    if let Some(us) = unit.filter(|u| *u > 0 && *u <= 16) {
        let ub = us as i128 * 8;
        let start = total / ub * ub;
        let bit = total - start;
        if bit + size as i128 <= ub {
            return (
                u64::try_from(start / 8).unwrap_or(0),
                Some((bit as u32, size)),
            );
        }
    }
    (
        u64::try_from(total / 8).unwrap_or(0),
        Some(((total % 8) as u32, size)),
    )
}

fn rename_ty(t: &mut Ty, map: &HashMap<String, String>) {
    match t {
        Ty::Named { name, .. } => {
            if let Some(n) = map.get(name) {
                *name = n.clone();
            }
        }
        Ty::Pointer { to, .. } => rename_ty(to, map),
        Ty::Array { of, .. } => rename_ty(of, map),
        Ty::Qualified { ty, .. } => rename_ty(ty, map),
        Ty::Function(sig) => {
            if let Some(r) = &mut sig.ret {
                rename_ty(r, map);
            }
            for p in &mut sig.params {
                rename_ty(&mut p.1, map);
            }
        }
        Ty::Void | Ty::Base { .. } | Ty::Unknown { .. } => {}
    }
}

fn rename_def(td: &mut TypeDef, map: &HashMap<String, String>) {
    for f in &mut td.fields {
        rename_ty(&mut f.ty, map);
    }
    if let Some(t) = &mut td.target {
        rename_ty(t, map);
    }
}

fn rename_ty_by_kind(t: &mut Ty, map: &HashMap<(DefKind, String), String>) {
    match t {
        Ty::Named { kind, name } => {
            if let Some(n) = map.get(&(*kind, name.clone())) {
                *name = n.clone();
            }
        }
        Ty::Pointer { to, .. } => rename_ty_by_kind(to, map),
        Ty::Array { of, .. } => rename_ty_by_kind(of, map),
        Ty::Qualified { ty, .. } => rename_ty_by_kind(ty, map),
        Ty::Function(sig) => {
            if let Some(r) = &mut sig.ret {
                rename_ty_by_kind(r, map);
            }
            for p in &mut sig.params {
                rename_ty_by_kind(&mut p.1, map);
            }
        }
        Ty::Void | Ty::Base { .. } | Ty::Unknown { .. } => {}
    }
}

fn ty_has_unknown(t: &Ty) -> bool {
    match t {
        Ty::Unknown { .. } => true,
        Ty::Pointer { to, .. } => ty_has_unknown(to),
        Ty::Array { of, .. } => ty_has_unknown(of),
        Ty::Qualified { ty, .. } => ty_has_unknown(ty),
        Ty::Function(sig) => {
            sig.ret.as_ref().is_some_and(ty_has_unknown)
                || sig.params.iter().any(|(_, p)| ty_has_unknown(p))
        }
        Ty::Void | Ty::Base { .. } | Ty::Named { .. } => false,
    }
}

/// True when `richer` is a strict refinement of `poorer` for the same named
/// type across DWARF compilation units:
/// - `poorer` is declaration-only while `richer` is a definition; or
/// - same `kind` and compatible `size` where `poorer` is an empty stub (no
///   fields, enumerators, or virtual bases) while `richer` is populated; or
/// - same `kind` and identical `size` where every field of `poorer` matches
///   `richer` at the same `(name, offset, bits)` and `richer` has strictly
///   more members, virtual bases, enumerators, or resolved (non-`Unknown`)
///   field types.
fn def_subsumes(richer: &TypeDef, poorer: &TypeDef) -> bool {
    if richer.kind != poorer.kind || richer.declaration_only {
        return false;
    }
    if poorer.declaration_only {
        return true;
    }
    let compatible_size =
        richer.size == poorer.size || (richer.size.is_some() && poorer.size.is_none());
    if !compatible_size {
        return false;
    }
    let poorer_empty = poorer.fields.is_empty()
        && poorer.enumerators.is_empty()
        && poorer.virtual_bases.is_empty();
    let richer_nonempty = !richer.fields.is_empty()
        || !richer.enumerators.is_empty()
        || !richer.virtual_bases.is_empty();
    if poorer_empty && richer_nonempty {
        return true;
    }
    if richer.kind == DefKind::Enum {
        return richer.enumerators.len() > poorer.enumerators.len()
            && poorer
                .enumerators
                .iter()
                .all(|e| richer.enumerators.contains(e));
    }
    if !matches!(richer.kind, DefKind::Struct | DefKind::Union) || richer.size != poorer.size {
        return false;
    }
    // Every field in `poorer` must match a field in `richer` at the same
    // `(offset, bits)` with either matching name or matching synthetic base
    // class type (since omitting an empty base shifts `__base_N` indices).
    let subset = poorer.fields.iter().all(|pf| {
        let base_field = pf.name.starts_with("__base_");
        richer.fields.iter().any(|rf| {
            rf.offset == pf.offset
                && rf.bits == pf.bits
                && (rf.name == pf.name
                    || (base_field && rf.name.starts_with("__base_") && rf.ty == pf.ty))
        })
    });
    if !subset {
        return false;
    }
    if richer.fields.len() > poorer.fields.len()
        || richer.virtual_bases.len() > poorer.virtual_bases.len()
    {
        return true;
    }
    if richer.fields.len() == poorer.fields.len() {
        let richer_resolved = richer
            .fields
            .iter()
            .filter(|f| !ty_has_unknown(&f.ty))
            .count();
        let poorer_resolved = poorer
            .fields
            .iter()
            .filter(|f| !ty_has_unknown(&f.ty))
            .count();
        if richer_resolved > poorer_resolved {
            return true;
        }
    }
    false
}

fn same_def(a: &TypeDef, b: &TypeDef) -> bool {
    a.kind == b.kind
        && a.size == b.size
        && a.align == b.align
        && a.fields == b.fields
        && a.enumerators == b.enumerators
        && a.target == b.target
        && a.declaration_only == b.declaration_only
        && a.pack == b.pack
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::model::DebugLimits;

    /// A minimal ELF section reader for the fixtures.
    struct Elf {
        data: Vec<u8>,
        le: bool,
        machine: u16,
        sections: Vec<(String, usize, usize)>,
    }

    impl Elf {
        fn parse(data: Vec<u8>) -> Elf {
            assert_eq!(&data[..4], b"\x7fELF");
            let is64 = data[4] == 2;
            let le = data[5] == 1;
            let rd = |off: usize, n: usize| -> u64 {
                let mut r = Rd::new(&data, off, le);
                r.un(n).unwrap()
            };
            let machine = rd(18, 2) as u16;
            let (shoff, shentsize, shnum, shstrndx) = if is64 {
                (
                    rd(0x28, 8) as usize,
                    rd(0x3a, 2) as usize,
                    rd(0x3c, 2) as usize,
                    rd(0x3e, 2) as usize,
                )
            } else {
                (
                    rd(0x20, 4) as usize,
                    rd(0x2e, 2) as usize,
                    rd(0x30, 2) as usize,
                    rd(0x32, 2) as usize,
                )
            };
            let mut raw = Vec::new();
            for i in 0..shnum {
                let b = shoff + i * shentsize;
                let (name, ty, off, size) = if is64 {
                    (
                        rd(b, 4) as usize,
                        rd(b + 4, 4),
                        rd(b + 0x18, 8) as usize,
                        rd(b + 0x20, 8) as usize,
                    )
                } else {
                    (
                        rd(b, 4) as usize,
                        rd(b + 4, 4),
                        rd(b + 0x10, 4) as usize,
                        rd(b + 0x14, 4) as usize,
                    )
                };
                raw.push((name, ty, off, size));
            }
            let strtab = raw[shstrndx].2;
            let mut sections = Vec::new();
            for (name, ty, off, size) in raw {
                if ty == 8 {
                    continue; // NOBITS
                }
                let n = cstr_at(Some(&data), (strtab + name) as u64).unwrap();
                sections.push((String::from_utf8_lossy(n).into_owned(), off, size));
            }
            Elf {
                data,
                le,
                machine,
                sections,
            }
        }

        fn get(&self, name: &str) -> Option<&[u8]> {
            let (_, off, size) = self.sections.iter().find(|s| s.0 == name)?;
            self.data.get(*off..*off + *size)
        }

        fn sections(&self) -> Sections<'_> {
            Sections {
                info: self.get(".debug_info"),
                abbrev: self.get(".debug_abbrev"),
                str: self.get(".debug_str"),
                line_str: self.get(".debug_line_str"),
                str_offsets: self.get(".debug_str_offsets"),
                addr: self.get(".debug_addr"),
                ranges: self.get(".debug_ranges"),
                rnglists: self.get(".debug_rnglists"),
                types: self.get(".debug_types"),
                line: self.get(".debug_line"),
                loc: self.get(".debug_loc"),
            }
        }

        fn arch(&self) -> Arch {
            match self.machine {
                62 => Arch::X86_64,
                3 => Arch::X86,
                183 => Arch::Aarch64,
                40 => Arch::Arm,
                21 => Arch::PowerPc64,
                20 => Arch::PowerPc32,
                _ => Arch::Other,
            }
        }
    }

    fn fixture(name: &str) -> Elf {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/types/dwarf")
            .join(name);
        Elf::parse(std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
    }

    fn load(name: &str) -> DebugInfo {
        let e = fixture(name);
        read(&e.sections(), e.le, e.arch(), &DebugLimits::default())
    }

    const ALL: [&str; 13] = [
        "ranges_gcc_dwarf4_O2.debug",
        "ranges_gcc_dwarf5_O2.debug",
        "c_gcc_dwarf4_O0.elf",
        "c_gcc_dwarf5_O0.debug",
        "c_gcc_dwarf5_O2.debug",
        "c_gcc_dwarf5_dwarf64.debug",
        "c_gcc_dwarf2_O0.debug",
        "c_clang_dwarf5_O0.debug",
        "c_clang_aarch64_dwarf5.debug",
        "c_clang_i386_dwarf3.debug",
        "cpp_gcc_dwarf5_O0.debug",
        "cpp_gcc_dwarf4_types.debug",
        "cpp_clang_dwarf5_types.debug",
    ];

    fn ty(d: &DebugInfo, kind: DefKind, name: &str) -> TypeDef {
        d.types
            .iter()
            .find(|t| t.kind == kind && t.name == name)
            .unwrap_or_else(|| panic!("no {kind:?} {name}"))
            .clone()
    }

    fn func<'d>(d: &'d DebugInfo, name: &str) -> &'d Function {
        d.functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no function {name}"))
    }

    fn field<'t>(t: &'t TypeDef, name: &str) -> &'t Field {
        t.fields
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no field {name} in {}", t.name))
    }

    fn named(kind: DefKind, name: &str) -> Ty {
        Ty::Named {
            kind,
            name: name.into(),
        }
    }

    fn base(name: &str, size: u32, encoding: Encoding) -> Ty {
        Ty::Base {
            name: name.into(),
            size,
            encoding,
        }
    }

    fn int() -> Ty {
        base("int", 4, Encoding::Signed)
    }

    fn frame(base: &str, offset: i64) -> Location {
        Location::Frame {
            base: base.into(),
            offset,
        }
    }

    fn ptr(to: Ty) -> Ty {
        Ty::Pointer {
            to: Box::new(to),
            size: 8,
            reference: false,
        }
    }

    fn konst(t: Ty) -> Ty {
        Ty::Qualified {
            ty: Box::new(t),
            is_const: true,
            is_volatile: false,
        }
    }

    /// Facts checked by hand against `llvm-dwarfdump --debug-info` of the C
    /// fixtures (see the fixture README).
    fn check_c_types(d: &DebugInfo, pointer: u32, node_size: u64) {
        let p = |t: Ty| Ty::Pointer {
            to: Box::new(t),
            size: pointer,
            reference: false,
        };
        let flags = ty(d, DefKind::Struct, "flags");
        assert_eq!(flags.size, Some(8));
        // GCC DWARF 4 and clang DWARF 3 give DW_AT_bit_offset (0x1d, 0x18,
        // 0x11, 0x09 from the MSB of 4/4/4/8-byte units); DWARF 5 gives
        // DW_AT_data_bit_offset 0, 3, 8, 15. Both are the same layout.
        assert_eq!(field(&flags, "a").bits, Some((0, 3)));
        assert_eq!(field(&flags, "b").bits, Some((3, 5)));
        assert_eq!(field(&flags, "c").bits, Some((8, 7)));
        assert_eq!(field(&flags, "c").ty, int());
        assert_eq!(field(&flags, "d").bits, Some((15, 40)));
        assert!(flags.fields.iter().all(|f| f.offset == 0));
        let node = ty(d, DefKind::Struct, "node");
        assert_eq!(node.size, Some(node_size));
        assert_eq!(field(&node, "next").ty, p(named(DefKind::Struct, "node")));
        assert_eq!(field(&node, "id").offset, 8.min(pointer as u64));
        let anon = &node.fields[2];
        assert_eq!(anon.name, "");
        let Ty::Named {
            kind: DefKind::Union,
            name,
        } = &anon.ty
        else {
            panic!("{:?}", anon.ty)
        };
        let u = ty(d, DefKind::Union, name);
        assert!(u.anonymous && u.name.starts_with("__anon_union_"));
        assert_eq!(u.size, Some(8));
        assert_eq!(u.fields.len(), 2);
        let Ty::Named {
            kind: DefKind::Struct,
            name,
        } = &field(&node, "pos").ty
        else {
            panic!()
        };
        let s = ty(d, DefKind::Struct, name);
        assert_eq!((s.size, field(&s, "y").offset), (Some(4), 2));
        let m = field(&node, "matrix");
        let inner = Ty::Array {
            of: Box::new(int()),
            count: Some(4),
        };
        assert_eq!(
            m.ty,
            Ty::Array {
                of: Box::new(inner),
                count: Some(3)
            }
        );
        let Ty::Pointer { to, .. } = &field(&node, "callback").ty else {
            panic!()
        };
        let Ty::Function(sig) = &**to else {
            panic!("{to:?}")
        };
        assert!(sig.variadic);
        assert_eq!(sig.ret, Some(int()));
        assert_eq!(sig.params.len(), 2);
        let cvp = &field(&node, "cvp").ty;
        let want = Ty::Qualified {
            ty: Box::new(named(DefKind::Typedef, "u32")),
            is_const: true,
            is_volatile: true,
        };
        assert_eq!(cvp, &p(want));
        let color = ty(d, DefKind::Enum, "color");
        assert_eq!(
            color.enumerators,
            vec![("RED".into(), 0), ("GREEN".into(), 5), ("BLUE".into(), 200)]
        );
        assert_eq!(color.size, Some(4));
        let td = ty(d, DefKind::Typedef, "node_t");
        assert_eq!(td.target, Some(named(DefKind::Struct, "node")));
        let value = ty(d, DefKind::Union, "value");
        assert_eq!(
            field(&value, "bytes").ty,
            Ty::Array {
                of: Box::new(base("char", 1, d_char(d))),
                count: Some(4)
            }
        );
        // Anonymous types appear once even though both units define them.
        let anon_unions = d
            .types
            .iter()
            .filter(|t| t.anonymous && t.kind == DefKind::Union)
            .count();
        assert_eq!(anon_unions, 1);
        let nodes = d
            .types
            .iter()
            .filter(|t| t.name.starts_with("node"))
            .count();
        assert_eq!(nodes, 2, "node and node_t, no node#2");
        assert!(!d.is_partial(), "{:?}", d.problems);
    }

    fn d_char(d: &DebugInfo) -> Encoding {
        // char is unsigned on AArch64.
        let f = func(d, "process");
        match &f.params[2].ty {
            Ty::Pointer { to, .. } => match &**to {
                Ty::Qualified { ty, .. } => match &**ty {
                    Ty::Base { encoding, .. } => *encoding,
                    _ => panic!(),
                },
                _ => panic!(),
            },
            _ => panic!(),
        }
    }

    fn check_c_functions(d: &DebugInfo) {
        let names: Vec<&str> = d.functions.iter().map(|f| f.name.as_str()).collect();
        for n in ["main", "process", "helper", "sum_list", "vsum", "get_scale"] {
            assert!(names.contains(&n), "{n} in {names:?}");
        }
        assert_eq!(d.functions.len(), 6);
        let vsum = func(d, "vsum");
        assert!(vsum.signature.variadic && vsum.external);
        assert!(!func(d, "helper").external);
        let process = func(d, "process");
        let pn: Vec<&str> = process.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(pn, ["n", "count", "label"]);
        assert_eq!(process.signature.params.len(), 3);
        assert_eq!(process.signature.params[1], ("count".to_string(), int()));
        assert_eq!(process.signature.ret, Some(int()));
        let ln: Vec<&str> = func(d, "helper")
            .locals
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(ln, ["t", "inner"], "lexical block locals are flattened");
        let gs: Vec<&str> = d.globals.iter().map(|g| g.name.as_str()).collect();
        for n in ["g_counter", "g_nodes", "g_handler", "scale"] {
            assert!(gs.contains(&n), "{n} in {gs:?}");
        }
        let g = d.globals.iter().find(|g| g.name == "g_nodes").unwrap();
        assert_eq!(
            g.ty,
            Ty::Array {
                of: Box::new(named(DefKind::Struct, "node")),
                count: Some(4)
            }
        );
    }

    #[test]
    fn gcc_dwarf4_matches_llvm_dwarfdump() {
        let d = load("c_gcc_dwarf4_O0.elf");
        assert_eq!(
            (d.format, d.version, d.units, d.units_failed),
            ("dwarf", 4, 2, 0)
        );
        check_c_types(&d, 8, 128);
        check_c_functions(&d);
        // main: DW_AT_low_pc 0x11e3, DW_AT_high_pc 0x1312 (address form).
        let main = func(&d, "main");
        assert_eq!((main.low, main.high), (0x11e3, Some(0x1312)));
        // Frame base DW_OP_call_frame_cfa; argc DW_OP_fbreg -68.
        assert_eq!(main.params[0].location, frame("cfa", -68));
        assert_eq!(
            main.params[1].ty,
            ptr(ptr(base("char", 1, Encoding::SignedChar)))
        );
        // static int calls: DW_OP_addr 0x4248.
        assert_eq!(main.locals[0].name, "calls");
        assert_eq!(
            main.locals[0].location,
            Location::Static { address: 0x4248 }
        );
        let p = func(&d, "process");
        assert_eq!((p.low, p.high), (0x1175, Some(0x11e3)));
        assert_eq!(p.params[0].location, frame("cfa", -40));
        assert_eq!(p.params[0].ty, ptr(named(DefKind::Typedef, "node_t")));
        assert_eq!(
            p.params[2].ty,
            ptr(konst(base("char", 1, Encoding::SignedChar)))
        );
        let sl = func(&d, "sum_list");
        assert_eq!(
            sl.params[0].ty,
            ptr(konst(named(DefKind::Typedef, "node_t")))
        );
        let vsum = func(&d, "vsum");
        assert_eq!(vsum.params[0].location, frame("cfa", -244));
        assert_eq!(vsum.locals[0].ty, named(DefKind::Typedef, "va_list"));
        // g_counter: DW_AT_specification to the extern declaration, DW_OP_addr 0x4010.
        let g = d.globals.iter().find(|g| g.name == "g_counter").unwrap();
        assert_eq!((g.address, &g.ty), (0x4010, &int()));
        let h = d.globals.iter().find(|g| g.name == "g_handler").unwrap();
        assert_eq!(
            (h.address, &h.ty),
            (0x4240, &named(DefKind::Typedef, "handler_t"))
        );
        let ht = ty(&d, DefKind::Typedef, "handler_t");
        let Some(Ty::Pointer { to, .. }) = &ht.target else {
            panic!()
        };
        let Ty::Function(sig) = &**to else { panic!() };
        assert_eq!(sig.params[0].1, ptr(named(DefKind::Typedef, "node_t")));
        assert_eq!(sig.params[1].1, ptr(Ty::Void));
    }

    #[test]
    fn gcc_dwarf5_dwarf64_and_dwarf2_agree() {
        for n in ["c_gcc_dwarf5_O0.debug", "c_gcc_dwarf5_dwarf64.debug"] {
            let d = load(n);
            assert_eq!(d.version, 5, "{n}");
            check_c_types(&d, 8, 128);
            check_c_functions(&d);
            let main = func(&d, "main");
            assert_eq!((main.low, main.high), (0x11e3, Some(0x1312)));
            assert_eq!(main.params[0].location, frame("cfa", -68));
        }
        let d = load("c_gcc_dwarf2_O0.debug");
        assert_eq!(d.version, 2);
        check_c_types(&d, 8, 128);
        check_c_functions(&d);
        // DWARF 2 frame bases are location lists (DW_FORM_data4).
        let p = func(&d, "process");
        assert_eq!(
            p.params[0].location,
            Location::Complex {
                what: "DW_OP_fbreg with a complex frame base".into()
            }
        );
    }

    #[test]
    fn gcc_o2_location_lists() {
        let d = load("c_gcc_dwarf5_O2.debug");
        assert!(!d.is_partial(), "{:?}", d.problems);
        // helper is inlined everywhere: no out-of-line copy.
        assert!(d.functions.iter().all(|f| f.name != "helper"));
        let main = func(&d, "main");
        assert_eq!((main.low, main.high), (0x1060, Some(0x10e8)));
        let p = func(&d, "process");
        assert_eq!(
            p.params[0].location,
            Location::Complex {
                what: "location list".into()
            }
        );
        // count: DW_OP_reg4 RSI.
        assert_eq!(
            p.params[1].location,
            Location::Register { name: "rsi".into() }
        );
    }

    #[test]
    fn clang_dwarf5_x86_64_aarch64_and_i386() {
        let d = load("c_clang_dwarf5_O0.debug");
        check_c_types(&d, 8, 128);
        check_c_functions(&d);
        // Frame base DW_OP_reg6 (rbp); n DW_OP_fbreg -8, count -12.
        let p = func(&d, "process");
        assert_eq!(p.params[0].location, frame("rbp", -8));
        assert_eq!(p.params[1].location, frame("rbp", -12));
        assert_eq!((p.low, p.high), (0x1130, Some(0x11a3)));

        let d = load("c_clang_aarch64_dwarf5.debug");
        check_c_types(&d, 8, 128);
        check_c_functions(&d);
        let p = func(&d, "process");
        assert_eq!((p.low, p.high), (0x2101b4, Some(0x210248)));
        // DW_OP_reg29 frame base; DW_OP_reg31 (sp) for sum_list.
        assert_eq!(p.params[0].location, frame("x29", -8));
        let s = func(&d, "sum_list");
        assert_eq!(s.params[0].location, frame("sp", 8));
        assert_eq!(s.locals[0].location, frame("sp", 4));

        let d = load("c_clang_i386_dwarf3.debug");
        assert_eq!(d.version, 3);
        check_c_types(&d, 4, 0x68);
        check_c_functions(&d);
        let p = func(&d, "process");
        assert_eq!(p.params[0].location, frame("ebp", 8));
        assert_eq!(p.params[1].location, frame("ebp", 12));
        assert_eq!(
            p.params[0].ty,
            Ty::Pointer {
                to: Box::new(named(DefKind::Typedef, "node_t")),
                size: 4,
                reference: false
            }
        );
        let s = func(&d, "sum_list");
        assert_eq!(s.locals[0].location, frame("ebp", -4));
    }

    fn check_cpp(d: &DebugInfo) {
        assert!(!d.is_partial(), "{:?}", d.problems);
        let rect = ty(d, DefKind::Struct, "geo::Rect");
        assert_eq!(rect.size, Some(32));
        assert_eq!(rect.fields[0].name, "__base_0");
        assert_eq!(rect.fields[0].ty, named(DefKind::Struct, "geo::Shape"));
        // tl at 0x0c, br at 0x14.
        assert_eq!(field(&rect, "tl").offset, 12);
        assert_eq!(field(&rect, "br").offset, 20);
        assert_eq!(field(&rect, "tl").ty, named(DefKind::Struct, "geo::Point"));
        let shape = ty(d, DefKind::Struct, "geo::Shape");
        assert_eq!(shape.size, Some(16));
        assert_eq!(field(&shape, "id").offset, 8);
        assert!(
            shape.fields.iter().all(|f| f.name != "count"),
            "static member skipped"
        );
        let kind = ty(d, DefKind::Enum, "geo::Kind");
        assert_eq!(kind.enumerators, vec![("A".into(), 1), ("B".into(), 250)]);
        assert_eq!(
            kind.target,
            Some(base("unsigned char", 1, Encoding::UnsignedChar))
        );
        let bits = ty(d, DefKind::Struct, "Bits");
        assert_eq!(field(&bits, "flag").bits, Some((0, 1)));
        assert_eq!(field(&bits, "mode").bits, Some((1, 3)));
        assert_eq!(field(&bits, "big").bits, Some((4, 33)));
        assert_eq!(field(&bits, "flag").ty, base("bool", 1, Encoding::Bool));
        ty(d, DefKind::Struct, "(anonymous namespace)::Hidden");
        assert!(
            d.types.iter().all(|t| !t.declaration_only),
            "declarations replaced by definitions"
        );
        let area = func(d, "geo::Rect::area");
        assert_eq!(area.linkage_name.as_deref(), Some("_ZNK3geo4Rect4areaEv"));
        assert_eq!(area.signature.ret, Some(base("double", 8, Encoding::Float)));
        assert_eq!(area.params[0].name, "this");
        let helper = func(d, "geo::detail::helper");
        assert!(helper.external);
        func(d, "geo::Shape::~Shape");
        func(d, "geo::Rect::Rect");
        func(d, "maxof<double>");
        let g = |n: &str| {
            d.globals
                .iter()
                .find(|g| g.name == n)
                .unwrap_or_else(|| panic!("no global {n}"))
        };
        assert_eq!(g("g_rect").ty, named(DefKind::Struct, "geo::Rect"));
        assert_eq!(
            g("ref_counter").ty,
            Ty::Pointer {
                to: Box::new(int()),
                size: 8,
                reference: true
            }
        );
        assert_eq!(
            g("g_null").ty,
            base("decltype(nullptr)", 8, Encoding::Unsigned)
        );
        assert!(matches!(g("g_pm").ty, Ty::Unknown { .. }));
        assert_eq!(
            g("(anonymous namespace)::hidden_obj").ty,
            named(DefKind::Struct, "(anonymous namespace)::Hidden")
        );
        let count = g("geo::Shape::count");
        assert_eq!(count.linkage_name.as_deref(), Some("_ZN3geo5Shape5countE"));
    }

    #[test]
    fn cpp_namespaces_classes_and_type_units() {
        let d = load("cpp_gcc_dwarf5_O0.debug");
        assert_eq!((d.units, d.version), (1, 5));
        check_cpp(&d);
        // DWARF 4 .debug_types (6 type units + 1 compile unit).
        let d = load("cpp_gcc_dwarf4_types.debug");
        assert_eq!((d.units, d.version), (7, 4));
        check_cpp(&d);
        // DWARF 5 type units in .debug_info, referenced by DW_FORM_ref_sig8.
        let d = load("cpp_clang_dwarf5_types.debug");
        assert_eq!((d.units, d.version), (5, 5));
        check_cpp(&d);
    }

    #[test]
    fn hot_cold_split_ranges() {
        // work: DW_AT_ranges [0x11f0, 0x1204) [0x10a4, 0x10ef) (the second
        // is work.cold) in .debug_ranges (DWARF 4) and .debug_rnglists
        // (DWARF 5); the entry is the first range listed.
        for n in ["ranges_gcc_dwarf4_O2.debug", "ranges_gcc_dwarf5_O2.debug"] {
            let d = load(n);
            assert!(!d.is_partial(), "{n}: {:?}", d.problems);
            let w = func(&d, "work");
            assert_eq!((w.low, w.high), (0x11f0, Some(0x1204)), "{n}");
            assert_eq!(w.params.len(), 2);
            let r = func(&d, "report");
            assert!(r.low != 0 && r.high.is_some());
        }
    }

    #[test]
    fn registers() {
        assert_eq!(register_name(Arch::X86_64, 5), Some("rdi"));
        assert_eq!(register_name(Arch::X86_64, 16), Some("rip"));
        assert_eq!(register_name(Arch::X86_64, 32), Some("xmm15"));
        assert_eq!(register_name(Arch::X86_64, 33), None);
        assert_eq!(register_name(Arch::X86, 1), Some("ecx"));
        assert_eq!(register_name(Arch::X86, 7), Some("edi"));
        assert_eq!(register_name(Arch::Aarch64, 29), Some("x29"));
        assert_eq!(register_name(Arch::Aarch64, 31), Some("sp"));
        assert_eq!(register_name(Arch::Aarch64, 95), Some("v31"));
        assert_eq!(register_name(Arch::Aarch64, 32), None);
        assert_eq!(register_name(Arch::Arm, 15), Some("r15"));
        assert_eq!(register_name(Arch::Other, 0), None);
    }

    #[test]
    fn leb128() {
        let u = |b: &[u8]| Rd::new(b, 0, true).uleb();
        let s = |b: &[u8]| Rd::new(b, 0, true).sleb();
        assert_eq!(u(&[0x7f]), Ok(127));
        assert_eq!(u(&[0xe5, 0x8e, 0x26]), Ok(624485));
        assert_eq!(
            u(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]),
            Ok(u64::MAX)
        );
        assert!(u(&[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]).is_err());
        assert!(u(&[0x80; 11]).is_err());
        assert!(u(&[0x80, 0x80]).is_err());
        assert_eq!(s(&[0x7f]), Ok(-1));
        assert_eq!(s(&[0xc0, 0xbb, 0x78]), Ok(-123456));
        assert_eq!(
            s(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x7f]),
            Ok(i64::MIN)
        );
        assert!(s(&[0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x10]).is_err());
    }

    // -----------------------------------------------------------------------
    // Synthetic and malformed input

    fn leb(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }

    /// Abbreviations used by the synthetic units (codes 1..).
    fn abbrevs() -> Vec<u8> {
        let table: &[(u64, u16, bool, &[(u16, u16)])] = &[
            (1, tag::COMPILE_UNIT, true, &[(at::NAME, form::STRING)]),
            (
                2,
                tag::BASE_TYPE,
                false,
                &[
                    (at::NAME, form::STRING),
                    (at::BYTE_SIZE, form::DATA1),
                    (at::ENCODING, form::DATA1),
                ],
            ),
            (3, tag::POINTER_TYPE, false, &[(at::TYPE, form::REF4)]),
            (
                4,
                tag::STRUCTURE_TYPE,
                true,
                &[(at::NAME, form::STRING), (at::BYTE_SIZE, form::DATA1)],
            ),
            (
                5,
                tag::MEMBER,
                false,
                &[
                    (at::NAME, form::STRING),
                    (at::TYPE, form::REF4),
                    (at::DATA_MEMBER_LOCATION, form::DATA1),
                ],
            ),
            (
                6,
                tag::TYPEDEF,
                false,
                &[(at::NAME, form::STRING), (at::TYPE, form::REF4)],
            ),
            (
                7,
                tag::SUBPROGRAM,
                true,
                &[
                    (at::NAME, form::STRING),
                    (at::LOW_PC, form::ADDR),
                    (at::HIGH_PC, form::DATA4),
                    (at::TYPE, form::REF4),
                    (at::FRAME_BASE, form::EXPRLOC),
                ],
            ),
            (
                8,
                tag::FORMAL_PARAMETER,
                false,
                &[
                    (at::NAME, form::STRING),
                    (at::TYPE, form::REF4),
                    (at::LOCATION, form::EXPRLOC),
                ],
            ),
            (9, tag::LEXICAL_BLOCK, true, &[]),
            (
                10,
                tag::VARIABLE,
                false,
                &[
                    (at::NAME, form::STRING),
                    (at::TYPE, form::REF4),
                    (at::LOCATION, form::EXPRLOC),
                ],
            ),
            (11, tag::CONST_TYPE, false, &[(at::TYPE, form::REF4)]),
            (12, tag::ARRAY_TYPE, true, &[(at::TYPE, form::REF4)]),
            (13, tag::SUBRANGE_TYPE, false, &[(at::COUNT, form::UDATA)]),
            (14, tag::SUBROUTINE_TYPE, true, &[(at::TYPE, form::REF4)]),
            (15, tag::FORMAL_PARAMETER, false, &[(at::TYPE, form::REF4)]),
        ];
        let mut out = Vec::new();
        for (code, tg, ch, attrs) in table {
            leb(*code, &mut out);
            leb(*tg as u64, &mut out);
            out.push(*ch as u8);
            for (n, f) in *attrs {
                leb(*n as u64, &mut out);
                leb(*f as u64, &mut out);
            }
            out.extend([0, 0]);
        }
        out.push(0);
        out
    }

    /// A DWARF 4, 32-bit, 8-byte-address unit around `body` (DIEs after
    /// the 11-byte header).
    fn unit(body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(((7 + body.len()) as u32).to_le_bytes());
        out.extend(4u16.to_le_bytes());
        out.extend(0u32.to_le_bytes());
        out.push(8);
        out.extend(body);
        out
    }

    fn s(text: &str, out: &mut Vec<u8>) {
        out.extend(text.as_bytes());
        out.push(0);
    }

    fn r4(off: u32, out: &mut Vec<u8>) {
        out.extend(off.to_le_bytes());
    }

    fn read_synthetic(info: &[u8], abbrev: &[u8], limits: &DebugLimits) -> DebugInfo {
        let sec = Sections {
            info: Some(info),
            abbrev: Some(abbrev),
            ..Default::default()
        };
        read(&sec, true, Arch::X86_64, limits)
    }

    /// A small valid unit: int, a struct with a pointer to itself, a
    /// function with a parameter, a local in a block and a static local.
    fn small_unit() -> Vec<u8> {
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        let int_off = 11 + b.len() as u32;
        b.push(2);
        s("int", &mut b);
        b.extend([4, 5]);
        let st_off = 11 + b.len() as u32;
        b.push(4);
        s("S", &mut b);
        b.push(16);
        b.push(5);
        s("next", &mut b);
        let ptr_field = b.len();
        r4(0, &mut b);
        b.push(0);
        b.push(5);
        s("v", &mut b);
        r4(int_off, &mut b);
        b.push(8);
        b.push(0);
        let ptr_off = 11 + b.len() as u32;
        b[ptr_field..ptr_field + 4].copy_from_slice(&ptr_off.to_le_bytes());
        b.push(3);
        r4(st_off, &mut b);
        b.push(7);
        s("f", &mut b);
        b.extend(0x1000u64.to_le_bytes());
        b.extend(0x20u32.to_le_bytes());
        r4(int_off, &mut b);
        b.extend([1, 0x56]); // DW_OP_reg6 (rbp)
        b.push(8);
        s("p", &mut b);
        r4(ptr_off, &mut b);
        b.extend([2, 0x91, 0x70]); // DW_OP_fbreg -16
        b.push(9);
        b.push(10);
        s("x", &mut b);
        r4(int_off, &mut b);
        b.extend([2, 0x55, 0]); // two ops: complex
        b.push(0);
        b.push(10);
        s("st", &mut b);
        r4(int_off, &mut b);
        b.push(9);
        b.push(op::ADDR);
        b.extend(0x5000u64.to_le_bytes());
        b.push(0); // end of f
        b.push(0); // end of unit
        unit(&b)
    }

    #[test]
    fn synthetic_unit() {
        let info = small_unit();
        let d = read_synthetic(&info, &abbrevs(), &DebugLimits::default());
        assert!(!d.is_partial(), "{:?}", d.problems);
        let st = ty(&d, DefKind::Struct, "S");
        assert_eq!(field(&st, "next").ty, ptr(named(DefKind::Struct, "S")));
        assert_eq!(field(&st, "v").offset, 8);
        let f = func(&d, "f");
        assert_eq!((f.low, f.high), (0x1000, Some(0x1020)));
        assert_eq!(f.params[0].location, frame("rbp", -16));
        assert_eq!(
            f.locals[0].location,
            Location::Complex {
                what: "DW_OP_reg expression".into()
            }
        );
        assert_eq!(f.locals[1].location, Location::Static { address: 0x5000 });
    }

    #[test]
    fn every_prefix_of_a_unit() {
        let info = small_unit();
        let ab = abbrevs();
        for n in 0..info.len() {
            let d = read_synthetic(&info[..n], &ab, &DebugLimits::default());
            if n > 0 {
                assert!(d.is_partial(), "prefix {n}");
            }
        }
        for n in 0..ab.len() {
            let _ = read_synthetic(&info, &ab[..n], &DebugLimits::default());
        }
        // Every prefix of every section of a real DWARF 5 file.
        let e = fixture("c_clang_dwarf5_O0.debug");
        let full = e.sections();
        let lim = DebugLimits::default();
        let info = full.info.unwrap();
        for n in (0..info.len()).step_by(3) {
            let _ = read(
                &Sections {
                    info: Some(&info[..n]),
                    ..full
                },
                true,
                Arch::X86_64,
                &lim,
            );
        }
        for (i, sec) in [
            full.abbrev,
            full.str_offsets,
            full.addr,
            full.rnglists,
            full.str,
        ]
        .iter()
        .enumerate()
        {
            let Some(b) = sec else { continue };
            for n in (0..b.len()).step_by(7) {
                let mut s = full;
                let cut = Some(&b[..n]);
                match i {
                    0 => s.abbrev = cut,
                    1 => s.str_offsets = cut,
                    2 => s.addr = cut,
                    3 => s.rnglists = cut,
                    _ => s.str = cut,
                }
                let _ = read(&s, true, Arch::X86_64, &lim);
            }
        }
    }

    #[test]
    fn self_referencing_types() {
        // const_type whose DW_AT_type is itself; pointer to itself; a
        // typedef to itself.
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        let c_off = 11 + b.len() as u32;
        b.push(11);
        r4(c_off, &mut b);
        let p_off = 11 + b.len() as u32;
        b.push(3);
        r4(p_off, &mut b);
        let t_off = 11 + b.len() as u32;
        b.push(6);
        s("T", &mut b);
        r4(t_off, &mut b);
        let a_off = 11 + b.len() as u32;
        b.push(12);
        r4(a_off, &mut b);
        b.push(13);
        leb(3, &mut b);
        b.push(0);
        for (name, off) in [
            ("c", c_off),
            ("p", p_off),
            ("t", t_off),
            ("a", a_off),
            ("bad", 0xffff),
        ] {
            b.push(10);
            s(name, &mut b);
            r4(off, &mut b);
            b.push(9);
            b.push(op::ADDR);
            b.extend(0x9000u64.to_le_bytes());
        }
        b.push(0);
        let info = unit(&b);
        let d = read_synthetic(&info, &abbrevs(), &DebugLimits::default());
        let g = |n: &str| d.globals.iter().find(|g| g.name == n).unwrap().ty.clone();
        assert!(matches!(g("c"), Ty::Qualified { .. }));
        assert!(matches!(g("p"), Ty::Pointer { .. }));
        assert_eq!(g("t"), named(DefKind::Typedef, "T"));
        assert!(matches!(
            ty(&d, DefKind::Typedef, "T").target,
            Some(Ty::Named { .. })
        ));
        assert!(matches!(g("a"), Ty::Array { .. }));
        assert!(matches!(g("bad"), Ty::Unknown { .. }));
    }

    #[test]
    fn shared_subtrees_do_not_blow_up() {
        // T0 = int (T1, T1, T1, T1), T1 = int (T2, ...), ... 30 levels: a
        // DAG of 30 DIEs that expands to 4^30 nodes.
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        let int_off = 11 + b.len() as u32;
        b.push(2);
        s("int", &mut b);
        b.extend([4, 5]);
        let levels = 30u32;
        // Each level: abbrev 14 + ref4 (5 bytes), 4 params (5 bytes each), null.
        let first = 11 + b.len() as u32;
        let size = 5 + 4 * 5 + 1;
        for i in 0..levels {
            b.push(14);
            r4(int_off, &mut b);
            let next = if i + 1 < levels {
                first + (i + 1) * size
            } else {
                int_off
            };
            for _ in 0..4 {
                b.push(15);
                r4(next, &mut b);
            }
            b.push(0);
        }
        b.push(10);
        s("g", &mut b);
        r4(first, &mut b);
        b.push(9);
        b.push(op::ADDR);
        b.extend(0x9000u64.to_le_bytes());
        b.push(0);
        let t = std::time::Instant::now();
        let d = read_synthetic(&unit(&b), &abbrevs(), &DebugLimits::default());
        assert!(t.elapsed().as_secs() < 5);
        let g = &d.globals[0];
        assert!(ty_nodes(&g.ty) <= 4 * MAX_TY_NODES, "{}", ty_nodes(&g.ty));
        assert!(format!("{:?}", g.ty).contains("type too large"));
    }

    #[test]
    fn deep_nesting_and_bad_headers() {
        let ab = abbrevs();
        // 300 nested lexical blocks inside a function.
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        b.push(7);
        s("f", &mut b);
        b.extend(0x1000u64.to_le_bytes());
        b.extend(4u32.to_le_bytes());
        r4(0, &mut b);
        b.extend([1, 0x56]);
        b.extend([9u8; 300]);
        b.extend([0u8; 302]);
        let d = read_synthetic(&unit(&b), &ab, &DebugLimits::default());
        assert_eq!(d.units_failed, 1);
        assert!(
            d.problems.iter().any(|p| p.contains("nesting")),
            "{:?}",
            d.problems
        );

        // Unit length past the end.
        let mut info = small_unit();
        info[0..4].copy_from_slice(&0x7fff_0000u32.to_le_bytes());
        let d = read_synthetic(&info, &ab, &DebugLimits::default());
        assert!(d.truncated && d.units_failed == 1);
        // Reserved length, 64-bit length past the end, bad version, bad address size.
        for patch in [
            vec![0xf0, 0xff, 0xff, 0xff],
            vec![
                0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f,
            ],
        ] {
            let mut info = small_unit();
            info[..patch.len()].copy_from_slice(&patch);
            let d = read_synthetic(&info, &ab, &DebugLimits::default());
            assert!(d.is_partial());
        }
        let mut info = small_unit();
        info[4] = 9;
        let mut two = info.clone();
        two.extend(small_unit());
        let d = read_synthetic(&two, &ab, &DebugLimits::default());
        assert_eq!(
            (d.units, d.units_failed),
            (1, 1),
            "bad version skipped, next unit read"
        );
        assert_eq!(d.functions.len(), 1);
        let mut info = small_unit();
        info[10] = 3;
        assert_eq!(
            read_synthetic(&info, &ab, &DebugLimits::default()).units_failed,
            1
        );

        // Unknown abbreviation code, and a huge LEB128 code.
        let mut info = small_unit();
        info[11] = 0x7e;
        let d = read_synthetic(&info, &ab, &DebugLimits::default());
        assert_eq!(d.units_failed, 1);
        let mut body = vec![0x80u8; 12];
        body.push(1);
        let d = read_synthetic(&unit(&body), &ab, &DebugLimits::default());
        assert_eq!(d.units_failed, 1);
        // Abbreviation offset past the end.
        let mut info = small_unit();
        info[6..10].copy_from_slice(&0x1000u32.to_le_bytes());
        assert_eq!(
            read_synthetic(&info, &ab, &DebugLimits::default()).units_failed,
            1
        );
        // An abbreviation with too many attributes.
        let mut big = vec![1u8, 0x11, 1];
        for _ in 0..300 {
            big.extend([3, 8]);
        }
        big.extend([0, 0, 0]);
        assert_eq!(
            read_synthetic(&small_unit(), &big, &DebugLimits::default()).units_failed,
            1
        );
        // Missing sections.
        let d = read(
            &Sections::default(),
            true,
            Arch::X86_64,
            &DebugLimits::default(),
        );
        assert!(d.is_partial());
    }

    #[test]
    fn limits_are_honoured() {
        let lim = DebugLimits {
            max_items: 3,
            ..DebugLimits::default()
        };
        let d = load_with("c_gcc_dwarf4_O0.elf", &lim);
        assert!(d.truncated);
        assert!(d.types.len() + d.functions.len() + d.globals.len() <= 3);
        let lim = DebugLimits {
            max_records: 50,
            ..DebugLimits::default()
        };
        let d = load_with("c_gcc_dwarf4_O0.elf", &lim);
        assert!(d.truncated);
        let lim = DebugLimits {
            max_variables_per_function: 1,
            ..DebugLimits::default()
        };
        let d = load_with("c_gcc_dwarf4_O0.elf", &lim);
        assert!(
            d.functions
                .iter()
                .all(|f| f.params.len() + f.locals.len() <= 1)
        );
        assert!(d.problem_count > 0);
        let lim = DebugLimits {
            max_section_bytes: 100,
            ..DebugLimits::default()
        };
        let d = load_with("c_gcc_dwarf4_O0.elf", &lim);
        assert!(d.truncated);
    }

    fn load_with(name: &str, lim: &DebugLimits) -> DebugInfo {
        let e = fixture(name);
        read(&e.sections(), e.le, e.arch(), lim)
    }

    #[test]
    fn random_mutations_never_panic() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let lim = DebugLimits {
            max_records: 200_000,
            ..DebugLimits::default()
        };
        for name in [
            "c_clang_dwarf5_O0.debug",
            "cpp_gcc_dwarf4_types.debug",
            "c_gcc_dwarf5_O2.debug",
            "cpp_clang_dwarf5_types.debug",
        ] {
            let e = fixture(name);
            let base = e.sections();
            let info0 = base.info.unwrap().to_vec();
            let abbrev0 = base.abbrev.unwrap().to_vec();
            let types0 = base.types.map(|t| t.to_vec());
            for i in 0..1500 {
                let mut info = info0.clone();
                let mut abbrev = abbrev0.clone();
                let mut types = types0.clone();
                let flips = 1 + (next() % 8) as usize;
                for _ in 0..flips {
                    let r = next();
                    let target = match (r >> 60) % 4 {
                        0 => &mut abbrev,
                        1 if types.is_some() => types.as_mut().unwrap(),
                        _ => &mut info,
                    };
                    if target.is_empty() {
                        continue;
                    }
                    let at = (r as usize >> 8) % target.len();
                    target[at] = match r % 4 {
                        0 => 0xff,
                        1 => 0,
                        _ => (r >> 32) as u8,
                    };
                }
                let s = Sections {
                    info: Some(&info),
                    abbrev: Some(&abbrev),
                    types: types.as_deref(),
                    ..base
                };
                let d = read(&s, e.le, e.arch(), &lim);
                assert!(
                    d.problems.len() <= crate::types::model::MAX_PROBLEMS,
                    "{name} mutation {i}"
                );
            }
        }
    }

    /// Every fixture reads completely; with `--nocapture` this prints what
    /// was read, for comparing with `llvm-dwarfdump`.
    #[test]
    fn every_fixture_reads_completely() {
        for n in ALL {
            let d = load(n);
            assert!(!d.is_partial() && d.units > 0, "{n}: {:?}", d.problems);
            println!(
                "== {n}: v{} units {} failed {} problems {:?} truncated {}",
                d.version, d.units, d.units_failed, d.problems, d.truncated
            );
            for t in &d.types {
                println!(
                    "  type {:?} {} size {:?} align {:?} decl {} anon {} target {:?}",
                    t.kind, t.name, t.size, t.align, t.declaration_only, t.anonymous, t.target
                );
                for f in &t.fields {
                    println!("    {} @{} {:?} : {:?}", f.name, f.offset, f.bits, f.ty);
                }
                if !t.enumerators.is_empty() {
                    println!("    enumerators {:?}", t.enumerators);
                }
            }
            for f in &d.functions {
                println!(
                    "  fn {} ({:?}) {:#x}..{:x?} ext {} ret {:?} variadic {} cc {:?}",
                    f.name,
                    f.linkage_name,
                    f.low,
                    f.high,
                    f.external,
                    f.signature.ret,
                    f.signature.variadic,
                    f.signature.calling_convention
                );
                for v in &f.params {
                    println!("    param {} {:?} : {:?}", v.name, v.location, v.ty);
                }
                for v in &f.locals {
                    println!("    local {} {:?} : {:?}", v.name, v.location, v.ty);
                }
            }
            for g in &d.globals {
                println!(
                    "  global {} ({:?}) {:#x} : {:?}",
                    g.name, g.linkage_name, g.address, g.ty
                );
            }
        }
    }

    // ---- security review 2026-12-02 ----

    /// `abbrevs()` plus 16: a structure type with no attributes and no
    /// children (a one-byte DIE).
    fn abbrevs_with_bare_struct() -> Vec<u8> {
        let mut out = abbrevs();
        assert_eq!(out.pop(), Some(0));
        leb(16, &mut out);
        leb(tag::STRUCTURE_TYPE as u64, &mut out);
        out.extend([0, 0, 0]);
        out.push(0);
        out
    }

    /// Security review H8: a unit of one-byte, attribute-less structure
    /// DIEs. Each became a raw definition held until the unit was resolved,
    /// bounded only by the DIE limit (50 million, about 136 bytes each).
    /// The unit is now cut at the item limit (at least 65,536) and the
    /// result says so; the next unit is still read.
    #[test]
    fn one_byte_definition_dies_stop_at_the_unit_item_bound() {
        let ab = abbrevs_with_bare_struct();
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        b.extend(vec![16u8; 100_000]);
        b.push(0);
        let info = unit(&b);
        let lim = DebugLimits {
            max_items: 1000,
            ..DebugLimits::default()
        };
        let d = read_synthetic(&info, &ab, &lim);
        assert!(d.truncated);
        assert!(
            d.problems
                .iter()
                .any(|p| p
                    .contains("more than 65536 definitions, functions and globals in one unit")),
            "{:?}",
            d.problems
        );
        // Identical anonymous definitions merge into one when resolved.
        assert!(d.types.len() <= 1000, "{}", d.types.len());

        // A unit under the bound is not cut by it.
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        b.extend(vec![16u8; 60_000]);
        b.push(0);
        let d = read_synthetic(&unit(&b), &ab, &DebugLimits::default());
        assert!(!d.truncated, "{:?}", d.problems);
        assert!(
            !d.problems.iter().any(|p| p.contains("in one unit")),
            "{:?}",
            d.problems
        );
    }

    /// Security review M7: a type whose expansion was cut is not memoised,
    /// so each reference expands it again; an array type also walks its
    /// children every time (up to 4,096, and 65,536 skipped descendants).
    /// 3,000 globals of one array type with 4,000 children and an element
    /// type nested too deep: 12 million DIE parses for a 60 KB unit before
    /// the walk was charged to the unit's type budget. Now the budget ends
    /// the expansion and the result says so.
    #[test]
    fn child_walks_of_cut_types_are_charged_to_the_unit_budget() {
        let ab = abbrevs_with_bare_struct();
        let mut b = Vec::new();
        b.push(1);
        s("t.c", &mut b);
        let int_off = 11 + b.len() as u32;
        b.push(2);
        s("int", &mut b);
        b.extend([4, 5]);
        // 40 const qualifiers in a chain: deeper than MAX_TYPE_DEPTH.
        let chain = 11 + b.len() as u32;
        for i in 0..40u32 {
            b.push(11);
            r4(
                if i + 1 < 40 {
                    chain + (i + 1) * 5
                } else {
                    int_off
                },
                &mut b,
            );
        }
        let array = 11 + b.len() as u32;
        b.push(12);
        r4(chain, &mut b);
        b.extend(vec![16u8; 4000]);
        b.push(0);
        let globals = 3000u64;
        for i in 0..globals {
            b.push(10);
            s(&format!("g{i}"), &mut b);
            r4(array, &mut b);
            b.push(9);
            b.push(op::ADDR);
            b.extend((0x9000 + i * 8).to_le_bytes());
        }
        b.push(0);
        let info = unit(&b);
        let budget = info.len() * 16 + (1 << 16);
        let t = std::time::Instant::now();
        let d = read_synthetic(&info, &ab, &DebugLimits::default());
        assert!(t.elapsed().as_secs() < 20, "{:?}", t.elapsed());
        assert_eq!(d.globals.len(), globals as usize);
        assert!(
            d.problems
                .iter()
                .any(|p| p.contains("type node bound of a unit")),
            "{:?}",
            d.problems
        );
        // Each expansion costs the 4,000 children and the chain; the budget
        // allows this many before later globals are `type too large`.
        let expanded = d
            .globals
            .iter()
            .filter(|g| !format!("{:?}", g.ty).contains("type too large"))
            .count();
        assert!(
            (1..=budget / 4000 + 1).contains(&expanded),
            "{expanded} expansions inside a budget of {budget}"
        );
    }
}
