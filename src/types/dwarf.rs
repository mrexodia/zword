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

use crate::elf_rel::dwarf::{Place, Places, Relocated};
use crate::types::model::{
    CompileUnit, DebugInfo, DebugLimits, DefKind, Encoding, Field, Function, Global, Location,
    MAX_MEMBERS, MAX_NAME_BYTES, MAX_TYPE_DEPTH, NOT_PASSED, Passed, Signature, Ty, TypeDef,
    Variable,
};
use std::{
    cell::Cell,
    collections::{HashMap, HashSet},
    ops::Range,
};

/// The function symbols of the file whose DWARF is read.
pub trait FunctionSymbols: std::fmt::Debug {
    /// Whether a function symbol of exactly this name is at `address`.
    fn has(&self, address: u64, name: &str) -> bool;
}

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
    /// Location lists of DWARF 2 to 4, and of DWARF 5.
    pub loc: Option<&'a [u8]>,
    pub loclists: Option<&'a [u8]>,
    /// DWARF 4 `.debug_types`.
    pub types: Option<&'a [u8]>,
    /// `.debug_line` (for CU source-file tables and `DW_AT_decl_file`).
    pub line: Option<&'a [u8]>,
    /// For a relocatable object: what relocating these sections did to them.
    pub relocated: Option<&'a Relocated>,
    /// The symbols, to find the entry of a function with code in several
    /// places.
    pub symbols: Option<&'a dyn FunctionSymbols>,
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
/// Entries of a location list read to find the one at a function's entry,
/// which compilers list first.
const MAX_LOCATIONS: usize = 64;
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
    pub const VARIANT: u16 = 0x19;
    pub const TEMPLATE_TYPE_PARAMETER: u16 = 0x2f;
    pub const VARIANT_PART: u16 = 0x33;
    pub const VARIABLE: u16 = 0x34;
    pub const VOLATILE_TYPE: u16 = 0x35;
    pub const RESTRICT_TYPE: u16 = 0x37;
    pub const NAMESPACE: u16 = 0x39;
    pub const UNSPECIFIED_TYPE: u16 = 0x3b;
    pub const IMPORTED_UNIT: u16 = 0x3d;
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
    pub const LANGUAGE: u16 = 0x13;
    pub const PROTOTYPED: u16 = 0x27;
    pub const ARTIFICIAL: u16 = 0x34;
    pub const VIRTUALITY: u16 = 0x4c;
    pub const DELETED: u16 = 0x8a;
    pub const DEFAULTED: u16 = 0x8b;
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
    pub const VARIABLE_PARAMETER: u16 = 0x4b;
    pub const VTABLE_ELEM_LOCATION: u16 = 0x4d;
    pub const ENTRY_PC: u16 = 0x52;
    pub const RANGES: u16 = 0x55;
    pub const DATA_BIT_OFFSET: u16 = 0x6b;
    pub const LINKAGE_NAME: u16 = 0x6e;
    pub const SIGNATURE: u16 = 0x69;
    pub const STR_OFFSETS_BASE: u16 = 0x72;
    pub const ADDR_BASE: u16 = 0x73;
    pub const RNGLISTS_BASE: u16 = 0x74;
    pub const LOCLISTS_BASE: u16 = 0x8c;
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
    pub const IMPLICIT_VALUE: u8 = 0x9e;
    pub const STACK_VALUE: u8 = 0x9f;
    pub const IMPLICIT_POINTER: u8 = 0xa0;
    pub const ADDRX: u8 = 0xa1;
    pub const ENTRY_VALUE: u8 = 0xa3;
    pub const CONSTX: u8 = 0xa2;
    pub const GNU_IMPLICIT_POINTER: u8 = 0xf2;
    pub const GNU_ENTRY_VALUE: u8 = 0xf3;
    pub const GNU_PARAMETER_REF: u8 = 0xfa;
    pub const GNU_CONST_INDEX: u8 = 0xfc;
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
    loclists_base: Option<u64>,
    language: Language,
    /// What the unit's range and location lists count from; None when its
    /// relocation is not resolved.
    base: Option<Stated>,
    type_die: Option<u64>,
    signature: Option<u64>,
    /// The offsets of this unit of a relocatable object have no relocations
    /// because a tool resolved them ([`Reader::offsets_stand`]).
    stands: bool,
    /// The first range of a function need not hold its entry
    /// ([`Reader::code_range`]).
    entry_unstated: bool,
    /// The header and root were read; DIEs can be parsed.
    ok: bool,
}

/// The languages whose classes say how they are passed only by what they
/// hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Language {
    /// `members`: a copy constructor or destructor without a mark is the
    /// programmer's.
    Cpp {
        members: bool,
    },
    Rust,
    C,
    /// Go's own compiler: lists the results of a function among its
    /// parameters, and has a calling convention of its own.
    Go,
    /// Another one, or none is stated.
    Other,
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

/// An address-sized number as a section states it.
#[derive(Debug, Clone, Copy)]
struct Stated {
    value: u64,
    /// It is an address: every one in a linked file, and in a relocatable
    /// object one that a relocation placed in the layout.
    placed: bool,
}

#[derive(Debug, Clone, Copy)]
enum Val<'a> {
    U(u64),
    S(i64),
    Addr(u64),
    /// An address-sized number of a relocatable object with no relocation:
    /// no address of its layout.
    Unplaced(u64),
    AddrX(u64),
    Str(&'a [u8]),
    StrX(u64),
    Ref(DieRef),
    Sig(u64),
    Block(&'a [u8]),
    Flag(bool),
    SecOff(u64),
    LocX(u64),
    RngX(u64),
    /// A form whose value lives elsewhere (supplementary file) or is not
    /// used (data16).
    Unavailable,
    /// A relocatable object's value whose relocation was not applied or is
    /// missing.
    Unresolved,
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
    /// The places of a relocatable object's sections; None for a linked file.
    places: Option<SectionPlaces<'a>>,
    /// A name or a type, and an address, that was needed and is not resolved.
    lost_name: Cell<bool>,
    lost_address: Cell<bool>,
    /// An offset other than 0 was read that no relocation wrote.
    offset_stated: Cell<bool>,
    /// [`Reader::disturbed`] was met, or a DIE of a relocatable object that
    /// cannot be read.
    spoiled: Cell<bool>,
    /// Functions left out because nothing states their entry.
    no_entry: Cell<u64>,
}

/// Attributes whose value may be an offset into a section in a data form,
/// before DWARF 4: DW_AT_location, DW_AT_stmt_list, DW_AT_string_length,
/// DW_AT_return_addr, DW_AT_frame_base, DW_AT_macro_info, DW_AT_static_link,
/// DW_AT_use_location and DW_AT_vtable_elem_location. No section they name
/// is read. (DW_AT_data_member_location is a constant in every known file.)
const OFFSET_IN_DATA: [u16; 9] = [0x02, 0x10, 0x19, 0x2a, 0x40, 0x43, 0x48, 0x4a, 0x4d];

/// Whether the attribute `name` in the form `fm` states an offset into a
/// debug section, and into which: None for one that is not read.
fn offset_into(u: &Unit, name: u16, fm: u16) -> Option<Option<&'static str>> {
    match fm {
        form::STRP => return Some(Some(".debug_str")),
        form::LINE_STRP => return Some(Some(".debug_line_str")),
        form::REF_ADDR => return Some(Some(".debug_info")),
        form::SEC_OFFSET | form::DATA4 | form::DATA8 => {}
        _ => return None,
    }
    Some(Some(match name {
        at::RANGES if u.version >= 5 => ".debug_rnglists",
        at::RANGES | at::GNU_RANGES_BASE => ".debug_ranges",
        at::STR_OFFSETS_BASE => ".debug_str_offsets",
        at::ADDR_BASE | at::GNU_ADDR_BASE => ".debug_addr",
        at::RNGLISTS_BASE => ".debug_rnglists",
        at::LOCATION if u.version >= 5 => ".debug_loclists",
        at::LOCATION => ".debug_loc",
        at::LOCLISTS_BASE => ".debug_loclists",
        _ if fm == form::SEC_OFFSET => return Some(None),
        _ => return None,
    }))
}

/// Whether an address is one of the two that linkers write for code they
/// left out.
fn is_no_address(u: &Unit, address: u64) -> bool {
    let last = match u.addr_size {
        8.. => u64::MAX,
        size => (1u64 << (8 * u32::from(size))) - 1,
    };
    address == last || address == last.wrapping_sub(1)
}

/// The base of a unit's table when its relocation is not resolved: every
/// entry lies outside the section.
const NO_BASE: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct SectionPlaces<'a> {
    info: Option<&'a Places>,
    types: Option<&'a Places>,
    str_offsets: Option<&'a Places>,
    addr: Option<&'a Places>,
    ranges: Option<&'a Places>,
    rnglists: Option<&'a Places>,
    loc: Option<&'a Places>,
    loclists: Option<&'a Places>,
}

impl<'a> Reader<'a> {
    /// The places of the section a unit lies in.
    fn unit_places(&self, sect: u8) -> Option<&'a Places> {
        let places = self.places?;
        if sect == SECT_INFO {
            places.info
        } else {
            places.types
        }
    }

    /// Read an address-sized number. None when its relocation is not
    /// resolved.
    fn stated(&self, places: Option<&Places>, r: &mut Rd<'a>, n: usize) -> R<Option<Stated>> {
        let at = r.pos;
        let value = r.un(n)?;
        let Some(places) = places else {
            return Ok(Some(Stated {
                value,
                placed: true,
            }));
        };
        Ok(match places.place(at..r.pos) {
            Place::Address => Some(Stated {
                value,
                placed: true,
            }),
            Place::Plain => Some(Stated {
                value,
                placed: false,
            }),
            Place::Offset(_) | Place::Unresolved => {
                self.lost_address.set(true);
                None
            }
        })
    }

    /// The address `base` + `distance`. In a relocatable object one of the
    /// two is an address and the other is not.
    fn sum(&self, base: Option<Stated>, distance: Stated) -> Option<u64> {
        let base = base.filter(|base| self.places.is_none() || base.placed != distance.placed);
        if base.is_none() {
            self.lost_address.set(true);
        }
        Some(base?.value.wrapping_add(distance.value))
    }

    /// The address of a value that states one by itself.
    fn placed(&self, stated: Option<Stated>) -> Option<u64> {
        match stated {
            Some(Stated {
                value,
                placed: true,
            }) => Some(value),
            _ => {
                self.lost_address.set(true);
                None
            }
        }
    }

    /// Whether an offset into the debug section `into`, read at `range`, is
    /// one: exactly what a relocation wrote and into that section, or one of
    /// a unit whose offsets a tool resolved.
    fn is_offset(
        &self,
        places: &Places,
        u: &Unit,
        range: Range<usize>,
        value: u64,
        into: Option<&'static str>,
    ) -> bool {
        match places.place(range) {
            Place::Offset(target) => into.is_none() || target == into,
            Place::Plain => {
                if value != 0 {
                    self.offset_stated.set(true);
                }
                u.stands
            }
            Place::Address | Place::Unresolved => false,
        }
    }

    /// A relocation names bytes that hold no address and no offset: neither
    /// they nor what follows them can be trusted.
    fn disturbed<T>(&self) -> R<T> {
        self.spoiled.set(true);
        self.lost_name.set(true);
        Err("a relocation names bytes that hold no address and no offset")
    }

    /// What relocation left of the value `val`, which the attribute `name`
    /// has in the form `fm` and which was read from `start` on, for a
    /// relocatable object.
    fn relocated(
        &self,
        places: &Places,
        u: &Unit,
        (name, fm): (u16, u16),
        r: &Rd<'a>,
        start: usize,
        val: Val<'a>,
    ) -> R<Val<'a>> {
        let end = r.pos;
        if start == end {
            // The value stands in the abbreviation.
            return Ok(val);
        }
        let range = start..end;
        if let Some(into) = offset_into(u, name, fm) {
            let raw = Rd::new(r.buf, start, r.le).un(end - start)?;
            let resolved = self.is_offset(places, u, range, raw, into)
                // A string past the end of its section has no name.
                && !(matches!(fm, form::STRP | form::LINE_STRP)
                    && matches!(val, Val::Unavailable));
            return Ok(if resolved { val } else { Val::Unresolved });
        }
        match (fm, val) {
            // The inner form was checked where it was read.
            (form::INDIRECT, _) => {
                let mut inner = Rd::new(r.buf, start, r.le);
                inner.uleb()?;
                if places.disturbed(start..inner.pos) {
                    return self.disturbed();
                }
                Ok(val)
            }
            (_, Val::Addr(value)) => Ok(match places.place(range) {
                Place::Address => val,
                Place::Plain => Val::Unplaced(value),
                Place::Offset(_) | Place::Unresolved => Val::Unresolved,
            }),
            (_, Val::Block(b)) => {
                let body = end - b.len();
                let disturbed = places.disturbed(body..end);
                if places.disturbed(start..body) || disturbed && name == at::DATA_MEMBER_LOCATION {
                    return self.disturbed();
                }
                if b.first() != Some(&op::ADDR) {
                    // A row over the operation itself: it may have been a
                    // DW_OP_addr. One behind it states another value, such
                    // as the offset of a thread-local variable.
                    return Ok(if disturbed && places.disturbed(body..body + 1) {
                        Val::Unresolved
                    } else if disturbed {
                        Val::Unavailable
                    } else {
                        val
                    });
                }
                // Only a lone DW_OP_addr is read as an address.
                let first = body + 1;
                let last = (first + u.addr_size as usize).min(end);
                let address = first < last
                    && places.place(first..last) == Place::Address
                    && !places.disturbed(body..first)
                    && !places.disturbed(last..end);
                Ok(if address { val } else { Val::Unresolved })
            }
            _ if u.version < 4
                && matches!(fm, form::DATA4 | form::DATA8)
                && OFFSET_IN_DATA.contains(&name) =>
            {
                Ok(match places.place(range) {
                    Place::Plain | Place::Offset(_) => val,
                    Place::Address | Place::Unresolved => Val::Unresolved,
                })
            }
            _ if places.disturbed(start..end) => self.disturbed(),
            _ => Ok(val),
        }
    }

    /// Whether the unit `u` has offsets into debug sections that a tool
    /// resolved without leaving a relocation. The root names several strings,
    /// and they are not all at offset 0; where relocations are missing for
    /// another reason, an assembler left zeros. (With `SHT_REL` it left the
    /// offsets themselves, which are then right.)
    fn offsets_stand(&self, u: &Unit) -> bool {
        self.offset_stated.set(false);
        let u = Unit { stands: true, ..*u };
        self.parse_die(&u, u.die_start, &mut Vec::new()).is_ok() && self.offset_stated.get()
    }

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
        (name, fm): (u16, u16),
        implicit: i64,
        indirect: bool,
    ) -> R<Val<'a>> {
        if self.places.is_none() {
            return self.read_stored(u, r, (name, fm), implicit, indirect);
        }
        let start = r.pos;
        let stored = self.read_stored(u, r, (name, fm), implicit, indirect)?;
        let Some(places) = self.unit_places(u.sect) else {
            return Ok(stored);
        };
        let val = self.relocated(places, u, (name, fm), r, start, stored)?;
        if let Val::Unresolved = val {
            match stored {
                // An expression counts where it is used.
                Val::Block(_) | Val::Unresolved => {}
                Val::Addr(_) => self.lost_address.set(true),
                _ if matches!(
                    name,
                    at::RANGES
                        | at::ADDR_BASE
                        | at::RNGLISTS_BASE
                        | at::GNU_ADDR_BASE
                        | at::GNU_RANGES_BASE
                ) =>
                {
                    self.lost_address.set(true)
                }
                _ => self.lost_name.set(true),
            }
        }
        Ok(val)
    }

    /// The value of a form as the section holds it.
    fn read_stored(
        &self,
        u: &Unit,
        r: &mut Rd<'a>,
        (name, fm): (u16, u16),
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
                return self.read_form(u, r, (name, f), 0, true);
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
        let read = self.read_die(u, pos, out);
        if read.is_err() && self.unit_places(u.sect).is_some() {
            // A relocation may have written what cannot be read, such as a
            // length, and then what stands before it may lack a parameter.
            self.spoiled.set(true);
            self.lost_name.set(true);
        }
        read
    }

    fn read_die(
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
        if let Some(places) = self.unit_places(u.sect)
            && places.disturbed(pos..r.pos)
        {
            return self.disturbed();
        }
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
            let val = self.read_form(u, &mut r, (sp.name, sp.form), sp.implicit, false)?;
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
                let at = usize::try_from(off).ok()?;
                let mut r = Rd::new(sec, at, self.le);
                let so = r.offset(u.dwarf64).ok()?;
                let resolved = self
                    .places
                    .and_then(|places| places.str_offsets)
                    .is_none_or(|places| {
                        self.is_offset(places, u, at..r.pos, so, Some(".debug_str"))
                    });
                if !resolved {
                    self.lost_name.set(true);
                    return None;
                }
                cstr_at(self.s.str, so)
            }
            _ => None,
        }
    }

    fn name(&self, u: &Unit, attrs: &[Attr<'a>], at_name: u16) -> Option<String> {
        let a = find(attrs, at_name)?;
        self.string(u, a.val).map(name_string)
    }

    /// Entry `i` of the unit's address table.
    fn addr_stated(&self, u: &Unit, i: u64) -> Option<Stated> {
        let sec = self.s.addr?;
        let base = u.addr_base.unwrap_or(if u.dwarf64 { 16 } else { 8 });
        let off = base.checked_add(i.checked_mul(u.addr_size as u64)?)?;
        let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
        let places = self.places.and_then(|places| places.addr);
        self.stated(places, &mut r, u.addr_size as usize).ok()?
    }

    fn addr_index(&self, u: &Unit, i: u64) -> Option<u64> {
        let stated = self.addr_stated(u, i)?;
        self.placed(Some(stated))
    }

    fn address(&self, u: &Unit, v: Val<'a>) -> Option<u64> {
        match v {
            Val::Addr(a) => Some(a),
            Val::AddrX(i) => self.addr_index(u, i),
            Val::Unplaced(_) | Val::Unresolved => self.placed(None),
            _ => None,
        }
    }

    /// The code range of a DIE: its entry and one past the end of the
    /// contiguous range holding the entry. None when it has no code.
    fn code_range(&self, u: &Unit, attrs: &[Attr<'a>]) -> Option<(u64, Option<u64>)> {
        if let Some(lo) = find(attrs, at::LOW_PC) {
            let low = self.address(u, lo.val)?;
            let high = find(attrs, at::HIGH_PC).and_then(|h| match h.val {
                Val::Addr(_) | Val::AddrX(_) | Val::Unplaced(_) | Val::Unresolved => {
                    self.address(u, h.val)
                }
                Val::U(v) => low.checked_add(v),
                Val::S(v) => u64::try_from(v).ok().and_then(|v| low.checked_add(v)),
                _ => None,
            });
            return Some((low, high));
        }
        // Non-contiguous code (GCC's hot/cold split): the entry is
        // DW_AT_entry_pc when given, else where the function's symbol is,
        // else the start of the first range listed (as GDB takes it: GCC
        // lists the entry range first, and the cold part usually lies at a
        // lower address). LLVM lists the entry range last, and tools that
        // move code afterwards list it first: without one of the first two
        // such a function gets no address.
        let ra = find(attrs, at::RANGES)?;
        let mut list = self.ranges(u, ra)?;
        list.retain(|(a, b)| b > a);
        let entry = find(attrs, at::ENTRY_PC).and_then(|e| match e.val {
            Val::Addr(_) | Val::AddrX(_) => self.address(u, e.val),
            _ => None,
        });
        let &(low, high) = list.first()?;
        if let Some(e) = entry
            && let Some(&(_, hi)) = list.iter().find(|(a, b)| *a <= e && e < *b)
        {
            return Some((e, Some(hi)));
        }
        if list.len() > 1 {
            if let Some((low, high)) = self.range_of_symbol(u, attrs, &list) {
                return Some((low, Some(high)));
            }
            if u.entry_unstated {
                // A copy the linker left out keeps its DIE. GNU ld writes 0
                // as the address of its parts, lld a number that is none.
                // The other parts then count from such an address.
                let left_out = self.places.is_none()
                    && list
                        .iter()
                        .any(|&(low, _)| low == 0 || is_no_address(u, low));
                if !left_out {
                    self.no_entry.set(self.no_entry.get() + 1);
                }
                return None;
            }
        }
        Some((low, Some(high)))
    }

    /// The one range that starts at the symbol of the function. The parts of
    /// it that are no entry have symbols of other names, such as `name.cold`.
    fn range_of_symbol(
        &self,
        u: &Unit,
        attrs: &[Attr<'a>],
        ranges: &[(u64, u64)],
    ) -> Option<(u64, u64)> {
        let symbols = self.s.symbols?;
        let name = self.symbol_name(u, attrs)?;
        let mut found = ranges.iter().filter(|(low, _)| symbols.has(*low, &name));
        let range = *found.next()?;
        found.next().is_none().then_some(range)
    }

    /// The name of the symbol of a function: its linkage name, or in C its
    /// name, from its DIE or those it completes.
    fn symbol_name(&self, u: &Unit, attrs: &[Attr<'a>]) -> Option<String> {
        let (mut unit, mut attrs) = (*u, attrs.to_vec());
        let mut plain = None;
        for _ in 0..MAX_CHAIN {
            let linkage = self
                .name(&unit, &attrs, at::LINKAGE_NAME)
                .or_else(|| self.name(&unit, &attrs, at::MIPS_LINKAGE_NAME));
            if linkage.is_some() {
                return linkage;
            }
            plain = plain.or_else(|| self.name(&unit, &attrs, at::NAME));
            let Some((next, die)) = ref_of(&attrs, at::SPECIFICATION)
                .or_else(|| ref_of(&attrs, at::ABSTRACT_ORIGIN))
                .and_then(|r| self.resolve_ref(r))
                .and_then(|d| self.die_at(d))
            else {
                break;
            };
            (unit, attrs) = (next, die.attrs);
        }
        plain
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
                    let first = r.pos;
                    let offset = r.offset(u.dwarf64).ok()?;
                    let places = self.places.and_then(|places| places.rnglists);
                    if places.is_some_and(|places| places.disturbed(first..r.pos)) {
                        return self.no_ranges();
                    }
                    base.checked_add(offset)?
                }
                Val::Unresolved => return self.no_ranges(),
                _ => return None,
            };
            self.rnglist(u, sec, off)
        } else {
            let sec = self.s.ranges?;
            let places = self.places.and_then(|places| places.ranges);
            let off = match a.val {
                Val::SecOff(o) | Val::U(o) => o,
                Val::Unresolved => return self.no_ranges(),
                _ => return None,
            };
            let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
            let n = u.addr_size as usize;
            let max = if n >= 8 {
                u64::MAX
            } else {
                (1u64 << (8 * n)) - 1
            };
            let mut base = u.base;
            let mut out = Vec::new();
            for _ in 0..MAX_RANGES {
                let a = self.stated(places, &mut r, n).ok()??;
                let b = self.stated(places, &mut r, n).ok()??;
                if a.value == 0 && b.value == 0 {
                    break;
                }
                if a.value == max {
                    base = Some(b);
                    continue;
                }
                out.push((self.sum(base, a)?, self.sum(base, b)?));
            }
            Some(out)
        }
    }

    /// The range list of a function whose place is not resolved.
    fn no_ranges(&self) -> Option<Vec<(u64, u64)>> {
        self.lost_address.set(true);
        None
    }

    fn rnglist(&self, u: &Unit, sec: &'a [u8], off: u64) -> Option<Vec<(u64, u64)>> {
        let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
        let n = u.addr_size as usize;
        let places = self.places.and_then(|places| places.rnglists);
        let mut base = u.base;
        let mut out = Vec::new();
        for _ in 0..MAX_RANGES {
            let at = r.pos;
            let kind = r.u8().ok()?;
            if let Some(places) = places {
                // The kind and the LEB128 numbers of the entry are no place
                // of a relocation.
                let mut own = r;
                if kind == 7 {
                    own.take(n).ok()?;
                }
                let first = own.pos;
                for _ in 0..[0, 1, 2, 2, 2, 0, 0, 1].get(kind as usize).copied()? {
                    own.uleb().ok()?;
                }
                if places.disturbed(at..r.pos) || places.disturbed(first..own.pos) {
                    return self.no_ranges();
                }
            }
            match kind {
                0 => break,
                1 => base = Some(self.addr_stated(u, r.uleb().ok()?)?),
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
                    let mut distance = || -> Option<u64> {
                        let value = r.uleb().ok()?;
                        self.sum(
                            base,
                            Stated {
                                value,
                                placed: false,
                            },
                        )
                    };
                    out.push((distance()?, distance()?));
                }
                5 => base = Some(self.stated(places, &mut r, n).ok()??),
                6 => {
                    let a = self.placed(self.stated(places, &mut r, n).ok()?)?;
                    let b = self.placed(self.stated(places, &mut r, n).ok()?)?;
                    out.push((a, b));
                }
                7 => {
                    let a = self.placed(self.stated(places, &mut r, n).ok()?)?;
                    let l = r.uleb().ok()?;
                    out.push((a, a.wrapping_add(l)));
                }
                _ => return None,
            }
        }
        Some(out)
    }

    /// The expression a location list has for `address`; None when it has
    /// none there or does not read.
    fn location_at(&self, u: &Unit, a: &Attr<'a>, address: u64) -> Option<&'a [u8]> {
        if u.version >= 5 {
            let sec = self.s.loclists?;
            let off = match a.val {
                Val::SecOff(o) => o,
                Val::LocX(i) => {
                    let base = u.loclists_base.unwrap_or(if u.dwarf64 { 20 } else { 12 });
                    let os: u64 = if u.dwarf64 { 8 } else { 4 };
                    let at = base.checked_add(i.checked_mul(os)?)?;
                    let mut r = Rd::new(sec, usize::try_from(at).ok()?, self.le);
                    let first = r.pos;
                    let offset = r.offset(u.dwarf64).ok()?;
                    let places = self.places.and_then(|places| places.loclists);
                    if !self.no_place(places, first..r.pos) {
                        return None;
                    }
                    base.checked_add(offset)?
                }
                _ => return None,
            };
            return self.loclist(u, sec, off, address);
        }
        let off = match a.val {
            Val::SecOff(o) => o,
            Val::U(o) if u.version < 4 => o,
            _ => return None,
        };
        let places = self.places.and_then(|places| places.loc);
        let mut r = Rd::new(self.s.loc?, usize::try_from(off).ok()?, self.le);
        let n = u.addr_size as usize;
        let max = if n >= 8 {
            u64::MAX
        } else {
            (1u64 << (8 * n)) - 1
        };
        let mut base = u.base;
        for _ in 0..MAX_LOCATIONS {
            let a = self.stated(places, &mut r, n).ok()??;
            let b = self.stated(places, &mut r, n).ok()??;
            if a.value == 0 && b.value == 0 {
                return None;
            }
            if a.value == max {
                base = Some(b);
                continue;
            }
            let at = r.pos;
            let length = r.u16().ok()?;
            let whole = self.no_place(places, at..r.pos);
            let expression = r.take(length.into()).ok()?;
            let holds = (self.sum(base, a)?..self.sum(base, b)?).contains(&address);
            if !whole || holds {
                return (whole && self.no_place(places, at..r.pos)).then_some(expression);
            }
        }
        None
    }

    /// Whether no relocation touches a part of a list, so that it stands as
    /// the section has it.
    fn no_place(&self, places: Option<&Places>, range: Range<usize>) -> bool {
        places.is_none_or(|places| !places.disturbed(range))
    }

    fn loclist(&self, u: &Unit, sec: &'a [u8], off: u64, address: u64) -> Option<&'a [u8]> {
        let places = self.places.and_then(|places| places.loclists);
        let mut r = Rd::new(sec, usize::try_from(off).ok()?, self.le);
        let n = u.addr_size as usize;
        let mut base = u.base;
        let mut default = None;
        for _ in 0..MAX_LOCATIONS {
            let at = r.pos;
            // None: the entry that holds where no other does.
            let kind = r.u8().ok()?;
            let addresses = r.pos;
            let range = match kind {
                0 => {
                    return default.filter(|_| self.no_place(places, at..r.pos));
                }
                1 => {
                    base = Some(self.addr_stated(u, r.uleb().ok()?)?);
                    if !self.no_place(places, at..r.pos) {
                        return None;
                    }
                    continue;
                }
                2 => {
                    let a = self.addr_index(u, r.uleb().ok()?)?;
                    Some(a..self.addr_index(u, r.uleb().ok()?)?)
                }
                3 => {
                    let a = self.addr_index(u, r.uleb().ok()?)?;
                    Some(a..a.wrapping_add(r.uleb().ok()?))
                }
                4 => {
                    let mut distance = || -> Option<u64> {
                        let value = r.uleb().ok()?;
                        self.sum(
                            base,
                            Stated {
                                value,
                                placed: false,
                            },
                        )
                    };
                    Some(distance()?..distance()?)
                }
                5 => None,
                6 => {
                    base = Some(self.stated(places, &mut r, n).ok()??);
                    if !self.no_place(places, at..addresses) {
                        return None;
                    }
                    continue;
                }
                7 => {
                    let a = self.placed(self.stated(places, &mut r, n).ok()?)?;
                    Some(a..self.placed(self.stated(places, &mut r, n).ok()?)?)
                }
                8 => {
                    let a = self.placed(self.stated(places, &mut r, n).ok()?)?;
                    Some(a..a.wrapping_add(r.uleb().ok()?))
                }
                // GCC's numbers for the views of the next entry.
                9 => {
                    r.uleb().ok()?;
                    r.uleb().ok()?;
                    if !self.no_place(places, at..r.pos) {
                        return None;
                    }
                    continue;
                }
                _ => return None,
            };
            let length = usize::try_from(r.uleb().ok()?).ok()?;
            let expression = r.take(length).ok()?;
            // Where the numbers of the entry begin, behind its addresses.
            let own = match kind {
                7 => addresses + 2 * n,
                8 => addresses + n,
                _ => addresses,
            };
            if !self.no_place(places, at..addresses) || !self.no_place(places, own..r.pos) {
                return None;
            }
            match range {
                Some(range) if range.contains(&address) => return Some(expression),
                Some(_) => {}
                None => default = Some(expression),
            }
        }
        None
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
    let mut base = u.base.map_or(0, |s| s.value);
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
        if let Some(Location::Register { name }) = entry_reg {
            return Location::Entry { name };
        }
        if !frame_conflict && let Some(fl) = frame_loc {
            return fl;
        }
        // Only fall back to `first_reg` when no function entry was given.
        if func_low.is_none()
            && let Some(Location::Register { name }) = first_reg
        {
            return Location::Entry { name };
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

/// The register an expression reads that holds at a function's entry: the
/// value lies in it, or is what it held at the entry.
fn whole_register(rd: &Reader, expression: &[u8]) -> Option<u64> {
    let mut r = Rd::new(expression, 0, rd.le);
    let register = match r.u8().ok()? {
        o @ op::REG0..=op::REG31 => u64::from(o - op::REG0),
        op::REGX => r.uleb().ok()?,
        op::ENTRY_VALUE | op::GNU_ENTRY_VALUE => {
            let length = usize::try_from(r.uleb().ok()?).ok()?;
            let inner = r.take(length).ok()?;
            if !r.at_end() && r.u8().ok()? != op::STACK_VALUE {
                return None;
            }
            match *inner {
                [o @ op::REG0..=op::REG31] => u64::from(o - op::REG0),
                _ => return None,
            }
        }
        _ => return None,
    };
    r.at_end().then_some(register)
}

/// Where a parameter lies: [`location`], or the register it has at the
/// entry `low` of its function when it lies elsewhere later.
fn parameter_location(rd: &Reader, u: &Unit, attrs: &[Attr], fb: &FrameBase, low: u64) -> Location {
    if let Some(a) = find(attrs, at::LOCATION)
        && !matches!(a.val, Val::Block(_))
        && let Some(expression) = rd.location_at(u, a, low)
        && let Some(reg) = whole_register(rd, expression).and_then(|n| u16::try_from(n).ok())
        && let Some(name) = register_name(rd.arch, reg)
    {
        return Location::Entry {
            name: name.to_owned(),
        };
    }
    let stated = location(rd, u, attrs, fb, Some(low), true);
    if !matches!(stated, Location::Complex { .. }) {
        return stated;
    }
    let register = find(attrs, at::LOCATION).and_then(|a| {
        let expression = match a.val {
            Val::Block(expression) => expression,
            _ => rd.location_at(u, a, low)?,
        };
        let name = register_name(rd.arch, whole_register(rd, expression)?.try_into().ok()?)?;
        Some(name.to_owned())
    });
    register.map_or(stated, |name| Location::Entry { name })
}

/// Whether an expression gives a value that no register or memory of the
/// function has: a constant, or a parameter of the function this one is a copy
/// of (`DW_OP_GNU_parameter_ref`).
fn known_value(rd: &Reader, u: &Unit, expression: &[u8]) -> bool {
    let mut r = Rd::new(expression, 0, rd.le);
    let constant = match r.u8() {
        Ok(op::IMPLICIT_VALUE | op::IMPLICIT_POINTER | op::GNU_IMPLICIT_POINTER) => return true,
        Ok(op::GNU_PARAMETER_REF) => return true,
        Ok(op::ADDR) => r.un(u.addr_size as usize).is_ok(),
        // `DW_OP_const1u` to `DW_OP_const8s`, two for each size.
        Ok(o @ 0x08..=0x0f) => r.take(1 << ((o - 0x08) / 2)).is_ok(),
        Ok(0x10 | op::ADDRX | op::CONSTX | op::GNU_ADDR_INDEX | op::GNU_CONST_INDEX) => {
            r.uleb().is_ok()
        }
        Ok(0x11) => r.sleb().is_ok(),
        // `DW_OP_lit0` to `DW_OP_lit31`.
        Ok(0x30..=0x4f) => true,
        _ => false,
    };
    constant && r.u8() == Ok(op::STACK_VALUE) && r.at_end()
}

/// Whether the function that starts at `low` does not get a parameter,
/// because the compiler knows its value or passes something else for it.
fn not_passed(rd: &Reader, u: &Unit, attrs: &[Attr], low: u64) -> bool {
    match find(attrs, at::LOCATION) {
        Some(a) => match a.val {
            Val::Block(expression) => known_value(rd, u, expression),
            _ => rd
                .location_at(u, a, low)
                .is_some_and(|expression| known_value(rd, u, expression)),
        },
        None => find(attrs, at::CONST_VALUE).is_some(),
    }
}

// ---------------------------------------------------------------------------
// Raw items of one unit

struct RawVar {
    name: Option<String>,
    ty: Option<RefOrSig>,
    origin: Option<DieRef>,
    loc: Location,
    /// Marked as one the function gives back (`DW_AT_variable_parameter`).
    output: bool,
}

struct RawFunc {
    name: Option<String>,
    linkage: Option<String>,
    chain: Option<DieRef>,
    ret: Option<RefOrSig>,
    prototyped: bool,
    low: u64,
    high: Option<u64>,
    external: bool,
    cc: Option<String>,
    variadic: bool,
    params: Vec<RawVar>,
    /// An instance of the function another DIE declares.
    instance: bool,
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
    die: DieRef,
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
    passed: Option<Passed>,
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
    /// How the classes of the unit are passed ([`Ctx::passed`]).
    passed: HashMap<DieRef, Option<Passed>>,
    /// Whether a unit describes types ([`Ctx::describes_types`]).
    described: HashMap<DieRef, bool>,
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
    /// Types of which two units say that they are passed differently.
    disputed: HashSet<usize>,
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
    cut(".debug_loc", &mut s.loc, &mut out);
    cut(".debug_loclists", &mut s.loclists, &mut out);

    if s.info.is_none() && s.types.is_none() {
        out.problem("no .debug_info section");
        return out;
    }
    if s.abbrev.is_none() {
        out.problem("no .debug_abbrev section");
        return out;
    }
    let rd = Reader {
        places: s.relocated.map(|relocated| SectionPlaces {
            info: relocated.places(".debug_info"),
            types: relocated.places(".debug_types"),
            str_offsets: relocated.places(".debug_str_offsets"),
            addr: relocated.places(".debug_addr"),
            ranges: relocated.places(".debug_ranges"),
            rnglists: relocated.places(".debug_rnglists"),
            loc: relocated.places(".debug_loc"),
            loclists: relocated.places(".debug_loclists"),
        }),
        lost_name: Cell::new(false),
        lost_address: Cell::new(false),
        offset_stated: Cell::new(false),
        spoiled: Cell::new(false),
        no_entry: Cell::new(0),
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
        passed: HashMap::new(),
        described: HashMap::new(),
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
        disputed: HashSet::new(),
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
    cx.finish_relocated();
    let no_entry = cx.rd.no_entry.get();
    if no_entry > 0 {
        cx.out.note(format!(
            "{no_entry} function{} with code in several places left out: neither the debug \
             information nor a symbol says which place is the entry",
            if no_entry == 1 { "" } else { "s" }
        ));
    }
    cx.out
}

impl<'a, 'l> Ctx<'a, 'l> {
    /// Say what a relocatable object's sections do not resolve.
    fn finish_relocated(&mut self) {
        let Some(relocated) = self.rd.s.relocated else {
            return;
        };
        let lost = match (self.rd.lost_name.get(), self.rd.lost_address.get()) {
            (false, false) => return,
            (true, false) => "names or types",
            (false, true) => "addresses",
            (true, true) => "names or types, and some addresses,",
        };
        self.out.problem(format!(
            "some {lost} in the debug information of this relocatable object are not resolved, \
             so what they belong to is not named: {}",
            relocated.note()
        ));
    }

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
            let places = self.rd.unit_places(sect);
            if places.is_some_and(|places| places.disturbed(start..r.pos)) {
                self.out.units_failed += 1;
                self.unit_problem(
                    sect,
                    start as u64,
                    "a relocation names its length; the units from here on were not read",
                );
                break;
            }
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
                loclists_base: None,
                language: Language::Other,
                base: Some(Stated {
                    value: 0,
                    placed: false,
                }),
                type_die: None,
                signature: None,
                stands: false,
                entry_unstated: false,
                ok: false,
            };
            let mut hr = Rd::new(&buf[..end], r.pos, self.rd.le);
            let first = hr.pos;
            // The offset of the unit's abbreviations. The units of a linked
            // object file (`ld -r`) each have their own.
            let mut abbreviations = 0..0;
            let mut abbreviation_offset = |hr: &mut Rd| -> R<u64> {
                let at = hr.pos;
                let offset = hr.offset(dwarf64)?;
                abbreviations = at..hr.pos;
                match places.map(|places| (places, places.place(at..hr.pos))) {
                    None | Some((_, Place::Offset(Some(".debug_abbrev")))) => Ok(offset),
                    // Whether it does is decided when the root is read.
                    Some((places, Place::Plain)) if places.offsets_may_stand() => Ok(offset),
                    Some(_) => Err("the relocation of its abbreviation offset is not resolved"),
                }
            };
            let res: R<u64> = (|| {
                u.version = hr.u16()?;
                if !(2..=5).contains(&u.version) {
                    return Err("unsupported DWARF version");
                }
                let abbrev_off;
                if u.version >= 5 {
                    u.unit_type = hr.u8()?;
                    u.addr_size = hr.u8()?;
                    abbrev_off = abbreviation_offset(&mut hr)?;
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
                    abbrev_off = abbreviation_offset(&mut hr)?;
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
            })()
            .and_then(|offset| {
                let disturbed = |range| places.is_some_and(|places| places.disturbed(range));
                if disturbed(first..abbreviations.start) || disturbed(abbreviations.end..hr.pos) {
                    return Err("a relocation names other bytes of its header");
                }
                Ok(offset)
            });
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
            let mut u = self.rd.units[i];
            if !u.ok {
                continue;
            }
            if self
                .rd
                .unit_places(u.sect)
                .is_some_and(Places::offsets_may_stand)
            {
                u.stands = self.rd.offsets_stand(&u);
                if !u.stands {
                    self.rd.units[i].ok = false;
                    self.out.units_failed += 1;
                    self.unit_problem(
                        u.sect,
                        u.off,
                        "the relocations of its offsets into other debug sections are missing",
                    );
                    continue;
                }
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
                    Val::Unresolved => Some(NO_BASE),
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
            // A linked file whose producer is not read is taken as GCC's: a
            // file `dwz` made names it in another file.
            m.entry_unstated = match self.rd.name(&m, &attrs, at::PRODUCER) {
                Some(producer) => producer.contains("clang") || producer.contains("LLVM"),
                None => self.rd.places.is_some(),
            };
            m.loclists_base = get_off(at::LOCLISTS_BASE);
            m.language = match find(&attrs, at::LANGUAGE).and_then(const_u) {
                // DW_LANG_Rust, and the number rustc used before it had one.
                Some(0x1c | 0x9000) => Language::Rust,
                // DW_LANG_C89, C, and those of C99, C11, C17 and C23.
                Some(0x01 | 0x02 | 0x0c | 0x1d | 0x2c | 0x3e) => Language::C,
                // gccgo compiles for the convention of C.
                Some(0x16) => match self.rd.name(&m, &attrs, at::PRODUCER) {
                    Some(by) if by.starts_with("GNU ") => Language::Other,
                    _ => Language::Go,
                },
                // DW_LANG_C_plus_plus and those of its years (03, 11, 14, 17,
                // 20, 23), and Objective-C++, which has the same classes.
                Some(0x04 | 0x11 | 0x19 | 0x1a | 0x21 | 0x2a | 0x2b | 0x3a) => {
                    let by = self.rd.name(&m, &attrs, at::PRODUCER).unwrap_or_default();
                    Language::Cpp {
                        // From DWARF 5 on GCC says what is defaulted.
                        members: m.version >= 5 && by.starts_with("GNU "),
                    }
                }
                _ => Language::Other,
            };
            if let Some(lo) = find(&attrs, at::LOW_PC) {
                m.base = match lo.val {
                    Val::Addr(value) => Some(Stated {
                        value,
                        placed: true,
                    }),
                    Val::Unplaced(value) => Some(Stated {
                        value,
                        placed: false,
                    }),
                    Val::AddrX(i) => self
                        .rd
                        .addr_stated(&m, i)
                        .or(m.base.filter(|_| self.rd.places.is_none())),
                    Val::Unresolved => None,
                    _ => m.base,
                };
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
        self.passed.clear();
        self.unit_ty_budget = (u.end - u.die_start)
            .saturating_mul(16)
            .saturating_add(1 << 16);
        self.unit_ty_cut = false;
        self.prefix.clear();
        self.out.units += 1;
        self.rd.spoiled.set(false);
        if let Err(e) = self.walk(&u) {
            self.out.units_failed += 1;
            if self.rd.spoiled.get() {
                // A structure or a prototype may lack what followed.
                self.unit_problem(u.sect, u.off, &format!("{e}; nothing of it was taken"));
                self.rd.units[ui].ok = false;
                self.funcs.clear();
                self.defs.clear();
                self.globals.clear();
                return;
            }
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
                let n = self.rd.name(u, attrs, at::NAME).unwrap_or_else(|| {
                    if self.rd.places.is_some() && find(attrs, at::NAME).is_some() {
                        "(name not resolved)".into()
                    } else {
                        "(anonymous namespace)".into()
                    }
                });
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
                    die: d,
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
                    passed: match find(attrs, at::CALLING_CONVENTION).and_then(const_u) {
                        Some(4) => Some(Passed::Reference),
                        Some(5) => Some(Passed::Value),
                        _ => None,
                    },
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
                if name.is_empty() && self.rd.places.is_some() {
                    // Its name is not resolved.
                    return frame;
                }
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
                match range {
                    Some((low, high))
                        if !is_no_address(u, low) && !has_flag(attrs, at::DECLARATION) =>
                    {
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
                            prototyped: has_flag(attrs, at::PROTOTYPED),
                            low,
                            high,
                            external: has_flag(attrs, at::EXTERNAL),
                            cc,
                            variadic: false,
                            params: Vec::new(),
                            instance: find(attrs, at::SPECIFICATION).is_none()
                                && find(attrs, at::ABSTRACT_ORIGIN).is_some(),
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
                    let (low, instance) = (self.funcs[fi].low, self.funcs[fi].instance);
                    let loc = if tg == tag::FORMAL_PARAMETER {
                        if instance && not_passed(&self.rd, u, attrs, low) {
                            Location::Complex {
                                what: NOT_PASSED.into(),
                            }
                        } else {
                            parameter_location(&self.rd, u, attrs, &fb, low)
                        }
                    } else {
                        location(&self.rd, u, attrs, &fb, Some(low), false)
                    };
                    let origin =
                        ref_of(attrs, at::ABSTRACT_ORIGIN).and_then(|r| self.rd.resolve_ref(r));
                    let v = RawVar {
                        name: self.rd.name(u, attrs, at::NAME),
                        ty: ref_of(attrs, at::TYPE),
                        origin,
                        loc,
                        output: has_flag(attrs, at::VARIABLE_PARAMETER),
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
                    if let Some(Val::Unresolved) = find(attrs, at::LOCATION).map(|a| a.val) {
                        self.rd.lost_address.set(true);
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

    /// A type whose description a relocation disturbs.
    fn unread_type(&mut self, size: Option<u64>) -> Ty {
        self.cuts += 1;
        Ty::Unknown {
            reason: "a relocation names bytes of this type that hold no address and no offset"
                .into(),
            size,
        }
    }

    fn build_ty(&mut self, d: DieRef, u: &Unit, die: &Die<'a>, depth: usize) -> Ty {
        let a = &die.attrs;
        let size = find(a, at::BYTE_SIZE).and_then(const_u);
        let inner = ref_of(a, at::TYPE);
        match die.tag {
            tag::BASE_TYPE => {
                let name = self.rd.name(u, a, at::NAME).unwrap_or_default();
                if name.is_empty() && self.rd.places.is_some() {
                    return Ty::Unknown {
                        reason: "the name of this base type is not resolved".into(),
                        size,
                    };
                }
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
                let Some(children) = self.type_children(u, die) else {
                    return self.unread_type(size);
                };
                for (_, c) in children {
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
                let Some(children) = self.type_children(u, die) else {
                    return self.unread_type(size);
                };
                for (_, c) in children {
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
    ///
    /// None when a relocation names bytes of theirs that are no place of
    /// one (only of a type in another unit: such a unit is not read itself).
    fn type_children(&mut self, u: &Unit, die: &Die<'a>) -> Option<Vec<(DieRef, Die<'a>)>> {
        let mut parsed = 0usize;
        self.rd.spoiled.set(false);
        let children = self.rd.children_counted(u, die, &mut parsed);
        self.unit_ty_budget = self.unit_ty_budget.saturating_sub(parsed);
        (!self.rd.spoiled.get()).then_some(children)
    }

    /// The byte size of a type DIE, through typedefs and qualifiers.
    fn type_size(&mut self, r: Option<RefOrSig>, depth: usize) -> Option<u64> {
        if depth > MAX_TYPE_DEPTH {
            return None;
        }
        let d = self.rd.resolve_ref(r?)?;
        let (u, die) = self.rd.die_at(d)?;
        if let Some(s) = find(&die.attrs, at::BYTE_SIZE).and_then(const_u) {
            return Some(s);
        }
        if let Some(s) = ref_of(&die.attrs, at::SIGNATURE) {
            return self.type_size(Some(s), depth + 1);
        }
        match die.tag {
            // GCC and Clang state no size of a vector.
            tag::ARRAY_TYPE if has_flag(&die.attrs, at::GNU_VECTOR) => {
                let mut size = self.type_size(ref_of(&die.attrs, at::TYPE), depth + 1)?;
                for (_, child) in self.type_children(&u, &die)? {
                    if child.tag == tag::SUBRANGE_TYPE {
                        size = size.checked_mul(subrange_count(&child.attrs)?)?;
                    }
                }
                Some(size)
            }
            tag::TYPEDEF
            | tag::CONST_TYPE
            | tag::VOLATILE_TYPE
            | tag::RESTRICT_TYPE
            | tag::ATOMIC_TYPE => self.type_size(ref_of(&die.attrs, at::TYPE), depth + 1),
            _ => None,
        }
    }

    /// How the C++ ABI passes a class, from its members, for a compiler that
    /// does not state it. By its address: a class with a copy or move
    /// constructor or a destructor of its own, one whose copies are all
    /// deleted, one with something virtual, and one that holds such a class.
    /// None where the file does not say it.
    fn passed(&mut self, class: Option<RefOrSig>, depth: usize) -> Option<Passed> {
        let d = self.rd.resolve_ref(class?)?;
        if let Some(known) = self.passed.get(&d) {
            return *known;
        }
        if depth > 8 || self.unit_ty_budget == 0 {
            return None;
        }
        let (u, die) = self.rd.die_at(d)?;
        if let Some(signature) = ref_of(&die.attrs, at::SIGNATURE) {
            return self.passed(Some(signature), depth + 1);
        }
        let Language::Cpp { members } = u.language else {
            return None;
        };
        match die.tag {
            tag::TYPEDEF | tag::CONST_TYPE | tag::VOLATILE_TYPE | tag::ARRAY_TYPE => {
                return self.passed(ref_of(&die.attrs, at::TYPE), depth + 1);
            }
            tag::STRUCTURE_TYPE | tag::CLASS_TYPE | tag::UNION_TYPE => {}
            _ => return Some(Passed::Value),
        }
        // Damaged references can lead back here.
        self.passed.insert(d, None);
        if has_flag(&die.attrs, at::DECLARATION) {
            return None;
        }
        let own = match find(&die.attrs, at::NAME) {
            Some(_) => self.rd.name(&u, &die.attrs, at::NAME)?,
            None => String::new(),
        };
        let own = own.split('<').next().unwrap_or_default();
        let (mut known, mut by_address, mut assigned) = (true, false, false);
        let (mut copies, mut deleted) = (0, 0);
        for (_, child) in self.type_children(&u, &die)? {
            if self.unit_ty_budget == 0 {
                return None;
            }
            let attrs = &child.attrs;
            let how = find(attrs, at::VIRTUALITY).and_then(const_u);
            by_address |= how.is_some_and(|how| how != 0);
            let artificial = has_flag(attrs, at::ARTIFICIAL);
            match child.tag {
                tag::MEMBER | tag::INHERITANCE
                    if !has_flag(attrs, at::EXTERNAL) && !has_flag(attrs, at::DECLARATION) =>
                {
                    let held = self.passed(ref_of(attrs, at::TYPE), depth + 1);
                    known &= held.is_some();
                    by_address |= held == Some(Passed::Reference);
                }
                tag::SUBPROGRAM => {
                    let Some(name) = self.rd.name(&u, attrs, at::NAME) else {
                        known = false;
                        continue;
                    };
                    let destructor = name.starts_with('~');
                    if name == "operator=" {
                        // A move assignment that is declared deletes the
                        // copy constructor that is not.
                        assigned |= !artificial
                            && self
                                .copied_from(&u, &child, d)
                                .is_some_and(|(tag, _)| tag == tag::RVALUE_REFERENCE_TYPE);
                    }
                    if !destructor {
                        if own.is_empty() || name != own {
                            continue;
                        }
                        match self.copied_from(&u, &child, d) {
                            None => continue,
                            Some((_, true)) => {}
                            // It copies only if the others have defaults,
                            // which is not stated.
                            Some((_, false)) => {
                                known = false;
                                continue;
                            }
                        }
                        copies += 1;
                        deleted += usize::from(has_flag(attrs, at::DELETED));
                    }
                    // DW_DEFAULTED_in_class
                    let defaulted = find(attrs, at::DEFAULTED).and_then(const_u) == Some(1);
                    if !artificial && !defaulted && !has_flag(attrs, at::DELETED) {
                        by_address |= members;
                        known &= members;
                    }
                }
                _ => {}
            }
        }
        by_address |= known && copies == deleted && (copies > 0 || assigned);
        let passed = match by_address {
            true => Some(Passed::Reference),
            false => known.then_some(Passed::Value),
        };
        self.passed.insert(d, passed);
        passed
    }

    /// The kind of reference to `class` a member function of it takes, and
    /// whether that is all it takes.
    fn copied_from(&mut self, u: &Unit, function: &Die<'a>, class: DieRef) -> Option<(u16, bool)> {
        let Some(children) = self.type_children(u, function) else {
            return Some((tag::REFERENCE_TYPE, false));
        };
        let mut taken = children
            .iter()
            .filter(|(_, child)| child.tag == tag::FORMAL_PARAMETER)
            .skip(1); // the object
        let target = |die: &Die| {
            let to = self.rd.resolve_ref(ref_of(&die.attrs, at::TYPE)?)?;
            Some((to, self.rd.die_at(to)?.1))
        };
        let (_, reference) = target(&taken.next()?.1)?;
        let alone = taken.next().is_none();
        if !matches!(
            reference.tag,
            tag::REFERENCE_TYPE | tag::RVALUE_REFERENCE_TYPE
        ) {
            return None;
        }
        let (mut at, mut die) = target(&reference)?;
        for _ in 0..8 {
            if at == class {
                return Some((reference.tag, alone));
            }
            if !matches!(die.tag, tag::CONST_TYPE | tag::VOLATILE_TYPE | tag::TYPEDEF) {
                return None;
            }
            (at, die) = target(&die)?;
        }
        None
    }

    /// Whether rustc keeps a type as a pair of scalars, which a function
    /// returns in two registers.
    fn pair(&mut self, r: Option<RefOrSig>) -> bool {
        self.scalars(r, 0, 0).is_some_and(|parts| parts.len() == 2)
    }

    /// The one or two scalars a Rust type consists of, with their offsets
    /// from `base` on; none for a type without a size. None for every other
    /// type. An enum has its tag and one scalar, the same in each variant
    /// that has data, or no tag of its own and data in one variant only.
    fn scalars(
        &mut self,
        r: Option<RefOrSig>,
        base: u64,
        depth: usize,
    ) -> Option<Vec<(u64, u64, u64)>> {
        if depth > 12 || self.unit_ty_budget == 0 {
            return None;
        }
        self.unit_ty_budget -= 1;
        let size = self.type_size(r, 0);
        let d = self.rd.resolve_ref(r?)?;
        let (u, die) = self.rd.die_at(d)?;
        let encoding = find(&die.attrs, at::ENCODING).and_then(const_u);
        match (die.tag, size) {
            // 0 is no encoding of a base type.
            (tag::POINTER_TYPE, _) => return Some(vec![(base, u.addr_size.into(), 0)]),
            (_, Some(0)) => return Some(Vec::new()),
            (tag::BASE_TYPE, _) => return Some(vec![(base, size?, encoding?)]),
            // Without data an enum is its unsigned tag.
            (tag::ENUMERATION_TYPE, _) => return Some(vec![(base, size?, 7)]),
            (tag::STRUCTURE_TYPE, Some(_)) => {}
            _ => return None,
        }
        let mut own = Vec::new();
        let mut enumerated = None;
        for (_, child) in self.type_children(&u, &die)? {
            match child.tag {
                tag::MEMBER => own.extend(self.member_scalars(&child, base, depth)?),
                tag::VARIANT_PART => enumerated = Some(child),
                _ => {}
            }
        }
        let Some(part) = enumerated else {
            return (own.len() <= 2).then_some(own);
        };
        if !own.is_empty() {
            return None;
        }
        let mut tag_of = None;
        let mut data: Vec<Vec<(u64, u64, u64)>> = Vec::new();
        for (_, child) in self.type_children(&u, &part)? {
            match child.tag {
                tag::MEMBER => tag_of = Some(self.member_scalars(&child, base, depth)?),
                tag::VARIANT => {
                    let mut parts = Vec::new();
                    for (_, member) in self.type_children(&u, &child)? {
                        if member.tag == tag::MEMBER {
                            parts.extend(self.member_scalars(&member, base, depth)?);
                        }
                    }
                    if !parts.is_empty() {
                        data.push(parts);
                    }
                }
                _ => {}
            }
        }
        let first = data.first().cloned();
        let mut tag_of = tag_of.unwrap_or_default();
        let in_data = data
            .iter()
            .flatten()
            .any(|part| tag_of.first().is_none_or(|tag| tag.0 == part.0));
        if in_data {
            return first.filter(|parts| data.len() == 1 && parts.len() <= 2);
        }
        if data
            .iter()
            .any(|parts| parts.len() != 1 || Some(parts) != first.as_ref())
        {
            return None;
        }
        tag_of.extend(first.unwrap_or_default());
        (tag_of.len() <= 2).then_some(tag_of)
    }

    fn member_scalars(
        &mut self,
        member: &Die<'a>,
        base: u64,
        depth: usize,
    ) -> Option<Vec<(u64, u64, u64)>> {
        let offset = find(&member.attrs, at::DATA_MEMBER_LOCATION).and_then(const_u);
        let at = base.checked_add(offset.unwrap_or(0))?;
        self.scalars(ref_of(&member.attrs, at::TYPE), at, depth + 1)
    }

    /// Whether a type is a vector, or a class that may be nothing else. What
    /// was not looked into, for its depth or because the work for the unit is
    /// used up, may be one.
    fn is_vector(&mut self, r: Option<RefOrSig>, depth: usize) -> bool {
        if depth >= 8 || self.unit_ty_budget == 0 {
            return true;
        }
        self.unit_ty_budget -= 1;
        let Some(d) = r.and_then(|r| self.rd.resolve_ref(r)) else {
            return false;
        };
        let Some((u, die)) = self.rd.die_at(d) else {
            return false;
        };
        let signature = ref_of(&die.attrs, at::SIGNATURE);
        if signature.is_some() {
            return self.is_vector(signature, depth + 1);
        }
        match die.tag {
            tag::ARRAY_TYPE => has_flag(&die.attrs, at::GNU_VECTOR),
            tag::TYPEDEF | tag::CONST_TYPE | tag::VOLATILE_TYPE => {
                self.is_vector(ref_of(&die.attrs, at::TYPE), depth + 1)
            }
            tag::STRUCTURE_TYPE | tag::CLASS_TYPE | tag::UNION_TYPE => {
                let size = self.type_size(r, 0);
                let Some(members) = self.type_children(&u, &die) else {
                    return true;
                };
                members.iter().any(|(_, member)| {
                    let ty = ref_of(&member.attrs, at::TYPE);
                    matches!(member.tag, tag::MEMBER | tag::INHERITANCE)
                        && self.type_size(ty, 0) == size
                        && self.is_vector(ty, depth + 1)
                })
            }
            _ => false,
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
            ci.prototyped |= has_flag(&die.attrs, at::PROTOTYPED);
            if ci.cc.is_none() {
                ci.cc = find(&die.attrs, at::CALLING_CONVENTION)
                    .and_then(const_u)
                    .and_then(calling_convention);
            }
            let first = ci.params.is_empty();
            if die.children && (first || !ci.variadic) {
                for (at, child) in self.rd.children(&u, &die) {
                    match child.tag {
                        tag::UNSPECIFIED_PARAMETERS => ci.variadic = true,
                        tag::FORMAL_PARAMETER if first => ci.params.push(at),
                        _ => {}
                    }
                }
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

    /// Take the results of a Go function out of its parameters: they are
    /// variables of its body. C has a type for one result only.
    fn go_result(&mut self, params: &mut Vec<RawVar>, locals: &mut Vec<RawVar>) -> Option<Ty> {
        let mut count = 0;
        let mut result = None;
        for param in std::mem::take(params) {
            let marked = |at| {
                let die = self.rd.die_at(at);
                die.is_some_and(|(_, die)| has_flag(&die.attrs, at::VARIABLE_PARAMETER))
            };
            if param.output || param.origin.is_some_and(marked) {
                count += 1;
                let of = self.chain_info(param.origin).ty;
                result = param.ty.or(of);
                locals.push(param);
            } else {
                params.push(param);
            }
        }
        match count {
            0 => None,
            1 => Some(self.ty_opt(result, 0)),
            _ => Some(Ty::Unknown {
                reason: format!("{count} results of a Go function"),
                size: None,
            }),
        }
    }

    /// Put the parameters of an instance into the order of its declaration,
    /// with those it leaves out. True if they were in another: GCC lists one
    /// last whose value it knows, whether or not the function still gets it,
    /// and in a copy of a variadic function in both places.
    fn reorder(&mut self, params: &mut Vec<RawVar>, declared: &[DieRef]) -> bool {
        let listed = params.len();
        let mut first: HashMap<DieRef, usize> = HashMap::new();
        let mut contradicted = Vec::new();
        for param in std::mem::take(params) {
            match param.origin.and_then(|at| first.get(&at).copied()) {
                Some(index) => {
                    if !params[index].loc.agree(param.loc) {
                        contradicted.push(index);
                    }
                }
                None => {
                    first.extend(param.origin.map(|at| (at, params.len())));
                    params.push(param);
                }
            }
        }
        for index in contradicted {
            params[index].loc = Location::None;
        }
        // GCC declares a constructor of a class with a virtual base with two
        // parameters after `this` that only some of its versions get. Those
        // that do list them.
        let mut declared = declared.to_vec();
        for index in [2, 1] {
            if declared.get(index).is_some_and(|at| {
                self.for_a_virtual_base(*at) && params.iter().all(|param| param.origin != Some(*at))
            }) {
                declared.remove(index);
            }
        }
        if params
            .iter()
            .map(|param| param.origin)
            .eq(declared.iter().map(|at| Some(*at)))
        {
            return params.len() != listed;
        }
        let missing = declared.len().saturating_sub(params.len());
        let mut places: HashMap<DieRef, usize> = declared
            .iter()
            .enumerate()
            .map(|(index, at)| (*at, index))
            .collect();
        let found: Option<Vec<usize>> = params
            .iter()
            .map(|param| places.remove(&param.origin?))
            .collect();
        let Some(found) = found.filter(|_| missing <= self.unit_ty_budget) else {
            return true;
        };
        self.unit_ty_budget -= missing;
        let mut all: Vec<RawVar> = declared
            .iter()
            .map(|at| RawVar {
                name: None,
                ty: None,
                origin: Some(*at),
                loc: Location::None,
                output: false,
            })
            .collect();
        for (index, param) in found.into_iter().zip(params.drain(..)) {
            all[index] = param;
        }
        *params = all;
        true
    }

    fn for_a_virtual_base(&self, parameter: DieRef) -> bool {
        self.rd.die_at(parameter).is_some_and(|(u, die)| {
            has_flag(&die.attrs, at::ARTIFICIAL)
                && self
                    .rd
                    .name(&u, &die.attrs, at::NAME)
                    .is_some_and(|name| matches!(&*name, "__in_chrg" | "__vtt_parm"))
        })
    }

    /// Whether anything in the unit describes a type or a parameter. Where
    /// nothing does, as with line tables only, a function without a result
    /// and parameters does not say that it has none.
    fn describes_types(&mut self, u: &Unit) -> bool {
        let key = DieRef {
            sect: u.sect,
            off: u.off,
        };
        if let Some(&known) = self.described.get(&key) {
            return known;
        }
        let (mut pos, mut attrs, mut found) = (u.die_start, Vec::new(), false);
        while pos < u.end && !found {
            let Ok((die, next)) = self.rd.parse_die(u, pos, &mut attrs) else {
                break;
            };
            if next <= pos {
                break;
            }
            pos = next;
            found = find(&attrs, at::TYPE).is_some()
                || die.is_some_and(|(tag, _)| {
                    matches!(
                        tag,
                        tag::BASE_TYPE
                            | tag::STRUCTURE_TYPE
                            | tag::CLASS_TYPE
                            | tag::UNION_TYPE
                            | tag::ENUMERATION_TYPE
                            | tag::POINTER_TYPE
                            | tag::SUBROUTINE_TYPE
                            | tag::UNSPECIFIED_TYPE
                            | tag::FORMAL_PARAMETER
                            | tag::UNSPECIFIED_PARAMETERS
                            | tag::IMPORTED_UNIT
                    )
                });
        }
        self.described.insert(key, found);
        found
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
            // A larger class goes through memory unless it is one vector.
            // 32-bit ARM code with hard float has a register for a short one.
            let vector_size = match rd.size {
                Some(32 | 64) => true,
                Some(8 | 16) => self.rd.arch == Arch::Arm,
                _ => false,
            };
            let one_vector = vector_size
                && rd.fields.iter().any(|f| {
                    f.offset == 0 && self.type_size(f.ty, 0) == rd.size && self.is_vector(f.ty, 0)
                });
            let class = matches!(rd.kind, DefKind::Struct | DefKind::Union);
            td.passed = match rd.size {
                _ if one_vector => Some(Passed::Vector),
                Some(size @ 1..=16) if class && rd.passed.is_none() => {
                    let class = Some(RefOrSig::Ref(rd.die));
                    match u.language {
                        Language::Cpp { .. } => {
                            Some(self.passed(class, 0).unwrap_or(Passed::Unknown))
                        }
                        Language::Rust if size > 8 && self.pair(class) => Some(Passed::Value),
                        _ => None,
                    }
                }
                Some(0..=16) => rd.passed,
                _ => None,
            };
            // 32-bit ARM code can have a larger class in registers, too. Only
            // of C it is known that every one is passed by value.
            if self.rd.arch == Arch::Arm && class && !rd.decl && u.language != Language::C {
                let said = td.passed.or(rd.passed);
                td.passed = said.or(Some(Passed::Unknown));
            }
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
            let name = match f.name.or(ci.name).or_else(|| linkage.clone()) {
                Some(name) => name,
                // Its name is not resolved.
                None if self.rd.places.is_some() => continue,
                None => format!("__anon_func_{:x}", f.low),
            };
            let ret_ref = f.ret.or(ci.ty);
            let mut ret = match ret_ref {
                None => None,
                Some(_) => Some(self.ty_opt(ret_ref, 0)),
            };
            if f.vars_cut {
                self.out.problem(format!(
                    "function {name}: more than {} variables; the rest were cut",
                    self.limits.max_variables_per_function
                ));
            }
            let mut params = f.params;
            let mut locals = f.locals;
            let reordered = f.instance && self.reorder(&mut params, &ci.params);
            let name_only = ret_ref.is_none()
                && params.is_empty()
                && ci.params.is_empty()
                && !(f.variadic || ci.variadic || f.prototyped || ci.prototyped)
                && !self.describes_types(u)
                && !f
                    .chain
                    .and_then(|die| self.rd.unit_of(die).copied())
                    .is_some_and(|unit| self.describes_types(&unit));
            if u.language == Language::Go && ret.is_none() {
                ret = self.go_result(&mut params, &mut locals);
            }
            let params: Vec<Variable> = params.into_iter().map(|v| self.var(v)).collect();
            let locals: Vec<Variable> = locals.into_iter().map(|v| self.var(v)).collect();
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
                reordered,
                name_only,
                locals,
                external: f.external || ci.external,
                rust: u.language == Language::Rust,
                c: u.language == Language::C,
                go: u.language == Language::Go,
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
            // One unit can say more about a class than another. Two that
            // contradict each other settle nothing, nor does a third.
            let existing_name = self.out.types[i].name.clone();
            if !self.disputed.contains(&i) {
                let said = &mut self.out.types[i].passed;
                *said = match (*said, td.passed) {
                    (None, other) | (other, None) => other,
                    (Some(Passed::Unknown), other) | (other, Some(Passed::Unknown)) => other,
                    (one, other) if one == other => one,
                    _ => {
                        self.disputed.insert(i);
                        Some(Passed::Unknown)
                    }
                };
            }
            return (existing_name, None);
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
        self.out.note(format!(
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
    /// The declaration states its parameters, if it has any.
    prototyped: bool,
    variadic: bool,
    params: Vec<DieRef>,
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

    const MAX_LINE_PATH_BYTES: usize = 4096;
    const MAX_LINE_TOTAL_BYTES: usize = 4 * 1024 * 1024;
    let mut dirs: Vec<String> = Vec::new();
    let mut dir_bytes: usize = 0;
    while r.pos < header_end {
        let Ok(bytes) = r.cstr() else {
            return Vec::new();
        };
        if bytes.is_empty() {
            break;
        }
        if dirs.len() < MAX_LINE_FILES {
            let capped = &bytes[..bytes.len().min(MAX_LINE_PATH_BYTES)];
            if dir_bytes.saturating_add(capped.len()) <= MAX_LINE_TOTAL_BYTES {
                let s = String::from_utf8_lossy(capped).into_owned();
                dir_bytes = dir_bytes.saturating_add(s.len());
                dirs.push(s);
            } else {
                dirs.push(String::new());
            }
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
    let mut total_file_bytes: usize = 0;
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
        let capped = &bytes[..bytes.len().min(MAX_LINE_PATH_BYTES)];
        let name = String::from_utf8_lossy(capped);
        let full = if is_abs(&name) {
            name.into_owned()
        } else {
            let dir = if dir_idx == 0 {
                comp_dir.map(|d| &d[..d.len().min(MAX_LINE_PATH_BYTES)])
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
        if total_file_bytes.saturating_add(full.len()) > MAX_LINE_TOTAL_BYTES {
            break;
        }
        total_file_bytes = total_file_bytes.saturating_add(full.len());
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

/// How the class is passed is left out: units tell it to different depths.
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
pub(super) mod tests {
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
                loc: self.get(".debug_loc"),
                loclists: self.get(".debug_loclists"),
                types: self.get(".debug_types"),
                line: self.get(".debug_line"),
                relocated: None,
                symbols: None,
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
        // n and label: lists whose first range, the entry, has DW_OP_reg5
        // and DW_OP_reg1.
        for (index, name) in [(0, "rdi"), (2, "rdx")] {
            let at = Location::Entry { name: name.into() };
            assert_eq!(p.params[index].location, at);
        }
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
    fn parameters_have_their_registers_at_the_entry() {
        let at_entry = |name: &str| Location::Entry { name: name.into() };
        // The entry of `work` is in the first of its two ranges; `why` is
        // in rbx at the end of the second.
        for n in ["ranges_gcc_dwarf4_O2.debug", "ranges_gcc_dwarf5_O2.debug"] {
            let d = load(n);
            for name in ["main", "work", "report"] {
                let places: Vec<_> = func(&d, name).params.iter().map(|p| &p.location).collect();
                assert_eq!(places, [&at_entry("rdi"), &at_entry("rsi")], "{n} {name}");
            }
        }
        // `count` is in one register for the whole function.
        let d = load("c_gcc_dwarf5_O2.debug");
        let places: Vec<_> = func(&d, "process")
            .params
            .iter()
            .map(|p| p.location.clone())
            .collect();
        let count = Location::Register { name: "rsi".into() };
        assert_eq!(places, [at_entry("rdi"), count, at_entry("rdx")]);
    }

    #[test]
    fn a_register_holds_at_the_entry_in_a_few_forms_only() {
        let e = fixture("c_gcc_dwarf5_O2.debug");
        let rd = reader(e.sections());
        for (expression, register) in [
            (&[0x55][..], Some(5)),
            (&[0x90, 0x11], Some(17)),
            // entry_value(reg1), with and without stack_value.
            (&[0xa3, 1, 0x51, 0x9f], Some(1)),
            (&[0xf3, 1, 0x51, 0x9f], Some(1)),
            (&[0xa3, 1, 0x51], Some(1)),
            // breg5 0; breg5 -8, stack_value; reg5 piece 8 reg4 piece 8.
            (&[0x75, 0], None),
            (&[0x75, 0x78, 0x9f], None),
            (&[0x55, 0x93, 8, 0x54, 0x93, 8], None),
            // entry_value(breg5 8); entry_value(reg1), plus_uconst 1.
            (&[0xa3, 2, 0x75, 8, 0x9f], None),
            (&[0xa3, 1, 0x51, 0x23, 1, 0x9f], None),
            (&[0xa3, 9, 0x51], None),
            (&[0x90], None),
            (&[], None),
        ] {
            assert_eq!(whole_register(&rd, expression), register, "{expression:x?}");
        }
    }

    fn reader(s: Sections<'_>) -> Reader<'_> {
        Reader {
            s,
            le: true,
            arch: Arch::X86_64,
            units: Vec::new(),
            by_sect: [Vec::new(), Vec::new()],
            tables: Vec::new(),
            sigs: HashMap::new(),
            places: None,
            lost_name: Cell::new(false),
            lost_address: Cell::new(false),
            offset_stated: Cell::new(false),
            spoiled: Cell::new(false),
            no_entry: Cell::new(0),
        }
    }

    #[test]
    fn a_location_list_is_read_at_one_address() {
        let u8s = |values: &[u64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let mut unit = Unit {
            sect: SECT_INFO,
            off: 0,
            end: 0,
            die_start: 0,
            version: 5,
            unit_type: UT_COMPILE,
            addr_size: 8,
            dwarf64: false,
            abbrev: 0,
            str_offsets_base: None,
            addr_base: Some(8),
            rnglists_base: None,
            loclists_base: Some(4),
            language: Language::Other,
            base: Some(Stated {
                value: 0x1000,
                placed: true,
            }),
            stands: false,
            entry_unstated: false,
            type_die: None,
            signature: None,
            ok: true,
        };
        // After a header of 8 bytes: 0x2000, 0x2010.
        let addr = [vec![0; 8], u8s(&[0x2000, 0x2010])].concat();
        let start_end = [&[7][..], &u8s(&[0x2000, 0x2010]), &[1, 0x55]].concat();
        let start_length = [&[8][..], &u8s(&[0x2000]), &[0x10, 1, 0x55]].concat();
        let new_base = [&[6][..], &u8s(&[0x1ff0]), &[4, 0x10, 0x20, 1, 0x55]].concat();
        for list in [
            &[2, 0, 1, 1, 0x55][..],
            &[3, 0, 0x10, 1, 0x55],
            &[1, 0, 4, 0, 0x10, 1, 0x55],
            // Offsets from the unit's own base.
            &[4, 0x80, 0x20, 0x90, 0x20, 1, 0x55],
            &start_end,
            &start_length,
            &new_base,
            // The views of the next entry; an empty range before it.
            &[9, 0, 1, 3, 0, 0x10, 1, 0x55],
            &[3, 0, 0, 1, 0x51, 3, 0, 0x10, 1, 0x55],
            // Where no other holds, wherever it stands.
            &[5, 1, 0x55, 3, 1, 0x10, 1, 0x51],
        ] {
            let list = [&[0; 8][..], list, &[0]].concat();
            let attr = |val| Attr {
                name: at::LOCATION,
                form: form::SEC_OFFSET,
                val,
            };
            let rd = reader(Sections {
                addr: Some(&addr),
                loclists: Some(&list),
                ..Default::default()
            });
            let found = rd.location_at(&unit, &attr(Val::SecOff(8)), 0x2000);
            assert_eq!(found, Some(&[0x55][..]), "{list:x?}");
            // The offset table: its first word leads 4 bytes on, to the list.
            let mut indexed = list.clone();
            indexed[4] = 4;
            let rd = reader(Sections {
                addr: Some(&addr),
                loclists: Some(&indexed),
                ..Default::default()
            });
            assert_eq!(rd.location_at(&unit, &attr(Val::LocX(0)), 0x2000), found);
            assert_eq!(
                rd.location_at(&unit, &attr(Val::LocX(u64::MAX)), 0x2000),
                None
            );
            for n in 0..list.len() - 1 {
                let rd = reader(Sections {
                    addr: Some(&addr),
                    loclists: Some(&list[..n]),
                    ..Default::default()
                });
                // A list that is cut has no entry past the cut.
                let cut = rd.location_at(&unit, &attr(Val::SecOff(8)), 0x2000);
                assert!(cut.is_none() || cut == found, "{n}: {list:x?}");
            }
        }
        // DWARF 4: pairs from the unit's base, a new base, the end.
        unit.version = 4;
        let list = [
            u8s(&[0, 0x10]),
            vec![1, 0, 0x51],
            u8s(&[u64::MAX, 0x1ff0, 0x10, 0x20]),
            vec![1, 0, 0x55],
            u8s(&[0, 0]),
        ]
        .concat();
        let rd = reader(Sections {
            loc: Some(&list),
            ..Default::default()
        });
        let attr = Attr {
            name: at::LOCATION,
            form: form::SEC_OFFSET,
            val: Val::SecOff(0),
        };
        let at = |address| rd.location_at(&unit, &attr, address);
        assert_eq!(at(0x1000), Some(&[0x51][..]));
        assert_eq!(at(0x2000), Some(&[0x55][..]));
        assert_eq!(at(0x2010), None);
        for n in 0..list.len() {
            let rd = reader(Sections {
                loc: Some(&list[..n]),
                ..Default::default()
            });
            let cut = rd.location_at(&unit, &attr, 0x2000);
            assert!(cut.is_none() || cut == Some(&[0x55][..]), "{n}");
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

    /// A unit written DIE by DIE, each with an abbreviation of its own.
    struct Dies {
        version: u16,
        info: Vec<u8>,
        abbrev: Vec<u8>,
        count: u64,
    }

    /// An attribute: a number, a text, a reference, a flag, an address, or
    /// an expression.
    enum A<'a> {
        N(u16, u64),
        S(u16, &'a str),
        R(u16, u32),
        F(u16),
        P(u16, u64),
        /// A reference to a unit before this one.
        G(u16, u32),
        X(u16, &'a [u8]),
    }

    impl Dies {
        fn new(version: u16, language: u64, producer: &str) -> Self {
            let mut dies = Dies {
                version,
                info: vec![0; if version >= 5 { 12 } else { 11 }],
                abbrev: Vec::new(),
                count: 0,
            };
            let attrs = [A::N(at::LANGUAGE, language), A::S(at::PRODUCER, producer)];
            // 0 is no language: the unit does not state one.
            let stated = usize::from(language == 0);
            dies.die(tag::COMPILE_UNIT, true, &attrs[stated..]);
            dies
        }

        /// Returns its offset, for references to it.
        fn die(&mut self, tag: u16, children: bool, attrs: &[A]) -> u32 {
            let offset = self.info.len() as u32;
            self.count += 1;
            leb(self.count, &mut self.info);
            for value in [self.count, tag.into(), children.into()] {
                leb(value, &mut self.abbrev);
            }
            for attr in attrs {
                let (name, form) = match *attr {
                    A::N(name, value) => {
                        leb(value, &mut self.info);
                        (name, form::UDATA)
                    }
                    A::S(name, text) => {
                        s(text, &mut self.info);
                        (name, form::STRING)
                    }
                    A::R(name, to) => {
                        r4(to, &mut self.info);
                        (name, form::REF4)
                    }
                    A::G(name, to) => {
                        r4(to, &mut self.info);
                        (name, form::REF_ADDR)
                    }
                    A::F(name) => (name, form::FLAG_PRESENT),
                    A::P(name, address) => {
                        self.info.extend(address.to_le_bytes());
                        (name, form::ADDR)
                    }
                    A::X(name, expression) => {
                        leb(expression.len() as u64, &mut self.info);
                        self.info.extend(expression);
                        (name, form::EXPRLOC)
                    }
                };
                leb(name.into(), &mut self.abbrev);
                leb(form.into(), &mut self.abbrev);
            }
            self.abbrev.extend([0, 0]);
            offset
        }

        fn end(&mut self) {
            self.info.push(0);
        }

        fn base(&mut self, name: &str, encoding: u64, size: u64) -> u32 {
            let attrs = [
                A::S(at::NAME, name),
                A::N(at::ENCODING, encoding),
                A::N(at::BYTE_SIZE, size),
            ];
            self.die(tag::BASE_TYPE, false, &attrs)
        }

        /// The start of a struct, up to its members.
        fn class(&mut self, name: &str, size: u64) -> u32 {
            let attrs = [A::S(at::NAME, name), A::N(at::BYTE_SIZE, size)];
            self.die(tag::STRUCTURE_TYPE, true, &attrs)
        }

        fn member(&mut self, ty: u32, offset: u64) {
            let attrs = [
                A::S(at::NAME, "m"),
                A::R(at::TYPE, ty),
                A::N(at::DATA_MEMBER_LOCATION, offset),
            ];
            self.die(tag::MEMBER, false, &attrs);
        }

        fn read(self) -> DebugInfo {
            let read = read_units([self]);
            assert!(!read.is_partial(), "{:?}", read.problems);
            read
        }
    }

    #[test]
    fn a_second_definition_of_a_name_is_nothing_unread() {
        let units = [4, 8].map(|size| {
            let mut d = Dies::new(4, 0x04, "clang version 18.1.3");
            let attrs = [A::S(at::NAME, "S"), A::N(at::BYTE_SIZE, size)];
            d.die(tag::STRUCTURE_TYPE, false, &attrs);
            d
        });
        let read = read_units(units);
        assert_eq!(
            (read.types.len(), read.notes),
            (2, 1),
            "{:?}",
            read.problems
        );
        assert!(read.is_partial() && read.is_whole());
    }

    fn read_units(units: impl IntoIterator<Item = Dies>) -> DebugInfo {
        read_units_of(Arch::X86_64, units)
    }

    fn read_units_of(arch: Arch, units: impl IntoIterator<Item = Dies>) -> DebugInfo {
        let (info, abbrev) = units_of(units);
        let sections = Sections {
            info: Some(&info),
            abbrev: Some(&abbrev),
            ..Default::default()
        };
        read(&sections, true, arch, &DebugLimits::default())
    }

    fn units_of(units: impl IntoIterator<Item = Dies>) -> (Vec<u8>, Vec<u8>) {
        let (mut info, mut abbrev) = (Vec::new(), Vec::new());
        for mut unit in units {
            unit.end();
            let length = unit.info.len() as u32 - 4;
            unit.info[..4].copy_from_slice(&length.to_le_bytes());
            unit.info[4..6].copy_from_slice(&unit.version.to_le_bytes());
            let table = (abbrev.len() as u32).to_le_bytes();
            if unit.version >= 5 {
                // DW_UT_compile, and the size of an address.
                unit.info[6..8].copy_from_slice(&[1, 8]);
                unit.info[8..12].copy_from_slice(&table);
            } else {
                unit.info[6..10].copy_from_slice(&table);
                unit.info[10] = 8;
            }
            info.append(&mut unit.info);
            abbrev.append(&mut unit.abbrev);
            abbrev.push(0);
        }
        (info, abbrev)
    }

    #[derive(Debug)]
    struct Named(Vec<(&'static str, u64)>);

    impl FunctionSymbols for Named {
        fn has(&self, address: u64, name: &str) -> bool {
            self.0.iter().any(|row| row.0 == name && row.1 == address)
        }
    }

    /// GCC lists the entry of a function with several ranges first, Clang
    /// last. A stated entry decides, then the symbol of the function.
    #[test]
    fn the_entry_of_a_function_with_code_in_several_places() {
        use A::{F, N, P, R, S};
        let last = u64::MAX;
        let lists = [
            [0x1000, 0x1010, 0x2000, 0x2010, 0, 0],
            // What linkers leave of a copy of the function they left out.
            [0, 0x10, 0, 0x20, 0, 0],
            [0, 0x10, 0x20, 0x30, 0, 0],
            [last - 1, last, last - 1, last, 0, 0],
        ];
        let ranges: Vec<u8> = lists
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (gcc, clang) = ("GNU C++14 13.2.0", "clang version 18.1.3");
        let here = |(producer, entry, symbols, expected)| (0, producer, entry, symbols, expected);
        let gone = (1..lists.len()).map(|list| (list, clang, None, vec![], None));
        let cases = [
            (gcc, None, vec![], Some(0x1000)),
            (clang, None, vec![], None),
            (clang, Some(0x2000), vec![], Some(0x2000)),
            (clang, Some(0x2004), vec![("_Z1fv", 0x1000)], Some(0x2004)),
            // It lies in none of the ranges.
            (clang, Some(0x3000), vec![], None),
            (clang, None, vec![("_Z1fv", 0x2000)], Some(0x2000)),
            (gcc, None, vec![("_Z1fv", 0x2000)], Some(0x2000)),
            // Not at the start of a range; other names; two places.
            (clang, None, vec![("_Z1fv", 0x2004)], None),
            (
                clang,
                None,
                vec![("f", 0x2000), ("_Z1fv.cold", 0x1000)],
                None,
            ),
            (
                clang,
                None,
                vec![("_Z1fv", 0x1000), ("_Z1fv", 0x2000)],
                None,
            ),
        ];
        for (list, producer, entry, symbols, expected) in cases.map(here).into_iter().chain(gone) {
            let mut d = Dies::new(4, 0x04, producer);
            let attrs = [
                S(at::NAME, "f"),
                S(at::LINKAGE_NAME, "_Z1fv"),
                F(at::DECLARATION),
            ];
            let declared = d.die(tag::SUBPROGRAM, false, &attrs);
            let mut attrs = vec![
                R(at::SPECIFICATION, declared),
                N(at::RANGES, list as u64 * 48),
            ];
            attrs.extend(entry.map(|entry| P(at::ENTRY_PC, entry)));
            d.die(tag::SUBPROGRAM, false, &attrs);
            let (info, abbrev) = units_of([d]);
            let symbols = Named(symbols);
            let sections = Sections {
                info: Some(&info),
                abbrev: Some(&abbrev),
                ranges: Some(&ranges),
                symbols: Some(&symbols),
                ..Default::default()
            };
            let read = read(&sections, true, Arch::X86_64, &DebugLimits::default());
            let case = format!("{list}, {producer}, {entry:?}, {symbols:?}");
            let low: Vec<u64> = read.functions.iter().map(|function| function.low).collect();
            assert_eq!(low, Vec::from_iter(expected), "{case}");
            let counted = read
                .problems
                .iter()
                .any(|problem| problem.starts_with("1 function with code in several places"));
            let missing = list == 0 && expected.is_none();
            assert_eq!(counted, missing, "{case}: {:?}", read.problems);
            assert_eq!(read.is_partial(), missing, "{case}: {:?}", read.problems);
            // The one an earlier version chose is taken back.
            assert!(read.is_whole(), "{case}: {:?}", read.problems);
        }
    }

    /// GCC does not state how a class is passed. Its members say it, those
    /// written by the programmer only from DWARF 5 on.
    #[test]
    fn the_members_of_a_class_say_how_it_is_passed() {
        use A::{F, N, R, S};
        let (value, reference) = (Some(Passed::Value), Some(Passed::Reference));
        let unknown = Some(Passed::Unknown);
        // A class, a function of it, what that takes (a reference to copy
        // or to move from, a number), a mark, and the result in DWARF 5.
        let cases = [
            ("plain area", "n", 0, value),
            ("made made", "n", 0, value),
            ("copied copied", "c", 0, reference),
            ("moved moved", "m", 0, reference),
            ("ended ~ended", "", 0, reference),
            ("implicit implicit", "c", at::ARTIFICIAL, value),
            ("defaulted defaulted", "c", at::DEFAULTED, value),
            ("deleted deleted", "c", at::DELETED, reference),
            // The number may have a default, which is not stated.
            ("loose loose", "cn", 0, unknown),
            // Without a copy constructor it has a deleted one.
            ("assigned operator=", "m", 0, reference),
            ("replaced operator=", "c", 0, value),
            ("shape area", "", at::VIRTUALITY, reference),
        ];
        for (version, producer) in [(5, "GNU C++17 13.2.0"), (4, "GNU C++17 13.2.0"), (5, "c++")] {
            let mut d = Dies::new(version, 0x21, producer);
            let long = d.base("long long", 5, 8);
            let mut classes = HashMap::new();
            for (names, takes, mark, _) in cases {
                let (class, function) = names.split_once(' ').unwrap();
                let own = d.class(class, 8);
                d.member(long, 0);
                let constant = d.die(tag::CONST_TYPE, false, &[R(at::TYPE, own)]);
                let copy = d.die(tag::REFERENCE_TYPE, false, &[R(at::TYPE, constant)]);
                let from = d.die(tag::RVALUE_REFERENCE_TYPE, false, &[R(at::TYPE, own)]);
                let mut attrs = vec![S(at::NAME, function), F(at::DECLARATION)];
                match mark {
                    0 => {}
                    at::DEFAULTED | at::VIRTUALITY => attrs.push(N(mark, 1)),
                    _ => attrs.push(F(mark)),
                }
                d.die(tag::SUBPROGRAM, true, &attrs);
                d.die(tag::FORMAL_PARAMETER, false, &[F(at::ARTIFICIAL)]);
                for taken in takes.chars() {
                    let ty = match taken {
                        'c' => copy,
                        'm' => from,
                        _ => long,
                    };
                    d.die(tag::FORMAL_PARAMETER, false, &[R(at::TYPE, ty)]);
                }
                d.end();
                d.end();
                classes.insert(class, own);
            }
            let opaque = d.die(
                tag::STRUCTURE_TYPE,
                false,
                &[S(at::NAME, "opaque"), F(at::DECLARATION)],
            );
            let mut held = Vec::new();
            for (name, base, passed) in [
                ("of_plain", classes["plain"], value),
                ("of_deleted", classes["deleted"], reference),
                ("of_shape", classes["shape"], reference),
                ("of_opaque", opaque, unknown),
            ] {
                d.class(name, 16);
                d.die(tag::INHERITANCE, false, &[R(at::TYPE, base)]);
                d.member(long, 8);
                d.end();
                held.push((name, passed));
            }
            let read = d.read();
            for (names, _, mark, passed) in cases {
                let (class, function) = names.split_once(' ').unwrap();
                // Without a mark it may be `= default`, too.
                let written = mark == 0 && passed == reference && function.contains(class);
                let known = version == 5 && producer != "c++" || !written;
                let found = ty(&read, DefKind::Struct, class).passed;
                assert_eq!(
                    found,
                    if known { passed } else { unknown },
                    "{names} {version} {producer}"
                );
            }
            for (name, passed) in held {
                assert_eq!(ty(&read, DefKind::Struct, name).passed, passed, "{name}");
            }
        }
    }

    /// A NEON vector in a structure has a floating-point register in 32-bit
    /// ARM code with hard float; an array of the same size has not. Compilers
    /// do not write the size of a vector.
    #[test]
    fn a_structure_of_one_vector_says_so() {
        use A::{F, R};
        let vector = Some(Passed::Vector);
        for (arch, short) in [
            (Arch::Arm, vector),
            (Arch::Aarch64, None),
            (Arch::X86_64, None),
        ] {
            let mut d = Dies::new(5, 0x0c, "GNU 13.2.0");
            let int = d.base("int", 5, 4);
            let arrays = [("two", 2, true), ("four", 4, true), ("eight", 8, true)];
            for (name, count, vector) in arrays.into_iter().chain([("list", 2, false)]) {
                let attrs = [R(at::TYPE, int), F(at::GNU_VECTOR)];
                let attrs = &attrs[..1 + usize::from(vector)];
                let held = d.die(tag::ARRAY_TYPE, true, attrs);
                d.die(tag::SUBRANGE_TYPE, false, &[A::N(at::COUNT, count)]);
                d.end();
                d.class(name, count * 4);
                d.member(held, 0);
                d.end();
            }
            let read = read_units_of(arch, [d]);
            let classes = [
                ("two", short),
                ("four", short),
                ("eight", vector),
                ("list", None),
            ];
            for (name, passed) in classes {
                assert_eq!(ty(&read, DefKind::Struct, name).passed, passed, "{name}");
            }
        }
    }

    /// `int f(struct four q, int n, double x)`, or with `result`
    /// `struct four f(int n, double x)`, without a linkage name, in a unit of
    /// `language` (0: it does not state one). `four` is 32 bytes of `double`s
    /// and has a destructor unless the unit is C.
    pub(in crate::types) fn four_doubles(language: u64, result: bool) -> DebugInfo {
        use A::{F, N, P, R, S};
        let mut d = Dies::new(5, language, "GNU 13.2.0");
        let (int, double) = (d.base("int", 5, 4), d.base("double", 4, 8));
        let four = d.class("four", 32);
        for at in 0..4 {
            d.member(double, at * 8);
        }
        if language != 0x0c {
            let ended = [S(at::NAME, "~four"), F(at::DECLARATION)];
            d.die(tag::SUBPROGRAM, true, &ended);
            d.die(tag::FORMAL_PARAMETER, false, &[F(at::ARTIFICIAL)]);
            d.end();
        }
        d.end();
        let returned = if result { four } else { int };
        let named = [S(at::NAME, "f"), R(at::TYPE, returned)];
        let [name, ty] = named;
        let place = [P(at::LOW_PC, 0x1000), N(at::HIGH_PC, 16)];
        let [low, high] = place;
        d.die(tag::SUBPROGRAM, true, &[name, ty, low, high]);
        let params = [("q", four), ("n", int), ("x", double)];
        for (name, ty) in &params[usize::from(result)..] {
            let param = [S(at::NAME, name), R(at::TYPE, *ty)];
            d.die(tag::FORMAL_PARAMETER, false, &param);
        }
        d.end();
        let read = read_units_of(Arch::Arm, [d]);
        assert!(!read.is_partial(), "{:?}", read.problems);
        read
    }

    /// Only a unit that says it is C is known to pass every class by value.
    /// In an ARM file the others say of each class that it is not known.
    #[test]
    fn a_function_says_whether_its_unit_is_c() {
        for language in [0x01, 0x02, 0x0c, 0x1d, 0x2c, 0x3e] {
            let read = four_doubles(language, false);
            assert!(func(&read, "f").c, "{language:#x}");
            assert_eq!(ty(&read, DefKind::Struct, "four").passed, None);
        }
        // None, C++, Objective-C, Rust, Go and an assembler.
        for language in [0, 0x04, 0x21, 0x2b, 0x10, 0x1c, 0x16, 0x8001] {
            let read = four_doubles(language, false);
            assert!(!func(&read, "f").c, "{language:#x}");
            let passed = ty(&read, DefKind::Struct, "four").passed;
            assert_eq!(passed, Some(Passed::Unknown), "{language:#x}");
        }
    }

    /// C and Objective-C have no classes of that kind. C17 and C++17 have
    /// numbers side by side.
    #[test]
    fn only_the_languages_of_cpp_have_such_classes() {
        let cpp = [0x04, 0x11, 0x19, 0x1a, 0x21, 0x2a, 0x2b, 0x3a];
        let c = [0x01, 0x02, 0x0c, 0x10, 0x1d, 0x2c, 0x3e];
        let units = cpp.iter().chain(&c).map(|&language| {
            let mut d = Dies::new(5, language, "GNU 13.2.0");
            let long = d.base("long long", 5, 8);
            d.class(&format!("of_{language:x}"), 8);
            d.member(long, 0);
            d.end();
            d
        });
        let read = read_units(units);
        assert!(!read.is_partial(), "{:?}", read.problems);
        for language in cpp.iter().chain(&c) {
            let passed = ty(&read, DefKind::Struct, &format!("of_{language:x}")).passed;
            let expected = cpp.contains(language).then_some(Passed::Value);
            assert_eq!(passed, expected, "{language:#x}");
        }
    }

    /// Units that describe one class to different depths describe one class.
    #[test]
    fn what_units_say_of_one_class_is_joined() {
        use A::{F, N, R, S};
        // Clang states it, GCC shows the copy constructor.
        let stated = |how: u64| {
            let mut d = Dies::new(5, 0x21, "clang version 18.1.3");
            let long = d.base("long long", 5, 8);
            let attrs = [
                S(at::NAME, "one"),
                N(at::BYTE_SIZE, 8),
                N(at::CALLING_CONVENTION, how),
            ];
            d.die(tag::STRUCTURE_TYPE, true, &attrs);
            d.member(long, 0);
            d.end();
            d
        };
        let shown = |version| {
            let mut d = Dies::new(version, 0x21, "GNU C++14 13.2.0");
            let long = d.base("long long", 5, 8);
            let own = d.class("one", 8);
            d.member(long, 0);
            let copy = d.die(tag::REFERENCE_TYPE, false, &[R(at::TYPE, own)]);
            d.die(tag::SUBPROGRAM, true, &[S(at::NAME, "one")]);
            d.die(tag::FORMAL_PARAMETER, false, &[F(at::ARTIFICIAL)]);
            d.die(tag::FORMAL_PARAMETER, false, &[R(at::TYPE, copy)]);
            d.end();
            d.end();
            d
        };
        let c = || {
            let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
            let long = d.base("long long", 5, 8);
            d.class("one", 8);
            d.member(long, 0);
            d.end();
            d
        };
        let (reference, value) = (4, 5);
        for (units, passed) in [
            (vec![c(), c()], None),
            (vec![shown(4), c()], Some(Passed::Unknown)),
            (vec![shown(4), shown(5)], Some(Passed::Reference)),
            (vec![shown(5), shown(4)], Some(Passed::Reference)),
            (vec![c(), stated(value), shown(4)], Some(Passed::Value)),
            (
                vec![stated(value), stated(reference), stated(value)],
                Some(Passed::Unknown),
            ),
        ] {
            let read = read_units(units);
            assert!(!read.is_partial(), "{:?}", read.problems);
            assert_eq!(read.types.len(), 1, "{:?}", read.types);
            assert_eq!(read.types[0].passed, passed);
        }
    }

    /// Each union holds a hundred of the one before, which are as large. To
    /// follow them all would take a hundred steps to the seventh power.
    #[test]
    fn unions_of_one_size_are_not_followed_without_end() {
        let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
        let long = d.base("long long", 5, 8);
        let mut last = d.class("last", 32);
        for offset in [0, 8, 16, 24] {
            d.member(long, offset);
        }
        d.end();
        for level in 0..7 {
            let attrs = [
                A::S(at::NAME, &format!("u{level}")),
                A::N(at::BYTE_SIZE, 32),
            ];
            let union = d.die(tag::UNION_TYPE, true, &attrs);
            for _ in 0..100 {
                d.member(last, 0);
            }
            d.end();
            last = union;
        }
        let read = read_units([d]);
        assert_eq!(ty(&read, DefKind::Union, "u0").passed, None);
        // Not looked into to the end, so it may be a vector.
        let top = ty(&read, DefKind::Union, "u6").passed;
        assert_eq!(top, Some(Passed::Vector));
    }

    /// GCC lists a parameter last whose value it knows. The register each one
    /// has stays with it.
    #[test]
    fn the_parameters_of_a_copy_are_in_the_order_of_the_declaration() {
        use A::{N, P, R, S, X};
        for (listed, expected, reordered) in [
            (&[0usize, 1][..], "a rdi, b rsi", false),
            (&[1, 0], "a rsi, b rdi", true),
            (&[1], "a -, b rdi", true),
            (&[], "a -, b -", true),
            // Listed twice, and in two places.
            (&[1, 1], "a -, b -", true),
            // This does not say which it is; the order stays.
            (&[1, 2], "b rdi, x rsi", true),
        ] {
            let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
            let long = d.base("long long", 5, 8);
            let f = d.die(tag::SUBPROGRAM, true, &[S(at::NAME, "f")]);
            let declared = ["a", "b"].map(|name| {
                let attrs = [S(at::NAME, name), R(at::TYPE, long)];
                d.die(tag::FORMAL_PARAMETER, false, &attrs)
            });
            d.end();
            let attrs = [
                R(at::ABSTRACT_ORIGIN, f),
                P(at::LOW_PC, 0x1000),
                N(at::HIGH_PC, 16),
            ];
            d.die(tag::SUBPROGRAM, true, &attrs);
            for (&which, register) in listed.iter().zip([5, 4]) {
                let place = [op::REG0 + register];
                let own = match declared.get(which) {
                    Some(origin) => R(at::ABSTRACT_ORIGIN, *origin),
                    None => S(at::NAME, "x"),
                };
                d.die(
                    tag::FORMAL_PARAMETER,
                    false,
                    &[own, X(at::LOCATION, &place)],
                );
            }
            d.end();
            let read = d.read();
            let f = func(&read, "f");
            let shown: Vec<String> = f
                .params
                .iter()
                .map(|param| match &param.location {
                    Location::Register { name } => format!("{} {name}", param.name),
                    Location::None => format!("{} -", param.name),
                    other => panic!("{other:?}"),
                })
                .collect();
            assert_eq!(shown.join(", "), expected);
            assert_eq!(f.reordered, reordered, "{expected}");
            let names = f.signature.params.iter().map(|(name, _)| name);
            assert!(names.eq(f.params.iter().map(|param| &param.name)));
            assert!(!expected.contains('-') || f.signature.params[0].1 == f.signature.params[1].1);
        }
    }

    /// GCC lists a parameter of a copy where it is, and once more with the
    /// value it always has. It is one parameter.
    #[test]
    fn a_parameter_listed_twice_is_one() {
        use A::{N, P, R, S, X};
        let (rdi, rsi, value) = ([op::REG0 + 5], [op::REG0 + 4], [0x30, op::STACK_VALUE]);
        let (rdi, rsi, value) = (&rdi[..], &rsi[..], &value[..]);
        for (listed, expected) in [
            (&[(0usize, rdi), (1, rsi), (1, value)][..], "a rdi, b rsi"),
            (&[(0, rdi), (1, value), (1, rsi)], "a rdi, b rsi"),
            (&[(0, rdi), (1, rsi), (1, rsi), (0, value)], "a rdi, b rsi"),
            (&[(1, rdi), (1, value)], "a -, b rdi"),
            (&[(0, rdi), (0, rsi), (1, value)], "a -, b -"),
            (&[(0, rdi), (0, rsi), (0, rdi)], "a -, b -"),
            (&[(0, rdi), (0, rsi), (0, value), (0, rsi)], "a -, b -"),
        ] {
            let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
            let int = d.base("int", 5, 4);
            let f = d.die(tag::SUBPROGRAM, true, &[S(at::NAME, "f")]);
            let declared = ["a", "b"].map(|name| {
                let attrs = [S(at::NAME, name), R(at::TYPE, int)];
                d.die(tag::FORMAL_PARAMETER, false, &attrs)
            });
            d.die(tag::UNSPECIFIED_PARAMETERS, false, &[]);
            d.end();
            let attrs = [
                R(at::ABSTRACT_ORIGIN, f),
                P(at::LOW_PC, 0x1000),
                N(at::HIGH_PC, 16),
            ];
            d.die(tag::SUBPROGRAM, true, &attrs);
            for &(which, place) in listed {
                let origin = R(at::ABSTRACT_ORIGIN, declared[which]);
                let attrs = [origin, X(at::LOCATION, place)];
                d.die(tag::FORMAL_PARAMETER, false, &attrs);
            }
            d.die(tag::UNSPECIFIED_PARAMETERS, false, &[]);
            d.end();
            let read = d.read();
            let f = func(&read, "f");
            let shown: Vec<String> = f
                .params
                .iter()
                .map(|param| match &param.location {
                    Location::Register { name } => format!("{} {name}", param.name),
                    _ => format!("{} -", param.name),
                })
                .collect();
            assert_eq!(shown.join(", "), expected);
            assert!(f.reordered && f.signature.variadic, "{expected}");
            assert_eq!(f.signature.params.len(), 2);
        }
    }

    /// GCC passes `strm->state` in place of `strm` to `handle_compress` of
    /// bzip2, and says so.
    #[test]
    fn a_parameter_whose_value_is_known_is_not_passed() {
        use A::{N, P, R, S, X};
        let reference = [op::GNU_PARAMETER_REF, 1, 0, 0, 0, op::STACK_VALUE];
        let text = [op::ADDR, 0xe6, 0x11, 0x20, 8, 0, 0, 0, 0, op::STACK_VALUE];
        let moved = [op::BREG0 + 5, 8, op::STACK_VALUE];
        let entry = [op::GNU_ENTRY_VALUE, 1, op::REG0 + 5, op::STACK_VALUE];
        for (place, copy, expected) in [
            (X(at::LOCATION, &reference), true, true),
            (X(at::LOCATION, &text), true, true),
            (X(at::LOCATION, &[0x30, op::STACK_VALUE]), true, true),
            (X(at::LOCATION, &[0x08, 0x9f, op::STACK_VALUE]), true, true),
            (X(at::LOCATION, &[0x11, 0x7f, op::STACK_VALUE]), true, true),
            (X(at::LOCATION, &[op::IMPLICIT_VALUE, 1, 7]), true, true),
            (N(at::CONST_VALUE, 3), true, true),
            // Another function's constant may still be passed.
            (N(at::CONST_VALUE, 3), false, false),
            // These read a register, a place in memory, or are cut short.
            (X(at::LOCATION, &[op::REG0 + 5]), true, false),
            (X(at::LOCATION, &moved), true, false),
            (X(at::LOCATION, &entry), true, false),
            (X(at::LOCATION, &text[..9]), true, false),
            (X(at::LOCATION, &[0x08, op::STACK_VALUE]), true, false),
            (X(at::LOCATION, &[]), true, false),
        ] {
            let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
            let int = d.base("int", 5, 4);
            let f = d.die(tag::SUBPROGRAM, true, &[S(at::NAME, "f")]);
            let attrs = [S(at::NAME, "a"), R(at::TYPE, int)];
            let a = d.die(tag::FORMAL_PARAMETER, false, &attrs);
            d.end();
            let own = if copy {
                R(at::ABSTRACT_ORIGIN, f)
            } else {
                S(at::NAME, "f")
            };
            let attrs = [own, P(at::LOW_PC, 0x1000), N(at::HIGH_PC, 16)];
            d.die(tag::SUBPROGRAM, true, &attrs);
            d.die(
                tag::FORMAL_PARAMETER,
                false,
                &[R(at::ABSTRACT_ORIGIN, a), place],
            );
            d.end();
            let read = d.read();
            let location = &func(&read, "f").params[0].location;
            let said = matches!(location, Location::Complex { what } if what == NOT_PASSED);
            assert_eq!(said, expected, "{location:?}");
        }
    }

    /// Four functions of Debian's busybox for i386, by address: GCC lists the
    /// parameters of the copy where they are, on the stack, and behind them
    /// those whose value it knows once more.
    #[test]
    fn the_copies_in_busybox_have_the_parameters_of_their_source() {
        use A::{N, P, R, S, X};
        let text = [op::ADDR, 0xe6, 0x11, 0x20, 8, 0, 0, 0, 0, op::STACK_VALUE];
        let (by_address, by_number) = (X(at::LOCATION, &text), N(at::CONST_VALUE, 3));
        let copies = [
            (
                0x81431de,
                "bc_error_fmt",
                &["fmt"][..],
                &[(0usize, &by_address)][..],
            ),
            (0x8149d6d, "log7", &["msg"], &[(0, &by_address)]),
            (
                0x815f4d6,
                "hmac_blocks",
                &["out", "key", "key_size"],
                &[(2, &by_number)],
            ),
            (
                0x817c9fb,
                "ash_msg_and_raise",
                &["cond", "msg"],
                &[(1, &by_address), (0, &by_number)],
            ),
        ];
        for (address, name, declared, again) in copies {
            let mut d = Dies::new(5, 0x0c, "GNU C17 13.2.0");
            let int = d.base("int", 5, 4);
            let f = d.die(tag::SUBPROGRAM, true, &[S(at::NAME, name)]);
            let origins: Vec<u32> = declared
                .iter()
                .map(|name| {
                    let attrs = [S(at::NAME, name), R(at::TYPE, int)];
                    d.die(tag::FORMAL_PARAMETER, false, &attrs)
                })
                .collect();
            d.die(tag::UNSPECIFIED_PARAMETERS, false, &[]);
            d.end();
            let attrs = [
                R(at::ABSTRACT_ORIGIN, f),
                P(at::LOW_PC, address),
                N(at::HIGH_PC, 16),
                X(at::FRAME_BASE, &[op::CALL_FRAME_CFA]),
            ];
            d.die(tag::SUBPROGRAM, true, &attrs);
            for (word, origin) in origins.iter().enumerate() {
                let place = [op::FBREG, 4 * word as u8];
                let attrs = [R(at::ABSTRACT_ORIGIN, *origin), X(at::LOCATION, &place)];
                d.die(tag::FORMAL_PARAMETER, false, &attrs);
            }
            d.die(tag::UNSPECIFIED_PARAMETERS, false, &[]);
            for (which, value) in again {
                let value = match value {
                    X(name, expression) => X(*name, expression),
                    N(name, value) => N(*name, *value),
                    _ => unreachable!(),
                };
                let attrs = [R(at::ABSTRACT_ORIGIN, origins[*which]), value];
                d.die(tag::FORMAL_PARAMETER, false, &attrs);
            }
            d.end();
            let read = d.read();
            let f = func(&read, name);
            let shown: Vec<_> = f
                .params
                .iter()
                .map(|param| (param.name.as_str(), param.location.clone()))
                .collect();
            let expected: Vec<_> = (0i64..)
                .zip(declared)
                .map(|(word, name)| {
                    let (base, offset) = ("cfa".to_owned(), 4 * word);
                    (*name, Location::Frame { base, offset })
                })
                .collect();
            assert_eq!(shown, expected, "{name}");
            let names: Vec<_> = f.signature.params.iter().map(|(name, _)| name).collect();
            assert_eq!(names, declared.iter().collect::<Vec<_>>());
            assert!(f.signature.variadic, "{name}");
        }
    }

    /// With line tables only, a function has a name and no more. That it
    /// lists no result and no parameters does not say that it has none.
    #[test]
    fn a_unit_without_types_has_functions_with_a_name_only() {
        use A::{F, G, N, P, R, S};
        let place = |low| [P(at::LOW_PC, low), N(at::HIGH_PC, 16)];
        let named = |name, low| {
            let [low, high] = place(low);
            [S(at::NAME, name), low, high]
        };
        let start = |language| Dies::new(4, language, "clang version 18.1.3");
        let name_only = |read: &DebugInfo, name: &str| {
            let f = func(read, name);
            assert!(f.signature.ret.is_none() && f.params.is_empty(), "{name}");
            f.name_only
        };
        let (c, cpp, rust) = (0x0c, 0x1a, 0x1c);

        for language in [c, cpp, rust] {
            let mut d = start(language);
            d.die(tag::SUBPROGRAM, false, &named("f", 0x1000));
            // An instance of a function that is inlined elsewhere.
            let inlined = d.die(tag::SUBPROGRAM, false, &[S(at::NAME, "g")]);
            let [low, high] = place(0x2000);
            let instance = [R(at::ABSTRACT_ORIGIN, inlined), low, high];
            d.die(tag::SUBPROGRAM, false, &instance);
            // C says of each function whether it is prototyped.
            let [name, low, high] = named("h", 0x3000);
            d.die(
                tag::SUBPROGRAM,
                false,
                &[name, low, high, F(at::PROTOTYPED)],
            );
            let read = d.read();
            assert!(name_only(&read, "f") && name_only(&read, "g"));
            assert!(!name_only(&read, "h"));
        }

        // One type or parameter anywhere in the unit, also behind it.
        let long = |d: &mut Dies| {
            d.base("long", 5, 8);
        };
        let parameter = |d: &mut Dies| {
            d.die(tag::SUBPROGRAM, true, &named("other", 0x2000));
            d.die(tag::FORMAL_PARAMETER, false, &[S(at::NAME, "a")]);
            d.end();
        };
        let imported = |d: &mut Dies| {
            d.die(tag::IMPORTED_UNIT, false, &[]);
        };
        let others: [&dyn Fn(&mut Dies); 3] = [&long, &parameter, &imported];
        for described in others {
            let mut d = start(cpp);
            d.die(tag::SUBPROGRAM, false, &named("f", 0x1000));
            described(&mut d);
            assert!(!name_only(&d.read(), "f"));
        }

        // The declaration is in another unit, as after link-time
        // optimization: that one says it.
        for described in [false, true] {
            let mut first = start(cpp);
            let declared = first.die(tag::SUBPROGRAM, false, &[S(at::NAME, "f")]);
            if described {
                long(&mut first);
            }
            let mut second = start(cpp);
            let [low, high] = place(0x1000);
            let instance = [G(at::ABSTRACT_ORIGIN, declared), low, high];
            second.die(tag::SUBPROGRAM, false, &instance);
            let read = read_units([first, second]);
            assert!(!read.is_partial(), "{:?}", read.problems);
            assert_eq!(name_only(&read, "f"), !described);
        }
    }

    /// Go lists what a function gives back among its parameters. Such a
    /// function is not one without a result.
    #[test]
    fn the_results_of_a_go_function_are_no_parameters() {
        use A::{F, N, P, R, S};
        let (go, ada) = (0x16, 0x0d);
        for (language, results, expected) in [
            (go, 0, "void f(int64 a)"),
            (go, 1, "int64 f(int64 a)"),
            (
                go,
                2,
                "__unknown /* 2 results of a Go function */ f(int64 a)",
            ),
            // A parameter by reference, as in Ada, has the same mark.
            (ada, 1, "void f(int64 a, int64 r)"),
        ] {
            for inlined in [false, true] {
                let mut d = Dies::new(4, language, "Go cmd/compile");
                let ty = d.base("int64", 5, 8);
                let place = [P(at::LOW_PC, 0x1000), N(at::HIGH_PC, 16)];
                let named = [S(at::NAME, "f")];
                let mut parameters = Vec::new();
                let names = ["a", "r", "ok"].into_iter().take(1 + results).enumerate();
                let list = names.map(|(index, name)| (name, index > 0));
                let [low, high] = place;
                if inlined {
                    let declared = d.die(tag::SUBPROGRAM, true, &named);
                    for (name, output) in list {
                        let attrs = [
                            S(at::NAME, name),
                            R(at::TYPE, ty),
                            F(at::VARIABLE_PARAMETER),
                        ];
                        let marked = attrs.len() - usize::from(!output);
                        parameters.push(d.die(tag::FORMAL_PARAMETER, false, &attrs[..marked]));
                    }
                    d.end();
                    let instance = [R(at::ABSTRACT_ORIGIN, declared), low, high];
                    d.die(tag::SUBPROGRAM, true, &instance);
                    for at in parameters {
                        d.die(tag::FORMAL_PARAMETER, false, &[R(at::ABSTRACT_ORIGIN, at)]);
                    }
                } else {
                    let [name] = named;
                    d.die(tag::SUBPROGRAM, true, &[name, low, high]);
                    for (name, output) in list {
                        let attrs = [
                            S(at::NAME, name),
                            R(at::TYPE, ty),
                            F(at::VARIABLE_PARAMETER),
                        ];
                        let marked = attrs.len() - usize::from(!output);
                        d.die(tag::FORMAL_PARAMETER, false, &attrs[..marked]);
                    }
                }
                d.end();
                let read = d.read();
                let f = func(&read, "f");
                let shown = crate::types::c::render_signature("f", &f.signature);
                assert_eq!(shown, expected, "inlined: {inlined}");
                assert_eq!(f.params.len(), f.signature.params.len());
                assert_eq!(f.go, language == go);
            }
        }
        // gccgo follows the convention of C.
        let mut d = Dies::new(4, go, "GNU Go 13.2.0");
        let place = [P(at::LOW_PC, 0x1000), N(at::HIGH_PC, 16)];
        let [low, high] = place;
        d.die(tag::SUBPROGRAM, false, &[S(at::NAME, "f"), low, high]);
        assert!(!func(&d.read(), "f").go);
    }

    /// The constructor of a whole object does not get what the one for a
    /// base gets, and its list does not have it.
    #[test]
    fn a_constructor_lists_what_it_gets_for_a_virtual_base() {
        use A::{F, N, P, R, S, X};
        for (listed, expected, reordered) in [
            (&[0usize, 3][..], "this rdi, a rsi", false),
            (&[0, 2, 3], "this rdi, __vtt_parm rsi, a rdx", false),
            (&[0, 3, 2], "this rdi, __vtt_parm rdx, a rsi", true),
            (&[0], "this rdi, a -", true),
        ] {
            let mut d = Dies::new(5, 0x21, "GNU C++14 13.2.0");
            let long = d.base("long long", 5, 8);
            let f = d.die(tag::SUBPROGRAM, true, &[S(at::NAME, "Mid")]);
            let declared = ["this", "__in_chrg", "__vtt_parm", "a"].map(|name| {
                let attrs = [S(at::NAME, name), R(at::TYPE, long), F(at::ARTIFICIAL)];
                let shown = attrs.len() - usize::from(name == "a");
                d.die(tag::FORMAL_PARAMETER, false, &attrs[..shown])
            });
            d.end();
            let attrs = [
                R(at::ABSTRACT_ORIGIN, f),
                P(at::LOW_PC, 0x1000),
                N(at::HIGH_PC, 16),
            ];
            d.die(tag::SUBPROGRAM, true, &attrs);
            for (&which, register) in listed.iter().zip([5, 4, 1]) {
                let place = [op::REG0 + register];
                let origin = R(at::ABSTRACT_ORIGIN, declared[which]);
                let attrs = [origin, X(at::LOCATION, &place)];
                d.die(tag::FORMAL_PARAMETER, false, &attrs);
            }
            d.end();
            let read = d.read();
            let f = func(&read, "Mid");
            let shown: Vec<String> = f
                .params
                .iter()
                .map(|param| match &param.location {
                    Location::Register { name } => format!("{} {name}", param.name),
                    _ => format!("{} -", param.name),
                })
                .collect();
            assert_eq!(shown.join(", "), expected);
            assert_eq!(f.reordered, reordered, "{expected}");
        }
    }

    /// rustc returns a pair of scalars in two registers, and other types of
    /// 9 to 16 bytes not in every version.
    #[test]
    fn a_pair_of_scalars_is_told_from_other_rust_types() {
        let mut d = Dies::new(4, 0x1c, "clang LLVM (rustc version 1.90.0)");
        let [long, signed, int] =
            [("u64", 7, 8), ("i64", 5, 8), ("u32", 7, 4)].map(|(n, e, s)| d.base(n, e, s));
        let pointer = d.die(tag::POINTER_TYPE, false, &[A::R(at::TYPE, long)]);
        let attrs = [A::S(at::NAME, "either"), A::N(at::BYTE_SIZE, 8)];
        let either = d.die(tag::UNION_TYPE, true, &attrs);
        d.member(long, 0);
        d.end();
        let mut structs = Vec::new();
        for (name, members) in [
            ("&str", &[(pointer, 0), (long, 8)][..]),
            ("three", &[(int, 0), (int, 4), (long, 8)]),
            ("raw", &[(either, 0), (long, 8)]),
            ("one", &[(long, 0)]),
        ] {
            structs.push(d.class(name, 16));
            for &(ty, offset) in members {
                d.member(ty, offset);
            }
            d.end();
        }
        d.class("outer", 16);
        d.member(structs[0], 0);
        d.end();
        // Each with a variant that has no data.
        for (name, tag_type, variants) in [
            ("tagged", long, &[&[(long, 8)][..]][..]),
            ("same", int, &[&[(long, 8)], &[(long, 8)]]),
            ("mixed", long, &[&[(long, 8)], &[(signed, 8)]]),
            ("fields", int, &[&[(int, 4), (long, 8)]]),
            ("niche", long, &[&[(pointer, 0), (long, 8)]]),
        ] {
            d.class(name, 16);
            let mut bodies = vec![d.class("Empty", 16)];
            d.end();
            for members in variants {
                bodies.push(d.class(&format!("V{}", bodies.len()), 16));
                for &(ty, offset) in *members {
                    d.member(ty, offset);
                }
                d.end();
            }
            d.die(tag::VARIANT_PART, true, &[]);
            d.member(tag_type, 0);
            for body in bodies {
                d.die(tag::VARIANT, true, &[]);
                d.member(body, 0);
                d.end();
            }
            d.end();
            d.end();
        }
        let read = d.read();
        for (name, pair) in [
            ("&str", true),
            ("outer", true),
            ("three", false),
            ("raw", false),
            ("one", false),
            ("tagged", true),
            ("same", true),
            ("mixed", false),
            ("fields", false),
            ("niche", true),
        ] {
            let passed = ty(&read, DefKind::Struct, name).passed;
            assert_eq!(passed, pair.then_some(Passed::Value), "{name}");
        }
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
        assert!(d.truncated && d.units_failed == 1 && !d.is_whole());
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
