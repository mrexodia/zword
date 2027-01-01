//! PDB (Microsoft program database) reader: the MSF 7.0 container, the PDB
//! info stream, the TPI and IPI type streams, the DBI stream with its module
//! symbol streams, and the symbol record stream (globals, `S_UDT` typedefs,
//! public symbols).
//!
//! Every byte is untrusted: all reads are checked, every count is bounded
//! before anything is allocated from it, recursion through type indices is
//! bounded by depth, by a per-expression budget and by a visited stack, and
//! a malformed module is skipped (`units_failed`) while reading continues.
//! What is not read is said in `DebugInfo::problems`.

use std::cell::Cell;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::io::{Cursor, Read, Seek, SeekFrom};

trait ReadSeek: Read + Seek {}
impl<T: Read + Seek> ReadSeek for T {}

const MAX_STREAM_READ_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const MAX_DIRECTORY_INDEX_BYTES: usize = 64 * 1024 * 1024;

use crate::types::model::{
    DebugIdentity, DebugInfo, DebugLimits, DefKind, Encoding, Field, Function, Global, Location,
    MAX_ALIASES, MAX_MEMBERS, MAX_NAME_BYTES, MAX_TYPE_DEPTH, NO_FUNCTION_TYPE, PublicFunction,
    Signature, THIS, Ty, TypeDef, Variable,
};

/// Where the PE puts its sections: PDB symbols give section:offset;
/// VA = image_base + sections[section-1].0 + offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeLayout {
    pub image_base: u64,
    /// (RVA, virtual size) per section, in section-table order.
    pub sections: Vec<(u32, u32)>,
}

/// The image's machine, for register names and frame registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Machine {
    X64,
    X86,
    Arm64,
    /// Unknown to the caller: the DBI stream's machine field decides.
    Other,
}

const MSF7_MAGIC: &[u8] = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0";
const MSF2_MAGIC: &[u8] = b"Microsoft C/C++ program database 2.00\r\n";

/// Nodes visited for one top-level type expression (parameters, pointers,
/// arrays...), so a hostile graph of wide argument lists cannot explode.
const TYPE_BUDGET: usize = 1 << 14;
/// Type nodes built for one PDB, over all its fields, variables and
/// signatures. `TYPE_BUDGET` bounds one expression, but a 14-byte symbol
/// record or a 12-byte member can each name an expression that spends all of
/// it, so the per-expression bound alone lets a small file build
/// records x 16,384 nodes. The item limit (400,000 by default) at some 40
/// nodes an item gives this total; real PDBs use a handful of nodes per
/// item. At about 64 bytes a node it is on the order of 1 GiB at most.
/// Types converted after it is spent are `Unknown` with the reason, and the
/// result is marked truncated.
const MAX_TOTAL_TYPE_NODES: usize = 16 << 20;
/// Field-list bytes scanned in each of the two passes over a PDB's UDTs
/// (fingerprints, then definitions), as a multiple of the type stream plus
/// a constant. A list belongs to one UDT in real files, so a pass scans
/// less than the stream once; UDT records that all name one long chain of
/// lists (padding and method
/// members do not count toward `MAX_MEMBERS`) otherwise rescan it per UDT,
/// quadratic in the stream.
const FIELD_LIST_SCAN_FACTOR: u64 = 8;
const FIELD_LIST_SCAN_BASE: u64 = 4 << 20;
/// Module stream bytes copied for one PDB: twice the file plus 16 MiB.
/// Module records own their streams in real files (the sum is under the
/// file size); records that all name one large stream copied it per record.
const MODULE_BYTES_FACTOR: u64 = 2;
const MODULE_BYTES_BASE: u64 = 16 << 20;
/// LF_INDEX continuations followed for one field list.
const MAX_FIELD_LISTS: usize = 4096;
/// Symbol scope nesting (S_BLOCK32 inside S_BLOCK32 ...).
const MAX_SCOPE_DEPTH: usize = 1024;

/// A fast multiply-rotate hasher for maps keyed by type record indices
/// (a dense range the file cannot choose freely) and for structural
/// fingerprints. Maps keyed by names or addresses from the input keep the
/// default SipHash, so crafted collisions cannot make them quadratic.
#[derive(Default, Clone, Copy)]
struct FxHasher {
    h: u64,
}

impl FxHasher {
    fn add(&mut self, w: u64) {
        self.h = (self.h.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            if let Ok(a) = <[u8; 8]>::try_from(c) {
                self.add(u64::from_le_bytes(a));
            }
        }
        let mut last = [0u8; 8];
        for (d, s) in last.iter_mut().zip(chunks.remainder()) {
            *d = *s;
        }
        self.add(u64::from_le_bytes(last) ^ ((bytes.len() as u64) << 56));
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64);
    }
    fn write_u16(&mut self, v: u16) {
        self.add(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
    fn finish(&self) -> u64 {
        self.h
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

// Stream numbers.
const STREAM_INFO: usize = 1;
const STREAM_TPI: usize = 2;
const STREAM_DBI: usize = 3;
const STREAM_IPI: usize = 4;
const NO_STREAM: u16 = 0xffff;

// Type leaves.
const LF_VTSHAPE: u16 = 0x000a;
const LF_MODIFIER: u16 = 0x1001;
const LF_POINTER: u16 = 0x1002;
const LF_PROCEDURE: u16 = 0x1008;
const LF_MFUNCTION: u16 = 0x1009;
const LF_ARGLIST: u16 = 0x1201;
const LF_FIELDLIST: u16 = 0x1203;
const LF_BITFIELD: u16 = 0x1205;
const LF_BCLASS: u16 = 0x1400;
const LF_VBCLASS: u16 = 0x1401;
const LF_IVBCLASS: u16 = 0x1402;
const LF_INDEX: u16 = 0x1404;
const LF_VFUNCTAB: u16 = 0x1409;
const LF_FRIENDCLS: u16 = 0x140a;
const LF_VFUNCOFF: u16 = 0x140c;
const LF_ENUMERATE: u16 = 0x1502;
const LF_ARRAY: u16 = 0x1503;
const LF_CLASS: u16 = 0x1504;
const LF_STRUCTURE: u16 = 0x1505;
const LF_UNION: u16 = 0x1506;
const LF_ENUM: u16 = 0x1507;
const LF_FRIENDFCN: u16 = 0x150c;
const LF_MEMBER: u16 = 0x150d;
const LF_STMEMBER: u16 = 0x150e;
const LF_METHOD: u16 = 0x150f;
const LF_NESTTYPE: u16 = 0x1510;
const LF_ONEMETHOD: u16 = 0x1511;
const LF_NESTTYPEEX: u16 = 0x1512;
const LF_MEMBERMODIFY: u16 = 0x1513;
const LF_INTERFACE: u16 = 0x1519;
const LF_BINTERFACE: u16 = 0x151a;
const LF_FUNC_ID: u16 = 0x1601;
const LF_MFUNC_ID: u16 = 0x1602;
const LF_CLASS2: u16 = 0x1608;
const LF_STRUCTURE2: u16 = 0x1609;
const LF_UNION2: u16 = 0x160a;
const LF_INTERFACE2: u16 = 0x160b;

// UDT property bits.
const PROP_FWDREF: u16 = 0x80;
const PROP_UNIQUE_NAME: u16 = 0x200;

// Symbol kinds.
const S_END: u16 = 0x0006;
const S_FRAMEPROC: u16 = 0x1012;
const S_THUNK32: u16 = 0x1102;
const S_BLOCK32: u16 = 0x1103;
const S_WITH32: u16 = 0x1104;
const S_REGISTER: u16 = 0x1106;
const S_UDT: u16 = 0x1108;
const S_BPREL32: u16 = 0x110b;
const S_LDATA32: u16 = 0x110c;
const S_GDATA32: u16 = 0x110d;
const S_PUB32: u16 = 0x110e;
/// `S_PUB32` flags: the symbol is code, and it is a function.
const CVPSF_CODE: u32 = 0x1;
const CVPSF_FUNCTION: u32 = 0x2;
const S_LPROC32: u16 = 0x110f;
const S_GPROC32: u16 = 0x1110;
const S_REGREL32: u16 = 0x1111;
const S_GMANPROC: u16 = 0x112a;
const S_LMANPROC: u16 = 0x112b;
const S_SEPCODE: u16 = 0x1132;
const S_COMPILE2: u16 = 0x1116;
const S_COMPILE3: u16 = 0x113c;
/// The language byte of those two for rustc.
const CV_CFL_RUST: u8 = 0x15;
const S_LOCAL: u16 = 0x113e;
const S_DEFRANGE_FIRST: u16 = 0x113f;
const S_DEFRANGE_REGISTER: u16 = 0x1141;
const S_DEFRANGE_FRAMEPOINTER_REL: u16 = 0x1142;
const S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE: u16 = 0x1144;
const S_DEFRANGE_REGISTER_REL: u16 = 0x1145;
const S_LPROC32_ID: u16 = 0x1146;
const S_GPROC32_ID: u16 = 0x1147;
const S_INLINESITE: u16 = 0x114d;
const S_INLINESITE_END: u16 = 0x114e;
const S_PROC_ID_END: u16 = 0x114f;
const S_LPROC32_DPC: u16 = 0x1155;
const S_LPROC32_DPC_ID: u16 = 0x1156;
const S_INLINESITE2: u16 = 0x115d;

/// CodeView C13 symbol stream signature.
const CV_SIGNATURE_C13: u32 = 4;

// ---------------------------------------------------------------------------
// Byte reading
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8]) -> Self {
        Cur { b, p: 0 }
    }

    fn at(b: &'a [u8], p: usize) -> Self {
        Cur { b, p }
    }

    fn left(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let e = self.p.checked_add(n)?;
        let s = self.b.get(self.p..e)?;
        self.p = e;
        Some(s)
    }

    fn skip(&mut self, n: usize) -> Option<()> {
        self.take(n).map(|_| ())
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1)?.first().copied()
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    /// A NUL-terminated string (to the end when unterminated).
    fn cstr(&mut self) -> &'a [u8] {
        let rest = self.b.get(self.p..).unwrap_or(&[]);
        match rest.iter().position(|&c| c == 0) {
            Some(n) => {
                self.p = self.p.saturating_add(n + 1);
                rest.get(..n).unwrap_or(&[])
            }
            None => {
                self.p = self.b.len();
                rest
            }
        }
    }

    /// A CodeView numeric leaf. `Some(None)` for a value that is not an
    /// integer (a float, a string); `None` when malformed.
    fn numeric(&mut self) -> Option<Option<i128>> {
        let v = self.u16()?;
        if v < 0x8000 {
            return Some(Some(v as i128));
        }
        let r = match v {
            0x8000 => Some(i8::from_le_bytes(self.take(1)?.try_into().ok()?) as i128),
            0x8001 => Some(i16::from_le_bytes(self.take(2)?.try_into().ok()?) as i128),
            0x8002 => Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?) as i128),
            0x8003 => Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?) as i128),
            0x8004 => Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?) as i128),
            0x8009 => Some(i64::from_le_bytes(self.take(8)?.try_into().ok()?) as i128),
            0x800a => Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?) as i128),
            0x8017 => Some(i128::from_le_bytes(self.take(16)?.try_into().ok()?)),
            0x8018 => i128::try_from(u128::from_le_bytes(self.take(16)?.try_into().ok()?)).ok(),
            0x8005 | 0x800c => {
                self.skip(if v == 0x8005 { 4 } else { 8 })?;
                None
            }
            0x8006 | 0x801a => {
                self.skip(8)?;
                None
            }
            0x8007 => {
                self.skip(10)?;
                None
            }
            0x8008 | 0x800d | 0x8019 => {
                self.skip(16)?;
                None
            }
            0x800b => {
                self.skip(6)?;
                None
            }
            0x800e => {
                self.skip(20)?;
                None
            }
            0x800f => {
                self.skip(32)?;
                None
            }
            0x801c => {
                self.skip(2)?;
                None
            }
            0x8010 => {
                let n = self.u16()? as usize;
                self.skip(n)?;
                None
            }
            0x801b => {
                self.cstr();
                None
            }
            _ => return None,
        };
        Some(r)
    }
}

fn u16_at(b: &[u8], off: usize) -> Option<u16> {
    Cur::at(b, off).u16()
}

fn u32_at(b: &[u8], off: usize) -> Option<u32> {
    Cur::at(b, off).u32()
}

/// Decorated C++ public linkage names (`S_PUB32`) routinely exceed 512 bytes;
/// allow up to 4 KiB before cutting so MSVC demangling and raw spelling stay intact.
const MAX_PUBLIC_NAME_BYTES: usize = 4096;

/// A name from the input: lossy UTF-8, at most `MAX_NAME_BYTES`.
fn name_of(raw: &[u8], cut: &mut usize) -> String {
    name_of_limit(raw, MAX_NAME_BYTES, cut)
}

fn name_of_limit(raw: &[u8], max: usize, cut: &mut usize) -> String {
    let lim = raw.get(..raw.len().min(max)).unwrap_or(&[]);
    let mut s = String::from_utf8_lossy(lim).into_owned();
    if raw.len() > max || s.len() > max {
        *cut += 1;
        truncate_to(&mut s, max);
    }
    s
}

fn truncate_to(s: &mut String, max: usize) {
    if s.len() <= max {
        return;
    }
    let mut n = max;
    while n > 0 && !s.is_char_boundary(n) {
        n -= 1;
    }
    s.truncate(n);
}

// ---------------------------------------------------------------------------
// MSF container
// ---------------------------------------------------------------------------

struct Msf<'a> {
    file: RefCell<Box<dyn ReadSeek + 'a>>,
    file_len: u64,
    stream_bytes: Cell<u64>,
    block_size: usize,
    num_blocks: u32,
    /// Per stream: None for a nil stream, else (size, block list).
    streams: Vec<Option<(u32, Vec<u32>)>>,
}

impl<'a> Msf<'a> {
    fn parse(file: &'a [u8]) -> Result<Msf<'a>, String> {
        Self::parse_reader(Cursor::new(file), file.len() as u64)
    }

    fn parse_reader(reader: impl Read + Seek + 'a, file_len: u64) -> Result<Msf<'a>, String> {
        let mut file = RefCell::new(Box::new(reader) as Box<dyn ReadSeek + 'a>);
        let mut header = Vec::new();
        file.get_mut()
            .take(56)
            .read_to_end(&mut header)
            .map_err(|e| e.to_string())?;
        let file_head = header.as_slice();
        if file_head.starts_with(MSF2_MAGIC) {
            return Err(
                "unsupported: MSF 2.0 (pre-VC 7) program database; only MSF 7.0 is read".into(),
            );
        }
        if !file_head.starts_with(MSF7_MAGIC) {
            return Err("not a PDB: no MSF 7.0 signature".into());
        }
        let mut c = Cur::at(file_head, MSF7_MAGIC.len());
        let short = || "PDB superblock is truncated".to_string();
        let block_size = c.u32().ok_or_else(short)?;
        let _free_map = c.u32().ok_or_else(short)?;
        let num_blocks = c.u32().ok_or_else(short)?;
        let dir_bytes = c.u32().ok_or_else(short)?;
        let _unknown = c.u32().ok_or_else(short)?;
        let map_addr = c.u32().ok_or_else(short)?;
        if !(512..=32768).contains(&block_size) || !block_size.is_power_of_two() {
            return Err(format!(
                "PDB block size {block_size} is not a power of two in 512..=32768"
            ));
        }
        let bs = block_size as usize;
        if (num_blocks as u64) * (block_size as u64) > file_len {
            return Err(format!(
                "PDB says {num_blocks} blocks of {block_size} bytes but the file has {} bytes (truncated?)",
                file_len
            ));
        }
        if dir_bytes as u64 > file_len {
            return Err(format!(
                "PDB stream directory of {dir_bytes} bytes is larger than the file"
            ));
        }
        let dir_blocks = (dir_bytes as usize).div_ceil(bs);
        // The superblock field at 0x34 is the first entry of an array of
        // block-map page numbers that runs to the end of the superblock. The
        // pages it names need not be adjacent; together they list the blocks
        // of the stream directory.
        let map_len = dir_blocks * 4;
        let map_pages = map_len.div_ceil(bs);
        let map_capacity = (bs - 0x34) / 4;
        if map_pages > map_capacity {
            return Err(format!(
                "PDB stream directory needs {map_pages} block map pages, more than the superblock lists ({map_capacity})"
            ));
        }
        if (dir_bytes as u64) + ((map_pages.max(1) * bs) as u64) > MAX_DIRECTORY_INDEX_BYTES as u64
        {
            return Err(format!(
                "PDB stream directory exceeds the {MAX_DIRECTORY_INDEX_BYTES}-byte index budget"
            ));
        }
        let mut msf = Msf {
            file,
            file_len,
            stream_bytes: Cell::new(0),
            block_size: bs,
            num_blocks,
            streams: Vec::new(),
        };
        // The page numbers after the first are read from the superblock
        // itself, block 0, which `num_blocks` covers.
        let mut pages = vec![map_addr];
        if map_pages > 1 {
            let mut superblock = vec![0; 0x34 + map_pages * 4];
            msf.read_block(0, &mut superblock)
                .ok_or("PDB superblock is truncated")?;
            let mut sc = Cur::at(&superblock, 0x38);
            for _ in 1..map_pages {
                pages.push(sc.u32().ok_or("PDB superblock is truncated")?);
            }
        }
        let mut map = vec![0; map_pages.max(1) * bs];
        for (&page, block) in pages.iter().zip(map.chunks_mut(bs)) {
            msf.read_block(page, block)
                .ok_or_else(|| format!("PDB block map block {page} is outside the file"))?;
        }
        let mut dir = vec![0; dir_bytes as usize];
        let mut mc = Cur::new(&map);
        for chunk in dir.chunks_mut(bs) {
            let b = mc.u32().ok_or("PDB block map is truncated")?;
            msf.read_block(b, chunk)
                .ok_or_else(|| format!("PDB stream directory block {b} is outside the file"))?;
        }
        let mut dc = Cur::new(&dir);
        let n = dc.u32().ok_or("PDB stream directory is empty")? as usize;
        if n.saturating_mul(4) > dc.left() {
            return Err(format!(
                "PDB stream directory claims {n} streams, more than it can hold"
            ));
        }
        let per_stream =
            std::mem::size_of::<u32>() + std::mem::size_of::<Option<(u32, Vec<u32>)>>();
        let mut index_bytes = n
            .checked_mul(per_stream)
            .and_then(|bytes| bytes.checked_add(dir.len() + map.len()))
            .filter(|&bytes| bytes <= MAX_DIRECTORY_INDEX_BYTES)
            .ok_or_else(|| {
                format!(
                    "PDB stream directory exceeds the {MAX_DIRECTORY_INDEX_BYTES}-byte index budget"
                )
            })?;
        let mut sizes = Vec::with_capacity(n);
        for _ in 0..n {
            sizes.push(dc.u32().ok_or("PDB stream directory is truncated")?);
        }
        let mut streams = Vec::with_capacity(n);
        for (i, &size) in sizes.iter().enumerate() {
            if size == u32::MAX {
                streams.push(None);
                continue;
            }
            let nb = (size as usize).div_ceil(bs);
            if nb.saturating_mul(4) > dc.left() {
                return Err(format!(
                    "PDB stream {i} of {size} bytes needs more block numbers than the directory holds"
                ));
            }
            index_bytes = nb.checked_mul(std::mem::size_of::<u32>())
                .and_then(|bytes| index_bytes.checked_add(bytes))
                .filter(|&bytes| bytes <= MAX_DIRECTORY_INDEX_BYTES)
                .ok_or_else(|| format!("PDB stream directory exceeds the {MAX_DIRECTORY_INDEX_BYTES}-byte index budget"))?;
            let mut blocks = Vec::with_capacity(nb);
            for _ in 0..nb {
                blocks.push(dc.u32().ok_or("PDB stream directory is truncated")?);
            }
            streams.push(Some((size, blocks)));
        }
        msf.streams = streams;
        Ok(msf)
    }

    fn read_block(&self, i: u32, out: &mut [u8]) -> Option<()> {
        if i >= self.num_blocks || out.len() > self.block_size {
            return None;
        }
        let start = u64::from(i).checked_mul(self.block_size as u64)?;
        if start.checked_add(self.block_size as u64)? > self.file_len {
            return None;
        }
        let mut file = self.file.borrow_mut();
        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(out).ok()?;
        Some(())
    }

    fn present(&self, i: usize) -> bool {
        matches!(self.streams.get(i), Some(Some(_)))
    }

    /// A stream's bytes, at most `max` long.
    fn stream(&self, i: usize, max: usize) -> Result<Vec<u8>, String> {
        self.stream_prefix(i, usize::MAX, max)
    }

    /// The first `want` bytes of a stream (all of it when shorter), at most
    /// `max` long.
    fn stream_prefix(&self, i: usize, want: usize, max: usize) -> Result<Vec<u8>, String> {
        let Some(Some((size, blocks))) = self.streams.get(i) else {
            return Err(format!("stream {i} is absent"));
        };
        let size = (*size as usize).min(want);
        if size > max {
            return Err(format!(
                "stream {i} has {size} bytes, more than the {max}-byte limit"
            ));
        }
        if size as u64 > self.file_len {
            return Err(format!(
                "stream {i} claims {size} bytes, more than the file"
            ));
        }
        let bytes_read = size as u64;
        let total = self
            .stream_bytes
            .get()
            .checked_add(bytes_read)
            .ok_or("PDB stream read budget exceeded")?;
        if total > MAX_STREAM_READ_BYTES {
            return Err("PDB stream read budget exceeded".into());
        }
        self.stream_bytes.set(total);
        let mut out = vec![0; size];
        for (&b, chunk) in blocks.iter().zip(out.chunks_mut(self.block_size)) {
            self.read_block(b, chunk)
                .ok_or_else(|| format!("stream {i} block {b} is outside the file"))?;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Info and DBI streams
// ---------------------------------------------------------------------------

struct InfoStream {
    version: u32,
    age: u32,
    guid: [u8; 16],
}

fn parse_info(s: &[u8]) -> Option<InfoStream> {
    let mut c = Cur::new(s);
    let version = c.u32()?;
    let _signature = c.u32()?;
    let age = c.u32()?;
    let guid: [u8; 16] = c.take(16)?.try_into().ok()?;
    Some(InfoStream { version, age, guid })
}

#[derive(Default)]
struct Dbi {
    age: u32,
    sym_records: u16,
    machine: u16,
    modules: std::ops::Range<usize>,
    optional: std::ops::Range<usize>,
}

fn parse_dbi(s: &[u8]) -> Result<Dbi, String> {
    let mut c = Cur::new(s);
    let short = || "DBI header is truncated".to_string();
    let sig = c.u32().ok_or_else(short)?;
    if sig != u32::MAX {
        return Err("unsupported: DBI stream of the old (pre-VC 4.1) format".into());
    }
    let _ver = c.u32().ok_or_else(short)?;
    let age = c.u32().ok_or_else(short)?;
    let _gsi = c.u16().ok_or_else(short)?;
    let _build = c.u16().ok_or_else(short)?;
    let _psi = c.u16().ok_or_else(short)?;
    let _dllver = c.u16().ok_or_else(short)?;
    let sym_records = c.u16().ok_or_else(short)?;
    let _rbld = c.u16().ok_or_else(short)?;
    let mut sizes = [0usize; 6];
    // ModInfo, SectionContribution, SectionMap, SourceInfo, TypeServerMap.
    for sz in sizes.iter_mut().take(5) {
        let v = c.i32().ok_or_else(short)?;
        *sz = usize::try_from(v).map_err(|_| "DBI substream size is negative".to_string())?;
    }
    let _mfc = c.u32().ok_or_else(short)?;
    let opt = c.i32().ok_or_else(short)?;
    let ec = c.i32().ok_or_else(short)?;
    let _flags = c.u16().ok_or_else(short)?;
    let machine = c.u16().ok_or_else(short)?;
    let _pad = c.u32().ok_or_else(short)?;
    let opt = usize::try_from(opt).map_err(|_| "DBI substream size is negative".to_string())?;
    let ec = usize::try_from(ec).map_err(|_| "DBI substream size is negative".to_string())?;
    sizes[5] = ec;
    let start = 64usize;
    let mod_end = start.checked_add(sizes[0]).ok_or_else(short)?;
    let mut p = start;
    for sz in sizes {
        p = p.checked_add(sz).ok_or_else(short)?;
    }
    let opt_end = p.checked_add(opt).ok_or_else(short)?;
    if mod_end > s.len() {
        return Err("DBI module substream runs past the stream".into());
    }
    let optional = if opt_end <= s.len() { p..opt_end } else { 0..0 };
    Ok(Dbi {
        age,
        sym_records,
        machine,
        modules: start..mod_end,
        optional,
    })
}

struct ModuleInfo {
    stream: u16,
    sym_bytes: u32,
    name: String,
}

fn parse_modules(
    dbi: &[u8],
    range: std::ops::Range<usize>,
    cut: &mut usize,
) -> Result<Vec<ModuleInfo>, String> {
    let sub = dbi.get(range).ok_or("DBI module substream out of range")?;
    let mut out = Vec::with_capacity(sub.len() / 64);
    let mut c = Cur::new(sub);
    while c.left() >= 64 {
        let fixed = c.take(64).ok_or("DBI module record truncated")?;
        let stream = u16_at(fixed, 34).ok_or("DBI module record truncated")?;
        let sym_bytes = u32_at(fixed, 36).ok_or("DBI module record truncated")?;
        let name = c.cstr();
        let _obj = c.cstr();
        let pad = (4 - c.p % 4) % 4;
        c.p = c.p.saturating_add(pad).min(sub.len());
        out.push(ModuleInfo {
            stream,
            sym_bytes,
            name: name_of(name, cut),
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Type streams (TPI, IPI)
// ---------------------------------------------------------------------------

struct TypeTable<'a> {
    data: &'a [u8],
    begin: u32,
    /// (offset of the leaf, length including the leaf) per record.
    recs: Vec<(u32, u32)>,
}

struct Ticker {
    n: usize,
    max: usize,
    hit: bool,
}

impl Ticker {
    /// Count one visited record; false once the bound is reached.
    fn tick(&mut self) -> bool {
        if self.n >= self.max {
            self.hit = true;
            return false;
        }
        self.n += 1;
        true
    }
}

impl<'a> TypeTable<'a> {
    fn parse(
        s: &'a [u8],
        what: &str,
        info: &mut DebugInfo,
        ticker: &mut Ticker,
    ) -> Option<TypeTable<'a>> {
        let mut c = Cur::new(s);
        let (Some(version), Some(hsize), Some(begin), Some(end), Some(bytes)) =
            (c.u32(), c.u32(), c.u32(), c.u32(), c.u32())
        else {
            info.problem(format!("{what} header is truncated"));
            return None;
        };
        if hsize < 56 || end < begin || begin < 0x1000 {
            info.problem(format!("{what} header is malformed (version {version})"));
            return None;
        }
        let start = hsize as usize;
        let Some(data) = s.get(start..) else {
            info.problem(format!("{what} header is larger than the stream"));
            return None;
        };
        let data = if (bytes as usize) <= data.len() {
            data.get(..bytes as usize).unwrap_or(&[])
        } else {
            info.problem(format!(
                "{what} says {bytes} record bytes but has {}",
                data.len()
            ));
            data
        };
        let want = (end - begin) as usize;
        let mut recs = Vec::with_capacity(want.min(data.len() / 4));
        let mut p = 0usize;
        while recs.len() < want && p + 4 <= data.len() {
            if !ticker.tick() {
                break;
            }
            let Some(len) = u16_at(data, p) else { break };
            let len = len as usize;
            if len < 2 {
                info.problem(format!("{what} record at 0x{p:x} has length {len}"));
                break;
            }
            let e = p + 2 + len;
            if e > data.len() {
                info.problem(format!("{what} record at 0x{p:x} runs past the stream"));
                break;
            }
            recs.push(((p + 2) as u32, len as u32));
            p = e;
        }
        if recs.len() < want && !ticker.hit {
            info.problem(format!(
                "{what} declares {want} records but {} could be read",
                recs.len()
            ));
        }
        Some(TypeTable { data, begin, recs })
    }

    fn get(&self, idx: u32) -> Option<(u16, &'a [u8])> {
        let i = idx.checked_sub(self.begin)? as usize;
        let &(off, len) = self.recs.get(i)?;
        let rec = self
            .data
            .get(off as usize..(off as usize).checked_add(len as usize)?)?;
        Some((u16_at(rec, 0)?, rec.get(2..)?))
    }

    fn indices(&self) -> std::ops::Range<u32> {
        self.begin..self.begin.saturating_add(self.recs.len() as u32)
    }
}

fn unknown(reason: impl Into<String>) -> Ty {
    Ty::Unknown {
        reason: reason.into(),
        size: None,
    }
}

fn base(name: &str, size: u32, encoding: Encoding) -> Ty {
    Ty::Base {
        name: name.to_string(),
        size,
        encoding,
    }
}

/// A function named only by public symbols: `raw` is the name kept and
/// `others` the rest at its address. A decorated C++ name gives the
/// qualified name and, when it is read in full, the prototype.
///
/// Names the linker folded onto one address need not state one prototype
/// (`this` of another class, `operator delete` folded with other
/// functions), so a prototype is given only when every name at the address
/// decodes to the same one; otherwise the name and its aliases are kept
/// and the entry states no types. `pointer_size` is `None` for a machine
/// whose pointer width the reader does not know, which gives none either.
fn public_function(
    raw: String,
    address: u64,
    others: Vec<String>,
    pointer_size: Option<u32>,
) -> PublicFunction {
    let signature = pointer_size.and_then(|size| {
        let signature = crate::demangle_msvc::function_signature(&raw, size)?;
        others
            .iter()
            .all(|other| {
                crate::demangle_msvc::function_signature(other, size).as_ref() == Some(&signature)
            })
            .then_some(signature)
    });
    let qualified = crate::demangle_msvc::qualified_name(&raw);
    let display =
        |name: &String| crate::demangle_msvc::qualified_name(name).unwrap_or_else(|| name.clone());
    let alias_count = others.len();
    let aliases = others.iter().take(MAX_ALIASES).map(display).collect();
    let (name, linkage_name) = match qualified {
        Some(name) => (name, Some(raw)),
        None => (raw, None),
    };
    PublicFunction {
        name,
        linkage_name,
        address,
        signature,
        aliases,
        alias_count,
    }
}

/// A CodeView simple (primitive) type index below 0x1000.
fn simple_type(idx: u32) -> Ty {
    use Encoding::*;
    let kind = idx & 0xff;
    let mode = (idx >> 8) & 0xf;
    let t = match kind {
        0x00 => unknown("no type (T_NOTYPE)"),
        0x03 => Ty::Void,
        0x08 => base("HRESULT", 4, Signed),
        0x10 => base("signed char", 1, SignedChar),
        0x20 => base("unsigned char", 1, UnsignedChar),
        0x70 => base("char", 1, SignedChar),
        0x71 => base("wchar_t", 2, Unsigned),
        0x7a => base("char16_t", 2, Unsigned),
        0x7b => base("char32_t", 4, Unsigned),
        0x7c => base("char8_t", 1, UnsignedChar),
        0x68 => base("__int8", 1, Signed),
        0x69 => base("unsigned __int8", 1, Unsigned),
        0x11 | 0x72 => base("short", 2, Signed),
        0x21 | 0x73 => base("unsigned short", 2, Unsigned),
        0x12 => base("long", 4, Signed),
        0x22 => base("unsigned long", 4, Unsigned),
        0x74 => base("int", 4, Signed),
        0x75 => base("unsigned int", 4, Unsigned),
        0x13 | 0x76 => base("long long", 8, Signed),
        0x23 | 0x77 => base("unsigned long long", 8, Unsigned),
        0x14 | 0x78 => base("__int128", 16, Signed),
        0x24 | 0x79 => base("unsigned __int128", 16, Unsigned),
        0x40 => base("float", 4, Float),
        0x41 => base("double", 8, Float),
        0x42 => base("long double", 10, Float),
        0x43 => base("__float128", 16, Float),
        0x44 => base("__real48", 6, Float),
        0x46 => base("_Float16", 2, Float),
        0x30 => base("bool", 1, Bool),
        0x31 => base("__bool16", 2, Bool),
        0x32 => base("__bool32", 4, Bool),
        0x33 => base("__bool64", 8, Bool),
        0x50 => base("_Complex float", 8, Other),
        0x51 => base("_Complex double", 16, Other),
        0x52 => base("_Complex long double", 20, Other),
        0x53 => base("_Complex __float128", 32, Other),
        k => unknown(format!("CodeView basic type 0x{k:02x}")),
    };
    if mode == 0 {
        return t;
    }
    let size = match mode {
        1 => 2,
        2 | 3 | 4 => 4,
        5 => 6,
        6 => 8,
        7 => 16,
        m => return unknown(format!("CodeView pointer mode {m}")),
    };
    Ty::Pointer {
        to: Box::new(t),
        size,
        reference: false,
    }
}

fn simple_size(idx: u32) -> Option<u64> {
    match simple_type(idx) {
        Ty::Base { size, .. } | Ty::Pointer { size, .. } => Some(size as u64),
        _ => None,
    }
}

fn calling_convention(cc: u8) -> Option<String> {
    let s = match cc {
        0x00 | 0x01 => "cdecl",
        0x02 | 0x03 => "pascal",
        0x04 | 0x05 => "fastcall",
        0x07 | 0x08 => "stdcall",
        0x09 | 0x0a => "syscall",
        0x0b => "thiscall",
        0x11 => "armcall",
        0x16 => "clrcall",
        0x18 => "vectorcall",
        0x19 => "swift",
        _ => return None,
    };
    Some(s.to_string())
}

/// The header of an LF_CLASS / LF_STRUCTURE / LF_INTERFACE / LF_UNION /
/// LF_ENUM record.
struct Udt<'a> {
    kind: DefKind,
    prop: u16,
    field: u32,
    size: Option<u64>,
    name: &'a [u8],
    unique: Option<&'a [u8]>,
    utype: u32,
}

impl Udt<'_> {
    fn fwd(&self) -> bool {
        self.prop & PROP_FWDREF != 0
    }
    /// The key under which a forward reference finds its definition.
    fn key(&self) -> &[u8] {
        self.unique.unwrap_or(self.name)
    }
}

fn parse_udt(leaf: u16, body: &[u8]) -> Option<Udt<'_>> {
    let mut c = Cur::new(body);
    match leaf {
        LF_CLASS | LF_STRUCTURE | LF_INTERFACE | LF_UNION => {
            let _count = c.u16()?;
            let prop = c.u16()?;
            let field = c.u32()?;
            if leaf != LF_UNION {
                let _derived = c.u32()?;
                let _vshape = c.u32()?;
            }
            let size = c.numeric()?.and_then(|v| u64::try_from(v).ok());
            let name = c.cstr();
            let unique = if prop & PROP_UNIQUE_NAME != 0 {
                Some(c.cstr())
            } else {
                None
            };
            let kind = if leaf == LF_UNION {
                DefKind::Union
            } else {
                DefKind::Struct
            };
            Some(Udt {
                kind,
                prop,
                field,
                size,
                name,
                unique,
                utype: 0,
            })
        }
        LF_ENUM => {
            let _count = c.u16()?;
            let prop = c.u16()?;
            let utype = c.u32()?;
            let field = c.u32()?;
            let name = c.cstr();
            let unique = if prop & PROP_UNIQUE_NAME != 0 {
                Some(c.cstr())
            } else {
                None
            };
            Some(Udt {
                kind: DefKind::Enum,
                prop,
                field,
                size: None,
                name,
                unique,
                utype,
            })
        }
        _ => None,
    }
}

fn is_anonymous(name: &[u8]) -> bool {
    fn contains(h: &[u8], n: &[u8]) -> bool {
        h.windows(n.len()).any(|w| w == n)
    }
    name.is_empty()
        || contains(name, b"<unnamed-")
        || contains(name, b"<anonymous-")
        || name.starts_with(b"__unnamed")
}

fn anon_name(kind: DefKind, idx: u32) -> String {
    format!("__anon_{}_{idx:x}", kind.keyword())
}

/// The name of a class's pointer to its table of virtual functions, as the
/// debugger of Visual Studio shows it.
const TABLE_POINTER: &str = "__vfptr";

/// One member of a field list.
enum Member<'a> {
    /// The pointer to the table of virtual functions of a class that has
    /// one of its own. The record states no offset: it is always at 0.
    Table {
        ty: u32,
    },
    Data {
        ty: u32,
        offset: u64,
        name: &'a [u8],
    },
    Base {
        ty: u32,
        offset: u64,
    },
    Enumerate {
        value: i128,
        name: &'a [u8],
    },
}

/// Converts type indices to the model.
struct Conv<'a> {
    tpi: Option<TypeTable<'a>>,
    /// UDT record index -> the (kind, name) a reference to it uses.
    names: FxMap<u32, (DefKind, String)>,
    /// Forward reference index -> definition index.
    fwd_def: FxMap<u32, u32>,
    budget: usize,
    stack: Vec<u32>,
    names_cut: usize,
    /// Type nodes left for the whole PDB (`MAX_TOTAL_TYPE_NODES`).
    total_left: usize,
    total_cut: bool,
    /// Field-list bytes `members` may still scan in the current pass over
    /// the UDTs (fingerprints, then definitions), and the budget of a pass.
    field_bytes_left: Cell<u64>,
    field_bytes_budget: u64,
    field_bytes_cut: Cell<bool>,
}

impl<'a> Conv<'a> {
    fn rec(&self, idx: u32) -> Option<(u16, &'a [u8])> {
        self.tpi.as_ref().and_then(|t| t.get(idx))
    }

    /// A type for one top-level use (a field, a variable, a signature).
    fn top(&mut self, idx: u32) -> Ty {
        self.budget = TYPE_BUDGET;
        self.stack.clear();
        self.ty(idx, 0)
    }

    fn ty(&mut self, idx: u32, depth: usize) -> Ty {
        // Every node built is charged, simple types included: an argument
        // list of 4,096 simple types costs 4,096, not the one unit of the
        // procedure that names it (4,096 such procedures as the parameters
        // of another were 16.7 million nodes for 4,097 units).
        if self.budget == 0 {
            return unknown("type expression too large");
        }
        if self.total_left == 0 {
            self.total_cut = true;
            return unknown("type node limit of the PDB reached");
        }
        self.budget -= 1;
        self.total_left -= 1;
        if idx < 0x1000 {
            return simple_type(idx);
        }
        if depth >= MAX_TYPE_DEPTH {
            return unknown(format!("type nesting deeper than {MAX_TYPE_DEPTH}"));
        }
        if self.stack.contains(&idx) {
            return unknown(format!("type 0x{idx:x} refers to itself"));
        }
        let Some((leaf, body)) = self.rec(idx) else {
            return unknown(format!("type index 0x{idx:x} is out of range"));
        };
        self.stack.push(idx);
        let t = self.leaf_ty(idx, leaf, body, depth);
        self.stack.pop();
        t
    }

    fn leaf_ty(&mut self, idx: u32, leaf: u16, body: &'a [u8], depth: usize) -> Ty {
        let bad = || {
            unknown(format!(
                "malformed CodeView leaf 0x{leaf:04x} at type 0x{idx:x}"
            ))
        };
        let mut c = Cur::new(body);
        match leaf {
            LF_MODIFIER => {
                let (Some(r), Some(attr)) = (c.u32(), c.u16()) else {
                    return bad();
                };
                let inner = self.ty(r, depth + 1);
                let (is_const, is_volatile) = (attr & 1 != 0, attr & 2 != 0);
                if !is_const && !is_volatile {
                    return inner;
                }
                Ty::Qualified {
                    ty: Box::new(inner),
                    is_const,
                    is_volatile,
                }
            }
            LF_POINTER => {
                let (Some(r), Some(attr)) = (c.u32(), c.u32()) else {
                    return bad();
                };
                let size = pointer_size(attr);
                let mode = (attr >> 5) & 7;
                if mode == 2 || mode == 3 {
                    return Ty::Unknown {
                        reason: "pointer to member".into(),
                        size: Some(size as u64),
                    };
                }
                let to = self.ty(r, depth + 1);
                let p = Ty::Pointer {
                    to: Box::new(to),
                    size,
                    reference: mode == 1 || mode == 4,
                };
                let (is_const, is_volatile) = (attr & (1 << 10) != 0, attr & (1 << 9) != 0);
                if is_const || is_volatile {
                    Ty::Qualified {
                        ty: Box::new(p),
                        is_const,
                        is_volatile,
                    }
                } else {
                    p
                }
            }
            LF_ARRAY => {
                let (Some(elem), Some(_index)) = (c.u32(), c.u32()) else {
                    return bad();
                };
                let Some(total) = c.numeric() else {
                    return bad();
                };
                let total = total.and_then(|v| u64::try_from(v).ok());
                let count = match (total, self.size_of(elem, depth + 1)) {
                    (Some(t), Some(e)) if t > 0 && e > 0 => Some(t / e),
                    _ => None,
                };
                let of = self.ty(elem, depth + 1);
                Ty::Array {
                    of: Box::new(of),
                    count,
                }
            }
            LF_PROCEDURE | LF_MFUNCTION => match self.signature(leaf, body, depth) {
                Some(s) => Ty::Function(Box::new(s)),
                None => bad(),
            },
            LF_CLASS | LF_STRUCTURE | LF_INTERFACE | LF_UNION | LF_ENUM => {
                match self.names.get(&idx) {
                    Some((kind, name)) => Ty::Named {
                        kind: *kind,
                        name: name.clone(),
                    },
                    None => bad(),
                }
            }
            LF_BITFIELD => match c.u32() {
                Some(r) => self.ty(r, depth + 1),
                None => bad(),
            },
            LF_CLASS2 | LF_STRUCTURE2 | LF_UNION2 | LF_INTERFACE2 => unknown(format!(
                "CodeView leaf 0x{leaf:04x} (v2 class/struct/union) is not read"
            )),
            LF_VTSHAPE => unknown("vtable shape"),
            _ => unknown(format!("CodeView leaf 0x{leaf:04x} is not a type")),
        }
    }

    /// A procedure's signature (`this` not included for member functions).
    fn signature(&mut self, leaf: u16, body: &'a [u8], depth: usize) -> Option<Signature> {
        let mut c = Cur::new(body);
        let rv = c.u32()?;
        if leaf == LF_MFUNCTION {
            let _class = c.u32()?;
            let _this = c.u32()?;
        }
        let cc = c.u8()?;
        let _attr = c.u8()?;
        let _n = c.u16()?;
        let arglist = c.u32()?;
        let ret = match self.ty(rv, depth + 1) {
            Ty::Void => None,
            t => Some(t),
        };
        let mut sig = Signature {
            ret,
            params: Vec::new(),
            variadic: false,
            calling_convention: calling_convention(cc),
        };
        if arglist == 0 {
            return Some(sig);
        }
        match self.rec(arglist) {
            Some((LF_ARGLIST, args)) => {
                let mut a = Cur::new(args);
                let count = a.u32()? as usize;
                let n = count.min(a.left() / 4).min(MAX_MEMBERS);
                for i in 0..n {
                    let t = a.u32()?;
                    if t == 0 && i + 1 == count {
                        sig.variadic = true;
                        break;
                    }
                    let ty = self.ty(t, depth + 1);
                    // A parameter refused for a spent budget says why; the
                    // ones after it would only repeat it.
                    let cut = matches!(ty, Ty::Unknown { .. })
                        && (self.budget == 0 || self.total_left == 0);
                    sig.params.push((String::new(), ty));
                    if cut {
                        break;
                    }
                }
            }
            _ => {
                sig.params
                    .push((String::new(), unknown("argument list is not an LF_ARGLIST")));
            }
        }
        Some(sig)
    }

    /// The byte size of a type, when known.
    fn size_of(&self, idx: u32, depth: usize) -> Option<u64> {
        if idx < 0x1000 {
            return simple_size(idx);
        }
        if depth >= MAX_TYPE_DEPTH {
            return None;
        }
        let (leaf, body) = self.rec(idx)?;
        let mut c = Cur::new(body);
        match leaf {
            LF_MODIFIER | LF_BITFIELD => self.size_of(c.u32()?, depth + 1),
            LF_POINTER => {
                let _r = c.u32()?;
                Some(pointer_size(c.u32()?) as u64)
            }
            LF_ARRAY => {
                c.skip(8)?;
                c.numeric()?.and_then(|v| u64::try_from(v).ok())
            }
            LF_CLASS | LF_STRUCTURE | LF_INTERFACE | LF_UNION | LF_ENUM => {
                if let Some(&d) = self.fwd_def.get(&idx)
                    && d != idx
                {
                    return self.size_of(d, depth + 1);
                }
                let udt = parse_udt(leaf, body)?;
                if udt.fwd() {
                    return None;
                }
                if udt.kind == DefKind::Enum {
                    self.size_of(udt.utype, depth + 1)
                } else {
                    udt.size
                }
            }
            _ => None,
        }
    }

    /// The members of a field list, following LF_INDEX continuations.
    fn members(
        &self,
        first: u32,
        mut info: Option<&mut DebugInfo>,
        owner: &str,
    ) -> (Vec<Member<'a>>, bool) {
        let mut out = Vec::new();
        // Lists already read: almost always one, so a short vector first.
        let mut seen: Vec<u32> = Vec::new();
        let mut seen_many: HashSet<u32> = HashSet::new();
        let mut next = Some(first);
        let mut cut = false;
        while let Some(list) = next.take() {
            let repeat = if seen.len() < 16 {
                let r = seen.contains(&list);
                seen.push(list);
                r
            } else {
                !seen_many.insert(list) || seen.contains(&list)
            };
            if repeat || seen.len() + seen_many.len() > MAX_FIELD_LISTS {
                if let Some(i) = info.as_deref_mut() {
                    i.problem(format!(
                        "{owner}: field list continuation loop or chain too long"
                    ));
                }
                break;
            }
            let Some((LF_FIELDLIST, body)) = self.rec(list) else {
                if let Some(i) = info.as_deref_mut() {
                    i.problem(format!(
                        "{owner}: field list 0x{list:x} is missing or not an LF_FIELDLIST"
                    ));
                }
                break;
            };
            let left = self.field_bytes_left.get();
            if body.len() as u64 > left {
                // Reported once, at the end of the read.
                self.field_bytes_cut.set(true);
                break;
            }
            self.field_bytes_left.set(left - body.len() as u64);
            let mut c = Cur::new(body);
            while c.left() > 0 {
                // Padding bytes LF_PAD0..LF_PAD15.
                if let Some(&b) = body.get(c.p)
                    && b >= 0xf0
                {
                    let n = ((b & 0x0f) as usize).max(1);
                    c.p = c.p.saturating_add(n);
                    continue;
                }
                if out.len() >= MAX_MEMBERS {
                    cut = true;
                    break;
                }
                let Some(kind) = c.u16() else { break };
                let ok = self.member(kind, &mut c, &mut out, &mut next);
                if ok.is_none() {
                    if let Some(i) = info.as_deref_mut() {
                        i.problem(format!(
                            "{owner}: field list member 0x{kind:04x} is malformed or not read; the rest of the list is skipped"
                        ));
                    }
                    break;
                }
            }
            if cut {
                break;
            }
        }
        (out, cut)
    }

    fn member(
        &self,
        kind: u16,
        c: &mut Cur<'a>,
        out: &mut Vec<Member<'a>>,
        next: &mut Option<u32>,
    ) -> Option<()> {
        let uoff = |v: Option<i128>| v.and_then(|v| u64::try_from(v).ok());
        match kind {
            LF_MEMBER => {
                let _attr = c.u16()?;
                let ty = c.u32()?;
                let offset = uoff(c.numeric()?)?;
                let name = c.cstr();
                out.push(Member::Data { ty, offset, name });
            }
            LF_BCLASS | LF_BINTERFACE => {
                let _attr = c.u16()?;
                let ty = c.u32()?;
                let offset = uoff(c.numeric()?)?;
                out.push(Member::Base { ty, offset });
            }
            LF_VBCLASS | LF_IVBCLASS => {
                c.skip(2 + 4 + 4)?;
                c.numeric()?;
                c.numeric()?;
            }
            LF_ENUMERATE => {
                let _attr = c.u16()?;
                let value = c.numeric()?.unwrap_or(0);
                let name = c.cstr();
                out.push(Member::Enumerate { value, name });
            }
            LF_INDEX => {
                c.skip(2)?;
                *next = Some(c.u32()?);
            }
            LF_STMEMBER | LF_NESTTYPEEX | LF_MEMBERMODIFY => {
                c.skip(6)?;
                c.cstr();
            }
            LF_NESTTYPE | LF_FRIENDFCN => {
                c.skip(6)?;
                c.cstr();
            }
            LF_METHOD => {
                c.skip(6)?;
                c.cstr();
            }
            LF_ONEMETHOD => {
                let attr = c.u16()?;
                c.skip(4)?;
                let mprop = (attr >> 2) & 7;
                if mprop == 4 || mprop == 6 {
                    c.skip(4)?;
                }
                c.cstr();
            }
            LF_VFUNCTAB => {
                c.skip(2)?;
                out.push(Member::Table { ty: c.u32()? });
            }
            LF_FRIENDCLS => c.skip(6)?,
            LF_VFUNCOFF => c.skip(10)?,
            _ => return None,
        }
        Some(())
    }
}

fn pointer_size(attr: u32) -> u32 {
    let size = (attr >> 13) & 0x3f;
    if size != 0 {
        return size;
    }
    match attr & 0x1f {
        0x0a | 0x0b => 4,
        0x0c => 8,
        0x00 => 2,
        _ => 4,
    }
}

// ---------------------------------------------------------------------------
// Registers
// ---------------------------------------------------------------------------

/// CodeView register number to name (AMD64: CV_AMD64_*, e.g. 328 rax, 330
/// rcx, 334 rbp, 335 rsp; x86: CV_REG_*; ARM64: CV_ARM64_*).
pub fn register_name(machine: Machine, number: u16) -> Option<&'static str> {
    const X86_LOW: [&str; 34] = [
        "al", "cl", "dl", "bl", "ah", "ch", "dh", "bh", "ax", "cx", "dx", "bx", "sp", "bp", "si",
        "di", "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "es", "cs", "ss", "ds", "fs",
        "gs", "ip", "flags", "eip", "eflags",
    ];
    const ST: [&str; 8] = ["st0", "st1", "st2", "st3", "st4", "st5", "st6", "st7"];
    const MM: [&str; 8] = ["mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7"];
    const XMM: [&str; 16] = [
        "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
        "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    ];
    const YMM: [&str; 16] = [
        "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10",
        "ymm11", "ymm12", "ymm13", "ymm14", "ymm15",
    ];
    let n = number as usize;
    let pick = |table: &'static [&'static str], first: usize| -> Option<&'static str> {
        n.checked_sub(first).and_then(|i| table.get(i).copied())
    };
    match machine {
        Machine::X86 => match n {
            1..=34 => pick(&X86_LOW, 1),
            128..=135 => pick(&ST, 128),
            146..=153 => pick(&MM, 146),
            154..=161 => pick(&XMM, 154),
            _ => None,
        },
        Machine::X64 => {
            const AMD64_LOW: [&str; 33] = [
                "al", "cl", "dl", "bl", "ah", "ch", "dh", "bh", "ax", "cx", "dx", "bx", "sp", "bp",
                "si", "di", "eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "es", "cs",
                "ss", "ds", "fs", "gs", "flags", "rip", "eflags",
            ];
            const GPR64: [&str; 20] = [
                "sil", "dil", "bpl", "spl", "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp",
                "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15",
            ];
            const RB: [&str; 8] = ["r8b", "r9b", "r10b", "r11b", "r12b", "r13b", "r14b", "r15b"];
            const RW: [&str; 8] = ["r8w", "r9w", "r10w", "r11w", "r12w", "r13w", "r14w", "r15w"];
            const RD: [&str; 8] = ["r8d", "r9d", "r10d", "r11d", "r12d", "r13d", "r14d", "r15d"];
            match n {
                1..=33 => pick(&AMD64_LOW, 1),
                128..=135 => pick(&ST, 128),
                146..=153 => pick(&MM, 146),
                154..=161 => pick(&XMM, 154),
                252..=259 => XMM.get(n - 252 + 8).copied(),
                324..=343 => pick(&GPR64, 324),
                344..=351 => pick(&RB, 344),
                352..=359 => pick(&RW, 352),
                360..=367 => pick(&RD, 360),
                368..=383 => pick(&YMM, 368),
                _ => None,
            }
        }
        Machine::Arm64 => {
            const W: [&str; 32] = [
                "w0", "w1", "w2", "w3", "w4", "w5", "w6", "w7", "w8", "w9", "w10", "w11", "w12",
                "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24",
                "w25", "w26", "w27", "w28", "w29", "w30", "wzr",
            ];
            const X: [&str; 34] = [
                "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12",
                "x13", "x14", "x15", "x16", "x17", "x18", "x19", "x20", "x21", "x22", "x23", "x24",
                "x25", "x26", "x27", "x28", "x29", "x30", "sp", "xzr", "pc",
            ];
            const S: [&str; 32] = [
                "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12",
                "s13", "s14", "s15", "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23", "s24",
                "s25", "s26", "s27", "s28", "s29", "s30", "s31",
            ];
            const D: [&str; 32] = [
                "d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d11", "d12",
                "d13", "d14", "d15", "d16", "d17", "d18", "d19", "d20", "d21", "d22", "d23", "d24",
                "d25", "d26", "d27", "d28", "d29", "d30", "d31",
            ];
            const Q: [&str; 32] = [
                "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11", "q12",
                "q13", "q14", "q15", "q16", "q17", "q18", "q19", "q20", "q21", "q22", "q23", "q24",
                "q25", "q26", "q27", "q28", "q29", "q30", "q31",
            ];
            match n {
                10..=41 => pick(&W, 10),
                50..=83 => pick(&X, 50),
                100..=131 => pick(&S, 100),
                140..=171 => pick(&D, 140),
                180..=211 => pick(&Q, 180),
                _ => None,
            }
        }
        Machine::Other => None,
    }
}

/// CV_ALLREG_VFRAME: x86 "virtual frame", not a machine register.
const CV_VFRAME: u16 = 30006;

fn register_relative(machine: Machine, reg: u16, off: i32) -> Location {
    match register_name(machine, reg) {
        Some(b) => Location::Frame {
            base: b.into(),
            offset: off as i64,
        },
        None if reg == CV_VFRAME => Location::Complex {
            what: "frame-relative to a virtual frame".into(),
        },
        None => Location::Complex {
            what: format!("relative to CodeView register {reg}"),
        },
    }
}

/// The frame register an S_FRAMEPROC encodes (2 bits) for a machine.
fn frame_register(machine: Machine, code: u32) -> Option<&'static str> {
    match (machine, code) {
        (Machine::X64, 1) => Some("rsp"),
        (Machine::X64, 2) => Some("rbp"),
        (Machine::X64, 3) => Some("r13"),
        (Machine::X86, 2) => Some("ebp"),
        (Machine::X86, 3) => Some("ebx"),
        (Machine::Arm64, 1) => Some("sp"),
        (Machine::Arm64, 2) => Some("x29"),
        (Machine::Arm64, 3) => Some("x19"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Symbols
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scope {
    Proc,
    Block,
    Inline,
    Other,
}

struct VarRec {
    var: Variable,
    /// From S_LOCAL flags; None for records without a parameter flag.
    param: Option<bool>,
    /// The scope (procedure or block) the record is in.
    scope: u32,
}

struct ProcBuild {
    func: Function,
    /// Signature came from a type record.
    sig_known: bool,
    frame_flags: Option<u32>,
    vars: Vec<VarRec>,
    /// The procedure's own scope id.
    scope: u32,
    cut: bool,
}

struct PendingLocal<'a> {
    name: String,
    ty: u32,
    flags: u16,
    ranges: Vec<(u16, &'a [u8])>,
    scope: u32,
}

/// How definite a location is, for merging repeated records of a variable.
fn location_rank(l: &Location) -> u8 {
    match l {
        Location::None => 0,
        Location::Complex { .. } => 1,
        _ => 2,
    }
}

struct Ctx<'a> {
    conv: Conv<'a>,
    ipi: Option<TypeTable<'a>>,
    machine: Machine,
    image_base: u64,
    sections: Vec<(u32, u32)>,
    limits: DebugLimits,
    ticker: Ticker,
    info: DebugInfo,
    global_seen: HashSet<(u64, String)>,
    bad_addresses: usize,
    items_cut: bool,
    unresolved_ids: usize,
    /// Who compiled the module that is read.
    rust: bool,
    msvc: bool,
}

impl<'a> Ctx<'a> {
    fn address(&self, seg: u16, off: u32) -> Option<u64> {
        let &(rva, _) = self.sections.get((seg as usize).checked_sub(1)?)?;
        self.image_base
            .checked_add(rva as u64)?
            .checked_add(off as u64)
    }

    /// Count a symbol whose address cannot be computed; section 0 is an
    /// absolute symbol (`__ImageBase`, constants), skipped without comment.
    fn bad_address(&mut self, seg: u16) {
        if seg != 0 {
            self.bad_addresses += 1;
        }
    }

    fn items(&self) -> usize {
        self.info.types.len()
            + self.info.functions.len()
            + self.info.public_functions.len()
            + self.info.globals.len()
    }

    fn room(&mut self) -> bool {
        if self.items() < self.limits.max_items {
            return true;
        }
        if !self.items_cut {
            self.items_cut = true;
            self.info.truncated = true;
            self.info.problem(format!(
                "item limit of {} reached: the rest is cut",
                self.limits.max_items
            ));
        }
        false
    }

    fn add_global(&mut self, name: String, address: u64, ty: Ty) {
        if !self.global_seen.insert((address, name.clone())) || !self.room() {
            return;
        }
        self.info.globals.push(Global {
            name,
            linkage_name: None,
            address,
            ty,
            source_file: None,
            decl_line: None,
            compile_unit: None,
        });
    }

    fn name(&mut self, raw: &[u8]) -> String {
        name_of(raw, &mut self.conv.names_cut)
    }

    fn public_name(&mut self, raw: &[u8]) -> String {
        name_of_limit(raw, MAX_PUBLIC_NAME_BYTES, &mut self.conv.names_cut)
    }

    fn proc_signature(&mut self, kind: u16, typ: u32) -> (Signature, bool) {
        let tpi_idx = if matches!(kind, S_GPROC32_ID | S_LPROC32_ID | S_LPROC32_DPC_ID) {
            let id = self.ipi.as_ref().and_then(|t| t.get(typ));
            match id {
                Some((LF_FUNC_ID | LF_MFUNC_ID, body)) => u32_at(body, 4),
                _ => None,
            }
        } else {
            Some(typ)
        };
        let Some(t) = tpi_idx else {
            self.unresolved_ids += 1;
            return (
                Signature {
                    ret: Some(unknown("function id not resolved through the IPI stream")),
                    ..Default::default()
                },
                false,
            );
        };
        if t >= 0x1000
            && let Some((leaf @ (LF_PROCEDURE | LF_MFUNCTION), body)) = self.conv.rec(t)
        {
            self.conv.budget = TYPE_BUDGET;
            self.conv.stack.clear();
            if let Some(mut s) = self.conv.signature(leaf, body, 0) {
                if leaf == LF_MFUNCTION
                    && let Some(this) = self.receiver(body)
                {
                    // Rust's `self` has a parameter record like the others.
                    let name = if self.rust { "" } else { THIS };
                    s.params.insert(0, (name.into(), this));
                }
                return (s, true);
            }
        }
        let reason = match t {
            0 => NO_FUNCTION_TYPE.to_owned(),
            _ => format!("type 0x{t:x} is not a procedure type"),
        };
        (
            Signature {
                ret: Some(unknown(reason)),
                ..Default::default()
            },
            false,
        )
    }

    /// The type of `this` in a member function's type record; a static
    /// member has none. A virtual function of a second base class is
    /// entered with a pointer into the object (`thisadjust`), which is no
    /// pointer to its class.
    fn receiver(&mut self, body: &[u8]) -> Option<Ty> {
        let this = u32_at(body, 8).filter(|&this| this != 0)?;
        let mut ty = self.conv.top(this);
        while let Ty::Qualified { ty: inner, .. } = ty {
            ty = *inner;
        }
        if let Ty::Pointer { to, .. } = &mut ty
            && u32_at(body, 20) != Some(0)
        {
            **to = Ty::Void;
        }
        Some(ty)
    }

    /// The register that holds a parameter when the function is entered:
    /// one of its live ranges starts there.
    fn entry_register(&self, p: &PendingLocal, low: u64) -> Option<String> {
        p.ranges
            .iter()
            .filter(|(kind, _)| *kind == S_DEFRANGE_REGISTER)
            .find_map(|&(_, body)| {
                let mut c = Cur::new(body);
                let register = c.u16()?;
                c.skip(2)?;
                let (offset, section) = (c.u32()?, c.u16()?);
                (self.address(section, offset)? == low)
                    .then(|| register_name(self.machine, register))
                    .flatten()
                    .map(str::to_owned)
            })
    }

    /// Whether a CodeView live range (offset, section, length) covers the
    /// whole function.
    fn covers(&self, range: &[u8], low: u64, high: Option<u64>) -> bool {
        let mut c = Cur::new(range);
        let (Some(off), Some(seg), Some(len)) = (c.u32(), c.u16(), c.u16()) else {
            return false;
        };
        let Some(start) = self.address(seg, off) else {
            return false;
        };
        start <= low && high.is_some_and(|h| start.saturating_add(len as u64) >= h)
    }

    fn local_location(&self, p: &PendingLocal, pb: &ProcBuild) -> Location {
        let frame_flags = pb.frame_flags;
        let is_param = p.flags & 1 != 0;
        if p.ranges.is_empty() {
            return Location::None;
        }
        if p.ranges.len() > 1 {
            return Location::Complex {
                what: "live ranges".into(),
            };
        }
        let Some(&(kind, body)) = p.ranges.first() else {
            return Location::None;
        };
        let mut c = Cur::new(body);
        let live = Location::Complex {
            what: "live ranges".into(),
        };
        let fp = |c: &mut Cur, has_range: bool| -> Location {
            let Some(off) = c.i32() else {
                return live.clone();
            };
            if has_range {
                if c.skip(8).is_none() || c.left() != 0 {
                    return live.clone();
                }
            }
            let code = frame_flags.map(|f| {
                if is_param {
                    (f >> 16) & 3
                } else {
                    (f >> 14) & 3
                }
            });
            match code.and_then(|code| frame_register(self.machine, code)) {
                Some(base) => Location::Frame {
                    base: base.into(),
                    offset: off as i64,
                },
                None => Location::Complex {
                    what: "frame-relative to a virtual frame".into(),
                },
            }
        };
        match kind {
            S_DEFRANGE_FRAMEPOINTER_REL => fp(&mut c, true),
            S_DEFRANGE_FRAMEPOINTER_REL_FULL_SCOPE => fp(&mut c, false),
            S_DEFRANGE_REGISTER => {
                // A register holds the variable only for its range: say so
                // unless that range is the whole function.
                let (Some(reg), Some(_attr), Some(range)) = (c.u16(), c.u16(), c.take(8)) else {
                    return live;
                };
                if c.left() != 0 || !self.covers(range, pb.func.low, pb.func.high) {
                    return live;
                }
                match register_name(self.machine, reg) {
                    Some(n) => Location::Register { name: n.into() },
                    None => live,
                }
            }
            S_DEFRANGE_REGISTER_REL => {
                let (Some(reg), Some(flags), Some(off)) = (c.u16(), c.u16(), c.i32()) else {
                    return live;
                };
                if flags != 0 || c.skip(8).is_none() || c.left() != 0 {
                    return live;
                }
                register_relative(self.machine, reg, off)
            }
            _ => live,
        }
    }

    fn push_var(&mut self, cur: &mut Option<ProcBuild>, rec: VarRec) {
        let Some(pb) = cur.as_mut() else { return };
        if pb.vars.len() >= self.limits.max_variables_per_function {
            if !pb.cut {
                pb.cut = true;
                self.info.truncated = true;
                self.info.problem(format!(
                    "{}: more than {} variables; the rest are cut",
                    pb.func.name, self.limits.max_variables_per_function
                ));
            }
            return;
        }
        pb.vars.push(rec);
    }

    fn flush_local(&mut self, cur: &mut Option<ProcBuild>, pending: &mut Option<PendingLocal>) {
        let Some(p) = pending.take() else { return };
        let Some(pb) = cur.as_ref() else { return };
        let mut loc = self.local_location(&p, pb);
        if p.flags & 1 != 0
            && matches!(loc, Location::Complex { .. })
            && let Some(name) = self.entry_register(&p, pb.func.low)
        {
            loc = Location::Entry { name };
        }
        let ty = self.conv.top(p.ty);
        let rec = VarRec {
            var: Variable {
                name: p.name,
                ty,
                location: loc,
            },
            param: Some(p.flags & 1 != 0),
            scope: p.scope,
        };
        self.push_var(cur, rec);
    }

    fn finish_proc(&mut self, pb: ProcBuild) {
        let ProcBuild {
            mut func,
            sig_known,
            vars: raw_vars,
            scope: proc_scope,
            ..
        } = pb;
        // Optimised MSVC output repeats a variable (several S_LOCAL records,
        // S_REGREL32 home slots): one variable per scope and name, flagged a
        // parameter when any record says so, with the first definite
        // location. MSVC writes the S_LOCAL records of parameters without a
        // live range last, and one home slot for each parameter in the order
        // of the declaration. LLVM writes no home slots, and its S_LOCAL
        // records are sorted by the number of the parameter.
        let homes: Vec<String> = raw_vars
            .iter()
            .filter(|v| v.scope == proc_scope && v.param.is_none())
            .map(|v| v.var.name.clone())
            .collect();
        let live = |v: &VarRec| !matches!(v.var.location, Location::None);
        let mut records = raw_vars.iter().filter(|v| v.param == Some(true));
        let mut unordered = self.msvc && records.clone().any(live) && !records.all(live);
        // At most `max_variables_per_function` records: a linear search.
        let mut vars: Vec<VarRec> = Vec::with_capacity(raw_vars.len());
        for v in raw_vars {
            let same = vars
                .iter_mut()
                .find(|m| m.scope == v.scope && m.var.name == v.var.name);
            match same {
                Some(m) if !v.var.name.is_empty() => {
                    if v.param == Some(true) {
                        m.param = Some(true);
                    }
                    if location_rank(&m.var.location) == 0 && location_rank(&v.var.location) > 0 {
                        m.var.location = v.var.location;
                    }
                }
                _ => vars.push(v),
            }
        }
        // `this` is known by its name, the others are matched below.
        let this = func
            .signature
            .params
            .first()
            .is_some_and(|(name, _)| name == THIS)
            .then(|| {
                let (name, ty) = func.signature.params.remove(0);
                let record = vars
                    .iter()
                    .position(|v| v.scope == proc_scope && v.var.name == THIS);
                Variable {
                    name,
                    ty,
                    location: record.map_or(Location::None, |at| vars.remove(at).var.location),
                }
            });
        let n = func.signature.params.len();
        let flagged = vars.iter().any(|v| v.param == Some(true));
        let mut params = Vec::new();
        let mut locals = Vec::new();
        if flagged {
            for v in vars {
                if v.param == Some(true) {
                    params.push(v.var);
                } else {
                    locals.push(v.var);
                }
            }
            let home = |p: &Variable| {
                let mut at = (0..homes.len()).filter(|&at| homes[at] == p.name);
                at.next().filter(|_| at.next().is_none())
            };
            if params.iter().all(|p| home(p).is_some()) {
                params.sort_by_cached_key(home);
                unordered = false;
            }
            if sig_known
                && !func.rust
                && params.len() == n + 1
                && let Some(i) = params.iter().position(|p| p.name == THIS)
            {
                locals.insert(0, params.remove(i));
            }
            if unordered {
                self.info.note(format!(
                    "{}: the order of the parameter records is not known",
                    func.name
                ));
            } else if !sig_known {
                func.signature.params = params
                    .iter()
                    .map(|p| (p.name.clone(), p.ty.clone()))
                    .collect();
            } else if params.len() == n {
                for (s, p) in func.signature.params.iter_mut().zip(&params) {
                    s.0 = p.name.clone();
                }
            } else {
                self.info.note(format!(
                    "{}: {} parameter records but the signature has {n} parameters",
                    func.name,
                    params.len()
                ));
            }
        } else {
            let outer: Vec<usize> = vars
                .iter()
                .enumerate()
                .filter(|(_, v)| v.scope == proc_scope)
                .map(|(i, _)| i)
                .take(n)
                .collect();
            let matches = n > 0
                && outer.len() == n
                && outer
                    .iter()
                    .zip(&func.signature.params)
                    .all(|(&i, (_, t))| vars.get(i).is_some_and(|v| &v.var.ty == t));
            for (i, v) in vars.into_iter().enumerate() {
                if matches && outer.contains(&i) {
                    params.push(v.var);
                } else {
                    locals.push(v.var);
                }
            }
            if matches {
                for (s, p) in func.signature.params.iter_mut().zip(&params) {
                    s.0 = p.name.clone();
                }
            }
        }
        if let Some(this) = this {
            let declared = (this.name.clone(), this.ty.clone());
            func.signature.params.insert(0, declared);
            params.insert(0, this);
        }
        func.params = params;
        func.locals = locals;
        if self.room() {
            self.info.functions.push(func);
        }
    }

    /// Read one module's symbol stream.
    fn read_module<'d>(
        &mut self,
        data: &'d [u8],
        sym_bytes: usize,
        module: &str,
    ) -> Result<(), String> {
        let end = sym_bytes.min(data.len());
        if sym_bytes > data.len() {
            return Err(format!(
                "{module}: symbol size {sym_bytes} is larger than its stream"
            ));
        }
        if end < 4 {
            return Ok(());
        }
        let sig = u32_at(data, 0).ok_or("symbol stream truncated")?;
        if sig != CV_SIGNATURE_C13 {
            return Err(format!(
                "{module}: unsupported symbol stream signature {sig}"
            ));
        }
        (self.rust, self.msvc) = (false, false);
        let mut p = 4usize;
        let mut stack: Vec<(Scope, u32)> = Vec::new();
        let mut next_scope: u32 = 0;
        let mut cur: Option<ProcBuild> = None;
        let mut pending: Option<PendingLocal<'d>> = None;
        let mut result = Ok(());
        while p + 4 <= end {
            if !self.ticker.tick() {
                break;
            }
            let Some(len) = u16_at(data, p) else { break };
            let len = len as usize;
            if len < 2 {
                result = Err(format!(
                    "{module}: symbol record of length {len} at 0x{p:x}"
                ));
                break;
            }
            let rend = p + 2 + len;
            if rend > end {
                result = Err(format!(
                    "{module}: symbol record at 0x{p:x} runs past the stream"
                ));
                break;
            }
            let kind = u16_at(data, p + 2).unwrap_or(0);
            let body = data.get(p + 4..rend).unwrap_or(&[]);
            p = rend;
            // Live ranges of the last S_LOCAL. Kinds 0x1170.. right after one
            // are newer MSVC range records this reader does not decode; they
            // still make the location `Complex`.
            if (S_DEFRANGE_FIRST..=S_DEFRANGE_REGISTER_REL).contains(&kind)
                || (pending.is_some() && (0x1170..0x1200).contains(&kind))
            {
                if let Some(pl) = pending.as_mut()
                    && pl.ranges.len() < 64
                {
                    pl.ranges.push((kind, body));
                }
                continue;
            }
            self.flush_local(&mut cur, &mut pending);
            let in_inline = stack.iter().any(|s| s.0 == Scope::Inline);
            let scope = stack.last().map(|s| s.1).unwrap_or(0);
            let outer = cur.as_ref().is_some_and(|pb| pb.scope == scope);
            let mut c = Cur::new(body);
            match kind {
                S_COMPILE2 | S_COMPILE3 => {
                    self.rust = body.first() == Some(&CV_CFL_RUST);
                    let compiler = body.get(if kind == S_COMPILE3 { 22 } else { 18 }..);
                    self.msvc = compiler.is_some_and(|name| name.starts_with(b"Microsoft"));
                }
                S_GPROC32 | S_LPROC32 | S_GPROC32_ID | S_LPROC32_ID | S_LPROC32_DPC
                | S_LPROC32_DPC_ID => {
                    if stack.len() >= MAX_SCOPE_DEPTH {
                        result = Err(format!(
                            "{module}: scopes nested deeper than {MAX_SCOPE_DEPTH}"
                        ));
                        break;
                    }
                    if cur.is_some() {
                        push_scope(&mut stack, &mut next_scope, Scope::Other);
                        continue;
                    }
                    let parsed = (|| {
                        c.skip(24)?;
                        let typ = c.u32()?;
                        let off = c.u32()?;
                        let seg = c.u16()?;
                        let _flags = c.u8()?;
                        let len = u32_at(body, 12)?;
                        Some((typ, off, seg, len, c.cstr()))
                    })();
                    push_scope(&mut stack, &mut next_scope, Scope::Proc);
                    let Some((typ, off, seg, len, raw)) = parsed else {
                        self.info
                            .problem(format!("{module}: malformed procedure record"));
                        stack.pop();
                        push_scope(&mut stack, &mut next_scope, Scope::Other);
                        continue;
                    };
                    let name = self.name(raw);
                    let Some(low) = self.address(seg, off) else {
                        self.bad_address(seg);
                        stack.pop();
                        push_scope(&mut stack, &mut next_scope, Scope::Other);
                        continue;
                    };
                    let (signature, sig_known) = self.proc_signature(kind, typ);
                    let external = matches!(kind, S_GPROC32 | S_GPROC32_ID);
                    cur = Some(ProcBuild {
                        func: Function {
                            name,
                            linkage_name: None,
                            low,
                            high: low.checked_add(len as u64),
                            signature,
                            params: Vec::new(),
                            locals: Vec::new(),
                            external,
                            rust: self.rust,
                            c: false,
                            go: false,
                            reordered: false,
                            name_only: false,
                            source_file: None,
                            decl_line: None,
                            compile_unit: (!module.is_empty()).then(|| module.to_owned()),
                        },
                        sig_known,
                        frame_flags: None,
                        vars: Vec::new(),
                        scope: stack.last().map(|s| s.1).unwrap_or(0),
                        cut: false,
                    });
                }
                S_BLOCK32 | S_THUNK32 | S_WITH32 | S_SEPCODE | S_GMANPROC | S_LMANPROC => {
                    if stack.len() >= MAX_SCOPE_DEPTH {
                        result = Err(format!(
                            "{module}: scopes nested deeper than {MAX_SCOPE_DEPTH}"
                        ));
                        break;
                    }
                    push_scope(
                        &mut stack,
                        &mut next_scope,
                        if kind == S_BLOCK32 {
                            Scope::Block
                        } else {
                            Scope::Other
                        },
                    );
                }
                S_INLINESITE | S_INLINESITE2 => {
                    if stack.len() >= MAX_SCOPE_DEPTH {
                        result = Err(format!(
                            "{module}: scopes nested deeper than {MAX_SCOPE_DEPTH}"
                        ));
                        break;
                    }
                    push_scope(&mut stack, &mut next_scope, Scope::Inline);
                }
                S_END | S_PROC_ID_END | S_INLINESITE_END => {
                    if stack.pop().map(|s| s.0) == Some(Scope::Proc)
                        && let Some(pb) = cur.take()
                    {
                        self.finish_proc(pb);
                    }
                }
                S_FRAMEPROC => {
                    if let Some(pb) = cur.as_mut()
                        && outer
                    {
                        pb.frame_flags = u32_at(body, 22);
                    }
                }
                S_LOCAL if cur.is_some() && !in_inline => {
                    let (Some(ty), Some(flags)) = (c.u32(), c.u16()) else {
                        continue;
                    };
                    let name = self.name(c.cstr());
                    pending = Some(PendingLocal {
                        name,
                        ty,
                        flags,
                        ranges: Vec::new(),
                        scope,
                    });
                }
                S_REGREL32 if cur.is_some() && !in_inline => {
                    let (Some(off), Some(ty), Some(reg)) = (c.i32(), c.u32(), c.u16()) else {
                        continue;
                    };
                    let name = self.name(c.cstr());
                    let location = register_relative(self.machine, reg, off);
                    let ty = self.conv.top(ty);
                    self.push_var(
                        &mut cur,
                        VarRec {
                            var: Variable { name, ty, location },
                            param: None,
                            scope,
                        },
                    );
                }
                S_BPREL32 if cur.is_some() && !in_inline => {
                    let (Some(off), Some(ty)) = (c.i32(), c.u32()) else {
                        continue;
                    };
                    let name = self.name(c.cstr());
                    let base = match self.machine {
                        Machine::X86 => "ebp",
                        Machine::Arm64 => "x29",
                        _ => "rbp",
                    };
                    let ty = self.conv.top(ty);
                    let location = Location::Frame {
                        base: base.into(),
                        offset: off as i64,
                    };
                    self.push_var(
                        &mut cur,
                        VarRec {
                            var: Variable { name, ty, location },
                            param: None,
                            scope,
                        },
                    );
                }
                S_REGISTER if cur.is_some() && !in_inline => {
                    let (Some(ty), Some(reg)) = (c.u32(), c.u16()) else {
                        continue;
                    };
                    let name = self.name(c.cstr());
                    let location = match register_name(self.machine, reg) {
                        Some(r) => Location::Register { name: r.into() },
                        None => Location::Complex {
                            what: format!("CodeView register {reg}"),
                        },
                    };
                    let ty = self.conv.top(ty);
                    self.push_var(
                        &mut cur,
                        VarRec {
                            var: Variable { name, ty, location },
                            param: None,
                            scope,
                        },
                    );
                }
                S_GDATA32 | S_LDATA32 => {
                    let (Some(ty), Some(off), Some(seg)) = (c.u32(), c.u32(), c.u16()) else {
                        continue;
                    };
                    let raw = c.cstr();
                    let Some(address) = self.address(seg, off) else {
                        self.bad_address(seg);
                        continue;
                    };
                    let name = self.name(raw);
                    let ty = self.conv.top(ty);
                    if cur.is_some() {
                        if !in_inline {
                            let var = Variable {
                                name,
                                ty,
                                location: Location::Static { address },
                            };
                            self.push_var(
                                &mut cur,
                                VarRec {
                                    var,
                                    param: None,
                                    scope: u32::MAX,
                                },
                            );
                        }
                    } else {
                        self.add_global(name, address, ty);
                    }
                }
                _ => {}
            }
        }
        self.flush_local(&mut cur, &mut pending);
        if let Some(pb) = cur.take() {
            self.info
                .problem(format!("{module}: procedure {} has no S_END", pb.func.name));
            self.finish_proc(pb);
        }
        result
    }
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

/// Just the identity (GUID, age) from the info and DBI streams: cheap, for
/// the match check before a full read.
pub fn identity(bytes: &[u8]) -> Result<DebugIdentity, String> {
    identity_msf(Msf::parse(bytes)?)
}

pub fn identity_file(file: &mut std::fs::File) -> Result<DebugIdentity, String> {
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    identity_msf(Msf::parse_reader(file, len)?)
}

fn identity_msf(msf: Msf<'_>) -> Result<DebugIdentity, String> {
    let info = msf.stream_prefix(STREAM_INFO, 28, 28)?;
    let is = parse_info(&info).ok_or("PDB info stream is truncated")?;
    let mut age = is.age;
    if msf.present(STREAM_DBI) {
        let head = msf.stream_prefix(STREAM_DBI, 64, 64)?;
        if head.len() < 12 {
            return Err("DBI header is truncated".into());
        }
        if u32_at(&head, 0) == Some(u32::MAX) {
            age = u32_at(&head, 8).ok_or("DBI header is truncated")?;
        }
    }
    Ok(DebugIdentity {
        build_id: None,
        pdb_guid: Some(is.guid),
        pdb_age: Some(age),
    })
}

/// Read a PDB. When `layout` is None, the PDB's own section header stream
/// (DBI optional debug header) gives the sections and the image base is 0:
/// addresses are then RVAs, and a problem says so.
pub fn read(
    bytes: &[u8],
    layout: Option<&PeLayout>,
    machine: Machine,
    limits: &DebugLimits,
) -> DebugInfo {
    read_bounded(bytes, layout, machine, limits, MAX_TOTAL_TYPE_NODES)
}

pub fn read_file(
    file: &mut std::fs::File,
    layout: Option<&PeLayout>,
    machine: Machine,
    limits: &DebugLimits,
) -> DebugInfo {
    let parsed = file
        .metadata()
        .map_err(|e| e.to_string())
        .and_then(|metadata| {
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            Msf::parse_reader(file, metadata.len())
        });
    read_msf(parsed, layout, machine, limits, MAX_TOTAL_TYPE_NODES)
}

/// [`read`] with the PDB-wide type node limit given (tests use a small one).
fn read_bounded(
    bytes: &[u8],
    layout: Option<&PeLayout>,
    machine: Machine,
    limits: &DebugLimits,
    max_type_nodes: usize,
) -> DebugInfo {
    read_msf(Msf::parse(bytes), layout, machine, limits, max_type_nodes)
}

fn read_msf(
    parsed: Result<Msf<'_>, String>,
    layout: Option<&PeLayout>,
    machine: Machine,
    limits: &DebugLimits,
    max_type_nodes: usize,
) -> DebugInfo {
    let mut info = DebugInfo {
        format: "pdb",
        ..Default::default()
    };
    let msf = match parsed {
        Ok(m) => m,
        Err(e) => {
            info.problem(e);
            return info;
        }
    };
    let max = limits.max_section_bytes;
    match msf
        .stream(STREAM_INFO, max.min(1 << 24))
        .ok()
        .as_deref()
        .and_then(parse_info)
    {
        Some(is) => {
            info.version = is.version;
            info.identity.pdb_guid = Some(is.guid);
            info.identity.pdb_age = Some(is.age);
        }
        None => info.problem("PDB info stream is missing or truncated"),
    }
    let mut ticker = Ticker {
        n: 0,
        max: limits.max_records,
        hit: false,
    };

    // DBI.
    let dbi_bytes = if msf.present(STREAM_DBI) {
        match msf.stream(STREAM_DBI, max) {
            Ok(b) => b,
            Err(e) => {
                info.problem(format!("DBI stream not read: {e}"));
                Vec::new()
            }
        }
    } else {
        info.problem("PDB has no DBI stream: no modules, functions or globals");
        Vec::new()
    };
    let dbi = if dbi_bytes.is_empty() {
        None
    } else {
        match parse_dbi(&dbi_bytes) {
            Ok(d) => Some(d),
            Err(e) => {
                info.problem(e);
                None
            }
        }
    };
    if let Some(d) = &dbi {
        info.identity.pdb_age = Some(d.age);
    }
    let machine = match machine {
        Machine::Other => match dbi.as_ref().map(|d| d.machine) {
            Some(0x8664) => Machine::X64,
            Some(0x14c) => Machine::X86,
            Some(0xaa64) => Machine::Arm64,
            _ => Machine::Other,
        },
        m => m,
    };

    // Sections.
    let (image_base, sections) = match layout {
        Some(l) => (l.image_base, l.sections.clone()),
        None => {
            let mut secs = Vec::new();
            let opt = dbi
                .as_ref()
                .and_then(|d| dbi_bytes.get(d.optional.clone()))
                .unwrap_or(&[]);
            if u16_at(opt, 4 * 2).is_some_and(|s| s != NO_STREAM) {
                info.problem("PDB has OMAP streams: addresses are not translated through them");
            }
            match u16_at(opt, 5 * 2) {
                Some(s) if s != NO_STREAM => match msf.stream(s as usize, max) {
                    Ok(sh) => {
                        for h in sh.chunks_exact(40) {
                            if let (Some(vsize), Some(va)) = (u32_at(h, 8), u32_at(h, 12)) {
                                secs.push((va, vsize));
                            }
                        }
                    }
                    Err(e) => info.problem(format!("section header stream not read: {e}")),
                },
                _ => info.problem(
                    "PDB has no section header stream: symbol addresses cannot be computed",
                ),
            }
            info.problem("no PE layout given: addresses are RVAs (image base 0) from the PDB's own section headers");
            (0, secs)
        }
    };

    // TPI and IPI.
    let tpi_bytes = if msf.present(STREAM_TPI) {
        msf.stream(STREAM_TPI, max).unwrap_or_else(|e| {
            info.problem(format!("TPI stream not read: {e}"));
            Vec::new()
        })
    } else {
        Vec::new()
    };
    let ipi_bytes = if msf.present(STREAM_IPI) {
        msf.stream(STREAM_IPI, max).unwrap_or_else(|e| {
            info.problem(format!("IPI stream not read: {e}"));
            Vec::new()
        })
    } else {
        Vec::new()
    };
    let tpi = if tpi_bytes.is_empty() {
        info.problem("PDB has no type stream (TPI)");
        None
    } else {
        TypeTable::parse(&tpi_bytes, "TPI", &mut info, &mut ticker)
    };
    let ipi = if ipi_bytes.len() >= 56 {
        TypeTable::parse(&ipi_bytes, "IPI", &mut info, &mut ticker)
    } else {
        None
    };

    // Symbol record stream (globals, S_UDT, publics).
    let symrec_bytes = match dbi.as_ref().map(|d| d.sym_records) {
        Some(s) if s != NO_STREAM => msf.stream(s as usize, max).unwrap_or_else(|e| {
            info.problem(format!("symbol record stream not read: {e}"));
            Vec::new()
        }),
        _ => Vec::new(),
    };

    let field_bytes_budget = (tpi_bytes.len() as u64)
        .saturating_mul(FIELD_LIST_SCAN_FACTOR)
        .saturating_add(FIELD_LIST_SCAN_BASE);
    let mut ctx = Ctx {
        conv: Conv {
            tpi,
            names: FxMap::default(),
            fwd_def: FxMap::default(),
            budget: TYPE_BUDGET,
            stack: Vec::new(),
            names_cut: 0,
            total_left: max_type_nodes,
            total_cut: false,
            field_bytes_left: Cell::new(field_bytes_budget),
            field_bytes_budget,
            field_bytes_cut: Cell::new(false),
        },
        ipi,
        machine,
        image_base,
        sections,
        limits: *limits,
        ticker,
        info,
        global_seen: HashSet::new(),
        bad_addresses: 0,
        items_cut: false,
        unresolved_ids: 0,
        rust: false,
        msvc: false,
    };

    // Scan the symbol records once.
    let mut udts: Vec<(&[u8], u32)> = Vec::new();
    let mut data_syms: Vec<(&[u8], u32, u32, u16)> = Vec::new();
    let mut publics: Vec<(&[u8], u32, u32, u16)> = Vec::new();
    {
        let s = &symrec_bytes;
        let mut p = 0usize;
        while p + 4 <= s.len() {
            if !ctx.ticker.tick() {
                break;
            }
            let len = u16_at(s, p).unwrap_or(0) as usize;
            if len < 2 || p + 2 + len > s.len() {
                ctx.info.problem(format!(
                    "symbol record stream: bad record at 0x{p:x}; the rest is skipped"
                ));
                break;
            }
            let kind = u16_at(s, p + 2).unwrap_or(0);
            let body = s.get(p + 4..p + 2 + len).unwrap_or(&[]);
            p += 2 + len;
            let mut c = Cur::new(body);
            match kind {
                S_UDT => {
                    if let Some(t) = c.u32() {
                        udts.push((c.cstr(), t));
                    }
                }
                S_GDATA32 | S_LDATA32 => {
                    if let (Some(t), Some(off), Some(seg)) = (c.u32(), c.u32(), c.u16()) {
                        data_syms.push((c.cstr(), t, off, seg));
                    }
                }
                S_PUB32 => {
                    if let (Some(flags), Some(off), Some(seg)) = (c.u32(), c.u32(), c.u16()) {
                        publics.push((c.cstr(), flags, off, seg));
                    }
                }
                _ => {}
            }
        }
    }

    build_types(&mut ctx, &udts);

    // Modules.
    if let Some(d) = &dbi {
        match parse_modules(&dbi_bytes, d.modules.clone(), &mut ctx.conv.names_cut) {
            Ok(mods) => {
                let module_budget = msf
                    .file_len
                    .saturating_mul(MODULE_BYTES_FACTOR)
                    .saturating_add(MODULE_BYTES_BASE);
                let mut module_bytes = 0u64;
                let mut modules_cut = 0usize;
                for m in mods {
                    if m.stream == NO_STREAM {
                        ctx.info.units += 1;
                        continue;
                    }
                    if ctx.ticker.hit {
                        break;
                    }
                    // Only the symbol prefix is read, and its bytes count
                    // toward a total: module records may all name one
                    // large stream.
                    let declared = msf
                        .streams
                        .get(m.stream as usize)
                        .and_then(Option::as_ref)
                        .map_or(0, |(size, _)| u64::from(*size))
                        .min(u64::from(m.sym_bytes));
                    if module_bytes.saturating_add(declared) > module_budget {
                        modules_cut += 1;
                        ctx.info.units_failed += 1;
                        continue;
                    }
                    module_bytes += declared;
                    let data = match msf.stream_prefix(m.stream as usize, m.sym_bytes as usize, max)
                    {
                        Ok(d) => d,
                        Err(e) => {
                            ctx.info.units_failed += 1;
                            ctx.info.problem(format!("module {}: {e}", m.name));
                            continue;
                        }
                    };
                    match ctx.read_module(&data, m.sym_bytes as usize, &m.name) {
                        Ok(()) => ctx.info.units += 1,
                        Err(e) => {
                            ctx.info.units_failed += 1;
                            ctx.info.problem(e);
                        }
                    }
                }
                if modules_cut > 0 {
                    ctx.info.truncated = true;
                    ctx.info.problem(format!(
                        "{modules_cut} modules not read: module symbol streams add up to more \
                         than {module_budget} bytes (twice the file plus 16 MiB)"
                    ));
                }
            }
            Err(e) => {
                ctx.info.units_failed += 1;
                ctx.info.problem(e);
            }
        }
    }

    // Globals from the symbol record stream.
    for (raw, t, off, seg) in data_syms {
        let Some(address) = ctx.address(seg, off) else {
            ctx.bad_address(seg);
            continue;
        };
        let name = ctx.name(raw);
        if ctx.global_seen.contains(&(address, name.clone())) {
            continue;
        }
        let ty = ctx.conv.top(t);
        ctx.add_global(name, address, ty);
    }

    // Publics: linkage names for functions and globals at their address;
    // data publics with no global there become untyped globals.
    let mut func_at: HashMap<u64, usize> = HashMap::new();
    for (i, f) in ctx.info.functions.iter().enumerate() {
        func_at.entry(f.low).or_insert(i);
    }
    let mut global_at: HashMap<u64, usize> = HashMap::new();
    for (i, g) in ctx.info.globals.iter().enumerate() {
        global_at.entry(g.address).or_insert(i);
    }
    let mut untyped = Vec::new();
    // Code publics with no procedure record, by address: a stripped PDB's
    // only names for most functions.
    let mut code: std::collections::BTreeMap<u64, Vec<String>> = Default::default();
    for (raw, flags, off, seg) in publics {
        let Some(address) = ctx.address(seg, off) else {
            continue;
        };
        if flags & (CVPSF_CODE | CVPSF_FUNCTION) != 0 && !func_at.contains_key(&address) {
            let name = ctx.public_name(raw);
            code.entry(address).or_default().push(name);
            continue;
        }
        if let Some(&i) = func_at.get(&address) {
            let name = ctx.public_name(raw);
            if let Some(f) = ctx.info.functions.get_mut(i)
                && f.linkage_name.is_none()
                && f.name != name
            {
                f.linkage_name = Some(name);
            }
        } else if let Some(&i) = global_at.get(&address) {
            let name = ctx.name(raw);
            if let Some(g) = ctx.info.globals.get_mut(i)
                && g.linkage_name.is_none()
                && g.name != name
            {
                g.linkage_name = Some(name);
            }
        } else if flags & 3 == 0 {
            let name = ctx.name(raw);
            untyped.push((name, address));
        }
    }
    for (name, address) in untyped {
        let ty = Ty::Unknown {
            reason: "public symbol without type".into(),
            size: None,
        };
        ctx.add_global(name, address, ty);
    }
    let pointer_size = match ctx.machine {
        Machine::X64 | Machine::Arm64 => Some(8),
        Machine::X86 => Some(4),
        Machine::Other => None,
    };
    for (address, mut names) in code {
        if !ctx.room() {
            break;
        }
        // Folded code has several names: the one kept is the first in
        // byte order, so the choice does not depend on the record order.
        names.sort();
        names.dedup();
        let raw = names.remove(0);
        ctx.info
            .public_functions
            .push(public_function(raw, address, names, pointer_size));
    }

    if ctx.bad_addresses > 0 {
        let n = ctx.bad_addresses;
        ctx.info.note(format!(
            "{n} symbols name a section the image does not have (absolute or linker-made); skipped"
        ));
    }
    if ctx.unresolved_ids > 0 {
        let n = ctx.unresolved_ids;
        ctx.info.problem(format!(
            "{n} procedures use a function id that the IPI stream does not resolve"
        ));
    }
    if ctx.conv.names_cut > 0 {
        let n = ctx.conv.names_cut;
        ctx.info.problem(format!(
            "{n} names longer than {MAX_NAME_BYTES} bytes were cut"
        ));
    }
    if ctx.conv.total_cut {
        ctx.info.truncated = true;
        ctx.info.problem(format!(
            "type node limit of {max_type_nodes} for the whole PDB reached: types converted \
             after it are unknown"
        ));
    }
    if ctx.conv.field_bytes_cut.get() {
        ctx.info.truncated = true;
        ctx.info.problem(format!(
            "field lists were scanned for more than {FIELD_LIST_SCAN_FACTOR} times the type \
             stream plus {} MiB in one pass (records share long lists): members of later types \
             are cut",
            FIELD_LIST_SCAN_BASE >> 20
        ));
    }
    if ctx.ticker.hit {
        ctx.info.truncated = true;
        ctx.info.problem(format!(
            "record limit of {} reached: the rest is not read",
            limits.max_records
        ));
    }
    ctx.info
}

/// Struct, union and enum definitions from the TPI, then typedefs from
/// `S_UDT` records.
fn build_types(ctx: &mut Ctx<'_>, udts: &[(&[u8], u32)]) {
    let Some(range) = ctx.conv.tpi.as_ref().map(|t| t.indices()) else {
        return;
    };
    // Pass 1: UDT headers and the definition each forward reference names.
    let mut defs: Vec<u32> = Vec::new();
    let mut fwds: Vec<u32> = Vec::new();
    let mut def_by_key: HashMap<(DefKind, Vec<u8>), u32> = HashMap::new();
    for idx in range.clone() {
        let Some((leaf, body)) = ctx.conv.rec(idx) else {
            continue;
        };
        let Some(u) = parse_udt(leaf, body) else {
            continue;
        };
        if u.fwd() {
            fwds.push(idx);
        } else {
            defs.push(idx);
            def_by_key.entry((u.kind, u.key().to_vec())).or_insert(idx);
        }
    }
    for &idx in &fwds {
        if let Some((leaf, body)) = ctx.conv.rec(idx)
            && let Some(u) = parse_udt(leaf, body)
            && let Some(&d) = def_by_key.get(&(u.kind, u.key().to_vec()))
        {
            ctx.conv.fwd_def.insert(idx, d);
        }
    }
    // Pass 2: names. Definitions are compared by structure (anonymous
    // members by their content, not their index): equal ones share a name,
    // a different one with the same kind and name gets `#n`.
    let mut fp = Fingerprinter {
        memo: FxMap::default(),
        stack: Vec::new(),
        budget: 0,
    };
    let mut anon_by_fp: HashMap<(DefKind, u64), String> = HashMap::new();
    let mut by_name: HashMap<(DefKind, String), Vec<(u64, String)>> = HashMap::new();
    let mut emit: Vec<(u32, String, bool)> = Vec::new();
    let mut renamed = 0usize;
    let mut examples: Vec<String> = Vec::new();
    for &idx in &defs {
        let Some((leaf, body)) = ctx.conv.rec(idx) else {
            continue;
        };
        let Some(u) = parse_udt(leaf, body) else {
            continue;
        };
        fp.budget = TYPE_BUDGET;
        let print = fp.udt(&ctx.conv, idx, 0);
        if is_anonymous(u.name) {
            if let Some(existing) = anon_by_fp.get(&(u.kind, print)) {
                ctx.conv.names.insert(idx, (u.kind, existing.clone()));
                continue;
            }
            let n = anon_name(u.kind, idx);
            anon_by_fp.insert((u.kind, print), n.clone());
            ctx.conv.names.insert(idx, (u.kind, n.clone()));
            emit.push((idx, n, true));
            continue;
        }
        let base_name = name_of(u.name, &mut ctx.conv.names_cut);
        let entries = by_name.entry((u.kind, base_name.clone())).or_default();
        if let Some((_, existing)) = entries.iter().find(|(f, _)| *f == print) {
            ctx.conv.names.insert(idx, (u.kind, existing.clone()));
            continue;
        }
        let final_name = if entries.is_empty() {
            base_name.clone()
        } else {
            let suffix = format!("#{}", entries.len() + 1);
            let mut b = base_name.clone();
            truncate_to(&mut b, MAX_NAME_BYTES.saturating_sub(suffix.len()));
            b.push_str(&suffix);
            renamed += 1;
            if examples.len() < 8 {
                examples.push(format!("{} {b}", u.kind.keyword()));
            }
            b
        };
        entries.push((print, final_name.clone()));
        ctx.conv.names.insert(idx, (u.kind, final_name.clone()));
        emit.push((idx, final_name, false));
    }
    if renamed > 0 {
        ctx.info.note(format!(
            "{renamed} definitions share a kind and name with a different definition and are named name#n (e.g. {})",
            examples.join(", ")
        ));
    }
    let mut decls: Vec<(DefKind, String)> = Vec::new();
    let mut decl_seen: HashSet<(DefKind, String)> = HashSet::new();
    for &idx in &fwds {
        let Some((leaf, body)) = ctx.conv.rec(idx) else {
            continue;
        };
        let Some(u) = parse_udt(leaf, body) else {
            continue;
        };
        if let Some(&d) = def_by_key.get(&(u.kind, u.key().to_vec())) {
            if let Some(n) = ctx.conv.names.get(&d).cloned() {
                ctx.conv.names.insert(idx, n);
                continue;
            }
        }
        let name = if is_anonymous(u.name) {
            anon_name(u.kind, idx)
        } else {
            name_of(u.name, &mut ctx.conv.names_cut)
        };
        ctx.conv.names.insert(idx, (u.kind, name.clone()));
        if !by_name.contains_key(&(u.kind, name.clone()))
            && decl_seen.insert((u.kind, name.clone()))
        {
            decls.push((u.kind, name));
        }
    }
    // Pass 3: definitions. The field-list scan budget starts again, so
    // lists read for fingerprints do not take members from definitions.
    ctx.conv.field_bytes_left.set(ctx.conv.field_bytes_budget);
    for (idx, name, anonymous) in emit {
        if !ctx.room() {
            return;
        }
        if !ctx.ticker.tick() {
            return;
        }
        let Some((leaf, body)) = ctx.conv.rec(idx) else {
            continue;
        };
        let Some(u) = parse_udt(leaf, body) else {
            continue;
        };
        let mut td = TypeDef::new(u.kind, name.clone());
        td.anonymous = anonymous;
        let (members, cut) = if u.field != 0 {
            ctx.conv.members(u.field, Some(&mut ctx.info), &name)
        } else {
            (Vec::new(), false)
        };
        if cut {
            ctx.info.truncated = true;
            ctx.info.problem(format!(
                "{name}: more than {MAX_MEMBERS} members; the rest are cut"
            ));
        }
        if u.kind == DefKind::Enum {
            let target = ctx.conv.top(u.utype);
            let (signed, bits) = match &target {
                Ty::Base { size, encoding, .. } => (
                    matches!(encoding, Encoding::Signed | Encoding::SignedChar),
                    size.saturating_mul(8),
                ),
                _ => (false, 64),
            };
            td.size = ctx.conv.size_of(u.utype, 0);
            td.target = Some(target);
            for m in members {
                if let Member::Enumerate { value, name } = m {
                    let v = enum_value(value, signed, bits);
                    td.enumerators
                        .push((name_of(name, &mut ctx.conv.names_cut), v));
                }
            }
        } else {
            td.size = u.size;
            let mut nbase = 0usize;
            for m in members {
                match m {
                    Member::Data { ty, offset, name } => {
                        let fname = name_of(name, &mut ctx.conv.names_cut);
                        let (ty, bits) = match ctx.conv.rec(ty) {
                            Some((LF_BITFIELD, b)) if ty >= 0x1000 => {
                                let mut c = Cur::new(b);
                                match (c.u32(), c.u8(), c.u8()) {
                                    (Some(t), Some(len), Some(pos)) => {
                                        (ctx.conv.top(t), Some((pos as u32, len as u32)))
                                    }
                                    _ => (unknown("malformed LF_BITFIELD"), None),
                                }
                            }
                            _ => (ctx.conv.top(ty), None),
                        };
                        td.fields.push(Field {
                            name: fname,
                            ty,
                            offset,
                            bits,
                        });
                    }
                    Member::Table { ty } => {
                        // Not described as a type: how many functions.
                        let mut ty = ctx.conv.top(ty);
                        if let Ty::Pointer { to, size, .. } = &mut ty
                            && matches!(**to, Ty::Unknown { .. })
                        {
                            **to = Ty::Pointer {
                                to: Box::new(Ty::Void),
                                size: *size,
                                reference: false,
                            };
                        }
                        td.fields.push(Field {
                            name: TABLE_POINTER.to_owned(),
                            ty,
                            offset: 0,
                            bits: None,
                        });
                    }
                    Member::Base { ty, offset } => {
                        let ty = ctx.conv.top(ty);
                        td.fields.push(Field {
                            name: format!("__base_{nbase}"),
                            ty,
                            offset,
                            bits: None,
                        });
                        nbase += 1;
                    }
                    Member::Enumerate { .. } => {}
                }
            }
        }
        ctx.info.types.push(td);
    }
    // Declarations with no definition anywhere.
    for (kind, name) in decls {
        if !ctx.room() {
            return;
        }
        let mut td = TypeDef::new(kind, name);
        td.declaration_only = true;
        ctx.info.types.push(td);
    }
    // Typedefs.
    let mut typedefs: HashMap<String, Vec<(Ty, String)>> = HashMap::new();
    let mut renamed = 0usize;
    let mut examples: Vec<String> = Vec::new();
    for &(raw, t) in udts {
        if !ctx.room() {
            return;
        }
        let name = name_of(raw, &mut ctx.conv.names_cut);
        let target = ctx.conv.top(t);
        if let Ty::Named { name: n, .. } = &target
            && *n == name
        {
            continue;
        }
        let entries = typedefs.entry(name.clone()).or_default();
        if entries.iter().any(|(ty, _)| *ty == target) {
            continue;
        }
        let final_name = if entries.is_empty() {
            name.clone()
        } else {
            let suffix = format!("#{}", entries.len() + 1);
            let mut b = name.clone();
            truncate_to(&mut b, MAX_NAME_BYTES.saturating_sub(suffix.len()));
            b.push_str(&suffix);
            renamed += 1;
            if examples.len() < 8 {
                examples.push(b.clone());
            }
            b
        };
        entries.push((target.clone(), final_name.clone()));
        let mut td = TypeDef::new(DefKind::Typedef, final_name);
        td.target = Some(target);
        ctx.info.types.push(td);
    }
    if renamed > 0 {
        ctx.info.note(format!(
            "{renamed} typedefs share a name with a different typedef and are named name#n (e.g. {})",
            examples.join(", ")
        ));
    }
}

fn enum_value(v: i128, signed: bool, bits: u32) -> i64 {
    if signed && (1..64).contains(&bits) {
        let mask = (1u64 << bits) - 1;
        let m = (v as u64) & mask;
        if m >> (bits - 1) & 1 == 1 {
            return (m | !mask) as i64;
        }
        return m as i64;
    }
    v as i64
}

/// Structural hashes of definitions: what makes two same-named definitions
/// the same. Named types referred to count by name; anonymous ones by their
/// own content, so the same anonymous member type at two indices matches.
struct Fingerprinter {
    memo: FxMap<u32, u64>,
    stack: Vec<u32>,
    budget: usize,
}

const FP_CUT: u64 = 0x5eed_5eed;

impl Fingerprinter {
    fn udt(&mut self, conv: &Conv, idx: u32, depth: usize) -> u64 {
        if let Some(&v) = self.memo.get(&idx) {
            return v;
        }
        if depth >= MAX_TYPE_DEPTH || self.budget == 0 || self.stack.contains(&idx) {
            return FP_CUT;
        }
        self.budget -= 1;
        let Some((leaf, body)) = conv.rec(idx) else {
            return 1;
        };
        let Some(u) = parse_udt(leaf, body) else {
            return 2;
        };
        self.stack.push(idx);
        let mut h = FxHasher::default();
        u.kind.hash(&mut h);
        u.size.hash(&mut h);
        if u.kind == DefKind::Enum {
            self.ty(conv, u.utype, depth + 1).hash(&mut h);
        }
        if u.field != 0 {
            let (members, cut) = conv.members(u.field, None, "");
            cut.hash(&mut h);
            for m in members {
                match m {
                    Member::Data { ty, offset, name } => {
                        (0u8, name, offset, self.ty(conv, ty, depth + 1)).hash(&mut h)
                    }
                    Member::Table { ty } => (3u8, self.ty(conv, ty, depth + 1)).hash(&mut h),
                    Member::Base { ty, offset } => {
                        (1u8, offset, self.ty(conv, ty, depth + 1)).hash(&mut h)
                    }
                    Member::Enumerate { value, name } => (2u8, value, name).hash(&mut h),
                }
            }
        }
        self.stack.pop();
        let v = h.finish();
        self.memo.insert(idx, v);
        v
    }

    fn ty(&mut self, conv: &Conv, idx: u32, depth: usize) -> u64 {
        // Simple types are charged too, as in `Conv::ty`: argument lists of
        // simple types would otherwise be hashed without limit.
        if self.budget == 0 {
            return FP_CUT;
        }
        self.budget -= 1;
        if idx < 0x1000 {
            return idx as u64;
        }
        if depth >= MAX_TYPE_DEPTH {
            return FP_CUT;
        }
        let Some((leaf, body)) = conv.rec(idx) else {
            return 3;
        };
        let mut h = FxHasher::default();
        leaf.hash(&mut h);
        let mut c = Cur::new(body);
        match leaf {
            LF_CLASS | LF_STRUCTURE | LF_INTERFACE | LF_UNION | LF_ENUM => {
                let d = conv.fwd_def.get(&idx).copied().unwrap_or(idx);
                match conv.rec(d).and_then(|(l, b)| parse_udt(l, b)) {
                    Some(u) if is_anonymous(u.name) => self.udt(conv, d, depth + 1).hash(&mut h),
                    Some(u) => {
                        u.kind.hash(&mut h);
                        u.name.hash(&mut h);
                    }
                    None => body.hash(&mut h),
                }
            }
            LF_MODIFIER | LF_POINTER | LF_BITFIELD => {
                let r = c.u32().unwrap_or(0);
                c.b.get(c.p..).hash(&mut h);
                self.ty(conv, r, depth + 1).hash(&mut h);
            }
            LF_ARRAY => {
                let e = c.u32().unwrap_or(0);
                c.b.get(8..).hash(&mut h);
                self.ty(conv, e, depth + 1).hash(&mut h);
            }
            LF_PROCEDURE | LF_MFUNCTION => {
                let rv = c.u32().unwrap_or(0);
                if leaf == LF_MFUNCTION {
                    c.skip(8);
                }
                let cc = c.u8();
                let _ = c.u8();
                let _ = c.u16();
                let args = c.u32().unwrap_or(0);
                cc.hash(&mut h);
                self.ty(conv, rv, depth + 1).hash(&mut h);
                if let Some((LF_ARGLIST, a)) = conv.rec(args) {
                    let mut ac = Cur::new(a);
                    let n = ac.u32().unwrap_or(0) as usize;
                    for _ in 0..n.min(ac.left() / 4).min(MAX_MEMBERS) {
                        let t = ac.u32().unwrap_or(0);
                        self.ty(conv, t, depth + 1).hash(&mut h);
                    }
                }
            }
            _ => body.hash(&mut h),
        }
        h.finish()
    }
}

fn push_scope(stack: &mut Vec<(Scope, u32)>, next: &mut u32, s: Scope) {
    *next = next.wrapping_add(1);
    stack.push((s, *next));
}

#[cfg(test)]
mod tests {
    use super::*;

    macro_rules! fixture {
        ($name:literal) => {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/types/pdb/",
                $name
            )
        };
    }

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/types/pdb/");

    fn load(path: &str) -> Vec<u8> {
        std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"))
    }

    /// Section layout and CodeView RSDS (GUID, age) of a PE.
    fn pe(exe: &[u8]) -> (PeLayout, [u8; 16], u32) {
        let at = |o: usize| u32::from_le_bytes(exe[o..o + 4].try_into().unwrap());
        let at16 = |o: usize| u16::from_le_bytes(exe[o..o + 2].try_into().unwrap());
        let pe = at(0x3c) as usize;
        assert_eq!(&exe[pe..pe + 4], b"PE\0\0");
        let nsec = at16(pe + 6) as usize;
        let opt_size = at16(pe + 20) as usize;
        let opt = pe + 24;
        let image_base = match at16(opt) {
            0x20b => u64::from_le_bytes(exe[opt + 24..opt + 32].try_into().unwrap()),
            _ => at(opt + 28) as u64,
        };
        let sec = opt + opt_size;
        let sections = (0..nsec)
            .map(|i| (at(sec + i * 40 + 12), at(sec + i * 40 + 8)))
            .collect();
        let r = exe.windows(4).position(|w| w == b"RSDS").expect("RSDS");
        let guid: [u8; 16] = exe[r + 4..r + 20].try_into().unwrap();
        (
            PeLayout {
                image_base,
                sections,
            },
            guid,
            at(r + 20),
        )
    }

    fn read_fixture(name: &str, machine: Machine) -> (DebugInfo, PeLayout) {
        let pdb = load(&format!("{FIXTURES}{name}.pdb"));
        let exe = load(&format!("{FIXTURES}{name}.exe"));
        let (layout, guid, age) = pe(&exe);
        let id = identity(&pdb).unwrap();
        assert_eq!(
            id.pdb_guid,
            Some(guid),
            "{name}: GUID matches the PE's RSDS"
        );
        assert_eq!(id.pdb_age, Some(age), "{name}: age matches the PE's RSDS");
        let info = read(&pdb, Some(&layout), machine, &DebugLimits::default());
        assert_eq!(info.identity, id);
        (info, layout)
    }

    fn ty<'a>(info: &'a DebugInfo, kind: DefKind, name: &str) -> &'a TypeDef {
        info.types
            .iter()
            .find(|t| t.kind == kind && t.name == name)
            .unwrap_or_else(|| panic!("no {kind:?} {name}"))
    }

    fn func<'a>(info: &'a DebugInfo, name: &str) -> &'a Function {
        info.functions
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no function {name}"))
    }

    fn int() -> Ty {
        base("int", 4, Encoding::Signed)
    }

    fn named(kind: DefKind, name: &str) -> Ty {
        Ty::Named {
            kind,
            name: name.into(),
        }
    }

    fn ptr(to: Ty, size: u32) -> Ty {
        Ty::Pointer {
            to: Box::new(to),
            size,
            reference: false,
        }
    }

    fn frame(base: &str, offset: i64) -> Location {
        Location::Frame {
            base: base.into(),
            offset,
        }
    }

    fn field<'a>(t: &'a TypeDef, name: &str) -> &'a Field {
        t.fields
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("no field {name}"))
    }

    // Expected values below are those `llvm-pdbutil dump -types -symbols
    // -globals -publics` prints for the fixtures (see the fixture README).

    #[test]
    fn x64_c_fixture() {
        let (info, layout) = read_fixture("t64", Machine::X64);
        assert_eq!(info.format, "pdb");
        assert_eq!(info.version, 20000404);
        assert_eq!((info.units, info.units_failed), (2, 0));
        assert!(!info.is_partial(), "problems: {:?}", info.problems);
        let text = layout.image_base + 0x1000;
        let data = layout.image_base + 0x3000;

        let node = ty(&info, DefKind::Struct, "Node");
        assert_eq!(node.size, Some(88));
        assert!(!node.declaration_only);
        let names: Vec<_> = node.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "next", "name", "counts", "value", "color", "flags", "pos", "l", "ul", "callback",
                "stamp", "label"
            ]
        );
        assert_eq!(
            field(node, "next").ty,
            ptr(named(DefKind::Struct, "Node"), 8)
        );
        let const_char = Ty::Qualified {
            ty: Box::new(base("char", 1, Encoding::SignedChar)),
            is_const: true,
            is_volatile: false,
        };
        assert_eq!(field(node, "name").ty, ptr(const_char, 8));
        assert_eq!(
            field(node, "counts").ty,
            Ty::Array {
                of: Box::new(int()),
                count: Some(4)
            }
        );
        assert_eq!(field(node, "value").ty, named(DefKind::Union, "Value"));
        assert_eq!(field(node, "color").offset, 40);
        assert_eq!(
            field(node, "pos").ty,
            named(DefKind::Struct, "__anon_struct_100e")
        );
        assert_eq!(field(node, "pos").offset, 52);
        assert_eq!(field(node, "ul").offset, 56);
        let Ty::Pointer { to, size: 8, .. } = &field(node, "callback").ty else {
            panic!()
        };
        let Ty::Function(sig) = &**to else { panic!() };
        assert_eq!(sig.ret, Some(int()));
        assert_eq!(sig.params.len(), 2);
        assert!(matches!(
            &field(node, "stamp").ty,
            Ty::Qualified {
                is_volatile: true,
                is_const: false,
                ..
            }
        ));
        assert_eq!(field(node, "label").offset, 80);

        let anon = ty(&info, DefKind::Struct, "__anon_struct_100e");
        assert!(anon.anonymous);
        assert_eq!(anon.size, Some(4));
        assert_eq!(field(anon, "y").offset, 2);

        let flags = ty(&info, DefKind::Struct, "Flags");
        assert_eq!(field(flags, "a").bits, Some((0, 3)));
        assert_eq!(field(flags, "b").bits, Some((3, 5)));
        assert_eq!(field(flags, "c").bits, Some((8, 24)));
        assert_eq!(
            field(flags, "c").ty,
            base("unsigned int", 4, Encoding::Unsigned)
        );
        assert_eq!(
            (field(flags, "tail").offset, field(flags, "tail").bits),
            (4, None)
        );

        let color = ty(&info, DefKind::Enum, "Color");
        assert_eq!(
            color.enumerators,
            [("RED".into(), 0), ("GREEN".into(), 5), ("BLUE".into(), -3)]
        );
        assert_eq!(color.size, Some(4));
        assert_eq!(color.target, Some(int()));

        let value = ty(&info, DefKind::Union, "Value");
        assert_eq!(value.size, Some(8));
        assert_eq!(value.fields.len(), 4);

        assert!(ty(&info, DefKind::Struct, "Opaque").declaration_only);
        assert_eq!(
            ty(&info, DefKind::Typedef, "PairT").target,
            Some(named(DefKind::Struct, "Pair"))
        );
        assert_eq!(
            ty(&info, DefKind::Typedef, "u32").target,
            Some(base("unsigned int", 4, Encoding::Unsigned))
        );
        assert_eq!(
            ty(&info, DefKind::Typedef, "u64").target,
            Some(base("unsigned long long", 8, Encoding::Unsigned))
        );
        // S_UDT naming a struct of the same name is not a typedef.
        assert!(
            !info
                .types
                .iter()
                .any(|t| t.kind == DefKind::Typedef && t.name == "Node")
        );
        // Each name once.
        let mut seen = HashSet::new();
        assert!(
            info.types
                .iter()
                .all(|t| seen.insert((t.kind, t.name.clone())))
        );

        let add = func(&info, "add");
        assert_eq!((add.low, add.high), (text, Some(text + 33)));
        assert!(add.external);
        assert_eq!(
            add.signature.params,
            [("a".to_string(), int()), ("b".to_string(), int())]
        );
        assert_eq!(add.signature.calling_convention.as_deref(), Some("cdecl"));
        assert_eq!(add.params[0].location, frame("rsp", 8));
        assert_eq!(add.params[1].location, frame("rsp", 12));
        assert_eq!(add.locals.len(), 1);
        assert_eq!(
            (add.locals[0].name.as_str(), &add.locals[0].location),
            ("sum", &frame("rsp", 4))
        );

        let scale = func(&info, "scale");
        assert_eq!(scale.low, text + 48);
        assert_eq!(
            scale.signature.ret,
            Some(base("double", 8, Encoding::Float))
        );
        let pnames: Vec<_> = scale.params.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(pnames, ["v", "times", "node"]);
        assert_eq!(scale.params[2].ty, ptr(named(DefKind::Struct, "Node"), 8));

        let helper = func(&info, "helper");
        assert!(!helper.external);
        assert_eq!(helper.low, text + 448);
        let lnames: Vec<_> = helper.locals.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(lnames, ["local", "inner"], "S_BLOCK32 locals are flattened");

        let main = func(&info, "main");
        assert!(main.params.is_empty() && main.signature.params.is_empty());
        assert_eq!(
            main.locals[2].ty,
            Ty::Array {
                of: Box::new(int()),
                count: Some(3)
            }
        );

        let g = |n: &str| {
            info.globals
                .iter()
                .find(|g| g.name == n)
                .unwrap_or_else(|| panic!("no global {n}"))
        };
        assert_eq!((g("g_counter").address, &g("g_counter").ty), (data, &int()));
        assert_eq!(g("s_scale").address, data + 8);
        assert_eq!(g("g_root").ty, named(DefKind::Struct, "Node"));
        assert_eq!(g("g_opaque").ty, ptr(named(DefKind::Struct, "Opaque"), 8));
        let uchar = base("unsigned char", 1, Encoding::UnsignedChar);
        let row = Ty::Array {
            of: Box::new(uchar),
            count: Some(5),
        };
        assert_eq!(
            g("g_matrix").ty,
            Ty::Array {
                of: Box::new(row),
                count: Some(3)
            }
        );
        assert_eq!(g("g_matrix").address, data + 120);
        // A data public with no typed global: kept, untyped.
        assert!(matches!(
            g("__real@4000000000000000").ty,
            Ty::Unknown { .. }
        ));
        assert_eq!(
            info.globals.iter().filter(|x| x.name == "s_scale").count(),
            1
        );
    }

    #[test]
    fn x86_c_fixture() {
        let (info, layout) = read_fixture("t32", Machine::X86);
        assert!(!info.is_partial(), "problems: {:?}", info.problems);
        let add = func(&info, "add");
        assert_eq!(add.low, layout.image_base + 0x1000);
        assert_eq!(add.linkage_name.as_deref(), Some("_add"));
        assert_eq!(add.params[0].location, frame("ebp", 8));
        assert_eq!(add.params[1].location, frame("ebp", 12));
        assert_eq!(add.locals[0].location, frame("ebp", -4));
        let scale = func(&info, "scale");
        // llvm-pdbutil: `v` is S_DEFRANGE_REGISTER_REL on VFRAME.
        assert!(matches!(scale.params[0].location, Location::Complex { .. }));
        assert_eq!(scale.params[2].ty, ptr(named(DefKind::Struct, "Node"), 4));
        assert_eq!(ty(&info, DefKind::Struct, "Node").size, Some(72));
    }

    #[test]
    fn arm64_c_fixture() {
        let (info, _) = read_fixture("ta64", Machine::Arm64);
        assert!(!info.is_partial(), "problems: {:?}", info.problems);
        let add = func(&info, "add");
        // llvm-pdbutil: S_DEFRANGE_REGISTER_REL register = ARM64_SP.
        assert_eq!(add.params[0].location, frame("sp", 8));
        assert_eq!(add.params[1].location, frame("sp", 12));
        assert_eq!(add.locals[0].location, frame("sp", 4));
        assert_eq!(func(&info, "helper").locals.len(), 2);
    }

    #[test]
    fn x64_cpp_fixture() {
        let (info, _) = read_fixture("c64", Machine::X64);
        assert!(!info.is_partial(), "problems: {:?}", info.problems);
        let derived = ty(&info, DefKind::Struct, "Derived");
        assert_eq!(derived.size, Some(40));
        let names: Vec<_> = derived.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            ["__base_0", "__base_1", "extra", "tag", "inner", "mode"]
        );
        assert_eq!(
            field(derived, "__base_1").ty,
            named(DefKind::Struct, "Other")
        );
        assert_eq!(field(derived, "__base_1").offset, 16);
        assert_eq!(
            field(derived, "inner").ty,
            named(DefKind::Struct, "Derived::Inner")
        );
        // The table of virtual functions, at the start of the class that
        // introduces it.
        let base = ty(&info, DefKind::Struct, "Base");
        let table = ptr(ptr(Ty::Void, 8), 8);
        assert_eq!(field(base, "__vfptr").offset, 0);
        assert_eq!(field(base, "__vfptr").ty, table);
        assert_eq!(base.fields.len(), 2);
        let mode = ty(&info, DefKind::Enum, "Derived::Mode");
        assert_eq!(mode.size, Some(1));
        assert_eq!(mode.enumerators.len(), 2);
        assert_eq!(field(ty(&info, DefKind::Struct, "Base"), "id").offset, 8);

        let length = func(&info, "ns::length");
        assert_eq!(
            length.linkage_name.as_deref(),
            Some("?length@ns@@YAHAEBUPoint@1@AEAPEAU21@$$QEAU21@@Z")
        );
        let point = named(DefKind::Struct, "ns::Point");
        let cpoint = Ty::Qualified {
            ty: Box::new(point.clone()),
            is_const: true,
            is_volatile: false,
        };
        let reference = |to: Ty| Ty::Pointer {
            to: Box::new(to),
            size: 8,
            reference: true,
        };
        let want = [
            ("p".to_string(), reference(cpoint)),
            ("out".to_string(), reference(ptr(point.clone(), 8))),
            ("tmp".to_string(), reference(point)),
        ];
        assert_eq!(length.signature.params, want);

        // Member function: `this` is the first parameter of the signature.
        let twice = func(&info, "Derived::twice");
        let object = Ty::Qualified {
            ty: Box::new(named(DefKind::Struct, "Derived")),
            is_const: true,
            is_volatile: false,
        };
        assert_eq!(
            twice.signature.params,
            [(THIS.to_string(), ptr(object, 8)), ("k".to_string(), int())]
        );
        assert_eq!(twice.params.len(), 2);
        assert!(twice.locals.iter().all(|local| local.name != THIS));
        assert_eq!(
            twice.linkage_name.as_deref(),
            Some("?twice@Derived@@QEBAHH@Z")
        );

        let g = info
            .globals
            .iter()
            .find(|g| g.name == "ns::g_origin")
            .unwrap();
        assert_eq!(g.linkage_name.as_deref(), Some("?g_origin@ns@@3UPoint@1@A"));
        assert!(info.globals.iter().any(|g| g.name == "Derived::instances"));
    }

    /// What stands in the argument registers when a member function is
    /// entered: `this` comes from the type of the function, the registers
    /// from the live ranges that start there.
    #[test]
    fn parameters_have_the_registers_they_are_entered_in() {
        let shown = |info: &DebugInfo, name: &str| -> Vec<String> {
            let function = func(info, name);
            assert_eq!(function.params.len(), function.signature.params.len());
            function
                .signature
                .params
                .iter()
                .zip(&function.params)
                .map(|((name, _), parameter)| match &parameter.location {
                    Location::Register { name: register } => format!("{name}={register}"),
                    Location::Entry { name: register } => format!("{name}>{register}"),
                    Location::None => format!("{name}-"),
                    _ => format!("{name}?"),
                })
                .collect()
        };
        let (info, _) = read_fixture("m64", Machine::X64);
        for (name, params) in [
            ("Box::area", &["this=rcx", "factor=rdx"][..]),
            ("Box::kept", &["this=rcx", "factor=rdx", "unused=r8"]),
            ("Box::deep", &["this=rcx"]),
            ("Box::operator+", &["this=rcx", "more=rdx"]),
            ("Box::ratio", &["this=rcx", "scale=xmm1", "count>r8"]),
            ("Box::twice", &["value=rcx", "bonus=rdx"]),
            ("Box::spread", &["value=rdx", "bonus>r8"]),
            ("Box::scaled", &["this>rcx", "factor>r8"]),
            ("Box::small", &["this=rcx", "factor>r8"]),
            ("token::~token", &["this=rcx"]),
            ("Both::second", &["this=rcx", "n=rdx"]),
            ("ns::scale", &["value=rcx", "bonus=rdx"]),
            ("make_token", &["source>rdx", "bonus>r8"]),
            ("run", &["box>rcx", "source>rdx", "both>r8"]),
        ] {
            assert_eq!(shown(&info, name), params, "{name}");
        }
        // The PDB has no record of the unused parameter: the others keep no
        // name, since it does not say which is missing.
        let lost = func(&info, "Box::lost");
        let names: Vec<&str> = lost.signature.params.iter().map(|p| p.0.as_str()).collect();
        assert_eq!(names, [THIS, "", ""]);
        // `this` of a virtual function of the second base class points into
        // the object.
        let object = |name: &str| func(&info, name).signature.params[0].1.clone();
        let both = ptr(named(DefKind::Struct, "Both"), 8);
        assert_eq!(object("Both::first"), both);
        assert_eq!(object("Both::second"), ptr(Ty::Void, 8));

        let (info, _) = read_fixture("ma64", Machine::Arm64);
        assert_eq!(shown(&info, "Box::area"), ["this>x0", "factor=x1"]);
        assert_eq!(shown(&info, "Box::small"), ["this>x0", "factor=x2"]);
        assert_eq!(shown(&info, "Box::spread"), ["value=x0", "bonus=x1"]);
        let (info, _) = read_fixture("m32", Machine::X86);
        assert_eq!(shown(&info, "Box::deep"), ["this=ecx"]);
        // Without optimization they are in the frame, and none is lost.
        let (info, _) = read_fixture("m0", Machine::X64);
        assert_eq!(shown(&info, "Box::area"), ["this?", "factor?"]);
        assert_eq!(shown(&info, "Box::lost"), ["this?", "unused?", "factor?"]);
        assert_eq!(shown(&info, "Box::twice"), ["value?", "bonus?"]);
    }

    /// rustc states neither its convention nor, for a parameter in two
    /// registers, that it is one. `self` is a parameter like the others.
    #[test]
    fn a_rust_module_says_so_and_names_self() {
        let names = |info: &DebugInfo, name: &str| -> Vec<String> {
            let function = func(info, name);
            assert!(function.rust, "{name}");
            let params = &function.signature.params;
            params.iter().map(|(name, _)| name.clone()).collect()
        };
        let (info, _) = read_fixture("r64", Machine::X64);
        assert_eq!(names(&info, "r::Meter::area"), ["self", "factor"]);
        assert_eq!(names(&info, "r::plain_pair"), ["source", "bonus"]);
        // `name: &str` has no parameter record.
        assert_eq!(names(&info, "r::text"), ["", "", ""]);
        // The optimizer passes the field for `self`, which has no place.
        let area = func(&info, "r::Meter::area");
        assert_eq!(area.params[0].location, Location::None);
        let rdx = Location::Register { name: "rdx".into() };
        assert_eq!(area.params[1].location, rdx);
        let (info, _) = read_fixture("r0", Machine::X64);
        assert_eq!(
            names(&info, "r::Meter::unused"),
            ["self", "_spare", "factor"]
        );
        let area = func(&info, "r::Meter::area");
        let meter = ptr(named(DefKind::Struct, "r::Meter"), 8);
        assert_eq!(area.signature.params[0].1, meter);
        assert!(matches!(area.params[0].location, Location::Frame { .. }));
        let (info, _) = read_fixture("m64", Machine::X64);
        assert!(!func(&info, "Box::area").rust);
    }

    #[test]
    fn without_layout_addresses_are_rvas() {
        let pdb = load(fixture!("t64.pdb"));
        let info = read(&pdb, None, Machine::Other, &DebugLimits::default());
        assert_eq!(func(&info, "add").low, 0x1000);
        assert_eq!(
            func(&info, "add").params[0].location,
            frame("rsp", 8),
            "machine from the DBI header"
        );
        assert!(info.problems.iter().any(|p| p.contains("RVA")));
    }

    #[test]
    fn limits_cut_and_say_so() {
        let pdb = load(fixture!("t64.pdb"));
        let limits = DebugLimits {
            max_items: 5,
            ..DebugLimits::default()
        };
        let info = read(&pdb, None, Machine::X64, &limits);
        assert_eq!(
            info.types.len() + info.functions.len() + info.globals.len(),
            5
        );
        assert!(info.truncated);
        let limits = DebugLimits {
            max_records: 10,
            ..DebugLimits::default()
        };
        let info = read(&pdb, None, Machine::X64, &limits);
        assert!(info.truncated && info.problems.iter().any(|p| p.contains("record limit")));
        let limits = DebugLimits {
            max_variables_per_function: 1,
            ..DebugLimits::default()
        };
        let info = read(&pdb, None, Machine::X64, &limits);
        assert!(info.truncated);
        assert!(
            info.functions
                .iter()
                .all(|f| f.params.len() + f.locals.len() <= 1)
        );
        let limits = DebugLimits {
            max_section_bytes: 100,
            ..DebugLimits::default()
        };
        let info = read(&pdb, None, Machine::X64, &limits);
        assert!(info.is_partial() && info.types.is_empty());
    }

    #[test]
    fn register_names() {
        assert_eq!(register_name(Machine::X64, 328), Some("rax"));
        assert_eq!(register_name(Machine::X64, 330), Some("rcx"));
        assert_eq!(register_name(Machine::X64, 334), Some("rbp"));
        assert_eq!(register_name(Machine::X64, 335), Some("rsp"));
        assert_eq!(register_name(Machine::X64, 336), Some("r8"));
        assert_eq!(register_name(Machine::X64, 343), Some("r15"));
        assert_eq!(register_name(Machine::X64, 367), Some("r15d"));
        assert_eq!(register_name(Machine::X64, 154), Some("xmm0"));
        assert_eq!(register_name(Machine::X64, 259), Some("xmm15"));
        assert_eq!(register_name(Machine::X64, 17), Some("eax"));
        assert_eq!(register_name(Machine::X86, 22), Some("ebp"));
        assert_eq!(register_name(Machine::X86, 21), Some("esp"));
        assert_eq!(register_name(Machine::X86, CV_VFRAME), None);
        assert_eq!(register_name(Machine::Arm64, 50), Some("x0"));
        assert_eq!(register_name(Machine::Arm64, 79), Some("x29"));
        assert_eq!(register_name(Machine::Arm64, 81), Some("sp"));
        assert_eq!(register_name(Machine::Arm64, 10), Some("w0"));
        assert_eq!(register_name(Machine::Arm64, 180), Some("q0"));
        assert_eq!(register_name(Machine::Other, 328), None);
        assert_eq!(register_name(Machine::X64, 0), None);
        assert_eq!(register_name(Machine::X64, u16::MAX), None);
    }

    // ---- hostile input -------------------------------------------------

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Read and identity must return, without panic, quickly.
    fn survive(bytes: &[u8]) -> DebugInfo {
        let t = std::time::Instant::now();
        let _ = identity(bytes);
        let info = read(bytes, None, Machine::Other, &DebugLimits::default());
        assert!(
            t.elapsed() < std::time::Duration::from_secs(5),
            "too slow: {:?}",
            t.elapsed()
        );
        info
    }

    #[test]
    fn every_prefix() {
        for name in ["t64.pdb", "c64.pdb", "m64.pdb"] {
            let pdb = load(&format!("{FIXTURES}{name}"));
            let mut n = 0;
            while n < pdb.len() {
                let info = survive(&pdb[..n]);
                assert!(info.is_partial(), "prefix {n} of {name}");
                n += if n < 1024 { 1 } else { 61 };
            }
        }
    }

    #[test]
    fn byte_flips() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for name in ["t64.pdb", "c64.pdb", "t32.pdb", "ta64.pdb", "m64.pdb"] {
            let pdb = load(&format!("{FIXTURES}{name}"));
            // Most flips land on non-zero bytes (the used parts).
            let used: Vec<usize> = (0..pdb.len()).filter(|&i| pdb[i] != 0).collect();
            for _ in 0..1000 {
                let mut m = pdb.clone();
                let flips = 1 + (xorshift(&mut seed) % 8) as usize;
                for _ in 0..flips {
                    let r = xorshift(&mut seed);
                    let i = if r % 4 == 0 {
                        (r >> 8) as usize % m.len()
                    } else {
                        used[(r >> 8) as usize % used.len()]
                    };
                    m[i] ^= (xorshift(&mut seed) & 0xff) as u8 | 1;
                }
                survive(&m);
            }
        }
    }

    #[test]
    fn rejects_other_containers() {
        let mut old = b"Microsoft C/C++ program database 2.00\r\n\x1aJG\0\0".to_vec();
        old.resize(4096, 0);
        let info = read(&old, None, Machine::X64, &DebugLimits::default());
        assert!(info.problems[0].starts_with("unsupported"));
        assert!(identity(&old).unwrap_err().starts_with("unsupported"));
        assert!(identity(b"MZ\x90\0").is_err());
        assert!(identity(&[]).is_err());
        // A block size that is not a power of two.
        let mut pdb = load(fixture!("t64.pdb"));
        pdb[32..36].copy_from_slice(&3000u32.to_le_bytes());
        assert!(identity(&pdb).unwrap_err().contains("block size"));
    }

    // A small MSF writer for crafted inputs.

    const BS: usize = 512;

    fn msf(streams: &[Option<Vec<u8>>]) -> Vec<u8> {
        let mut blocks: Vec<Vec<u8>> = vec![vec![0; BS]; 3];
        let mut lists = Vec::new();
        for s in streams {
            match s {
                None => lists.push(None),
                Some(d) => {
                    let mut l = Vec::new();
                    for ch in d.chunks(BS) {
                        let mut b = ch.to_vec();
                        b.resize(BS, 0);
                        l.push(blocks.len() as u32);
                        blocks.push(b);
                    }
                    lists.push(Some((d.len() as u32, l)));
                }
            }
        }
        let mut dir = Vec::new();
        dir.extend((streams.len() as u32).to_le_bytes());
        for l in &lists {
            dir.extend(l.as_ref().map_or(u32::MAX, |(s, _)| *s).to_le_bytes());
        }
        for (_, l) in lists.iter().flatten() {
            for b in l {
                dir.extend(b.to_le_bytes());
            }
        }
        let mut map = Vec::new();
        for ch in dir.chunks(BS) {
            map.extend((blocks.len() as u32).to_le_bytes());
            let mut b = ch.to_vec();
            b.resize(BS, 0);
            blocks.push(b);
        }
        map.resize(BS, 0);
        let map_addr = blocks.len() as u32;
        blocks.push(map);
        let mut sb = MSF7_MAGIC.to_vec();
        for v in [
            BS as u32,
            1,
            blocks.len() as u32,
            dir.len() as u32,
            0,
            map_addr,
        ] {
            sb.extend(v.to_le_bytes());
        }
        sb.resize(BS, 0);
        blocks[0] = sb;
        blocks.concat()
    }

    /// Byte offset of the (first) directory block of an `msf` output.
    fn dir_offset(m: &[u8]) -> (usize, usize) {
        let map_addr = u32::from_le_bytes(m[52..56].try_into().unwrap()) as usize;
        let dir_block =
            u32::from_le_bytes(m[map_addr * BS..map_addr * BS + 4].try_into().unwrap()) as usize;
        (dir_block * BS, map_addr)
    }

    fn info_stream() -> Vec<u8> {
        let mut s = Vec::new();
        for v in [20000404u32, 0x1234, 3] {
            s.extend(v.to_le_bytes());
        }
        s.extend([7u8; 16]);
        s
    }

    /// The DBI stream's age is the PDB's: a DBI stream that is present but
    /// cannot be read, or holds fewer than the 12 bytes up to its age, fails
    /// the identity instead of falling back to the info stream's age, which
    /// the DBI age may differ from. An absent DBI stream, or one of the old
    /// format (no `0xffffffff` signature), gives the info stream's age.
    #[test]
    fn a_present_dbi_stream_that_is_unreadable_or_short_fails_identity() {
        let with_dbi = |dbi: Vec<u8>| msf(&[None, Some(info_stream()), None, Some(dbi)]);
        let absent = msf(&[None, Some(info_stream()), None, None]);
        assert_eq!(identity(&absent).unwrap().pdb_age, Some(3));
        assert_eq!(
            identity(&with_dbi(dbi_stream(&[], 9, 0))).unwrap().pdb_age,
            Some(9)
        );
        // Up to the age (signature, version, age) is enough.
        let mut header = dbi_stream(&[], 9, 0);
        header.truncate(12);
        assert_eq!(identity(&with_dbi(header)).unwrap().pdb_age, Some(9));
        // Shorter: refused, not read as the info age.
        for length in [0, 4, 8, 11] {
            let mut short = dbi_stream(&[], 9, 0);
            short.truncate(length);
            let error = identity(&with_dbi(short)).unwrap_err();
            assert!(
                error.contains("DBI header is truncated"),
                "{length}: {error}"
            );
        }
        // A DBI block outside the file: the directory holds the stream
        // count, four sizes, the info stream's block, then the DBI's.
        let mut unreadable = with_dbi(dbi_stream(&[], 9, 0));
        let (dir, _) = dir_offset(&unreadable);
        unreadable[dir + 24..dir + 28].copy_from_slice(&le32(0xffff));
        let error = identity(&unreadable).unwrap_err();
        assert!(error.contains("outside the file"), "{error}");
        // The same through a file, as a load and a symbol-path candidate
        // read it.
        let scratch = crate::strings::fixtures::Scratch::new("pdb-short-dbi");
        let path = scratch.0.join("short.pdb");
        let mut short = dbi_stream(&[], 9, 0);
        short.truncate(8);
        std::fs::write(&path, with_dbi(short)).unwrap();
        let error = identity_file(&mut std::fs::File::open(&path).unwrap()).unwrap_err();
        assert!(error.contains("DBI header is truncated"), "{error}");
        // The old DBI format keeps the info age.
        let mut old = dbi_stream(&[], 9, 0);
        old[..4].copy_from_slice(&le32(19960307));
        assert_eq!(identity(&with_dbi(old)).unwrap().pdb_age, Some(3));
    }

    /// The stream is written past 4 GiB into a sparse file; Windows CI
    /// would write the zeros, so the test runs on Unix only.
    #[cfg(unix)]
    #[test]
    fn sparse_msf_reads_stream_past_four_gib_and_rejects_truncation() {
        use std::io::Write;
        let scratch = crate::strings::fixtures::Scratch::new("pdb-sparse-msf");
        let path = scratch.0.join("large.pdb");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap();
        let mut small = msf(&[None, Some(info_stream()), None, None]);
        let (dir, _) = dir_offset(&small);
        let far_block = (1u32 << 23) + 1;
        small[40..44].copy_from_slice(&(far_block + 1).to_le_bytes());
        small[dir + 20..dir + 24].copy_from_slice(&far_block.to_le_bytes());
        file.write_all(&small).unwrap();
        file.seek(SeekFrom::Start(u64::from(far_block) * BS as u64))
            .unwrap();
        let mut block = info_stream();
        block.resize(BS, 0);
        file.write_all(&block).unwrap();
        let id = identity_file(&mut file).unwrap();
        assert_eq!(id.pdb_guid, Some([7; 16]));
        assert_eq!(id.pdb_age, Some(3));
        let parsed = read_file(&mut file, None, Machine::Other, &DebugLimits::default());
        assert_eq!(parsed.identity.pdb_guid, Some([7; 16]));
        file.set_len(u64::from(far_block) * BS as u64 + 28).unwrap();
        assert!(identity_file(&mut file).unwrap_err().contains("truncated"));
    }

    #[test]
    fn oversized_directory_and_stream_index_are_rejected() {
        let mut header = msf(&[None, Some(info_stream())]);
        header[32..36].copy_from_slice(&32768u32.to_le_bytes());
        header[40..44].copy_from_slice(&4096u32.to_le_bytes());
        header[44..48].copy_from_slice(&((MAX_DIRECTORY_INDEX_BYTES + 1) as u32).to_le_bytes());
        let error = Msf::parse_reader(Cursor::new(&header), 4096 * 32768)
            .err()
            .unwrap();
        assert!(error.contains("index budget"), "{error}");

        let block_size = 32768usize;
        let n = 3_500_000u32;
        let dir_size = 4 + n as usize * 4;
        let dir_blocks = dir_size.div_ceil(block_size);
        let mut file = vec![0; (2 + dir_blocks) * block_size];
        file[..MSF7_MAGIC.len()].copy_from_slice(MSF7_MAGIC);
        file[32..36].copy_from_slice(&(block_size as u32).to_le_bytes());
        file[40..44].copy_from_slice(&((2 + dir_blocks) as u32).to_le_bytes());
        file[44..48].copy_from_slice(&(dir_size as u32).to_le_bytes());
        file[52..56].copy_from_slice(&1u32.to_le_bytes());
        for i in 0..dir_blocks {
            let pos = block_size + 4 * i;
            file[pos..pos + 4].copy_from_slice(&((i + 2) as u32).to_le_bytes());
        }
        file[2 * block_size..2 * block_size + 4].copy_from_slice(&n.to_le_bytes());
        let error = Msf::parse(&file).err().unwrap();
        assert!(error.contains("index budget"), "{error}");
    }

    fn rec(leaf: u16, body: &[u8]) -> Vec<u8> {
        let mut r = Vec::new();
        r.extend(((body.len() + 2) as u16).to_le_bytes());
        r.extend(leaf.to_le_bytes());
        r.extend(body);
        r
    }

    fn tpi(records: &[Vec<u8>]) -> Vec<u8> {
        let bytes: Vec<u8> = records.concat();
        let mut s = Vec::new();
        for v in [
            20040203u32,
            56,
            0x1000,
            0x1000 + records.len() as u32,
            bytes.len() as u32,
        ] {
            s.extend(v.to_le_bytes());
        }
        s.resize(56, 0);
        s.extend(bytes);
        s
    }

    fn le32(v: u32) -> [u8; 4] {
        v.to_le_bytes()
    }

    fn structure(name: &str, field: u32, size: u16) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(1u16.to_le_bytes());
        b.extend(0u16.to_le_bytes());
        b.extend(le32(field));
        b.extend(le32(0));
        b.extend(le32(0));
        b.extend(size.to_le_bytes());
        b.extend(name.as_bytes());
        b.push(0);
        rec(LF_STRUCTURE, &b)
    }

    fn member(ty: u32, offset: u16, name: &str) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(LF_MEMBER.to_le_bytes());
        b.extend(3u16.to_le_bytes());
        b.extend(le32(ty));
        b.extend(offset.to_le_bytes());
        b.extend(name.as_bytes());
        b.push(0);
        b
    }

    fn index(to: u32) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(LF_INDEX.to_le_bytes());
        b.extend(0u16.to_le_bytes());
        b.extend(le32(to));
        b
    }

    fn pointer(to: u32) -> Vec<u8> {
        let mut b = le32(to).to_vec();
        b.extend(le32(0x0c | (8 << 13)));
        rec(LF_POINTER, &b)
    }

    fn crafted(types: &[Vec<u8>]) -> DebugInfo {
        let pdb = msf(&[None, Some(info_stream()), Some(tpi(types)), None]);
        survive(&pdb)
    }

    #[test]
    fn crafted_synthetic_pdb_reads() {
        // 0x1000 field list, 0x1001 struct S { int a; S *next; }, 0x1002 S*.
        let mut fl = member(0x74, 0, "a");
        fl.extend(member(0x1002, 8, "next"));
        let info = crafted(&[
            rec(LF_FIELDLIST, &fl),
            structure("S", 0x1000, 16),
            pointer(0x1001),
        ]);
        let s = ty(&info, DefKind::Struct, "S");
        assert_eq!(s.size, Some(16));
        assert_eq!(s.fields[1].ty, ptr(named(DefKind::Struct, "S"), 8));
        assert_eq!(info.identity.pdb_age, Some(3));
        assert_eq!(info.identity.pdb_guid, Some([7; 16]));
        assert!(info.problems.iter().any(|p| p.contains("DBI")));
    }

    #[test]
    fn crafted_vtable_pointers() {
        // 0x1000 the shape, 0x1001 a pointer to it, 0x1002 the field list,
        // 0x1003 the class.
        let table = |to: u32| {
            let mut b = LF_VFUNCTAB.to_le_bytes().to_vec();
            b.extend(0u16.to_le_bytes());
            b.extend(le32(to));
            b
        };
        let list = |to: u32| {
            let mut list = table(to);
            list.extend(member(0x74, 8, "a"));
            list
        };
        let shape = rec(LF_VTSHAPE, &[1, 0, 5, 0]);
        let info = crafted(&[
            shape.clone(),
            pointer(0x1000),
            rec(LF_FIELDLIST, &list(0x1001)),
            structure("C", 0x1002, 16),
        ]);
        let class = ty(&info, DefKind::Struct, "C");
        assert_eq!(class.fields.len(), 2);
        assert_eq!(field(class, "__vfptr").ty, ptr(ptr(Ty::Void, 8), 8));
        assert_eq!(field(class, "a").offset, 8);
        // A record that names no pointer to a shape, and a cut one.
        let info = crafted(&[
            shape,
            pointer(0x74),
            rec(LF_FIELDLIST, &list(0x1001)),
            structure("C", 0x1002, 16),
            rec(LF_FIELDLIST, &list(0x7fff_ffff)),
            structure("D", 0x1004, 16),
            rec(LF_FIELDLIST, &table(0x1001)[..6]),
            structure("E", 0x1006, 16),
        ]);
        let class = |name: &str| ty(&info, DefKind::Struct, name);
        assert_eq!(field(class("C"), "__vfptr").ty, ptr(int(), 8));
        let unknown = &field(class("D"), "__vfptr").ty;
        assert!(matches!(unknown, Ty::Unknown { .. }), "{unknown:?}");
        assert!(class("E").fields.is_empty());
        assert!(info.problems.iter().any(|p| p.contains("malformed")));
    }

    #[test]
    fn crafted_index_loop_and_self_reference() {
        // Field list 0x1000 continues to itself; 0x1002 is a pointer to
        // itself; 0x1003 and 0x1004 are modifiers of each other.
        let mut fl = member(0x1002, 0, "p");
        fl.extend(member(0x1003, 8, "q"));
        fl.extend(index(0x1000));
        let mut m1 = le32(0x1004).to_vec();
        m1.extend(1u16.to_le_bytes());
        let mut m2 = le32(0x1003).to_vec();
        m2.extend(2u16.to_le_bytes());
        let info = crafted(&[
            rec(LF_FIELDLIST, &fl),
            structure("Loop", 0x1000, 16),
            pointer(0x1002),
            rec(LF_MODIFIER, &m1),
            rec(LF_MODIFIER, &m2),
        ]);
        let l = ty(&info, DefKind::Struct, "Loop");
        assert_eq!(l.fields.len(), 2, "the looping continuation is read once");
        assert!(info.problems.iter().any(|p| p.contains("loop")));
        let Ty::Pointer { to, .. } = &l.fields[0].ty else {
            panic!("{:?}", l.fields[0].ty)
        };
        assert!(matches!(&**to, Ty::Unknown { .. }));
        fn has_unknown(t: &Ty) -> bool {
            match t {
                Ty::Unknown { .. } => true,
                Ty::Qualified { ty, .. } => has_unknown(ty),
                _ => false,
            }
        }
        assert!(has_unknown(&l.fields[1].ty));
    }

    #[test]
    fn crafted_bad_type_records() {
        // A record of length 0.
        let mut zero = 0u16.to_le_bytes().to_vec();
        zero.extend([0u8; 8]);
        let info = crafted(&[zero]);
        assert!(
            info.problems.iter().any(|p| p.contains("length 0")),
            "{:?}",
            info.problems
        );
        // A record that runs past the stream.
        let mut long = 400u16.to_le_bytes().to_vec();
        long.extend(LF_FIELDLIST.to_le_bytes());
        let info = crafted(&[long]);
        assert!(
            info.problems.iter().any(|p| p.contains("past")),
            "{:?}",
            info.problems
        );
        // Field list indices out of range or not a field list.
        let info = crafted(&[structure("A", 0x7fff_ffff, 4), structure("B", 0x1000, 4)]);
        assert!(info.types.iter().any(|t| t.name == "A"));
        assert!(info.types.iter().any(|t| t.name == "B"));
        // Wide argument lists nested deeply: the budget cuts them.
        let mut recs = Vec::new();
        for i in 0..20u32 {
            let mut args = le32(1000).to_vec();
            for _ in 0..1000 {
                args.extend(le32(0x1000 + 2 * i + 2));
            }
            recs.push(rec(LF_ARGLIST, &args));
            let mut p = le32(0x74).to_vec();
            p.extend([0, 0]);
            p.extend(1000u16.to_le_bytes());
            p.extend(le32(0x1000 + 2 * i));
            recs.push(rec(LF_PROCEDURE, &p));
        }
        let mut fl = member(0x1001, 0, "f");
        fl.extend([0xf2, 0xf1]);
        recs.push(rec(LF_FIELDLIST, &fl));
        recs.push(structure("Wide", 0x1000 + 40, 8));
        let info = crafted(&recs);
        assert!(info.types.iter().any(|t| t.name == "Wide"));
    }

    #[test]
    fn crafted_containers() {
        let good = msf(&[None, Some(info_stream()), None, None]);
        assert!(identity(&good).is_ok());
        // Directory size larger than the file.
        let mut m = good.clone();
        m[44..48].copy_from_slice(&le32(1 << 30));
        assert!(identity(&m).is_err());
        survive(&m);
        // Block map pointing past the file.
        let mut m = good.clone();
        m[52..56].copy_from_slice(&le32(100_000));
        assert!(identity(&m).is_err());
        // Block count larger than the file.
        let mut m = good.clone();
        m[40..44].copy_from_slice(&le32(1 << 20));
        assert!(identity(&m).is_err());
        // Absurd stream count.
        let mut m = good.clone();
        let (d, _) = dir_offset(&m);
        m[d..d + 4].copy_from_slice(&le32(u32::MAX));
        assert!(identity(&m).is_err());
        // A stream whose blocks loop over the superblock, the directory and
        // the block map; then the same stream claiming nearly 4 GiB.
        let mut m = msf(&[None, Some(info_stream()), Some(vec![0u8; 3 * BS])]);
        let (d, map_addr) = dir_offset(&m);
        let lists = d + 16 + 4;
        m[lists..lists + 4].copy_from_slice(&le32(0));
        m[lists + 4..lists + 8].copy_from_slice(&le32((d / BS) as u32));
        m[lists + 8..lists + 12].copy_from_slice(&le32(map_addr as u32));
        survive(&m);
        m[d + 12..d + 16].copy_from_slice(&le32(u32::MAX - 1));
        let info = survive(&m);
        assert!(info.is_partial());
    }

    const BIG_STREAM_BLOCKS: u32 = 16_384;

    /// A PDB whose stream directory spans 129 blocks, so its block map takes
    /// two pages: block 131 and `second_map_page`, both listed in the
    /// superblock. Blocks 132..140 between them are 0xFF filler; block 140 is
    /// the real second page.
    fn two_map_page_msf(second_map_page: u32) -> Vec<u8> {
        let info = info_stream();
        let mut dir = Vec::new();
        dir.extend(3u32.to_le_bytes());
        dir.extend(u32::MAX.to_le_bytes());
        dir.extend((info.len() as u32).to_le_bytes());
        dir.extend((BIG_STREAM_BLOCKS * BS as u32).to_le_bytes());
        dir.extend(130u32.to_le_bytes());
        for _ in 0..BIG_STREAM_BLOCKS {
            dir.extend(130u32.to_le_bytes());
        }
        let dir_blocks = dir.len().div_ceil(BS);
        assert_eq!(dir_blocks, 129);

        let mut blocks: Vec<Vec<u8>> = vec![vec![0; BS]];
        for chunk in dir.chunks(BS) {
            let mut block = chunk.to_vec();
            block.resize(BS, 0);
            blocks.push(block);
        }
        let mut info_block = info;
        info_block.resize(BS, 0);
        blocks.push(info_block);
        let mut map = Vec::new();
        for index in 0..dir_blocks {
            map.extend(((index + 1) as u32).to_le_bytes());
        }
        let mut map_pages = map.chunks(BS).map(|chunk| {
            let mut block = chunk.to_vec();
            block.resize(BS, 0);
            block
        });
        blocks.push(map_pages.next().unwrap());
        assert_eq!(blocks.len(), 132);
        blocks.resize(140, vec![0xFF; BS]);
        blocks.push(map_pages.next().unwrap());
        assert!(map_pages.next().is_none());

        let mut sb = MSF7_MAGIC.to_vec();
        for value in [
            BS as u32,
            1,
            blocks.len() as u32,
            dir.len() as u32,
            0,
            131,
            second_map_page,
        ] {
            sb.extend(value.to_le_bytes());
        }
        sb.resize(BS, 0);
        blocks[0] = sb;
        blocks.concat()
    }

    #[test]
    fn a_directory_whose_block_map_spans_two_listed_pages_is_read() {
        let pdb = two_map_page_msf(140);
        let msf = Msf::parse(&pdb).unwrap();
        assert_eq!(msf.streams.len(), 3);
        let (size, blocks) = msf.streams[2].as_ref().unwrap();
        assert_eq!(*size, BIG_STREAM_BLOCKS * BS as u32);
        assert_eq!(blocks.len(), BIG_STREAM_BLOCKS as usize);
        assert!(blocks.iter().all(|&block| block == 130));
        assert!(identity(&pdb).is_ok());
    }

    #[test]
    fn a_block_map_page_outside_the_file_is_an_error() {
        let pdb = two_map_page_msf(141);
        let error = Msf::parse(&pdb).err().unwrap();
        assert!(error.contains("block map block 141"), "{error}");
    }

    #[test]
    fn a_block_map_longer_than_the_superblock_lists_is_an_error() {
        // At 512-byte blocks the superblock lists (512 - 0x34) / 4 = 115 map
        // pages, each naming 128 directory blocks.
        let parse = |dir_blocks: usize| {
            let mut pdb = vec![0; (dir_blocks + 1) * BS];
            pdb[..MSF7_MAGIC.len()].copy_from_slice(MSF7_MAGIC);
            for (index, value) in [BS as u32, 1, 1, (dir_blocks * BS) as u32, 0, 0]
                .into_iter()
                .enumerate()
            {
                let at = MSF7_MAGIC.len() + index * 4;
                pdb[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
            Msf::parse(&pdb).err().unwrap()
        };
        let error = parse(116 * 128);
        assert!(error.contains("needs 116 block map pages"), "{error}");
        let error = parse(115 * 128);
        assert!(!error.contains("block map pages"), "{error}");
        assert!(error.contains("stream directory block"), "{error}");
    }

    #[test]
    fn crafted_module_streams() {
        // A DBI with three modules: one nests S_BLOCK32 too deeply, one has a
        // record of length 1, one names a missing stream. Reading continues
        // and counts each failure.
        let mut proc_body = vec![0u8; 24];
        proc_body.extend(le32(0x74));
        proc_body.extend(le32(0x10));
        proc_body.extend(1u16.to_le_bytes());
        proc_body.push(0);
        proc_body.extend(b"f\0");
        let mut deep = le32(CV_SIGNATURE_C13).to_vec();
        deep.extend(rec(S_GPROC32, &proc_body));
        for _ in 0..5000 {
            deep.extend(rec(S_BLOCK32, &[0u8; 16]));
        }
        let mut bad = le32(CV_SIGNATURE_C13).to_vec();
        bad.extend(rec(S_GPROC32, &proc_body));
        bad.extend(1u16.to_le_bytes());
        bad.extend([0u8; 6]);
        let mut modi = module_info(5, deep.len() as u32, "deep");
        modi.extend(module_info(6, bad.len() as u32, "bad"));
        modi.extend(module_info(7, 99, "missing"));
        let dbi = dbi_stream(&modi, 9, 8);
        let mut section = vec![0u8; 40];
        section[12..16].copy_from_slice(&le32(0x1000));
        let pdb = msf(&[
            None,
            Some(info_stream()),
            None,
            Some(dbi),
            None,
            Some(deep),
            Some(bad),
            None,
            Some(section),
        ]);
        let info = survive(&pdb);
        assert_eq!(info.identity.pdb_age, Some(9));
        assert_eq!(
            (info.units, info.units_failed),
            (0, 3),
            "{:?}",
            info.problems
        );
        assert!(info.problems.iter().any(|p| p.contains("deeper")));
        assert!(info.problems.iter().any(|p| p.contains("missing")));
        // The procedures before the failures are kept.
        assert!(
            info.functions
                .iter()
                .any(|f| f.name == "f" && f.low == 0x1010)
        );
    }

    /// A DBI module record.
    fn module_info(stream: u16, size: u32, name: &str) -> Vec<u8> {
        let mut m = vec![0u8; 64];
        m[34..36].copy_from_slice(&stream.to_le_bytes());
        m[36..40].copy_from_slice(&size.to_le_bytes());
        m.extend(name.as_bytes());
        m.extend(b"\0obj\0");
        while m.len() % 4 != 0 {
            m.push(0);
        }
        m
    }

    /// A DBI stream for x64 with these module records, no symbol record
    /// stream, and the section headers in stream `sections`.
    fn dbi_stream(modi: &[u8], age: u32, sections: u16) -> Vec<u8> {
        let mut opt = vec![0xffu8; 22];
        opt[10..12].copy_from_slice(&sections.to_le_bytes());
        let mut dbi = Vec::new();
        dbi.extend(le32(u32::MAX));
        dbi.extend(le32(19990903));
        dbi.extend(le32(age));
        dbi.extend([0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0, 0xff, 0xff, 0, 0]);
        dbi.extend(le32(modi.len() as u32));
        dbi.extend([0u8; 16]);
        dbi.extend(le32(0));
        dbi.extend(le32(opt.len() as u32));
        dbi.extend(le32(0));
        dbi.extend(0u16.to_le_bytes());
        dbi.extend(0x8664u16.to_le_bytes());
        dbi.extend(le32(0));
        assert_eq!(dbi.len(), 64);
        dbi.extend(modi);
        dbi.extend(&opt);
        dbi
    }

    #[test]
    fn crafted_function_ids_resolve_through_the_ipi() {
        // TPI: 0x1000 arglist (int, int*), 0x1001 int (int, int*).
        let mut args = le32(2).to_vec();
        args.extend(le32(0x74));
        args.extend(le32(0x0674));
        let mut proc_ty = le32(0x74).to_vec();
        proc_ty.extend([0, 0]);
        proc_ty.extend(2u16.to_le_bytes());
        proc_ty.extend(le32(0x1000));
        let tpi_s = tpi(&[rec(LF_ARGLIST, &args), rec(LF_PROCEDURE, &proc_ty)]);
        // IPI: 0x1000 LF_FUNC_ID naming type 0x1001.
        let mut fid = le32(0).to_vec();
        fid.extend(le32(0x1001));
        fid.extend(b"g\0");
        let ipi_s = tpi(&[rec(LF_FUNC_ID, &fid)]);
        // Module: S_GPROC32_ID g (id 0x1000) with two S_REGREL32 records
        // that match the signature, a block local, S_PROC_ID_END; then an
        // S_LPROC32_ID with an id the IPI does not have.
        let proc_rec = |id: u32, off: u32, name: &[u8]| {
            let mut b = vec![0u8; 12];
            b.extend(le32(0x40));
            b.extend([0u8; 8]);
            b.extend(le32(id));
            b.extend(le32(off));
            b.extend(1u16.to_le_bytes());
            b.push(0);
            b.extend(name);
            b
        };
        let regrel = |off: i32, ty: u32, name: &[u8]| {
            let mut b = off.to_le_bytes().to_vec();
            b.extend(le32(ty));
            b.extend(335u16.to_le_bytes());
            b.extend(name);
            b
        };
        let mut syms = le32(CV_SIGNATURE_C13).to_vec();
        syms.extend(rec(S_GPROC32_ID, &proc_rec(0x1000, 0x20, b"g\0")));
        syms.extend(rec(S_REGREL32, &regrel(8, 0x74, b"n\0")));
        syms.extend(rec(S_REGREL32, &regrel(16, 0x0674, b"p\0")));
        syms.extend(rec(S_BLOCK32, &[0u8; 16]));
        syms.extend(rec(S_REGREL32, &regrel(-4, 0x74, b"t\0")));
        syms.extend(rec(S_END, &[]));
        syms.extend(rec(S_PROC_ID_END, &[]));
        syms.extend(rec(S_LPROC32_ID, &proc_rec(0x7777, 0x80, b"h\0")));
        syms.extend(rec(S_PROC_ID_END, &[]));
        let dbi = dbi_stream(&module_info(5, syms.len() as u32, "m"), 1, 6);
        let mut section = vec![0u8; 40];
        section[12..16].copy_from_slice(&le32(0x1000));
        let pdb = msf(&[
            None,
            Some(info_stream()),
            Some(tpi_s),
            Some(dbi),
            Some(ipi_s),
            Some(syms),
            Some(section),
        ]);
        let info = survive(&pdb);
        assert_eq!(
            (info.units, info.units_failed),
            (1, 0),
            "{:?}",
            info.problems
        );
        let g = func(&info, "g");
        assert_eq!((g.low, g.high), (0x1020, Some(0x1060)));
        assert_eq!(g.signature.ret, Some(int()));
        assert_eq!(
            g.signature.params,
            [("n".to_string(), int()), ("p".to_string(), ptr(int(), 8))]
        );
        assert_eq!(g.params[1].location, frame("rsp", 16));
        assert_eq!(g.locals.len(), 1);
        assert_eq!(g.locals[0].location, frame("rsp", -4));
        let h = func(&info, "h");
        assert!(!h.external);
        assert!(matches!(h.signature.ret, Some(Ty::Unknown { .. })));
        assert!(info.problems.iter().any(|p| p.contains("IPI")));
    }

    /// `int f(int module, int data, int errors)` where `module` is not used:
    /// MSVC writes its S_LOCAL record after the others, and the home slots
    /// in the order of the declaration.
    #[test]
    fn msvc_parameters_are_in_the_order_of_their_home_slots() {
        let read = |compiler: &str, locals: &[&str], homes: &[&str]| {
            let named = |mut body: Vec<u8>, name: &str| {
                body.extend(name.as_bytes());
                body.push(0);
                body
            };
            let mut syms = le32(CV_SIGNATURE_C13).to_vec();
            syms.extend(rec(S_COMPILE3, &named(vec![0; 22], compiler)));
            let mut function = vec![0u8; 12];
            function.extend(le32(0x40));
            function.extend([0u8; 8]);
            function.extend(le32(0x1001));
            function.extend(le32(0x20));
            function.extend([1, 0, 0]);
            syms.extend(rec(S_GPROC32, &named(function, "f")));
            for name in locals {
                let mut local = le32(0x74).to_vec();
                local.extend([1, 0]);
                syms.extend(rec(S_LOCAL, &named(local, name)));
                let register: u16 = match *name {
                    "data" => 331,
                    "errors" => 336,
                    "more" => 337,
                    _ => continue,
                };
                let mut range = register.to_le_bytes().to_vec();
                range.extend([0, 0]);
                range.extend(le32(0x20));
                range.extend([1, 0, 0x40, 0]);
                syms.extend(rec(S_DEFRANGE_REGISTER, &range));
            }
            for name in homes {
                let mut home = le32(0).to_vec();
                home.extend(le32(0x74));
                home.extend(335u16.to_le_bytes());
                syms.extend(rec(S_REGREL32, &named(home, name)));
            }
            syms.extend(rec(S_END, &[]));
            let mut section = vec![0u8; 40];
            section[12..16].copy_from_slice(&le32(0x1000));
            let info = survive(&msf(&[
                None,
                Some(info_stream()),
                Some(tpi(&[arglist(&[0x74, 0x74, 0x74]), procedure(0x1000, 3)])),
                Some(dbi_stream(&module_info(5, syms.len() as u32, "m"), 1, 6)),
                None,
                Some(syms),
                Some(section),
            ]));
            let f = func(&info, "f");
            let names: Vec<String> = f.signature.params.iter().map(|p| p.0.clone()).collect();
            let unordered = info.problems.iter().any(|p| p.contains("order"));
            assert_eq!(unordered, names.iter().all(String::is_empty), "{names:?}");
            (names.join(" "), f.params.clone())
        };
        let msvc = "Microsoft (R) Optimizing Compiler";
        let written = ["data", "errors", "module"];
        let declared = ["module", "data", "errors"];
        let (names, params) = read(msvc, &written, &declared);
        assert_eq!(names, "module data errors");
        let rdx = Location::Register { name: "rdx".into() };
        assert_eq!(
            (params[1].name.as_str(), &params[1].location),
            ("data", &rdx)
        );
        // Without a home slot for each, the order is not known.
        for homes in [
            &[][..],
            &["module", "data"],
            &["module", "data", "errors", "data"],
        ] {
            assert_eq!(read(msvc, &written, homes).0, "  ", "{homes:?}");
        }
        // Where every one is live the records are in order. So are LLVM's.
        let live = ["data", "errors", "more"];
        assert_eq!(read(msvc, &live, &[]).0, "data errors more");
        assert_eq!(read("clang LLVM", &declared, &[]).0, "module data errors");
    }

    /// A stripped ("public") PDB: no modules and only `S_PUB32` records in
    /// the symbol record stream, as Microsoft's symbol server serves them.
    #[test]
    fn stripped_pdbs_name_functions_from_their_public_symbols() {
        let public = |flags: u32, off: u32, name: &str| {
            let mut b = le32(flags).to_vec();
            b.extend(le32(off));
            b.extend(1u16.to_le_bytes());
            b.extend(name.as_bytes());
            b.push(0);
            rec(S_PUB32, &b)
        };
        let symrec: Vec<u8> = [
            public(2, 0x10, "?AddDevice@DXGPROCESS@@QEAAXPEAVDXGDEVICE@@@Z"),
            public(2, 0x20, "DxgkCreateAllocation"),
            // Folded code: two names at one address, the first in byte
            // order kept.
            public(2, 0x30, "W32kStub_B"),
            public(2, 0x30, "W32kStub_A"),
            // A template: named by its decorated name, no prototype.
            public(2, 0x40, "??$Make@H@@YAXXZ"),
            // Data stays an untyped global.
            public(0, 0x80, "g_count"),
        ]
        .concat();
        let mut dbi = dbi_stream(&[], 1, 6);
        dbi[20..22].copy_from_slice(&5u16.to_le_bytes());
        let mut section = vec![0u8; 40];
        section[12..16].copy_from_slice(&le32(0x1000));
        let pdb = msf(&[
            None,
            Some(info_stream()),
            Some(tpi(&[])),
            Some(dbi),
            None,
            Some(symrec),
            Some(section),
        ]);
        let info = survive(&pdb);
        assert!(info.functions.is_empty());
        let names: Vec<(&str, u64)> = info
            .public_functions
            .iter()
            .map(|f| (f.name.as_str(), f.address))
            .collect();
        assert_eq!(
            names,
            [
                ("DXGPROCESS::AddDevice", 0x1010),
                ("DxgkCreateAllocation", 0x1020),
                ("W32kStub_A", 0x1030),
                ("??$Make@H@@YAXXZ", 0x1040),
            ]
        );
        let add = &info.public_functions[0];
        assert_eq!(
            add.linkage_name.as_deref(),
            Some("?AddDevice@DXGPROCESS@@QEAAXPEAVDXGDEVICE@@@Z")
        );
        let signature = add.signature.as_ref().unwrap();
        assert_eq!(
            signature.params,
            [
                (
                    "this".to_string(),
                    ptr(named(DefKind::Struct, "DXGPROCESS"), 8)
                ),
                (String::new(), ptr(named(DefKind::Struct, "DXGDEVICE"), 8)),
            ]
        );
        let c = &info.public_functions[1];
        assert_eq!(
            (c.linkage_name.as_deref(), c.signature.as_ref()),
            (None, None)
        );
        let folded = &info.public_functions[2];
        assert_eq!(
            (folded.aliases.as_slice(), folded.alias_count),
            (&["W32kStub_B".to_string()][..], 1)
        );
        assert_eq!(info.public_functions[3].signature, None);
        assert_eq!(
            info.globals
                .iter()
                .map(|g| (g.name.as_str(), g.address))
                .collect::<Vec<_>>(),
            [("g_count", 0x1080)]
        );
    }

    /// A stripped PDB of `machine` with code publics at `(offset, name)`.
    fn public_pdb(machine: u16, publics: &[(u32, &str)]) -> Vec<u8> {
        let symrec: Vec<u8> = publics
            .iter()
            .flat_map(|(off, name)| {
                let mut b = le32(2).to_vec();
                b.extend(le32(*off));
                b.extend(1u16.to_le_bytes());
                b.extend(name.as_bytes());
                b.push(0);
                rec(S_PUB32, &b)
            })
            .collect();
        let mut dbi = dbi_stream(&[], 1, 6);
        dbi[20..22].copy_from_slice(&5u16.to_le_bytes());
        dbi[58..60].copy_from_slice(&machine.to_le_bytes());
        let mut section = vec![0u8; 40];
        section[12..16].copy_from_slice(&le32(0x1000));
        msf(&[
            None,
            Some(info_stream()),
            Some(tpi(&[])),
            Some(dbi),
            None,
            Some(symrec),
            Some(section),
        ])
    }

    /// Review of #57: names the linker folded onto one address give a
    /// prototype only when every one of them states the same prototype.
    #[test]
    fn folded_publics_give_a_prototype_only_when_every_name_states_it() {
        let pdb = public_pdb(
            0x8664,
            &[
                // `this` of two classes.
                (0x10, "?Release@A@@UEAAKXZ"),
                (0x10, "?Release@B@@UEAAKXZ"),
                // Two functions of one prototype, `void (int)`.
                (0x20, "?g@@YAXH@Z"),
                (0x20, "?f@@YAXH@Z"),
                // A C name states no prototype.
                (0x30, "?h@@YAXXZ"),
                (0x30, "h_alias"),
                // One name the decoder does not read.
                (0x40, "?k@@YAXXZ"),
                (0x40, "??$k@H@@YAXXZ"),
            ],
        );
        let info = survive(&pdb);
        let rows: Vec<(&str, Option<&Signature>, &[String], usize)> = info
            .public_functions
            .iter()
            .map(|f| {
                (
                    f.name.as_str(),
                    f.signature.as_ref(),
                    f.aliases.as_slice(),
                    f.alias_count,
                )
            })
            .collect();
        assert_eq!(rows.len(), 4, "{rows:?}");
        assert_eq!(rows[0].0, "A::Release");
        assert_eq!(rows[0].1, None);
        assert_eq!(rows[0].2, ["B::Release".to_string()]);
        assert_eq!(rows[1].0, "f");
        assert_eq!(rows[1].2, ["g".to_string()]);
        let shared = rows[1].1.expect("both names state void (int)");
        assert_eq!(shared.params.len(), 1);
        assert_eq!((rows[2].0, rows[2].1, rows[2].3), ("h", None, 1));
        // The template's decorated name sorts first and is kept.
        assert_eq!((rows[3].0, rows[3].1), ("??$k@H@@YAXXZ", None));
        assert_eq!(rows[3].2, ["k".to_string()]);
        // A single name keeps its prototype.
        let single = survive(&public_pdb(0x8664, &[(0x10, "?Release@A@@UEAAKXZ")]));
        assert!(single.public_functions[0].signature.is_some());
    }

    /// A machine whose pointer width the reader does not know (32-bit ARM
    /// here) names its public functions without prototypes.
    #[test]
    fn publics_of_an_unknown_machine_are_named_without_prototypes() {
        let info = survive(&public_pdb(0x1c4, &[(0x10, "?f@@YAXPAH@Z")]));
        assert_eq!(info.public_functions.len(), 1);
        assert_eq!(info.public_functions[0].name, "f");
        assert_eq!(info.public_functions[0].signature, None);
    }

    // ---- security review 2026-12-02 ----

    /// Nodes of a type tree.
    fn nodes(t: &Ty) -> usize {
        1 + match t {
            Ty::Pointer { to, .. } => nodes(to),
            Ty::Array { of, .. } => nodes(of),
            Ty::Qualified { ty, .. } => nodes(ty),
            Ty::Function(s) => {
                s.ret.as_ref().map_or(0, nodes)
                    + s.params.iter().map(|(_, t)| nodes(t)).sum::<usize>()
            }
            _ => 0,
        }
    }

    fn procedure(arglist: u32, count: u16) -> Vec<u8> {
        let mut body = le32(0x74).to_vec();
        body.extend([0, 0]);
        body.extend(count.to_le_bytes());
        body.extend(le32(arglist));
        rec(LF_PROCEDURE, &body)
    }

    fn arglist(types: &[u32]) -> Vec<u8> {
        let mut body = le32(types.len() as u32).to_vec();
        for t in types {
            body.extend(le32(*t));
        }
        rec(LF_ARGLIST, &body)
    }

    /// Security review H6: simple types returned before the per-expression
    /// budget was charged, so a procedure whose N parameters are procedures
    /// of N simple parameters cost N + 1 units and built N x N nodes (the
    /// review's N is 4,096: 16.7 million nodes from one field; 512 here).
    #[test]
    fn nested_argument_lists_spend_the_expression_budget() {
        let n = 512u16;
        // 0x1000 (int x n), 0x1001 P0(0x1000), 0x1002 (P0 x n),
        // 0x1003 P1(0x1002), 0x1004 P1*, 0x1005 field list, 0x1006 S.
        let info = crafted(&[
            arglist(&vec![0x74; n as usize]),
            procedure(0x1000, n),
            arglist(&vec![0x1001; n as usize]),
            procedure(0x1002, n),
            pointer(0x1003),
            rec(LF_FIELDLIST, &member(0x1004, 0, "callback")),
            structure("S", 0x1005, 8),
        ]);
        let s = ty(&info, DefKind::Struct, "S");
        let built = nodes(&s.fields[0].ty);
        assert!(
            built <= TYPE_BUDGET + 2,
            "{built} nodes from one member, over the budget of {TYPE_BUDGET}"
        );
        fn has_cut(t: &Ty) -> bool {
            match t {
                Ty::Unknown { reason, .. } => reason.contains("too large"),
                Ty::Pointer { to, .. } => has_cut(to),
                Ty::Function(s) => s.params.iter().any(|(_, t)| has_cut(t)),
                _ => false,
            }
        }
        assert!(has_cut(&s.fields[0].ty), "the cut is stated in the type");

        // A signature inside the budget is whole.
        let info = crafted(&[
            arglist(&vec![0x74; 100]),
            procedure(0x1000, 100),
            pointer(0x1001),
            rec(LF_FIELDLIST, &member(0x1002, 0, "callback")),
            structure("S", 0x1003, 8),
        ]);
        let s = ty(&info, DefKind::Struct, "S");
        assert_eq!(nodes(&s.fields[0].ty), 1 + 1 + 1 + 100);
        assert!(!info.truncated);
    }

    /// Security review L4/H6: the expression budget restarts for every
    /// member and symbol, so the nodes of a whole PDB need their own bound.
    /// With a limit of 5,000 nodes, 40 members of 1,002 nodes each stop
    /// after the fifth and the result says so.
    #[test]
    fn type_nodes_of_the_whole_pdb_are_bounded() {
        let mut fields = Vec::new();
        for i in 0..40u16 {
            fields.extend(member(0x1001, i * 8, &format!("f{i}")));
        }
        let pdb = msf(&[
            None,
            Some(info_stream()),
            Some(tpi(&[
                arglist(&vec![0x74; 1000]),
                procedure(0x1000, 1000),
                rec(LF_FIELDLIST, &fields),
                structure("S", 0x1002, 320),
            ])),
            None,
        ]);
        let info = read_bounded(&pdb, None, Machine::Other, &DebugLimits::default(), 5000);
        let s = ty(&info, DefKind::Struct, "S");
        assert_eq!(s.fields.len(), 40, "every member is listed");
        let built: usize = s.fields.iter().map(|f| nodes(&f.ty)).sum();
        assert!(built <= 5000 + 40, "{built} nodes");
        assert!(info.truncated);
        assert!(
            info.problems.iter().any(|p| p.contains("type node limit")),
            "{:?}",
            info.problems
        );
        assert!(matches!(s.fields[39].ty, Ty::Unknown { .. }));
        // The default limit does not touch this file.
        let whole = read(&pdb, None, Machine::Other, &DebugLimits::default());
        assert!(!whole.truncated, "{:?}", whole.problems);
    }

    /// Security review M5: padding bytes and method members do not count
    /// toward `MAX_MEMBERS`, and every UDT record may name the same chain of
    /// field lists, so the chain was rescanned per UDT. 16 lists of 60,000
    /// padding bytes named by 30 structures: 30 scans of 0.96 MB a pass is
    /// over 8 x the 1 MB type stream + 4 MiB, so the scan stops and the
    /// result says so.
    #[test]
    fn shared_field_list_chains_stop_at_the_scan_budget() {
        let lists = 16u32;
        let structures = 30u32;
        let mut records = Vec::new();
        for i in 0..lists {
            let mut body = vec![0xf1u8; 60_000];
            if i + 1 < lists {
                body.extend(index(0x1000 + i + 1));
            } else {
                body.extend(member(0x74, 0, "last"));
            }
            records.push(rec(LF_FIELDLIST, &body));
        }
        for i in 0..structures {
            records.push(structure(&format!("S{i}"), 0x1000, 4));
        }
        let info = crafted(&records);
        assert!(info.truncated, "{:?}", info.problems);
        assert!(
            info.problems
                .iter()
                .any(|p| p.contains("field lists were scanned")),
            "{:?}",
            info.problems
        );
        // The structures before the budget ran out have their member.
        assert_eq!(ty(&info, DefKind::Struct, "S0").fields.len(), 1);
        assert_eq!(info.types.len(), structures as usize);

        // One structure with the same chain is read whole.
        let info = crafted(&records[..lists as usize + 1]);
        assert!(!info.truncated, "{:?}", info.problems);
        assert_eq!(ty(&info, DefKind::Struct, "S0").fields.len(), 1);
    }

    /// Security review M4: every DBI module record may name the same
    /// stream, and the whole stream was copied per record. 64 records over
    /// one 1 MiB stream: the copies stop at twice the file plus 16 MiB, the
    /// modules past that are counted as failed and the result says so.
    #[test]
    fn module_records_sharing_a_stream_stop_at_the_module_byte_budget() {
        let mut syms = le32(CV_SIGNATURE_C13).to_vec();
        while syms.len() < 1 << 20 {
            // A record kind the reader skips.
            syms.extend(rec(0x1234, &[0u8; 4000]));
        }
        let modules = 64usize;
        let mut modi = Vec::new();
        for i in 0..modules {
            modi.extend(module_info(5, syms.len() as u32, &format!("m{i}")));
        }
        let mut section = vec![0u8; 40];
        section[12..16].copy_from_slice(&le32(0x1000));
        let pdb = msf(&[
            None,
            Some(info_stream()),
            None,
            Some(dbi_stream(&modi, 1, 6)),
            None,
            Some(syms.clone()),
            Some(section),
        ]);
        let info = survive(&pdb);
        assert_eq!(info.units + info.units_failed, modules);
        let budget = 2 * pdb.len() + (16 << 20);
        assert_eq!(info.units, budget / syms.len(), "{:?}", info.problems);
        assert!(info.truncated);
        assert!(
            info.problems.iter().any(|p| p.contains("modules not read")),
            "{:?}",
            info.problems
        );
    }

    /// A module whose record declares fewer symbol bytes than its stream
    /// holds is read from that prefix only.
    #[test]
    fn module_symbol_prefix_is_all_that_is_read() {
        let file = msf(&[Some(vec![7u8; 3 * BS + 5])]);
        let m = Msf::parse(&file).unwrap();
        assert_eq!(m.stream_prefix(0, 10, 1 << 20).unwrap(), vec![7u8; 10]);
        assert_eq!(m.stream_prefix(0, BS, 1 << 20).unwrap().len(), BS);
        assert_eq!(m.stream(0, 1 << 20).unwrap().len(), 3 * BS + 5);
        assert!(m.stream_prefix(0, usize::MAX, 100).is_err());
    }
}
