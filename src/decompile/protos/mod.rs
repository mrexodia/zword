//! Embedded database of known function prototypes.
//!
//! The rows are *declarations*, extracted from C headers by
//! `src/bin/zword-protogen.rs` (see `docs/prototype-sources.md` for the header
//! packages, versions, licences and the regeneration command). A row says
//! what a library documents about a symbol name. It is never evidence that a
//! particular binary's function of that name has that signature: a consumer
//! that uses a row to type a call must label the result as coming from a
//! prototype, and [`Lookup::basis`] and [`Lookup::name`] say how strong the
//! name match was.
//!
//! Layout: one [`Table`] per platform family, each a set of plain `static`
//! arrays (no pointers, no relocations, nothing parsed at start-up). Rows are
//! sorted by symbol, so a lookup is a binary search; a second index sorted by
//! `(library, symbol)` answers library-qualified lookups.
//!
//! Types are stored unresolved: a `DWORD` parameter keeps the name `DWORD`
//! and a chain to `unsigned long`, and integer widths are computed for a
//! [`DataModel`] at query time, so one Windows table serves 32-bit and 64-bit
//! images.

use sha2::{Digest, Sha256};

use super::abi::{AbiId, Aggregate, AssignStatus, Assignment, CallShape, ParamKind};
pub use super::abi::{DataModel, DeclaredConvention};

#[rustfmt::skip]
mod digest;
#[rustfmt::skip]
mod libc;
mod runtime_void;
#[rustfmt::skip]
mod win32;

pub(crate) use runtime_void::returns_nothing;

pub use digest::{PROTO_DB_DIGEST, PROTO_DB_ROWS, PROTO_DB_SOURCES};

/// Version of the table encoding and of the canonical byte stream the
/// digests are computed over.
pub const TABLE_FORMAT: u32 = 1;

/// Longest symbol a lookup will consider. Every stored name is shorter (the
/// pool stores lengths in one byte), so longer input cannot match.
pub const MAX_SYMBOL_BYTES: usize = 255;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Win32, the NT native API and the Microsoft C runtime.
    Windows,
    /// ISO C and POSIX as declared by the GNU C library, plus the Linux
    /// system libraries listed in `docs/prototype-sources.md`.
    Posix,
}

impl Family {
    pub const ALL: [Family; 2] = [Family::Windows, Family::Posix];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Posix => "posix",
        }
    }

    pub const fn table(self) -> &'static Table {
        match self {
            Self::Windows => &win32::TABLE,
            Self::Posix => &libc::TABLE,
        }
    }

    /// Family whose tables describe the imports of an image in `format`
    /// (`"pe"`, `"elf"`, `"macho"`, as in `crate::ir`).
    ///
    /// Mach-O maps to [`Family::Posix`]: the rows come from glibc headers, so
    /// for Darwin they are an approximation that holds for ISO C and most of
    /// POSIX but not for Darwin-only or glibc-only functions.
    pub fn for_format(format: &str) -> Option<Self> {
        match format {
            "pe" => Some(Self::Windows),
            "elf" | "macho" => Some(Self::Posix),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Raw encoding. Public so the generated tables and the generator can name the
// types; consumers use the accessor types further down.
// ---------------------------------------------------------------------------

pub const KIND_VOID: u8 = 0;
pub const KIND_BOOL: u8 = 1;
pub const KIND_INT: u8 = 2;
pub const KIND_FLOAT: u8 = 3;
pub const KIND_POINTER: u8 = 4;
pub const KIND_TYPEDEF: u8 = 5;
pub const KIND_STRUCT: u8 = 6;
pub const KIND_UNION: u8 = 7;
pub const KIND_ENUM: u8 = 8;
pub const KIND_FUNCTION: u8 = 9;
pub const KIND_ARRAY: u8 = 10;
pub const KIND_HANDLE: u8 = 11;
pub const KIND_VA_LIST: u8 = 12;
pub const KIND_UNSUPPORTED: u8 = 13;

/// `RawType::flags`: the pointee of a pointer is `const`.
pub const TYPE_CONST_POINTEE: u8 = 1;
/// `RawType::b` of an array with no declared length.
pub const ARRAY_NO_LENGTH: u32 = u32::MAX;

pub const FLAG_VARIADIC: u8 = 1 << 0;
pub const FLAG_NORETURN: u8 = 1 << 1;
pub const FLAG_NORETURN_CONDITIONAL: u8 = 1 << 2;
/// The noreturn state comes from the audited manual list, not from a header
/// attribute.
pub const FLAG_NORETURN_AUDITED: u8 = 1 << 3;
/// Declared with an empty parameter list `()`: the parameters are unknown.
pub const FLAG_UNPROTOTYPED: u8 = 1 << 4;
/// The row was written by hand from public documentation (no header on the
/// generation machine declares the symbol).
pub const FLAG_MANUAL: u8 = 1 << 5;
/// The row copies another declaration: an `__asm__` redirect target, the
/// `Nt`/`Zw` twin of a declared native call, or the target of a PE export
/// forwarder.
pub const FLAG_ALIAS: u8 = 1 << 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawRow {
    pub id: u32,
    /// Pool offset of the symbol.
    pub name: u32,
    /// Index of the first parameter in `Table::params`.
    pub params: u32,
    pub ret: u16,
    /// Index into `Table::headers`.
    pub header: u16,
    pub nparams: u8,
    pub conv: u8,
    pub flags: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawParam {
    /// Index into `Table::names`; 0 is "unnamed".
    pub name: u16,
    pub ty: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawType {
    pub kind: u8,
    pub flags: u8,
    pub a: u32,
    pub b: u32,
}

/// Signature of a function type (the pointee of a function pointer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawSig {
    pub params: u32,
    pub ret: u16,
    pub nparams: u8,
    pub conv: u8,
    pub flags: u8,
}

#[allow(clippy::too_many_arguments)]
pub const fn row(
    id: u32,
    name: u32,
    params: u32,
    ret: u16,
    header: u16,
    nparams: u8,
    conv: u8,
    flags: u8,
) -> RawRow {
    RawRow {
        id,
        name,
        params,
        ret,
        header,
        nparams,
        conv,
        flags,
    }
}

pub const fn par(name: u16, ty: u16) -> RawParam {
    RawParam { name, ty }
}

pub const fn ty(kind: u8, flags: u8, a: u32, b: u32) -> RawType {
    RawType { kind, flags, a, b }
}

pub const fn sig(params: u32, ret: u16, nparams: u8, conv: u8, flags: u8) -> RawSig {
    RawSig {
        params,
        ret,
        nparams,
        conv,
        flags,
    }
}

/// One family's prototypes.
#[derive(Debug)]
pub struct Table {
    pub family: Family,
    /// `sha256:<hex>` of [`Table::canonical_digest`], written by the
    /// generator.
    pub digest: &'static str,
    /// Byte strings, each stored as one length byte followed by that many
    /// bytes. Offset 0 holds the empty string.
    pub pool: &'static [u8],
    /// Sorted by symbol bytes; symbols are unique.
    pub rows: &'static [RawRow],
    pub params: &'static [RawParam],
    pub types: &'static [RawType],
    pub sigs: &'static [RawSig],
    /// Parameter-name pool offsets; entry 0 is the empty string.
    pub names: &'static [u32],
    /// Header path pool offsets.
    pub headers: &'static [u32],
    /// Library key pool offsets, sorted by key bytes.
    pub libs: &'static [u32],
    /// `lib_ranges[i]` is the range of `lib_rows` belonging to `libs[i]`.
    pub lib_ranges: &'static [(u32, u32)],
    /// Row indices, ascending within each library (so sorted by symbol).
    pub lib_rows: &'static [u32],
    /// Row indices sorted by row ID.
    pub by_id: &'static [u32],
}

/// Feed the canonical byte stream of a table to SHA-256.
///
/// The stream is every array in declaration order, each prefixed by its
/// element count, all integers little-endian, preceded by the format version
/// and the family name. The generator calls this with the arrays it is about
/// to write and the test suite calls it with the arrays that were compiled
/// in, so an edited table is detected.
#[allow(clippy::too_many_arguments)]
pub fn canonical_digest(
    family: Family,
    pool: &[u8],
    rows: &[RawRow],
    params: &[RawParam],
    types: &[RawType],
    sigs: &[RawSig],
    names: &[u32],
    headers: &[u32],
    libs: &[u32],
    lib_ranges: &[(u32, u32)],
    lib_rows: &[u32],
    by_id: &[u32],
) -> String {
    fn count(hasher: &mut Sha256, len: usize) {
        hasher.update(u64::try_from(len).unwrap_or(u64::MAX).to_le_bytes());
    }
    fn words(hasher: &mut Sha256, values: &[u32]) {
        count(hasher, values.len());
        for value in values {
            hasher.update(value.to_le_bytes());
        }
    }
    let mut hasher = Sha256::new();
    hasher.update(b"zword-proto-table\0");
    hasher.update(TABLE_FORMAT.to_le_bytes());
    hasher.update(family.name().as_bytes());
    hasher.update([0]);
    count(&mut hasher, pool.len());
    hasher.update(pool);
    count(&mut hasher, rows.len());
    for row in rows {
        hasher.update(row.id.to_le_bytes());
        hasher.update(row.name.to_le_bytes());
        hasher.update(row.params.to_le_bytes());
        hasher.update(row.ret.to_le_bytes());
        hasher.update(row.header.to_le_bytes());
        hasher.update([row.nparams, row.conv, row.flags]);
    }
    count(&mut hasher, params.len());
    for param in params {
        hasher.update(param.name.to_le_bytes());
        hasher.update(param.ty.to_le_bytes());
    }
    count(&mut hasher, types.len());
    for ty in types {
        hasher.update([ty.kind, ty.flags]);
        hasher.update(ty.a.to_le_bytes());
        hasher.update(ty.b.to_le_bytes());
    }
    count(&mut hasher, sigs.len());
    for sig in sigs {
        hasher.update(sig.params.to_le_bytes());
        hasher.update(sig.ret.to_le_bytes());
        hasher.update([sig.nparams, sig.conv, sig.flags]);
    }
    words(&mut hasher, names);
    words(&mut hasher, headers);
    words(&mut hasher, libs);
    count(&mut hasher, lib_ranges.len());
    for (start, end) in lib_ranges {
        hasher.update(start.to_le_bytes());
        hasher.update(end.to_le_bytes());
    }
    words(&mut hasher, lib_rows);
    words(&mut hasher, by_id);
    format!("sha256:{}", hex(&hasher.finalize()))
}

/// Digest of the whole database from the per-family digests, in
/// [`Family::ALL`] order.
pub fn combined_digest(family_digests: &[&str]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"zword-proto-db\0");
    hasher.update(TABLE_FORMAT.to_le_bytes());
    for digest in family_digests {
        hasher.update(digest.as_bytes());
        hasher.update([0]);
    }
    format!("sha256:{}", hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// Stable row ID: the first four bytes (big-endian) of
/// `SHA-256("zword-proto-row\0" family "\0" symbol)`. It depends only on the
/// family and the symbol, so it survives regeneration of the tables. The
/// generator refuses to write a database in which two rows share an ID.
pub fn row_id_for(family: Family, symbol: &str) -> RowId {
    let mut hasher = Sha256::new();
    hasher.update(b"zword-proto-row\0");
    hasher.update(family.name().as_bytes());
    hasher.update([0]);
    hasher.update(symbol.as_bytes());
    let out = hasher.finalize();
    RowId(u32::from_be_bytes([out[0], out[1], out[2], out[3]]))
}

impl Table {
    /// Recompute the digest from the compiled-in arrays.
    pub fn canonical_digest(&self) -> String {
        canonical_digest(
            self.family,
            self.pool,
            self.rows,
            self.params,
            self.types,
            self.sigs,
            self.names,
            self.headers,
            self.libs,
            self.lib_ranges,
            self.lib_rows,
            self.by_id,
        )
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn string(&self, offset: u32) -> &'static str {
        std::str::from_utf8(self.name_bytes(offset)).unwrap_or("")
    }

    /// The bytes of [`string`](Self::string), for a search among names, which
    /// need not be checked to be text (a test checks that all are).
    fn name_bytes(&self, offset: u32) -> &'static [u8] {
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let Some(len) = self.pool.get(start) else {
            return b"";
        };
        (self.pool)
            .get(start + 1..start + 1 + usize::from(*len))
            .unwrap_or_default()
    }

    fn find(&'static self, symbol: &str) -> Option<Prototype> {
        if symbol.is_empty() || symbol.len() > MAX_SYMBOL_BYTES {
            return None;
        }
        let rows = self.rows;
        let index = rows
            .binary_search_by(|row| self.name_bytes(row.name).cmp(symbol.as_bytes()))
            .ok()?;
        Some(Prototype {
            table: self,
            index: u32::try_from(index).ok()?,
        })
    }

    fn library_index(&self, key: &str) -> Option<usize> {
        self.libs
            .binary_search_by(|offset| self.name_bytes(*offset).cmp(key.as_bytes()))
            .ok()
    }

    fn library_has(&self, library: usize, row: u32) -> bool {
        let Some((start, end)) = self.lib_ranges.get(library) else {
            return false;
        };
        let range = usize::try_from(*start).unwrap_or(0)..usize::try_from(*end).unwrap_or(0);
        self.lib_rows
            .get(range)
            .is_some_and(|rows| rows.binary_search(&row).is_ok())
    }

    /// Library keys this table has an export list for, sorted.
    pub fn libraries(&'static self) -> impl Iterator<Item = &'static str> {
        self.libs.iter().map(|offset| self.string(*offset))
    }

    /// Every row, in symbol order.
    pub fn prototypes(&'static self) -> impl Iterator<Item = Prototype> {
        (0..u32::try_from(self.rows.len()).unwrap_or(0))
            .map(move |index| Prototype { table: self, index })
    }

    /// Every type of the table, in table order (the generator of the replay
    /// harness's type shim walks the typedefs among them).
    pub fn type_refs(&'static self) -> impl Iterator<Item = TypeRef> {
        (0..self.types.len())
            .map_while(|index| u16::try_from(index).ok())
            .map(move |index| TypeRef { table: self, index })
    }
}

// ---------------------------------------------------------------------------
// Type model
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Signedness {
    Signed,
    Unsigned,
    /// Plain `char`: signed on x86, unsigned on Arm Linux.
    Plain,
}

/// C integer types, by what the data model does to their width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntKind {
    Char,
    SignedChar,
    UnsignedChar,
    Short,
    UnsignedShort,
    Int,
    UnsignedInt,
    Long,
    UnsignedLong,
    LongLong,
    UnsignedLongLong,
    /// Pointer-width signed integer (`intptr_t`, `LONG_PTR`, `ssize_t`).
    IntPtr,
    /// Pointer-width unsigned integer (`size_t`, `ULONG_PTR`).
    UIntPtr,
    Int128,
    UInt128,
}

impl IntKind {
    pub const ALL: [IntKind; 15] = [
        Self::Char,
        Self::SignedChar,
        Self::UnsignedChar,
        Self::Short,
        Self::UnsignedShort,
        Self::Int,
        Self::UnsignedInt,
        Self::Long,
        Self::UnsignedLong,
        Self::LongLong,
        Self::UnsignedLongLong,
        Self::IntPtr,
        Self::UIntPtr,
        Self::Int128,
        Self::UInt128,
    ];

    pub const fn code(self) -> u32 {
        self as u32
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(usize::try_from(code).ok()?).copied()
    }

    pub const fn bytes(self, model: DataModel) -> u8 {
        match self {
            Self::Char | Self::SignedChar | Self::UnsignedChar => 1,
            Self::Short | Self::UnsignedShort => 2,
            Self::Int | Self::UnsignedInt => 4,
            Self::Long | Self::UnsignedLong => model.long_bytes(),
            Self::LongLong | Self::UnsignedLongLong => 8,
            Self::IntPtr | Self::UIntPtr => model.pointer_bytes(),
            Self::Int128 | Self::UInt128 => 16,
        }
    }

    pub const fn signedness(self) -> Signedness {
        match self {
            Self::Char => Signedness::Plain,
            Self::SignedChar
            | Self::Short
            | Self::Int
            | Self::Long
            | Self::LongLong
            | Self::IntPtr
            | Self::Int128 => Signedness::Signed,
            Self::UnsignedChar
            | Self::UnsignedShort
            | Self::UnsignedInt
            | Self::UnsignedLong
            | Self::UnsignedLongLong
            | Self::UIntPtr
            | Self::UInt128 => Signedness::Unsigned,
        }
    }

    pub const fn c_name(self) -> &'static str {
        match self {
            Self::Char => "char",
            Self::SignedChar => "signed char",
            Self::UnsignedChar => "unsigned char",
            Self::Short => "short",
            Self::UnsignedShort => "unsigned short",
            Self::Int => "int",
            Self::UnsignedInt => "unsigned int",
            Self::Long => "long",
            Self::UnsignedLong => "unsigned long",
            Self::LongLong => "long long",
            Self::UnsignedLongLong => "unsigned long long",
            Self::IntPtr => "intptr_t",
            Self::UIntPtr => "uintptr_t",
            Self::Int128 => "__int128",
            Self::UInt128 => "unsigned __int128",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FloatKind {
    Float,
    Double,
    /// Representation depends on the platform, not only on the data model:
    /// 80-bit x87 (Linux x86), IEEE binary64 (MSVC, Apple arm64, Arm32) or
    /// IEEE binary128 (Linux AArch64).
    LongDouble,
    Float128,
}

impl FloatKind {
    pub const ALL: [FloatKind; 4] = [Self::Float, Self::Double, Self::LongDouble, Self::Float128];

    pub const fn code(self) -> u32 {
        self as u32
    }

    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(usize::try_from(code).ok()?).copied()
    }

    /// `None` for `long double`.
    pub const fn bytes(self) -> Option<u8> {
        match self {
            Self::Float => Some(4),
            Self::Double => Some(8),
            Self::LongDouble => None,
            Self::Float128 => Some(16),
        }
    }

    pub const fn c_name(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Double => "double",
            Self::LongDouble => "long double",
            Self::Float128 => "_Float128",
        }
    }
}

pub fn convention_code(convention: DeclaredConvention) -> u8 {
    match convention {
        DeclaredConvention::C => 0,
        DeclaredConvention::Stdcall => 1,
        DeclaredConvention::Fastcall => 2,
        DeclaredConvention::Thiscall => 3,
        DeclaredConvention::Vectorcall => 4,
        DeclaredConvention::MsAbi => 5,
        DeclaredConvention::SysvAbi => 6,
    }
}

fn convention_from_code(code: u8) -> DeclaredConvention {
    match code {
        1 => DeclaredConvention::Stdcall,
        2 => DeclaredConvention::Fastcall,
        3 => DeclaredConvention::Thiscall,
        4 => DeclaredConvention::Vectorcall,
        5 => DeclaredConvention::MsAbi,
        6 => DeclaredConvention::SysvAbi,
        _ => DeclaredConvention::C,
    }
}

/// A type in a table.
#[derive(Clone, Copy)]
pub struct TypeRef {
    table: &'static Table,
    index: u16,
}

impl PartialEq for TypeRef {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.table, other.table) && self.index == other.index
    }
}

impl Eq for TypeRef {}

impl std::fmt::Debug for TypeRef {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "TypeRef({})", self.render())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeKind {
    Void,
    Bool,
    Int(IntKind),
    Float(FloatKind),
    Pointer {
        pointee: TypeRef,
        const_pointee: bool,
    },
    /// A named alias as written in the header (`DWORD`, `size_t`, `LPCWSTR`).
    Typedef {
        name: &'static str,
        target: TypeRef,
    },
    /// Struct by tag (or by typedef name when the tag is anonymous). The
    /// layout is not recorded.
    Struct(&'static str),
    Union(&'static str),
    /// Treated as `int` for size purposes.
    Enum(&'static str),
    Function(Signature),
    Array {
        element: TypeRef,
        len: Option<u32>,
    },
    /// Opaque pointer-sized handle (`HANDLE`, `HWND`, ...): a pointer whose
    /// pointee is deliberately not described.
    Handle,
    /// `va_list`. As a parameter it occupies one pointer-sized slot under
    /// every convention in [`super::abi`].
    VaList,
    /// A type the generator does not model (`_Complex`, vector types).
    Unsupported(&'static str),
}

/// Upper bound on typedef and pointer chains followed by the accessors, so a
/// corrupted table cannot loop.
const MAX_TYPE_DEPTH: usize = 64;

impl TypeRef {
    fn raw(self) -> RawType {
        self.table
            .types
            .get(usize::from(self.index))
            .copied()
            .unwrap_or(RawType {
                kind: KIND_UNSUPPORTED,
                flags: 0,
                a: 0,
                b: 0,
            })
    }

    fn other(self, index: u32) -> TypeRef {
        TypeRef {
            table: self.table,
            index: u16::try_from(index).unwrap_or(u16::MAX),
        }
    }

    pub fn kind(self) -> TypeKind {
        let raw = self.raw();
        match raw.kind {
            KIND_VOID => TypeKind::Void,
            KIND_BOOL => TypeKind::Bool,
            KIND_INT => IntKind::from_code(raw.a).map_or(TypeKind::Unsupported(""), TypeKind::Int),
            KIND_FLOAT => {
                FloatKind::from_code(raw.a).map_or(TypeKind::Unsupported(""), TypeKind::Float)
            }
            KIND_POINTER => TypeKind::Pointer {
                pointee: self.other(raw.a),
                const_pointee: raw.flags & TYPE_CONST_POINTEE != 0,
            },
            KIND_TYPEDEF => TypeKind::Typedef {
                name: self.table.string(raw.a),
                target: self.other(raw.b),
            },
            KIND_STRUCT => TypeKind::Struct(self.table.string(raw.a)),
            KIND_UNION => TypeKind::Union(self.table.string(raw.a)),
            KIND_ENUM => TypeKind::Enum(self.table.string(raw.a)),
            KIND_FUNCTION => TypeKind::Function(Signature {
                table: self.table,
                index: raw.a,
            }),
            KIND_ARRAY => TypeKind::Array {
                element: self.other(raw.a),
                len: (raw.b != ARRAY_NO_LENGTH).then_some(raw.b),
            },
            KIND_HANDLE => TypeKind::Handle,
            KIND_VA_LIST => TypeKind::VaList,
            _ => TypeKind::Unsupported(self.table.string(raw.a)),
        }
    }

    /// Outermost typedef name, if the type was written as one.
    pub fn typedef_name(self) -> Option<&'static str> {
        match self.kind() {
            TypeKind::Typedef { name, .. } => Some(name),
            _ => None,
        }
    }

    /// The type with typedef names removed at the top level.
    pub fn resolved(self) -> TypeRef {
        let mut current = self;
        for _ in 0..MAX_TYPE_DEPTH {
            match current.kind() {
                TypeKind::Typedef { target, .. } => current = target,
                _ => break,
            }
        }
        current
    }

    pub fn is_void(self) -> bool {
        self.resolved().kind() == TypeKind::Void
    }

    /// True for pointers, handles and function pointers.
    pub fn is_pointer_like(self) -> bool {
        matches!(
            self.resolved().kind(),
            TypeKind::Pointer { .. } | TypeKind::Handle
        )
    }

    /// `sizeof` under `model`, or `None` when the table does not determine it
    /// (struct and union layouts, `long double`, `va_list`, `void`, function
    /// types, unsized arrays, unsupported types).
    pub fn size(self, model: DataModel) -> Option<u32> {
        match self.resolved().kind() {
            TypeKind::Bool => Some(1),
            TypeKind::Int(kind) => Some(u32::from(kind.bytes(model))),
            TypeKind::Float(kind) => kind.bytes().map(u32::from),
            TypeKind::Pointer { .. } | TypeKind::Handle => Some(u32::from(model.pointer_bytes())),
            TypeKind::Enum(_) => Some(4),
            TypeKind::Array { element, len } => {
                // One level only: nested arrays of arrays stay bounded by
                // the depth guard in `resolved`.
                let element = match element.resolved().kind() {
                    TypeKind::Array { .. } => None,
                    _ => element.size(model),
                };
                element?.checked_mul(len?)
            }
            _ => None,
        }
    }

    /// How a value of this type travels as an argument or result.
    ///
    /// Arrays and function types have already decayed to pointers in
    /// parameter position when the table was generated; if one appears here
    /// it is classified as the pointer it decays to.
    pub fn param_kind(self, model: DataModel) -> ParamKind {
        let pointer = ParamKind::Integer {
            bytes: model.pointer_bytes(),
        };
        match self.resolved().kind() {
            TypeKind::Bool => ParamKind::Integer { bytes: 1 },
            TypeKind::Int(kind) => ParamKind::Integer {
                bytes: kind.bytes(model),
            },
            TypeKind::Enum(_) => ParamKind::Integer { bytes: 4 },
            TypeKind::Float(FloatKind::LongDouble) => ParamKind::LongDouble,
            TypeKind::Float(kind) => kind
                .bytes()
                .map_or(ParamKind::Unknown, |bytes| ParamKind::Float { bytes }),
            TypeKind::Pointer { .. }
            | TypeKind::Handle
            | TypeKind::VaList
            | TypeKind::Function(_)
            | TypeKind::Array { .. } => pointer,
            TypeKind::Struct(_) | TypeKind::Union(_) => ParamKind::Aggregate(Aggregate::UNKNOWN),
            TypeKind::Void | TypeKind::Typedef { .. } | TypeKind::Unsupported(_) => {
                ParamKind::Unknown
            }
        }
    }

    /// C spelling: the typedef name when there is one, else the structure.
    pub fn render(self) -> String {
        let mut out = String::new();
        self.render_into(&mut out, 0);
        out
    }

    /// Declaration of `name` with this type; a function pointer puts the
    /// name inside the declarator (`int (*compare)(const void *)`).
    fn render_named(self, name: Option<&str>, out: &mut String, depth: usize) {
        if depth > MAX_TYPE_DEPTH {
            out.push_str("...");
            return;
        }
        if let TypeKind::Pointer { pointee, .. } = self.kind()
            && let TypeKind::Function(signature) = pointee.kind()
        {
            signature.return_type().render_into(out, depth + 1);
            if !out.ends_with('*') {
                out.push(' ');
            }
            out.push_str("(*");
            out.push_str(name.unwrap_or(""));
            out.push_str(")(");
            signature.render_params(out, depth + 1);
            out.push(')');
            return;
        }
        self.render_into(out, depth);
        if let Some(name) = name {
            if !out.ends_with('*') {
                out.push(' ');
            }
            out.push_str(name);
        }
    }

    fn render_into(self, out: &mut String, depth: usize) {
        if depth > MAX_TYPE_DEPTH {
            out.push_str("...");
            return;
        }
        match self.kind() {
            TypeKind::Void => out.push_str("void"),
            TypeKind::Bool => out.push_str("_Bool"),
            TypeKind::Int(kind) => out.push_str(kind.c_name()),
            TypeKind::Float(kind) => out.push_str(kind.c_name()),
            TypeKind::Typedef { name, .. } => out.push_str(name),
            TypeKind::Pointer {
                pointee,
                const_pointee,
            } => {
                if matches!(pointee.kind(), TypeKind::Function(_)) {
                    self.render_named(None, out, depth);
                    return;
                }
                let mut inner = String::new();
                pointee.render_into(&mut inner, depth + 1);
                if inner.ends_with('*') {
                    // Pointer to pointer: `char *const *`.
                    out.push_str(&inner);
                    if const_pointee {
                        out.push_str("const ");
                    }
                    out.push('*');
                } else {
                    if const_pointee {
                        out.push_str("const ");
                    }
                    out.push_str(&inner);
                    out.push_str(" *");
                }
            }
            TypeKind::Struct(name) => {
                out.push_str("struct ");
                out.push_str(name);
            }
            TypeKind::Union(name) => {
                out.push_str("union ");
                out.push_str(name);
            }
            TypeKind::Enum(name) => {
                out.push_str("enum ");
                out.push_str(name);
            }
            TypeKind::Function(signature) => {
                signature.return_type().render_into(out, depth + 1);
                out.push_str(" (");
                signature.render_params(out, depth + 1);
                out.push(')');
            }
            TypeKind::Array { element, len } => {
                element.render_into(out, depth + 1);
                match len {
                    Some(len) => out.push_str(&format!(" [{len}]")),
                    None => out.push_str(" []"),
                }
            }
            TypeKind::Handle => out.push_str("void *"),
            TypeKind::VaList => out.push_str("va_list"),
            TypeKind::Unsupported(name) => {
                out.push_str("/* unsupported: ");
                out.push_str(name);
                out.push_str(" */");
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Param {
    /// Name as declared, with leading underscores removed. `None` when the
    /// header left the parameter unnamed.
    pub name: Option<&'static str>,
    pub ty: TypeRef,
}

/// Iterator over a parameter list.
#[derive(Debug, Clone)]
pub struct Params {
    table: &'static Table,
    next: u32,
    end: u32,
}

impl Iterator for Params {
    type Item = Param;

    fn next(&mut self) -> Option<Param> {
        if self.next >= self.end {
            return None;
        }
        let raw = self.table.params.get(usize::try_from(self.next).ok()?)?;
        self.next += 1;
        let name = self
            .table
            .names
            .get(usize::from(raw.name))
            .map(|offset| self.table.string(*offset))
            .filter(|name| !name.is_empty());
        Some(Param {
            name,
            ty: TypeRef {
                table: self.table,
                index: raw.ty,
            },
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = usize::try_from(self.end.saturating_sub(self.next)).unwrap_or(0);
        (left, Some(left))
    }
}

impl ExactSizeIterator for Params {}

/// A function type that is not itself a named row (a callback parameter).
#[derive(Clone, Copy)]
pub struct Signature {
    table: &'static Table,
    index: u32,
}

impl PartialEq for Signature {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.table, other.table) && self.index == other.index
    }
}

impl Eq for Signature {}

impl std::fmt::Debug for Signature {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Signature({})", self.index)
    }
}

impl Signature {
    fn raw(self) -> RawSig {
        usize::try_from(self.index)
            .ok()
            .and_then(|index| self.table.sigs.get(index))
            .copied()
            .unwrap_or(RawSig {
                params: 0,
                ret: 0,
                nparams: 0,
                conv: 0,
                flags: 0,
            })
    }

    pub fn return_type(self) -> TypeRef {
        TypeRef {
            table: self.table,
            index: self.raw().ret,
        }
    }

    pub fn params(self) -> Params {
        let raw = self.raw();
        Params {
            table: self.table,
            next: raw.params,
            end: raw.params.saturating_add(u32::from(raw.nparams)),
        }
    }

    pub fn convention(self) -> DeclaredConvention {
        convention_from_code(self.raw().conv)
    }

    pub fn is_variadic(self) -> bool {
        self.raw().flags & FLAG_VARIADIC != 0
    }

    fn render_params(self, out: &mut String, depth: usize) {
        render_param_list(self.params(), self.is_variadic(), false, out, depth);
    }
}

fn render_param_list(
    params: Params,
    variadic: bool,
    unprototyped: bool,
    out: &mut String,
    depth: usize,
) {
    if unprototyped {
        return;
    }
    let mut any = false;
    for param in params {
        if any {
            out.push_str(", ");
        }
        any = true;
        param.ty.render_named(param.name, out, depth);
    }
    if variadic {
        out.push_str(if any { ", ..." } else { "..." });
    } else if !any {
        out.push_str("void");
    }
}

/// Whether a call to the function comes back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NoReturn {
    Returns,
    /// Never returns to the instruction after the call.
    Never,
    /// Returns for some arguments or program states and not for others
    /// (`RtlRaiseException`, `RaiseException`). A consumer must keep the
    /// fall-through edge.
    Conditional,
}

/// Where a row's content came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RowSource {
    /// Parsed from the declaration in [`Prototype::header`].
    Header,
    /// Copied from a header declaration of another name: an `__asm__`
    /// redirect target, the `Nt`/`Zw` twin of a declared native call, or the
    /// target of a PE export forwarder (`RtlEnterCriticalSection` carries the
    /// declaration of `EnterCriticalSection`). The parameters are those of
    /// the same entry point, but the copied return type is the declaring
    /// name's and can differ from the documented one of this name (`void`
    /// where the native routine returns `NTSTATUS`).
    HeaderAlias,
    /// Written from public documentation, by hand in the generator or by
    /// `scripts/prototypes/msdocs_windows.py`; see
    /// `docs/prototype-sources.md`.
    Manual,
}

/// Stable identifier of a row; see [`row_id_for`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RowId(pub u32);

/// One row of the database.
#[derive(Clone, Copy)]
pub struct Prototype {
    table: &'static Table,
    index: u32,
}

impl PartialEq for Prototype {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.table, other.table) && self.index == other.index
    }
}

impl Eq for Prototype {}

impl std::fmt::Debug for Prototype {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "Prototype({})", self.render())
    }
}

impl Prototype {
    fn raw(self) -> RawRow {
        usize::try_from(self.index)
            .ok()
            .and_then(|index| self.table.rows.get(index))
            .copied()
            .unwrap_or(row(0, 0, 0, 0, 0, 0, 0, 0))
    }

    pub fn family(self) -> Family {
        self.table.family
    }

    pub fn row_id(self) -> RowId {
        RowId(self.raw().id)
    }

    /// Undecorated symbol name.
    pub fn symbol(self) -> &'static str {
        self.table.string(self.raw().name)
    }

    /// Header that declares the symbol, relative to its include root
    /// (`fileapi.h`, `bits/fcntl2.h`), or `manual` for a hand-written row.
    /// A [`RowSource::Manual`] row written from Microsoft's documentation in
    /// place of a Wine-derived header row names the documented header.
    pub fn header(self) -> &'static str {
        self.table
            .headers
            .get(usize::from(self.raw().header))
            .map_or("", |offset| self.table.string(*offset))
    }

    pub fn source(self) -> RowSource {
        let flags = self.raw().flags;
        if flags & FLAG_MANUAL != 0 {
            RowSource::Manual
        } else if flags & FLAG_ALIAS != 0 {
            RowSource::HeaderAlias
        } else {
            RowSource::Header
        }
    }

    pub fn return_type(self) -> TypeRef {
        TypeRef {
            table: self.table,
            index: self.raw().ret,
        }
    }

    pub fn params(self) -> Params {
        let raw = self.raw();
        Params {
            table: self.table,
            next: raw.params,
            end: raw.params.saturating_add(u32::from(raw.nparams)),
        }
    }

    /// Number of named parameters.
    pub fn param_count(self) -> usize {
        usize::from(self.raw().nparams)
    }

    pub fn convention(self) -> DeclaredConvention {
        convention_from_code(self.raw().conv)
    }

    pub fn is_variadic(self) -> bool {
        self.raw().flags & FLAG_VARIADIC != 0
    }

    /// Declared as `name()`: the header gives no parameter list, so
    /// `param_count() == 0` means "unknown", not "none".
    pub fn is_unprototyped(self) -> bool {
        self.raw().flags & FLAG_UNPROTOTYPED != 0
    }

    pub fn noreturn(self) -> NoReturn {
        let flags = self.raw().flags;
        if flags & FLAG_NORETURN != 0 {
            NoReturn::Never
        } else if flags & FLAG_NORETURN_CONDITIONAL != 0 {
            NoReturn::Conditional
        } else {
            NoReturn::Returns
        }
    }

    /// True when [`Prototype::noreturn`] was decided by the audited manual
    /// list in the generator instead of by a header attribute.
    pub fn noreturn_is_audited(self) -> bool {
        self.raw().flags & FLAG_NORETURN_AUDITED != 0
    }

    /// Libraries whose export list contains this symbol.
    pub fn libraries(self) -> impl Iterator<Item = &'static str> {
        let table = self.table;
        let index = self.index;
        (0..table.libs.len())
            .filter(move |library| table.library_has(*library, index))
            .filter_map(move |library| table.libs.get(library).map(|offset| table.string(*offset)))
    }

    /// Argument kinds for [`super::abi::assign`].
    pub fn param_kinds(self, model: DataModel) -> Vec<ParamKind> {
        self.params()
            .map(|param| param.ty.param_kind(model))
            .collect()
    }

    /// Result kinds for [`super::abi::assign`]: empty for `void`.
    pub fn result_kinds(self, model: DataModel) -> Vec<ParamKind> {
        let ret = self.return_type();
        if ret.is_void() {
            Vec::new()
        } else {
            vec![ret.param_kind(model)]
        }
    }

    /// Locations of the named parameters and the result on a target whose
    /// default C convention is `platform` (see [`AbiId::default_for`]).
    ///
    /// The declared convention keyword selects the table (`WINAPI` is
    /// `__stdcall` on i386 and nothing elsewhere). `None` when this module has
    /// no table for the declared convention on that target. A variadic
    /// prototype is assigned as a variadic call with no unnamed arguments;
    /// an unprototyped one (`name()`) has unknown parameters, so its status
    /// is never `Complete`.
    pub fn assign(self, platform: AbiId) -> Option<Assignment> {
        let abi = platform.for_declared(self.convention())?;
        let model = abi.model();
        let params = self.param_kinds(model.data_model);
        let results = self.result_kinds(model.data_model);
        let mut assignment = super::abi::assign(
            model,
            &CallShape {
                params: &params,
                results: &results,
                variadic_from: self.is_variadic().then_some(params.len()),
            },
        );
        if self.is_unprototyped() && assignment.status == AssignStatus::Complete {
            assignment.status = AssignStatus::Partial;
        }
        Some(assignment)
    }

    /// The `N` an i386 `__stdcall` decoration `_name@N` carries for this
    /// prototype: every parameter's ILP32 size rounded up to 4. `None` when a
    /// by-value aggregate, `long double` or unsupported type makes the size
    /// unknown, or the prototype is variadic or unprototyped.
    pub fn stdcall_argument_bytes(self) -> Option<u32> {
        if self.is_variadic() {
            return None;
        }
        self.declared_argument_bytes()
    }

    /// The bytes the declared parameters take on an i386 stack, each rounded
    /// up to 4: of a variadic prototype the ones in front of the `...`.
    /// `None` as for [`Self::stdcall_argument_bytes`].
    pub(crate) fn declared_argument_bytes(self) -> Option<u32> {
        if self.is_unprototyped() {
            return None;
        }
        self.params().try_fold(0u32, |total, param| {
            let bytes = match param.ty.param_kind(DataModel::Ilp32) {
                ParamKind::Integer { bytes } | ParamKind::Float { bytes } => u32::from(bytes),
                ParamKind::Aggregate(_) => ilp32_known_aggregate_bytes(param.ty.resolved())?,
                _ => return None,
            };
            total.checked_add(bytes.div_ceil(4) * 4)
        })
    }

    /// One-line C declaration.
    pub fn render(self) -> String {
        let mut out = String::new();
        self.return_type().render_into(&mut out, 0);
        if !out.ends_with('*') {
            out.push(' ');
        }
        match self.convention() {
            DeclaredConvention::C => {}
            other => {
                out.push_str("__");
                out.push_str(other.name());
                out.push(' ');
            }
        }
        out.push_str(self.symbol());
        out.push('(');
        render_param_list(
            self.params(),
            self.is_variadic(),
            self.is_unprototyped(),
            &mut out,
            0,
        );
        out.push(')');
        out
    }
}

// ---------------------------------------------------------------------------
// Lookup
// ---------------------------------------------------------------------------

/// Known ILP32 by-value sizes for standard Win32/POSIX structs and unions
/// that appear by value in `__stdcall` / `__cdecl` APIs (e.g. `SetFilePointerEx`
/// taking `LARGE_INTEGER`, `inet_ntoa` taking `struct in_addr`).
fn ilp32_known_aggregate_bytes(ty: TypeRef) -> Option<u32> {
    let name = match ty.kind() {
        TypeKind::Struct(name) | TypeKind::Union(name) => name,
        _ => return None,
    };
    Some(match name {
        "in_addr" | "IN_ADDR" | "COORD" | "_COORD" => 4,
        "LARGE_INTEGER" | "_LARGE_INTEGER" | "ULARGE_INTEGER" | "_ULARGE_INTEGER" | "POINT"
        | "tagPOINT" | "SIZE" | "tagSIZE" | "FILETIME" | "_FILETIME" | "POINTL" | "_POINTL"
        | "SIZEL" | "CURRENCY" | "CY" | "tagCY" => 8,
        "RECT" | "tagRECT" | "GUID" | "_GUID" | "IID" | "CLSID" | "UUID" | "VARIANT"
        | "tagVARIANT" | "DECIMAL" | "tagDEC" | "in6_addr" | "IN6_ADDR" => 16,
        _ => return None,
    })
}

/// How the library half of a query matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatchBasis {
    /// The named library's export list contains the symbol.
    LibrarySymbol,
    /// The query named a Windows API set (`api-ms-win-*`, `ext-ms-*`), which
    /// is a forwarding contract with no export list of its own here; the row
    /// was found by symbol within the family.
    ApiSetSymbol,
    /// Found by symbol only: no library was given, or the table has no export
    /// list for it, or its list does not contain the symbol.
    SymbolOnly,
}

/// How the symbol half of a query matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NameMatch {
    /// `__imp_` / `__imp__` import-pointer prefix removed.
    pub import_pointer: bool,
    /// One leading underscore removed (i386 C decoration, Mach-O).
    pub leading_underscore: bool,
    /// The `N` of a `name@N` suffix (i386 `__stdcall` / `__fastcall`).
    pub stack_bytes: Option<u32>,
    /// Leading `@` of an i386 `__fastcall` decoration removed.
    pub fastcall: bool,
    /// ELF symbol version (`@GLIBC_2.2.5`, `@@GLIBC_2.34`) removed.
    pub symbol_version: bool,
    /// The `Nt`/`Zw` prefix was swapped to find the row.
    pub nt_zw_twin: bool,
    /// The `_o_` prefix of a UCRT private export was removed. Those exports
    /// (`api-ms-win-crt-private`, `ucrtbase!_o_malloc`) are undocumented; the
    /// row is the public function of the same name, on the assumption that
    /// the private entry keeps its signature.
    pub ucrt_private: bool,
    /// `stack_bytes` compared with [`Prototype::stdcall_argument_bytes`];
    /// `None` when either side is unknown.
    pub stack_bytes_agree: Option<bool>,
}

impl NameMatch {
    /// The query was the row's symbol, byte for byte.
    pub fn is_exact(&self) -> bool {
        *self == Self::default()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lookup {
    pub prototype: Prototype,
    pub basis: MatchBasis,
    pub name: NameMatch,
}

/// Normalised library key: lower case, directories removed, and the image
/// suffix (`.dll`, `.exe`, `.sys`, `.drv`, `.ocx`, `.cpl`, or `.so` with any
/// version, or `.dylib`) removed. `KERNEL32.dll` and `kernel32` give
/// `kernel32`; `libc.so.6` gives `libc`.
pub fn library_key(library: &str) -> String {
    let base = library.rsplit(['/', '\\']).next().unwrap_or(library);
    let mut key = base.to_ascii_lowercase();
    // The suffix is the first `.so` that ends the name or is followed by a
    // version (`.so.6`); an earlier `.so` inside the stem (`lib.sound.so`)
    // is part of the name.
    let suffix = key
        .match_indices(".so")
        .map(|(position, _)| position)
        .find(|position| {
            let rest = &key[position + 3..];
            rest.is_empty() || rest.starts_with('.')
        });
    if let Some(position) = suffix {
        key.truncate(position);
    }
    for suffix in [".dll", ".exe", ".sys", ".drv", ".ocx", ".cpl", ".dylib"] {
        if let Some(stripped) = key.strip_suffix(suffix) {
            key.truncate(stripped.len());
            break;
        }
    }
    key
}

/// How a library name relates to the export lists in a table.
enum LibraryClass {
    Key(String),
    ApiSet,
}

fn classify_library(family: Family, library: &str) -> LibraryClass {
    let key = library_key(library);
    if family == Family::Windows {
        // The UCRT API sets all forward to ucrtbase.dll.
        if key.starts_with("api-ms-win-crt-") {
            return LibraryClass::Key("ucrtbase".to_owned());
        }
        if key.starts_with("api-ms-") || key.starts_with("ext-ms-") {
            return LibraryClass::ApiSet;
        }
    }
    LibraryClass::Key(key)
}

/// Look `symbol` up exactly as given, with no undecoration.
pub fn lookup_exact(family: Family, symbol: &str) -> Option<Prototype> {
    family.table().find(symbol)
}

pub fn by_row_id(id: RowId) -> Option<Prototype> {
    Family::ALL.into_iter().find_map(|family| {
        let table = family.table();
        let position = table
            .by_id
            .binary_search_by(|row| {
                usize::try_from(*row)
                    .ok()
                    .and_then(|row| table.rows.get(row))
                    .map_or(std::cmp::Ordering::Greater, |row| row.id.cmp(&id.0))
            })
            .ok()?;
        Some(Prototype {
            table,
            index: *table.by_id.get(position)?,
        })
    })
}

/// Find the prototype for an imported or otherwise named symbol.
///
/// `symbol` may be decorated. Candidates are tried in this order and the
/// first that names a row wins; what was removed is reported in
/// [`Lookup::name`]:
///
/// 1. the symbol as given;
/// 2. without an `__imp_` / `__imp__` prefix;
/// 3. without an ELF symbol version (`name@GLIBC_2.2.5`);
/// 4. without an i386 `@N` suffix, and without the leading `_` (stdcall) or
///    `@` (fastcall) that goes with it;
/// 5. in the Windows family, without the `_o_` prefix of a UCRT private
///    export;
/// 6. without one leading underscore;
/// 7. at every step, in the Windows family, with `Nt` and `Zw` swapped.
///
/// `library` is the name the binary gives for the exporting image, if any.
pub fn lookup(family: Family, library: Option<&str>, symbol: &str) -> Option<Lookup> {
    if symbol.is_empty() || symbol.len() > MAX_SYMBOL_BYTES + 64 {
        return None;
    }
    let table = family.table();
    let (prototype, mut name) = find_decorated(table, symbol)?;
    if let Some(bytes) = name.stack_bytes {
        name.stack_bytes_agree = prototype
            .stdcall_argument_bytes()
            .map(|expected| expected == bytes);
    }
    let basis = match library.map(|library| classify_library(family, library)) {
        Some(LibraryClass::ApiSet) => MatchBasis::ApiSetSymbol,
        Some(LibraryClass::Key(key)) => match table.library_index(&key) {
            Some(index) if table.library_has(index, prototype.index) => MatchBasis::LibrarySymbol,
            _ => MatchBasis::SymbolOnly,
        },
        None => MatchBasis::SymbolOnly,
    };
    Some(Lookup {
        prototype,
        basis,
        name,
    })
}

fn find_decorated(table: &'static Table, symbol: &str) -> Option<(Prototype, NameMatch)> {
    let mut name = NameMatch::default();
    if let Some(found) = find_plain(table, symbol, name) {
        return Some(found);
    }
    let mut current = symbol;
    for prefix in ["__imp__", "__imp_"] {
        if let Some(rest) = current.strip_prefix(prefix) {
            // `__imp__name` is `__imp_` + i386 `_name`; try the longer strip
            // only if it names a row, otherwise keep the underscore for the
            // later steps.
            if prefix == "__imp__" && find_plain(table, rest, name).is_none() {
                continue;
            }
            current = rest;
            name.import_pointer = true;
            if prefix == "__imp__" {
                name.leading_underscore = true;
            }
            break;
        }
    }
    if name.import_pointer
        && let Some(found) = find_plain(table, current, name)
    {
        return Some(found);
    }
    if let Some((base, suffix)) = current.split_once('@') {
        if !suffix.is_empty()
            && suffix.bytes().all(|byte| byte.is_ascii_digit())
            && suffix.len() <= 6
        {
            let mut decorated = name;
            decorated.stack_bytes = suffix.parse().ok();
            if let Some(found) = find_plain(table, base, decorated) {
                return Some(found);
            }
            if let Some(rest) = base.strip_prefix('_') {
                let mut stdcall = decorated;
                stdcall.leading_underscore = true;
                if let Some(found) = find_plain(table, rest, stdcall) {
                    return Some(found);
                }
            }
        } else if !base.is_empty() && is_symbol_version(suffix) {
            let mut versioned = name;
            versioned.symbol_version = true;
            if let Some(found) = find_plain(table, base, versioned) {
                return Some(found);
            }
        }
    }
    // `@name@N`
    if let Some(rest) = current.strip_prefix('@')
        && let Some((base, suffix)) = rest.split_once('@')
        && !suffix.is_empty()
        && suffix.len() <= 6
        && suffix.bytes().all(|byte| byte.is_ascii_digit())
    {
        let mut fastcall = name;
        fastcall.fastcall = true;
        fastcall.stack_bytes = suffix.parse().ok();
        if let Some(found) = find_plain(table, base, fastcall) {
            return Some(found);
        }
    }
    if table.family == Family::Windows
        && let Some(rest) = current.strip_prefix("_o_")
    {
        let mut private = name;
        private.ucrt_private = true;
        if let Some(found) = find_plain(table, rest, private) {
            return Some(found);
        }
    }
    if let Some(rest) = current.strip_prefix('_') {
        let mut stripped = name;
        stripped.leading_underscore = true;
        if let Some(found) = find_plain(table, rest, stripped) {
            return Some(found);
        }
    }
    None
}

/// Exact match, then the `Nt`/`Zw` twin in the Windows family.
fn find_plain(
    table: &'static Table,
    symbol: &str,
    name: NameMatch,
) -> Option<(Prototype, NameMatch)> {
    if let Some(found) = table.find(symbol) {
        return Some((found, name));
    }
    if table.family != Family::Windows || symbol.len() < 3 || !symbol.is_char_boundary(2) {
        return None;
    }
    let (prefix, rest) = symbol.split_at(2);
    let twin_prefix = match prefix {
        "Nt" => "Zw",
        "Zw" => "Nt",
        _ => return None,
    };
    if !rest.starts_with(|first: char| first.is_ascii_uppercase()) {
        return None;
    }
    let twin = format!("{twin_prefix}{rest}");
    let found = table.find(&twin)?;
    Some((
        found,
        NameMatch {
            nt_zw_twin: true,
            ..name
        },
    ))
}

/// `GLIBC_2.2.5`, `@GLIBC_2.34` (default version), `LIBSELINUX_1.0`, ...
fn is_symbol_version(suffix: &str) -> bool {
    let version = suffix.strip_prefix('@').unwrap_or(suffix);
    !version.is_empty()
        && version.starts_with(|first: char| first.is_ascii_alphabetic())
        && version
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'.')
}

/// Total rows across families.
pub fn row_count() -> usize {
    Family::ALL
        .into_iter()
        .map(|family| family.table().len())
        .sum()
}
