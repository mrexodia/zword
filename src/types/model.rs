//! The neutral type model shared by the C declaration parser, the DWARF and
//! PDB readers and the store.
//!
//! This module depends only on `std`, so each producer can be tested on its
//! own. Every producer bounds what it builds with the limits below; a value
//! that would exceed one is cut and the cut is reported as a problem.

/// Nesting of one type expression (pointer to array of pointer ...).
pub const MAX_TYPE_DEPTH: usize = 32;
/// Fields of one struct or union, enumerators of one enum, parameters of one
/// function type.
pub const MAX_MEMBERS: usize = 4096;
/// Bytes of one identifier (fits within `annotations::MAX_KEY_BYTES` = 512
/// while keeping long C++ template instantiations intact).
pub const MAX_NAME_BYTES: usize = 512;
/// Problems kept per result; later ones are only counted.
pub const MAX_PROBLEMS: usize = 256;

/// The target conventions that fix sizes and alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Abi {
    /// A short label: `sysv-x86_64`, `win64`, `aapcs64`, `win32-x86`,
    /// `sysv-i386`, `aapcs32`, `apple-arm64`.
    pub name: &'static str,
    pub pointer_size: u32,
    /// 8 under LP64, 4 under LLP64 (Windows) and ILP32.
    pub long_size: u32,
    /// Size and alignment of `long double`.
    pub long_double: (u32, u32),
    /// Alignment of 8-byte integers and doubles (4 on i386 System V).
    pub align_8: u32,
    /// `wchar_t` size: 2 on Windows, 4 elsewhere.
    pub wchar_size: u32,
    pub big_endian: bool,
}

impl Abi {
    pub const SYSV_X86_64: Abi = Abi {
        name: "sysv-x86_64",
        pointer_size: 8,
        long_size: 8,
        long_double: (16, 16),
        align_8: 8,
        wchar_size: 4,
        big_endian: false,
    };
    pub const WIN64: Abi = Abi {
        name: "win64",
        pointer_size: 8,
        long_size: 4,
        long_double: (8, 8),
        align_8: 8,
        wchar_size: 2,
        big_endian: false,
    };
    pub const AAPCS64: Abi = Abi {
        name: "aapcs64",
        pointer_size: 8,
        long_size: 8,
        long_double: (16, 16),
        align_8: 8,
        wchar_size: 4,
        big_endian: false,
    };
    pub const APPLE_ARM64: Abi = Abi {
        name: "apple-arm64",
        pointer_size: 8,
        long_size: 8,
        long_double: (8, 8),
        align_8: 8,
        wchar_size: 4,
        big_endian: false,
    };
    pub const WIN32_X86: Abi = Abi {
        name: "win32-x86",
        pointer_size: 4,
        long_size: 4,
        long_double: (8, 8),
        align_8: 8,
        wchar_size: 2,
        big_endian: false,
    };
    pub const SYSV_I386: Abi = Abi {
        name: "sysv-i386",
        pointer_size: 4,
        long_size: 4,
        long_double: (12, 4),
        align_8: 4,
        wchar_size: 4,
        big_endian: false,
    };
    pub const AAPCS32: Abi = Abi {
        name: "aapcs32",
        pointer_size: 4,
        long_size: 4,
        long_double: (8, 8),
        align_8: 8,
        wchar_size: 4,
        big_endian: false,
    };
    /// PlayStation 3 Cell OS PPU ILP32 ABI (SNC / GCC): big-endian, 32-bit
    /// pointers and `long`, 64-bit `long double`, 2-byte `wchar_t`.
    pub const CELL_PPU_ILP32: Abi = Abi {
        name: "cell-ppu-ilp32",
        pointer_size: 4,
        long_size: 4,
        long_double: (8, 8),
        align_8: 8,
        wchar_size: 2,
        big_endian: true,
    };
    pub const PPC64_BE: Abi = Abi {
        name: "ppc64-be",
        pointer_size: 8,
        long_size: 8,
        long_double: (16, 16),
        align_8: 8,
        wchar_size: 4,
        big_endian: true,
    };
    pub const PPC64_LE: Abi = Abi {
        name: "ppc64-le",
        pointer_size: 8,
        long_size: 8,
        long_double: (16, 16),
        align_8: 8,
        wchar_size: 4,
        big_endian: false,
    };
    pub const PPC32_BE: Abi = Abi {
        name: "ppc32-be",
        pointer_size: 4,
        long_size: 4,
        long_double: (16, 16),
        align_8: 8,
        wchar_size: 4,
        big_endian: true,
    };
}

/// What kind of named definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DefKind {
    Struct,
    Union,
    Enum,
    Typedef,
}

impl DefKind {
    /// The C keyword (`typedef` for typedefs).
    pub fn keyword(self) -> &'static str {
        match self {
            DefKind::Struct => "struct",
            DefKind::Union => "union",
            DefKind::Enum => "enum",
            DefKind::Typedef => "typedef",
        }
    }
}

/// How a base type's bits are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    Signed,
    Unsigned,
    SignedChar,
    UnsignedChar,
    Float,
    Bool,
    /// Complex, decimal float, vector or an encoding the producer did not
    /// recognise: the size is still known.
    Other,
}

/// A type expression. Named aggregates, enums and typedefs are referred to
/// by kind and name; their definitions are [`TypeDef`]s.
#[derive(Debug, Clone, PartialEq)]
pub enum Ty {
    Void,
    /// A base type with its spelling (`int`, `unsigned long`, `uint32_t`
    /// when the producer names it so) and size in bytes.
    Base {
        name: String,
        size: u32,
        encoding: Encoding,
    },
    /// A reference to a struct, union, enum or typedef by name.
    Named {
        kind: DefKind,
        name: String,
    },
    /// A pointer (or C++ reference: `reference` true) of `size` bytes.
    Pointer {
        to: Box<Ty>,
        size: u32,
        reference: bool,
    },
    /// An array; `count` is None for an unknown bound (`int a[]`).
    Array {
        of: Box<Ty>,
        count: Option<u64>,
    },
    /// A function type (a pointer to one is `Pointer { to: Function }`).
    Function(Box<Signature>),
    /// `const` and `volatile`.
    Qualified {
        ty: Box<Ty>,
        is_const: bool,
        is_volatile: bool,
    },
    /// A type the producer could not express (a DWARF tag or CodeView leaf
    /// it does not read, a cut at a bound). `size` when the input said it.
    Unknown {
        reason: String,
        size: Option<u64>,
    },
}

/// The first parameter of a member function that is not static: the
/// address of its object. The stored entry of a function a PDB describes
/// says under this key whether it has one.
pub const THIS: &str = "this";

/// The result of a function whose PDB record has no type (`T_NOTYPE`).
/// Microsoft's compiler writes one for an exception filter and a termination
/// handler, and lists there the parameters of the function around it: such a
/// record names a function and states no prototype.
pub const NO_FUNCTION_TYPE: &str = "type 0x0 is not a procedure type";

/// A function prototype.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Signature {
    pub ret: Option<Ty>,
    /// Parameter names may be empty.
    pub params: Vec<(String, Ty)>,
    pub variadic: bool,
    /// `cdecl`, `stdcall`, `fastcall`, `thiscall`, `vectorcall`, `sysv`,
    /// `win64`, `aapcs`... as the producer states it; None when unstated.
    pub calling_convention: Option<String>,
}

impl Signature {
    /// The return type, `void` when absent.
    pub fn ret(&self) -> Ty {
        self.ret.clone().unwrap_or(Ty::Void)
    }
}

/// One field of a struct or union.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    /// Empty for an anonymous member (its type is usually an anonymous
    /// struct or union whose fields are reached through it).
    pub name: String,
    pub ty: Ty,
    /// Byte offset of the field (of the storage unit for a bitfield).
    pub offset: u64,
    /// For a bitfield: the bit offset inside the unit at `offset`, counted
    /// from the unit's least significant bit, and the width in bits.
    pub bits: Option<(u32, u32)>,
}

/// A named struct, union, enum or typedef.
#[derive(Debug, Clone, PartialEq)]
pub struct TypeDef {
    pub kind: DefKind,
    /// The tag or typedef name. Anonymous definitions get a producer-made
    /// name `__anon_<kind>_<id>` and `anonymous` true.
    pub name: String,
    pub anonymous: bool,
    /// Size and alignment in bytes when known (`None` for an incomplete
    /// declaration and for a typedef, whose size is its target's).
    pub size: Option<u64>,
    pub align: Option<u32>,
    /// Struct and union fields in declaration order.
    pub fields: Vec<Field>,
    /// Enum constants in declaration order.
    pub enumerators: Vec<(String, i64)>,
    /// The underlying type of a typedef, or of an enum when stated.
    pub target: Option<Ty>,
    /// Only declared (`struct S;`): no layout.
    pub declaration_only: bool,
    /// `#pragma pack(n)` or `__attribute__((packed))` (1) in force, when the
    /// producer knows it.
    pub pack: Option<u32>,
    /// How a debug file says the class is passed and returned, where its
    /// size alone does not decide it.
    pub passed: Option<Passed>,
    /// Virtual base class names when DWARF describes virtual inheritance
    /// (resolved via vtable offset at runtime rather than a fixed byte offset).
    pub virtual_bases: Vec<String>,
    /// Source file path from DWARF (`DW_AT_decl_file` + `.debug_line`) when known.
    pub source_file: Option<String>,
    /// Declaration line number from DWARF (`DW_AT_decl_line`) when known.
    pub decl_line: Option<u32>,
    /// Compile unit / object source file (`DW_TAG_compile_unit` `DW_AT_name`).
    pub compile_unit: Option<String>,
}

/// How a function gets and returns a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Passed {
    /// By its address: a C++ class with a copy or a destructor of its own.
    Reference,
    /// As a C struct of its size and members.
    Value,
    /// It is one vector, which is in a register if the compiler uses
    /// registers of that size.
    Vector,
    /// A C++ class of which the debug file does not say it.
    Unknown,
}

impl TypeDef {
    pub fn new(kind: DefKind, name: impl Into<String>) -> Self {
        TypeDef {
            kind,
            name: name.into(),
            anonymous: false,
            size: None,
            align: None,
            fields: Vec::new(),
            enumerators: Vec::new(),
            target: None,
            declaration_only: false,
            pack: None,
            passed: None,
            virtual_bases: Vec::new(),
            source_file: None,
            decl_line: None,
            compile_unit: None,
        }
    }
}

/// Where a variable lives, when it is simple enough to say.
#[derive(Debug, Clone, PartialEq)]
pub enum Location {
    /// In a register for the whole function. `name` is the conventional
    /// register name (`rdi`, `x0`, `ecx`).
    Register { name: String },
    /// In a register when the function is entered; later it may lie
    /// elsewhere.
    Entry { name: String },
    /// At a fixed offset from a register (`rbp`, `rsp`, `x29`, `sp`) or
    /// from the canonical frame address (`cfa`).
    Frame { base: String, offset: i64 },
    /// At a fixed address (a static local).
    Static { address: u64 },
    /// The input gives a location that is not one of the above (a location
    /// list, a composite or computed expression); `what` says which.
    Complex { what: String },
    /// No location (optimised out, or a declaration).
    None,
}

/// The [`Location::Complex`] of a parameter that the caller does not pass:
/// the compiler works its value out, from a constant or from what it passes
/// in its place.
pub const NOT_PASSED: &str = "not passed";

impl Location {
    /// Take in what another record of the same variable says: the one that
    /// gives a place counts. False if both give one and it is not the same.
    #[must_use]
    pub fn agree(&mut self, other: Location) -> bool {
        let unplaced = |at: &Location| matches!(at, Location::Complex { .. } | Location::None);
        if unplaced(self) {
            *self = other;
            return true;
        }
        unplaced(&other) || *self == other
    }
}

/// A parameter or local variable of a function.
#[derive(Debug, Clone, PartialEq)]
pub struct Variable {
    pub name: String,
    pub ty: Ty,
    pub location: Location,
}

/// A function with code.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub name: String,
    /// The mangled name when the input has one that differs.
    pub linkage_name: Option<String>,
    /// Entry address as a virtual address of the image.
    pub low: u64,
    /// One past the last byte, when known.
    pub high: Option<u64>,
    pub signature: Signature,
    /// Parameters with their locations, in order (the same names and types
    /// as `signature.params`).
    pub params: Vec<Variable>,
    /// The input lists them in another order than the declaration, or not
    /// all: the compiler knew the value of one, and may pass it no more. So
    /// the order does not say which register has which.
    pub reordered: bool,
    /// The unit describes no types, so a signature without a result and
    /// parameters does not say that the function has none.
    pub name_only: bool,
    /// Locals of the function body and nested scopes, flattened.
    pub locals: Vec<Variable>,
    /// The function is external (visible outside its unit).
    pub external: bool,
    /// The debug file says that rustc compiled the unit.
    pub rust: bool,
    /// The DWARF unit says that it is C, which passes every structure by
    /// value. A unit that states no language does not.
    pub c: bool,
    /// The DWARF unit says that it is Go, which has a calling convention of
    /// its own.
    pub go: bool,
    /// Source file path from DWARF (`DW_AT_decl_file` + `.debug_line`) when known.
    pub source_file: Option<String>,
    /// Declaration line number from DWARF (`DW_AT_decl_line`) when known.
    pub decl_line: Option<u32>,
    /// Compile unit / object source file (`DW_TAG_compile_unit` `DW_AT_name`).
    pub compile_unit: Option<String>,
}

/// A function a debug file names only by a public symbol: a PDB `S_PUB32`
/// record for code with no procedure record at its address, which is all a
/// stripped ("public") PDB such as those of Microsoft's symbol server has
/// for most functions. There are no locals and no stated end.
#[derive(Debug, Clone, PartialEq)]
pub struct PublicFunction {
    /// The qualified name of a decorated C++ symbol, else the symbol.
    pub name: String,
    /// The decorated name when it differs from `name`.
    pub linkage_name: Option<String>,
    /// Entry address as a virtual address of the image.
    pub address: u64,
    /// The prototype the decorated name states, when it is one zword reads
    /// in full ([`crate::demangle_msvc::function_signature`]); `None` for a
    /// C name, which states none.
    pub signature: Option<Signature>,
    /// Other public names at the same address (identical code folded by
    /// the linker), at most [`MAX_ALIASES`]; `alias_count` counts all.
    pub aliases: Vec<String>,
    pub alias_count: usize,
}

/// Other names kept for one [`PublicFunction`].
pub const MAX_ALIASES: usize = 8;

/// A global variable at a fixed address.
#[derive(Debug, Clone, PartialEq)]
pub struct Global {
    pub name: String,
    pub linkage_name: Option<String>,
    pub address: u64,
    pub ty: Ty,
    /// Source file path from DWARF (`DW_AT_decl_file` + `.debug_line`) when known.
    pub source_file: Option<String>,
    /// Declaration line number from DWARF (`DW_AT_decl_line`) when known.
    pub decl_line: Option<u32>,
    /// Compile unit / object source file (`DW_TAG_compile_unit` `DW_AT_name`).
    pub compile_unit: Option<String>,
}

/// One DWARF compile unit / object cluster: its source path, build directory,
/// address range, `.debug_line` header/source files, and clustered functions & types.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CompileUnit {
    pub name: String,
    pub comp_dir: Option<String>,
    pub producer: Option<String>,
    pub low_pc: Option<u64>,
    pub high_pc: Option<u64>,
    pub source_files: Vec<String>,
    pub functions: Vec<u64>,
    pub types: Vec<String>,
}

/// Facts that tie a debug file to an image.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DebugIdentity {
    /// ELF `.note.gnu.build-id` descriptor.
    pub build_id: Option<Vec<u8>>,
    /// PDB info stream GUID, in the byte order of the file.
    pub pdb_guid: Option<[u8; 16]>,
    /// PDB age (from the DBI stream when present, else the info stream).
    pub pdb_age: Option<u32>,
}

/// What one debug-info reader found.
#[derive(Debug, Clone, Default)]
pub struct DebugInfo {
    /// `dwarf` or `pdb`.
    pub format: &'static str,
    /// For DWARF the highest unit version seen (2..=5); for PDB the info
    /// stream version.
    pub version: u32,
    pub identity: DebugIdentity,
    /// Named and anonymous struct, union, enum and typedef definitions,
    /// deduplicated by (kind, name) when identical; a second, different
    /// definition of one name is kept with a suffixed name
    /// (`name#2`) and a problem is reported.
    pub types: Vec<TypeDef>,
    pub functions: Vec<Function>,
    /// Functions with only a public symbol (PDB): names, and prototypes
    /// read from decorated names.
    pub public_functions: Vec<PublicFunction>,
    pub globals: Vec<Global>,
    /// DWARF compile-unit / object clusters with source file tables and
    /// per-object function & type membership.
    pub compile_units: Vec<CompileUnit>,
    /// Virtual method names keyed by `(qualified_class_name, vtable_slot_index)`
    /// recovered from DWARF `DW_AT_vtable_elem_location`.
    pub vtable_methods: std::collections::BTreeMap<(String, u64), String>,
    /// Compilation units (DWARF) or modules (PDB) read, and how many could
    /// not be read.
    pub units: usize,
    pub units_failed: usize,
    /// Why the result is partial, at most [`MAX_PROBLEMS`]; `problem_count`
    /// counts all.
    pub problems: Vec<String>,
    pub problem_count: usize,
    /// How many of the problems are notes (see [`DebugInfo::note`]).
    pub notes: usize,
    /// A bound was reached: the result is cut.
    pub truncated: bool,
}

impl DebugInfo {
    pub fn problem(&mut self, text: impl Into<String>) {
        self.problem_count += 1;
        if self.problems.len() < MAX_PROBLEMS {
            self.problems.push(text.into());
        }
    }

    /// A problem of what the file states, not of reading it: nothing was
    /// left unread.
    pub fn note(&mut self, text: impl Into<String>) {
        self.notes += 1;
        self.problem(text);
    }

    /// Whether the whole file was read: what is not here, it does not state.
    pub fn is_whole(&self) -> bool {
        !self.truncated && self.units_failed == 0 && self.problem_count == self.notes
    }

    /// Anything not read completely.
    pub fn is_partial(&self) -> bool {
        self.truncated || self.problem_count > 0 || self.units_failed > 0
    }
}

/// Bounds for a debug-info reader, chosen by the caller.
#[derive(Debug, Clone, Copy)]
pub struct DebugLimits {
    /// Total items (types + functions + globals) kept.
    pub max_items: usize,
    /// Variables kept per function (parameters + locals).
    pub max_variables_per_function: usize,
    /// DIEs or CodeView records visited in all.
    pub max_records: usize,
    /// Bytes of one input stream or section the reader will look at.
    pub max_section_bytes: usize,
}

impl Default for DebugLimits {
    fn default() -> Self {
        DebugLimits {
            max_items: 400_000,
            max_variables_per_function: 512,
            max_records: 50_000_000,
            max_section_bytes: 1 << 30,
        }
    }
}
