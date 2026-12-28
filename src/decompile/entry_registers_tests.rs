//! Tests of the registers a function reads at its entry although its
//! convention passes nothing in them (`entry_registers`): the header and the
//! calls name the same ones, and what is no read stays out of both.

use std::sync::Arc;

use super::callees::{self, CalleeNames};
use super::calls::{self, CalleeSource, MsvcX64Helper, argument_registers};
use super::entry_registers::{
    EntryReads, SideRegisters, any_kind, asking_callees, bit, is_i386, names, registers, resolve,
};
use super::pipeline;
use super::profile::{self, SemanticProfile};
use super::{Decompilation, DecompilationStatus};
use crate::analysis::{AnalysisProfile, Limits, analyze_function_with_profile};
use crate::image::Image;
use crate::ir::CallConvention;
use crate::strings::fixtures::Scratch;

const TEXT: u64 = 0x1000;
/// The distance of the functions of a program.
const SLOT: u64 = 0x80;
pub(super) const X86_64: u16 = 62;
pub(super) const AARCH64: u16 = 183;
pub(super) const ARM: u16 = 40;
pub(super) const I386: u16 = 3;
/// i386 code in a PE32 image, whose calls are modeled. Its functions have no
/// names.
pub(super) const PE32: u16 = 0x14c;
/// x86-64 code in a PE32+ image. Its functions have no names either.
pub(super) const PE64: u16 = 0x8664;

/// One piece of a function: instructions, or a call of or a jump to another
/// function of the program by its number.
#[derive(Clone, Copy)]
pub(super) enum Piece {
    Code(&'static [u8]),
    Call(u64),
    Jump(u64),
}

use Piece::{Call, Code, Jump};

/// The code of functions that begin [`SLOT`] bytes apart.
fn code(machine: u16, functions: &[&[Piece]]) -> Vec<u8> {
    let fill: &[u8] = match machine {
        AARCH64 => &[0, 0, 0x20, 0xd4], // brk #0
        ARM => &[0xf0, 0, 0xf0, 0xe7],  // udf #0
        _ => &[0xcc],
    };
    let mut code = fill.repeat(functions.len() * SLOT as usize / fill.len());
    for (number, pieces) in functions.iter().enumerate() {
        let start = number * SLOT as usize;
        let mut body = Vec::new();
        for &piece in *pieces {
            let (to, call) = match piece {
                Code(bytes) => {
                    body.extend_from_slice(bytes);
                    continue;
                }
                Call(to) => (to, true),
                Jump(to) => (to, false),
            };
            let distance = (to * SLOT) as i64 - (start + body.len()) as i64;
            if machine == AARCH64 {
                let word: u32 = if call { 0x9400_0000 } else { 0x1400_0000 };
                let word = word | ((distance >> 2) as u32 & 0x03ff_ffff);
                body.extend_from_slice(&word.to_le_bytes());
            } else if machine == ARM {
                let word: u32 = if call { 0xeb00_0000 } else { 0xea00_0000 };
                let word = word | (((distance - 8) >> 2) as u32 & 0x00ff_ffff);
                body.extend_from_slice(&word.to_le_bytes());
            } else {
                body.push(if call { 0xe8 } else { 0xe9 });
                body.extend_from_slice(&((distance - 5) as i32).to_le_bytes());
            }
        }
        assert!(body.len() <= SLOT as usize);
        code[start..start + body.len()].copy_from_slice(&body);
    }
    code
}

/// An ELF executable of one segment whose functions have the names `name`
/// gives them by their number.
fn program(machine: u16, functions: &[&[Piece]], name: impl Fn(u64) -> String) -> Vec<u8> {
    let code = code(machine, functions);
    let mut names = vec![0_u8];
    let mut symbols = vec![0_u8; 24];
    for number in 0..functions.len() as u64 {
        symbols.extend_from_slice(&(names.len() as u32).to_le_bytes());
        // A global function of the first section.
        symbols.extend_from_slice(&[0x12, 0, 1, 0]);
        symbols.extend_from_slice(&(TEXT + number * SLOT).to_le_bytes());
        symbols.extend_from_slice(&SLOT.to_le_bytes());
        names.extend_from_slice(name(number).as_bytes());
        names.push(0);
    }
    let sections = b"\0.text\0.symtab\0.strtab\0.shstrtab\0";
    let mut file = vec![0_u8; 0x100];
    let mut placed = Vec::new();
    for part in [&code[..], &symbols, &names, sections] {
        file.resize(file.len().next_multiple_of(16), 0);
        placed.push((file.len() as u64, part.len() as u64));
        file.extend_from_slice(part);
    }
    file.resize(file.len().next_multiple_of(16), 0);
    let headers = file.len();
    file.resize(headers + 5 * 64, 0);
    let mut put = |at: usize, value: u64, bytes: usize| {
        file[at..at + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
    };
    put(0, 0x0001_0102_464c_457f, 8);
    put(16, 2, 2);
    put(18, u64::from(machine), 2);
    put(20, 1, 4);
    put(24, TEXT, 8);
    put(32, 64, 8);
    put(40, headers as u64, 8);
    for (at, value) in [(52, 64), (54, 56), (56, 1), (58, 64), (60, 5), (62, 4)] {
        put(at, value, 2);
    }
    // PT_LOAD, read and execute.
    put(64, 1 | 5 << 32, 8);
    let length = code.len() as u64;
    for (at, value) in [
        (72, 0x100),
        (80, TEXT),
        (88, TEXT),
        (96, length),
        (104, length),
    ] {
        put(at, value, 8);
    }
    // Name, type, flags, address, link, one more than the last local symbol,
    // size of an entry.
    let rows: [[u64; 7]; 4] = [
        [1, 1, 6, TEXT, 0, 0, 0],
        [7, 2, 0, 0, 3, 1, 24],
        [15, 3, 0, 0, 0, 0, 0],
        [23, 3, 0, 0, 0, 0, 0],
    ];
    for (index, (row, (offset, size))) in rows.into_iter().zip(placed).enumerate() {
        let at = headers + (index + 1) * 64;
        let [name, kind, flags, address, link, info, entry] = row;
        put(at, name, 4);
        put(at + 4, kind, 4);
        put(at + 8, flags, 8);
        put(at + 16, address, 8);
        put(at + 24, offset, 8);
        put(at + 32, size, 8);
        put(at + 40, link, 4);
        put(at + 44, info, 4);
        put(at + 48, 1, 8);
        put(at + 56, entry, 8);
    }
    file
}

/// The same as a 32-bit executable, of A32 or of i386 code.
pub(super) fn program_32(
    machine: u16,
    functions: &[&[Piece]],
    name: impl Fn(u64) -> String,
) -> Vec<u8> {
    let code = code(machine, functions);
    let words = |words: &[u64]| -> Vec<u8> {
        let words = words.iter().map(|&word| word as u32);
        words.flat_map(u32::to_le_bytes).collect()
    };
    let mut names = vec![0_u8];
    let mut symbols = vec![0_u8; 16];
    for number in 0..functions.len() as u64 {
        // A global function of the first section.
        let info = 0x12 | 1 << 16;
        let start = TEXT + number * SLOT;
        symbols.extend_from_slice(&words(&[names.len() as u64, start, SLOT, info]));
        names.extend_from_slice(name(number).as_bytes());
        names.push(0);
    }
    let sections = b"\0.text\0.symtab\0.strtab\0.shstrtab\0";
    let mut file = vec![0_u8; 0x100];
    let mut placed = Vec::new();
    for part in [&code[..], &symbols, &names, sections] {
        file.resize(file.len().next_multiple_of(16), 0);
        placed.push((file.len() as u64, part.len() as u64));
        file.extend_from_slice(part);
    }
    file.resize(file.len().next_multiple_of(16), 0);
    let headers = file.len() as u64;
    file.resize(file.len() + 40, 0);
    let rows: [[u64; 7]; 4] = [
        [1, 1, 6, TEXT, 0, 0, 0],
        [7, 2, 0, 0, 3, 1, 16],
        [15, 3, 0, 0, 0, 0, 0],
        [23, 3, 0, 0, 0, 0, 0],
    ];
    for ([name, kind, flags, address, link, info, entry], (offset, size)) in
        rows.into_iter().zip(placed)
    {
        let row = [
            name, kind, flags, address, offset, size, link, info, 1, entry,
        ];
        file.extend_from_slice(&words(&row));
    }
    // Little-endian ELF32, for ARM of the EABI version 5, then PT_LOAD, read
    // and execute.
    let flags = if machine == ARM { 0x0500_0000 } else { 0 };
    let length = code.len() as u64;
    let header = words(&[
        0x464c_457f,
        0x0001_0101,
        0,
        0,
        2 | u64::from(machine) << 16,
        1,
        TEXT,
        52,
        headers,
        flags,
        52 | 32 << 16,
        1 | 40 << 16,
        5 | 4 << 16,
    ]);
    file[..header.len()].copy_from_slice(&header);
    let segment = words(&[1, 0x100, TEXT, TEXT, length, length, 5, 0x100]);
    file[header.len()..header.len() + segment.len()].copy_from_slice(&segment);
    file
}

/// The same code as a PE32 or PE32+ image that is loaded at address 0.
fn program_pe(machine: u16, functions: &[&[Piece]]) -> Vec<u8> {
    const PE: usize = 0x80;
    const OPTIONAL: usize = PE + 24;
    const RAW: usize = 0x200;
    // The PE32+ header has no base of the data, and wider sizes at its end.
    let (magic, optional, data, directories) = match machine {
        PE64 => (0x20b, 240, 0, 108),
        _ => (0x10b, 224, 0x2000, 92),
    };
    let section = OPTIONAL + usize::from(optional);
    let code = code(machine, functions);
    let size = code.len().next_multiple_of(0x200) as u32;
    let mut file = vec![0_u8; RAW + size as usize];
    file[RAW..RAW + code.len()].copy_from_slice(&code);
    file[..2].copy_from_slice(b"MZ");
    file[PE..PE + 4].copy_from_slice(b"PE\0\0");
    file[section..section + 5].copy_from_slice(b".text");
    for (at, value) in [
        (PE + 4, machine),
        (PE + 6, 1), // sections
        (PE + 20, optional),
        (PE + 22, 0x102),
        (OPTIONAL, magic),
        (OPTIONAL + 40, 6),
        (OPTIONAL + 48, 6),
        (OPTIONAL + 68, 3),
    ] {
        file[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }
    for (at, value) in [
        (0x3c, PE as u32),
        (OPTIONAL + 4, size),
        (OPTIONAL + 16, TEXT as u32),
        (OPTIONAL + 20, TEXT as u32),
        (OPTIONAL + 24, data),
        (OPTIONAL + 32, 0x1000),
        (OPTIONAL + 36, 0x200),
        (OPTIONAL + 56, 0x1000 + size.next_multiple_of(0x1000)),
        (OPTIONAL + 60, RAW as u32),
        (OPTIONAL + directories, 16),
        (section + 8, code.len() as u32),
        (section + 12, TEXT as u32),
        (section + 16, size),
        (section + 20, RAW as u32),
        (section + 36, 0x6000_0020),
    ] {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    file
}

pub(super) struct Program {
    _root: Scratch,
    image: Image,
    pub(super) callees: Arc<CalleeNames>,
    asks: bool,
}

impl Program {
    /// The functions f0, f1, ….
    pub(super) fn new(machine: u16, functions: &[&[Piece]]) -> Self {
        Self::named(machine, functions, |number| format!("f{number}"))
    }

    pub(super) fn named(
        machine: u16,
        functions: &[&[Piece]],
        name: impl Fn(u64) -> String,
    ) -> Self {
        let root = Scratch::new("entry-registers");
        let file = match machine {
            ARM | I386 => program_32(machine, functions, name),
            PE32 | PE64 => program_pe(machine, functions),
            _ => program(machine, functions, name),
        };
        let path = crate::strings::fixtures::write(&root.0, &file);
        let snapshot = crate::store::snapshot_input(&path, &root.0, 1 << 20).unwrap();
        let image = Image::open(&snapshot.path).unwrap();
        let callees = callees::for_binary(&root.0, &snapshot.binary_id, Some(&image));
        Self {
            _root: root,
            image,
            callees,
            asks: false,
        }
    }

    pub(super) fn image(&self) -> &Image {
        &self.image
    }

    /// Its functions ask those they call what they read (`asks_callees`).
    pub(super) fn asking(self) -> Self {
        Self { asks: true, ..self }
    }

    pub(super) fn answer(&self, number: u64, requested: &'static SemanticProfile) -> Decompilation {
        self.answer_with(number, requested, self.callees.as_ref())
    }

    pub(super) fn answer_with(
        &self,
        number: u64,
        requested: &'static SemanticProfile,
        callees: &dyn CalleeSource,
    ) -> Decompilation {
        let limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let entry = TEXT + number * SLOT;
        let graph = analyze_function_with_profile(
            &self.image,
            entry,
            limits,
            AnalysisProfile::Current,
            None,
        )
        .unwrap();
        let context = pipeline::Context::for_profile(requested);
        let run = || pipeline::run_with(&graph, &context, callees).decompilation;
        if self.asks {
            asking_callees(run)
        } else {
            run()
        }
    }

    /// The registers that a function reads beside its arguments, as its
    /// callers find them.
    pub(super) fn reads(&self, number: u64, convention: CallConvention) -> Vec<&'static str> {
        let entry = TEXT + number * SLOT;
        let answer = self.callees.side_registers(entry, convention);
        let read = answer.map_or(0, |answer| answer.read);
        names(any_kind(convention), read).collect()
    }

    /// The text of a function that is complete.
    pub(super) fn text(&self, number: u64) -> String {
        let answer = self.answer(number, profile::current());
        let text = answer.text();
        assert_eq!(
            answer.status,
            DecompilationStatus::Complete,
            "f{number}: {:?} {text}",
            answer.unknowns
        );
        text
    }

    /// The names of what the header of a complete function declares.
    fn declared(&self, number: u64) -> Vec<String> {
        parameters(&self.text(number), number)
    }
}

pub(super) fn parameters(text: &str, number: u64) -> Vec<String> {
    let name = format!("f{number}(");
    let line = text
        .lines()
        .find(|line| line.ends_with(") {") && line.contains(&name))
        .unwrap_or_else(|| panic!("no header of f{number}: {text}"));
    let from = line.find(&name).unwrap() + name.len();
    line[from..line.len() - ") {".len()]
        .split(", ")
        .filter(|declared| !declared.is_empty() && *declared != "void")
        .map(|declared| declared.rsplit([' ', '*']).next().unwrap().to_owned())
        .collect()
}

pub(super) const RET: Piece = Code(&[0xc3]);
/// push rbx, pop rbx
pub(super) const PUSH_RBX: Piece = Code(&[0x53]);
pub(super) const POP_RBX: Piece = Code(&[0x5b]);
/// mov rbx, rdi
pub(super) const RBX_IS_RDI: Piece = Code(&[0x48, 0x89, 0xfb]);
/// mov dword [rbx], 1
const STORE_AT_RBX: Piece = Code(&[0xc7, 0x03, 1, 0, 0, 0]);
/// mov r10, rdi
const R10_IS_RDI: Piece = Code(&[0x49, 0x89, 0xfa]);
/// mov dword [r10], 1
const STORE_AT_R10: Piece = Code(&[0x41, 0xc7, 0x02, 1, 0, 0, 0]);
pub(super) const NOT_DECLARED: &str = "and is not declared as a parameter";

#[test]
fn a_register_that_a_part_of_a_function_reads_is_declared_and_passed() {
    let program = Program::new(
        X86_64,
        &[
            &[PUSH_RBX, RBX_IS_RDI, Call(1), POP_RBX, RET],
            &[STORE_AT_RBX, RET],
            &[R10_IS_RDI, Call(3), RET],
            &[STORE_AT_R10, RET],
        ],
    )
    .asking();
    for (caller, callee, register) in [(0, 1, "rbx"), (2, 3, "r10")] {
        assert_eq!(program.declared(callee), [register]);
        let text = program.text(caller);
        assert!(
            text.contains(&format!("f{callee}({register}=rdi)")),
            "{text}"
        );
        assert_eq!(parameters(&text, caller), ["rdi"], "{text}");
        for text in [text, program.text(callee)] {
            assert!(!text.contains(NOT_DECLARED), "{text}");
        }
    }
}

#[test]
fn a_part_is_read_once_for_all_its_callers() {
    let calls: &[Piece] = &[PUSH_RBX, RBX_IS_RDI, Call(2), POP_RBX, RET];
    let nothing: &[Piece] = &[PUSH_RBX, RBX_IS_RDI, Call(4), POP_RBX, RET];
    let program = Program::new(
        X86_64,
        // f4 is xor eax, eax; ret.
        &[
            calls,
            calls,
            &[STORE_AT_RBX, RET],
            nothing,
            &[Code(&[0x31, 0xc0]), RET],
        ],
    )
    .asking();
    let count = || super::callee_reads::SIDE_BODIES.with(std::cell::Cell::get);
    let before = count();
    for number in 0..5 {
        program.text(number);
    }
    // One of f2, for its own text as well. The others say nothing here, and
    // are not read a second time.
    assert_eq!(count() - before, 1);
}

/// Counts the functions asked for the registers beside the arguments.
pub(super) struct Counted<'a>(pub &'a CalleeNames, pub std::cell::RefCell<Vec<u64>>);

impl CalleeSource for Counted<'_> {
    fn side_registers(&self, address: u64, convention: CallConvention) -> Option<SideRegisters> {
        self.1.borrow_mut().push(address);
        self.0.side_registers(address, convention)
    }
}

/// As it ships (`asks_callees`): a function says of itself what it reads and
/// does not declare, its callers say nothing, and they do not ask.
#[test]
fn no_caller_asks_what_a_callee_reads_beside_its_arguments() {
    let x64: &[&[Piece]] = &[
        &[PUSH_RBX, RBX_IS_RDI, Call(1), POP_RBX, RET],
        &[STORE_AT_RBX, RET],
    ];
    let a64: &[&[Piece]] = &[
        // stp x19, x30, [sp, #-16]!; mov x19, x1; bl f1
        // ldp x19, x30, [sp], #16; ret
        &[
            Code(&[0xf3, 0x7b, 0xbf, 0xa9, 0xf3, 0x03, 0x01, 0xaa]),
            Call(1),
            Code(&[0xf3, 0x7b, 0xc1, 0xa8, 0xc0, 0x03, 0x5f, 0xd6]),
        ],
        // str x0, [x19]; ret
        &[Code(&[0x60, 0x02, 0x00, 0xf9, 0xc0, 0x03, 0x5f, 0xd6])],
    ];
    let a32: &[&[Piece]] = &[
        // push {r4, lr}; mov r4, r1; bl f1; pop {r4, pc}
        &[
            Code(&[0x10, 0x40, 0x2d, 0xe9, 0x01, 0x40, 0xa0, 0xe1]),
            Call(1),
            Code(&[0x10, 0x80, 0xbd, 0xe8]),
        ],
        // str r0, [r4]; bx lr
        &[Code(&[0x00, 0x00, 0x84, 0xe5, 0x1e, 0xff, 0x2f, 0xe1])],
    ];
    for (machine, functions, register, passed) in [
        (X86_64, x64, "rbx", &[][..]),
        (AARCH64, a64, "x19", &["x0"]),
        (ARM, a32, "arm_r4", &["arm_r0"]),
    ] {
        let program = Program::new(machine, functions);
        let text = program.text(1);
        assert_eq!(parameters(&text, 1), passed, "{text}");
        let told = format!("{register} is read as the function received it, {NOT_DECLARED}");
        assert!(text.contains(&told), "{text}");
        let source = Counted(&program.callees, Default::default());
        let answer = program.answer_with(0, profile::current(), &source);
        assert_eq!(answer.status, DecompilationStatus::Complete);
        let text = answer.text();
        assert!(!text.contains(&format!("{register}=")), "{text}");
        assert!(!text.contains(NOT_DECLARED), "{text}");
        assert!(source.1.into_inner().is_empty(), "{text}");
        // Nor does the one that reads it have its own code read again.
        let source = Counted(&program.callees, Default::default());
        let text = program.answer_with(1, profile::current(), &source).text();
        assert!(text.contains(&told), "{text}");
        assert!(source.1.into_inner().is_empty(), "{text}");
    }
}

/// As [`Counted`], with a name for every function.
struct Named<'a>(Counted<'a>);

impl CalleeSource for Named<'_> {
    fn side_registers(&self, address: u64, convention: CallConvention) -> Option<SideRegisters> {
        self.0.side_registers(address, convention)
    }

    fn start(&self, _: u64) -> Option<calls::Start> {
        Some(calls::Start::Function)
    }
}

/// A function without a name reads its own code as it was built. One that has a
/// name asks for it as for that of another function: it could be one of Go or
/// Swift. Both say the same.
#[test]
fn a_function_reads_its_own_code_as_it_is_read_for_others() {
    // sub rsp, 0x48; mov [rsp+8], rsi; test al, al; je +5
    // movaps [rsp+0x10], xmm0; add rsp, 0x48; ret
    const VARIADIC: &[u8] = &[
        0x48, 0x83, 0xec, 0x48, 0x48, 0x89, 0x74, 0x24, 0x08, 0x84, 0xc0, 0x74, 0x05, 0x0f, 0x29,
        0x44, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x48, 0xc3,
    ];
    let functions: &[&[Piece]] = &[
        &[STORE_AT_RBX, RET],
        &[STORE_AT_R10, RET],
        &[RBX_IS_RDI, Call(0), RET],
        &[PUSH_RBX, RBX_IS_RDI, STORE_AT_RBX, POP_RBX, RET],
        &[Code(VARIADIC)],
        // mov [rdi], rax; mov al, 1; ret
        &[Code(&[0x48, 0x89, 0x07, 0xb0, 1, 0xc3])],
        // mov al, 1; ret, and xor eax, eax; ret
        &[Code(&[0xb0, 1, 0xc3])],
        &[Code(&[0x31, 0xc0, 0xc3])],
        // test edi, edi; je +5; mov ebx, 1; ret
        &[Code(&[0x85, 0xff, 0x74, 5, 0xbb, 1, 0, 0, 0, 0xc3])],
        // test edi, edi; je +7; push rbx; mov ebx, 1; pop rbx; ret
        &[Code(&[
            0x85, 0xff, 0x74, 7, 0x53, 0xbb, 1, 0, 0, 0, 0x5b, 0xc3,
        ])],
    ];
    let program = Program::new(X86_64, functions);
    let mut asked = Vec::new();
    for number in 0..functions.len() as u64 {
        let unnamed = Counted(&program.callees, Default::default());
        let named = Named(Counted(&program.callees, Default::default()));
        let [one, other] = [&unnamed as &dyn CalleeSource, &named]
            .map(|source| program.answer_with(number, profile::current(), source));
        assert_eq!(one.text(), other.text());
        assert_eq!(one.status, other.status, "{}", one.text());
        let entry = TEXT + number * SLOT;
        let asks = [unnamed, named.0].map(|source| source.1.into_inner().contains(&entry));
        if asks == [false; 2] {
            let answer = program
                .callees
                .side_registers(entry, CallConvention::SysvAmd64);
            assert_eq!(answer, None, "f{number}");
        }
        asked.push(asks);
    }
    // What a function leaves for its caller depends on those it calls, so that
    // is asked in both cases.
    let [never, by_name, always] = [[false, false], [false, true], [true, true]];
    let expected = [
        by_name, by_name, always, never, by_name, by_name, never, never, always, never,
    ];
    assert_eq!(asked, expected);
}

#[test]
fn the_outputs_of_the_last_release_stay_as_they_were() {
    let program = Program::new(
        X86_64,
        &[
            &[PUSH_RBX, RBX_IS_RDI, Call(1), POP_RBX, RET],
            &[STORE_AT_RBX, RET],
        ],
    );
    let before = program.answer(1, profile::before_outputs_025()).text();
    assert!(parameters(&before, 1).is_empty(), "{before}");
    assert!(!before.contains(NOT_DECLARED), "{before}");
    let before = program.answer(0, profile::before_outputs_025()).text();
    assert!(!before.contains("rbx="), "{before}");
}

#[test]
fn an_aarch64_fragment_declares_a_register_the_convention_preserves() {
    let program = Program::new(
        AARCH64,
        &[
            // stp x19, x30, [sp, #-16]!; mov x19, x1; bl f1
            // ldp x19, x30, [sp], #16; ret
            &[
                Code(&[0xf3, 0x7b, 0xbf, 0xa9, 0xf3, 0x03, 0x01, 0xaa]),
                Call(1),
                Code(&[0xf3, 0x7b, 0xc1, 0xa8, 0xc0, 0x03, 0x5f, 0xd6]),
            ],
            // str x0, [x19]; ret
            &[Code(&[0x60, 0x02, 0x00, 0xf9, 0xc0, 0x03, 0x5f, 0xd6])],
            // b f1
            &[Jump(1)],
        ],
    )
    .asking();
    assert_eq!(program.declared(1), ["x0", "x19"]);
    // It hands on X19 without a word of it in its own code.
    assert_eq!(program.declared(2), ["x0"]);
    let text = program.text(0);
    assert!(text.contains("x19=x1)"), "{text}");
    assert_eq!(parameters(&text, 0), ["x0", "x1"], "{text}");
}

#[test]
fn an_arm32_part_declares_r4_and_its_caller_passes_it() {
    let program = Program::new(
        ARM,
        &[
            // push {r4, lr}; mov r4, r1; bl f1; pop {r4, pc}
            &[
                Code(&[0x10, 0x40, 0x2d, 0xe9, 0x01, 0x40, 0xa0, 0xe1]),
                Call(1),
                Code(&[0x10, 0x80, 0xbd, 0xe8]),
            ],
            // str r0, [r4]; bx lr
            &[Code(&[0x00, 0x00, 0x84, 0xe5, 0x1e, 0xff, 0x2f, 0xe1])],
        ],
    )
    .asking();
    assert_eq!(program.declared(1), ["arm_r0", "arm_r4"]);
    let text = program.text(0);
    assert!(text.contains("arm_r4=arm_r1)"), "{text}");
    assert_eq!(parameters(&text, 0), ["arm_r0", "arm_r1"], "{text}");
}

/// An instruction that gives the same whatever the register held asks for
/// nothing: the next one stores its result.
#[test]
fn a_register_that_is_cleared_is_not_read() {
    // mov [rdi], r10
    const X86: Piece = Code(&[0x4c, 0x89, 0x17]);
    // str x9, [x0]; ret
    const A64: Piece = Code(&[0x09, 0x00, 0x00, 0xf9, 0xc0, 0x03, 0x5f, 0xd6]);
    // str r12, [r0]; bx lr
    const A32: Piece = Code(&[0x00, 0xc0, 0x80, 0xe5, 0x1e, 0xff, 0x2f, 0xe1]);
    let x86: [(&'static [u8], bool); 8] = [
        // xor r10d, r10d; sub r10, r10
        (&[0x45, 0x31, 0xd2], false),
        (&[0x4d, 0x29, 0xd2], false),
        // cmp rdi, 1; sbb r10, r10: the flag is read, not the register.
        (&[0x48, 0x83, 0xff, 0x01, 0x4d, 0x19, 0xd2], false),
        // or r10, -1; and r10, 0
        (&[0x49, 0x83, 0xca, 0xff], false),
        (&[0x49, 0x83, 0xe2, 0x00], false),
        // or r10, 1; xor r10, rdi; sbb r10, rdi behind the same comparison
        (&[0x49, 0x83, 0xca, 0x01], true),
        (&[0x49, 0x31, 0xfa], true),
        (&[0x48, 0x83, 0xff, 0x01, 0x49, 0x19, 0xfa], true),
    ];
    for (code, reads) in x86 {
        let program = Program::new(X86_64, &[&[Code(code), X86, RET]]).asking();
        let expected: &[&str] = if reads { &["rdi", "r10"] } else { &["rdi"] };
        assert_eq!(program.declared(0), expected, "{code:x?}");
    }
    let arm: [(u16, Piece, &'static [u8], &[&str]); 9] = [
        // eor x9, x9, x9; sub x9, x9, x9; eor x9, x9, x0
        (AARCH64, A64, &[0x29, 0x01, 0x09, 0xca], &["x0"]),
        (AARCH64, A64, &[0x29, 0x01, 0x09, 0xcb], &["x0"]),
        (AARCH64, A64, &[0x29, 0x01, 0x00, 0xca], &["x0", "x9"]),
        // cmp x0, x1; sbc x9, x9, x9: the flag is read, not the register.
        (
            AARCH64,
            A64,
            &[0x1f, 0x00, 0x01, 0xeb, 0x29, 0x01, 0x09, 0xda],
            &["x0", "x1"],
        ),
        // Nothing in front of the store.
        (AARCH64, A64, &[], &["x0", "x9"]),
        (ARM, A32, &[], &["arm_r0", "arm_r12"]),
        // eor r12, r12, r12; sub r12, r12, r12; eor r12, r12, r0
        (ARM, A32, &[0x0c, 0xc0, 0x2c, 0xe0], &["arm_r0"]),
        (ARM, A32, &[0x0c, 0xc0, 0x4c, 0xe0], &["arm_r0"]),
        (ARM, A32, &[0x00, 0xc0, 0x2c, 0xe0], &["arm_r0", "arm_r12"]),
    ];
    for (machine, store, code, expected) in arm {
        let program = Program::new(machine, &[&[Code(code), store]]).asking();
        let text = program.text(0);
        assert_eq!(parameters(&text, 0), expected, "{code:x?} {text}");
    }
}

/// A function can store such a register many times and load the slot many
/// times. The work grows with the one plus the other, not with their product
/// and the length of the body.
#[test]
fn many_stores_and_loads_of_one_slot_are_read_once_each() {
    // and qword [rsp+8], 0; mov [rsp+8], r10
    const PAIR: Piece = Code(&[
        0x48, 0x83, 0x64, 0x24, 0x08, 0x00, 0x4c, 0x89, 0x54, 0x24, 0x08,
    ]);
    // mov [rsp+8], r10; mov [rsp+0x10], rdi; mov rax, [rsp+8]
    const SAVE: Piece = Code(&[0x4c, 0x89, 0x54, 0x24, 0x08]);
    const OTHER: Piece = Code(&[0x48, 0x89, 0x7c, 0x24, 0x10]);
    const LOAD: Piece = Code(&[0x48, 0x8b, 0x44, 0x24, 0x08]);
    let work = |pieces: &[(Piece, usize)]| {
        let mut body: Vec<Piece> = Vec::new();
        for &(piece, times) in pieces {
            body.extend(std::iter::repeat_n(piece, times));
        }
        body.push(RET);
        let program = Program::new(X86_64, &[&body]).asking();
        super::entry_registers::RELOAD_WORK.set((0, 0));
        super::put_away::PUT_AWAY_WORK.set((0, 0));
        let declared = program.declared(0);
        let (steps, bodies) = super::entry_registers::RELOAD_WORK.get();
        let (more_steps, more_bodies) = super::put_away::PUT_AWAY_WORK.get();
        (declared, steps + more_steps, bodies + more_bodies)
    };
    let (declared, _, few) = work(&[(PAIR, 5)]);
    assert!(!declared.contains(&"r10".to_owned()), "{declared:?}");
    let (declared, _, many) = work(&[(PAIR, 10)]);
    assert!(!declared.contains(&"r10".to_owned()), "{declared:?}");
    assert!(few > 0 && many <= 2 * few + 2, "{few} and {many} bodies");
    let (declared, few, _) = work(&[(SAVE, 4), (OTHER, 8), (LOAD, 2)]);
    assert!(declared.contains(&"r10".to_owned()), "{declared:?}");
    let (declared, many, _) = work(&[(SAVE, 4), (OTHER, 8), (LOAD, 8)]);
    assert!(declared.contains(&"r10".to_owned()), "{declared:?}");
    assert!(few > 0 && many <= few + few / 2, "{few} and {many} steps");
    // mov rax, [rsp+8]; and rax, 0; mov rcx, [rsp+8]; mov [rdi], rcx: the first
    // load finds the store and says nothing, the second one reads it.
    const TWICE: Piece = Code(&[
        0x48, 0x8b, 0x44, 0x24, 0x08, 0x48, 0x83, 0xe0, 0x00, 0x48, 0x8b, 0x4c, 0x24, 0x08, 0x48,
        0x89, 0x0f,
    ]);
    let (declared, ..) = work(&[(SAVE, 1), (OTHER, 1), (TWICE, 1)]);
    assert!(declared.contains(&"r10".to_owned()), "{declared:?}");
    // and rsp, -64: the words lie no known distance from the entry.
    const ALIGN: Piece = Code(&[0x48, 0x83, 0xe4, 0xc0]);
    let (declared, few, _) = work(&[(ALIGN, 1), (SAVE, 4), (OTHER, 8), (LOAD, 2)]);
    assert!(declared.contains(&"r10".to_owned()), "{declared:?}");
    let (declared, many, _) = work(&[(ALIGN, 1), (SAVE, 4), (OTHER, 8), (LOAD, 8)]);
    assert!(declared.contains(&"r10".to_owned()), "{declared:?}");
    assert!(few > 0 && many <= few + few / 2, "{few} and {many} steps");
    let (_, _, few) = work(&[(ALIGN, 1), (LOAD, 2), (SAVE, 4)]);
    let (_, _, many) = work(&[(ALIGN, 1), (LOAD, 12), (SAVE, 4)]);
    assert!(few > 0 && many == few, "{few} and {many} bodies");
}

/// GCC passes the arguments of a function that only the same file calls in
/// EAX, EDX and ECX, and no convention says so.
#[test]
fn an_i386_function_declares_the_registers_it_reads() {
    let program = Program::new(
        I386,
        &[
            // mov [eax], edx; ret
            &[Code(&[0x89, 0x10]), RET],
            // mov ecx, [esp + 4]; mov dword [ecx], 1; ret
            &[Code(&[0x8b, 0x4c, 0x24, 0x04, 0xc7, 0x01, 1, 0, 0, 0]), RET],
            // push ebx; mov ebx, [esp + 8]; mov dword [ebx], 1; pop ebx; ret
            &[
                Code(&[0x53, 0x8b, 0x5c, 0x24, 0x08, 0xc7, 0x03, 1, 0, 0, 0, 0x5b]),
                RET,
            ],
            // xor eax, eax; mov [edx], eax; ret
            &[Code(&[0x31, 0xc0, 0x89, 0x02]), RET],
            // A jump hands on EAX and EDX, which this code never names.
            &[Jump(0)],
            // mov cl, 5; mov eax, ecx; ret
            &[Code(&[0xb1, 5, 0x89, 0xc8]), RET],
            // mov eax, [esp + 4]; movsd [eax], xmm1; ret
            &[Code(&[0x8b, 0x44, 0x24, 4, 0xf2, 0x0f, 0x11, 0x08]), RET],
        ],
    )
    .asking();
    let text = program.text(6);
    assert!(
        text.contains(&format!(
            "xmm1 is read as the function received it, {NOT_DECLARED}"
        )),
        "{text}"
    );
    // Only the upper bytes of ECX are left of the entry. That is no read of
    // it, and the line of assumptions says what the name in the text is.
    let text = program.text(5);
    assert!(text.contains("ecx & 0xffffff00"), "{text}");
    assert!(parameters(&text, 5).is_empty(), "{text}");
    assert!(
        text.contains(&format!(
            "ecx is read as the function received it, {NOT_DECLARED}"
        )),
        "{text}"
    );
    let text = program.text(0);
    assert!(text.contains("(uint32_t eax, uint32_t edx) {"), "{text}");
    assert!(!text.contains("not declared"), "{text}");
    for number in [1, 2] {
        let declared = program.declared(number);
        assert!(!declared.iter().any(|name| is_i386(name)), "{declared:?}");
    }
    assert_eq!(program.declared(3), ["edx"]);
    let text = program.answer(4, profile::current()).text();
    assert!(parameters(&text, 4).is_empty(), "{text}");
    let before = program.answer(0, profile::before_outputs_025()).text();
    assert!(parameters(&before, 0).is_empty(), "{before}");
}

/// The words above the return address are the arguments of the function a jump
/// goes to. One that gets what a register held at the entry reads it.
#[test]
fn a_stack_word_that_a_jump_hands_on_is_a_read() {
    // mov [esp + 4], eax; mov [esp - 4], eax; jmp [0x3000]
    let above = Code(&[0x89, 0x44, 0x24, 0x04]);
    let below = Code(&[0x89, 0x44, 0x24, 0xfc]);
    let away = Code(&[0xff, 0x25, 0x00, 0x30, 0, 0]);
    let program = Program::new(
        I386,
        &[
            &[above, away],
            &[above, Jump(2)],
            // mov ecx, [esp + 4]; mov dword [ecx], 1; ret
            &[Code(&[0x8b, 0x4c, 0x24, 0x04, 0xc7, 0x01, 1, 0, 0, 0]), RET],
            &[above, RET],
            &[below, away],
            // mov eax, 5; call f0; ret. No 32-bit convention passes EAX, so
            // the call is not modeled, and the text of the caller says so.
            &[Code(&[0xb8, 5, 0, 0, 0]), Call(0), RET],
        ],
    )
    .asking();
    let text = |number| program.answer(number, profile::current()).text();
    for (number, read) in [(0, true), (1, true), (2, false), (3, false), (4, false)] {
        let text = text(number);
        let declared = parameters(&text, number);
        assert_eq!(declared.iter().any(|name| name == "eax"), read, "{text}");
    }
    let answer = program.answer(5, profile::current());
    assert_eq!(answer.status, DecompilationStatus::Partial);
    let text = answer.text();
    assert!(text.contains("f0(/* unknown arguments */)"), "{text}");
}

/// What a kind passes in a register is an argument there and no more.
#[test]
fn a_kind_of_i386_does_not_name_its_arguments_twice() {
    use crate::ir::{I386Basis, I386Call, I386Kind};
    let of = |kind| {
        CallConvention::I386(I386Call {
            kind,
            callee_pops: 0,
            stack_words: None,
            basis: I386Basis::OwnEntry,
            reads: None,
            edx_alone: false,
            extra_regs: 0,
            kept_regs: 0,
        })
    };
    let every = ["eax", "ecx", "edx", "ebx", "ebp", "esi", "edi"];
    for (kind, passed) in [
        (I386Kind::Cdecl, &[][..]),
        (I386Kind::Stdcall, &[]),
        (I386Kind::Thiscall, &["ecx"]),
        (I386Kind::Fastcall, &["ecx", "edx"]),
    ] {
        let convention = of(kind);
        let expected = every.iter().filter(|root| !passed.contains(root));
        assert!(names(convention, 0x7f).eq(expected.copied()), "{kind:?}");
        for (place, root) in every.iter().enumerate() {
            let bit = bit(convention, root);
            assert_eq!(bit, (!passed.contains(root)).then_some(1 << place));
        }
        // One question for all of them.
        assert_eq!(any_kind(convention), any_kind(of(I386Kind::Cdecl)));
    }
}

#[test]
fn a_swift_function_says_what_x20_and_r13_hold() {
    // Each returns the word that the object points to.
    let arm: &[Piece] = &[
        // ldr x0, [x20]; ret
        Code(&[0x80, 0x02, 0x40, 0xf9, 0xc0, 0x03, 0x5f, 0xd6]),
    ];
    // mov rax, [r13]; ret
    let x86: &[Piece] = &[Code(&[0x49, 0x8b, 0x45, 0x00]), RET];
    for (machine, function, register) in [(AARCH64, arm, "x20"), (X86_64, x86, "r13")] {
        let told = format!("{register} holds self or the context of a closure, as Swift passes it");
        // main.f() -> (), as Swift 5 and as Swift 4.0 name it.
        for name in ["$s4main1fyyF", "_T04main1fyyF"] {
            let program = Program::named(machine, &[function], |_| name.to_owned()).asking();
            let text = program.text(0);
            assert!(text.contains(&told), "{text}");
            assert!(text.contains(&format!("uint64_t {register}) {{")), "{text}");
        }
        // The line says so of a register that the header does not declare too.
        let program = Program::named(machine, &[function], |_| "$s4main1fyyF".to_owned());
        let text = program.text(0);
        assert!(text.contains(&told), "{text}");
        assert!(!text.contains(NOT_DECLARED), "{text}");
        assert!(!text.contains(&format!("{register}) {{")), "{text}");
        // Without such a name nothing says that it is Swift.
        let program = Program::new(machine, &[function]).asking();
        assert_eq!(program.declared(0), [register]);
        assert!(!program.text(0).contains("Swift"));
    }
}

#[test]
fn a_jump_hands_on_what_it_does_not_change() {
    let program = Program::new(
        X86_64,
        &[
            // The first jumps to a part that reads RBX, the second sets it
            // and calls the first.
            &[Jump(2)],
            &[PUSH_RBX, RBX_IS_RDI, Call(0), POP_RBX, RET],
            &[STORE_AT_RBX, RET],
            // xor r10d, r10d in front of a jump to a part that reads R10
            &[Code(&[0x45, 0x31, 0xd2]), Jump(4)],
            &[STORE_AT_R10, RET],
        ],
    )
    .asking();
    // A function whose own code never names RBX does not ask who reads it, and
    // says nothing of it. Its caller, which sets RBX, finds the reader behind
    // the jump.
    let text = program.text(0);
    assert!(parameters(&text, 0).is_empty(), "{text}");
    assert!(!text.contains("rbx"), "{text}");
    let text = program.text(1);
    assert!(text.contains("f0(rbx=rdi)"), "{text}");
    let text = program.text(3);
    assert!(parameters(&text, 3).is_empty(), "{text}");
    assert!(text.contains("f4(r10=0"), "{text}");
}

/// A value set in such a register that no instruction reads is what a caller
/// asks about, also from another block. One given back from the frame is for
/// the caller of the function.
#[test]
fn a_value_that_nothing_reads_is_asked_about() {
    let program = Program::new(
        X86_64,
        &[
            // mov r10, rdi; test rsi, rsi; je +3; mov [rdi], rsi; call f1
            // xor eax, eax; ret
            &[
                R10_IS_RDI,
                Code(&[0x48, 0x85, 0xf6, 0x74, 0x03, 0x48, 0x89, 0x37]),
                Call(1),
                Code(&[0x31, 0xc0]),
                RET,
            ],
            &[STORE_AT_R10, RET],
            &[PUSH_RBX, RBX_IS_RDI, STORE_AT_RBX, POP_RBX, Jump(3)],
            &[STORE_AT_RBX, RET],
        ],
    )
    .asking();
    let text = program.text(0);
    assert!(text.contains("f1(r10="), "{text}");
    let text = program.text(2);
    assert!(
        !text.contains("rbx=") && !text.contains(NOT_DECLARED),
        "{text}"
    );
}

/// LLVM's outliner leaves an argument of a later call in its register.
#[test]
fn an_argument_that_an_outlined_fragment_sets_is_reported() {
    // stp x29, x30, [sp, #-16]!; ldp x29, x30, [sp], #16; ret
    let open = Code(&[0xfd, 0x7b, 0xbf, 0xa9]);
    let close = Code(&[0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03, 0x5f, 0xd6]);
    let functions: &[&[Piece]] = &[
        &[open, Call(1), Call(2), close],
        // mov w5, #24; ret
        &[Code(&[0x05, 0x03, 0x80, 0x52, 0xc0, 0x03, 0x5f, 0xd6])],
        // str x5, [x0]; ret
        &[Code(&[0x05, 0x00, 0x00, 0xf9, 0xc0, 0x03, 0x5f, 0xd6])],
        // The callee reads X0 alone.
        &[open, Call(1), Call(4), close],
        // str xzr, [x0]; ret
        &[Code(&[0x1f, 0x00, 0x00, 0xf9, 0xc0, 0x03, 0x5f, 0xd6])],
        // The function sets the register itself in front of the fragment:
        // mov w5, #1
        &[
            open,
            Code(&[0x25, 0x00, 0x80, 0x52]),
            Call(1),
            Call(2),
            close,
        ],
    ];
    let program = Program::named(AARCH64, functions, |number| match number {
        1 => "OUTLINED_FUNCTION_1".to_owned(),
        _ => format!("f{number}"),
    });
    for number in [0, 5] {
        let answer = program.answer(number, profile::current());
        let text = answer.text();
        assert_eq!(answer.status, DecompilationStatus::Partial, "{text}");
        let unknowns = answer.unknowns.iter();
        let reasons: Vec<&str> = unknowns.map(|unknown| unknown.reason.as_str()).collect();
        assert_eq!(
            reasons,
            [
                "a register that the function called reads holds what an earlier call or \
              instruction left there, which is not known: x5 for f2, behind OUTLINED_FUNCTION_1"
            ]
        );
    }
    program.text(3);
    let before = program.answer(0, profile::before_outputs_025());
    assert_eq!(before.status, DecompilationStatus::Complete);
    // The same code without the name of a fragment.
    Program::new(AARCH64, functions).text(0);
}

#[test]
fn a_blank_stands_behind_the_comment_of_an_unknown_list() {
    // mov r10, rdi; call f1; ret: f1 ends in a byte that is no instruction,
    // so nobody knows what else it reads.
    let program = Program::new(
        X86_64,
        &[&[R10_IS_RDI, Call(1), RET], &[STORE_AT_R10, Code(&[0x06])]],
    )
    .asking();
    let text = program.answer(0, profile::current()).text();
    assert!(
        text.contains("f1(/* unknown arguments */ r10=rdi)"),
        "{text}"
    );
}

#[test]
fn what_a_call_left_there_is_not_known() {
    // mov rax, [rbx]; call rax; call f1; ret: R10 is whatever the first call
    // left in it. The third does the same with RDI, so that nothing in its
    // own code speaks for a register beside the arguments, and it does not
    // ask.
    let program = Program::new(
        X86_64,
        &[
            &[Code(&[0x48, 0x8b, 0x03, 0xff, 0xd0]), Call(1), RET],
            &[STORE_AT_R10, RET],
            &[Code(&[0x48, 0x8b, 0x07, 0xff, 0xd0]), Call(1), RET],
        ],
    )
    .asking();
    assert!(!program.text(2).contains("r10"));
    let answer = program.answer(0, profile::current());
    assert_eq!(answer.status, DecompilationStatus::Partial);
    let reasons: Vec<&str> = answer
        .unknowns
        .iter()
        .map(|unknown| unknown.reason.as_str())
        .collect();
    assert_eq!(
        reasons,
        [
            "a register that the function called reads holds what an earlier call or \
          instruction left there, which is not known: r10 for f1"
        ]
    );
    let before = program.answer(0, profile::before_outputs_025());
    assert_eq!(before.status, DecompilationStatus::Complete);
}

/// An instruction that writes a register only where its condition holds keeps
/// what the register held where it does not. That is a join of two paths; the
/// value is read where something uses the result.
#[test]
fn a_write_under_a_condition_is_no_read() {
    // cmp rdi, 1; cmovb r10, rdi; and then mov [rdi], r10
    const X86: Piece = Code(&[0x48, 0x83, 0xff, 0x01, 0x4c, 0x0f, 0x42, 0xd7]);
    const X86_USE: Piece = Code(&[0x4c, 0x89, 0x17]);
    // cmp x0, #1; csel x9, x0, x9, eq; and then str x9, [x0]
    const A64: Piece = Code(&[0x1f, 0x04, 0x00, 0xf1, 0x09, 0x00, 0x89, 0x9a]);
    const A64_USE: Piece = Code(&[0x09, 0x00, 0x00, 0xf9]);
    const A64_RET: Piece = Code(&[0xc0, 0x03, 0x5f, 0xd6]);
    // cmp r0, #1; movlo r12, r0; and then str r12, [r0]
    const A32: Piece = Code(&[0x01, 0x00, 0x50, 0xe3, 0x00, 0xc0, 0xa0, 0x31]);
    const A32_USE: Piece = Code(&[0x00, 0xc0, 0x80, 0xe5]);
    const A32_RET: Piece = Code(&[0x1e, 0xff, 0x2f, 0xe1]);
    for (machine, register, body, used, ret) in [
        (X86_64, "r10", X86, X86_USE, RET),
        (AARCH64, "x9", A64, A64_USE, A64_RET),
        (ARM, "arm_r12", A32, A32_USE, A32_RET),
    ] {
        let program = Program::new(machine, &[&[body, ret], &[body, used, ret]]).asking();
        let declared = program.declared(0);
        assert!(!declared.contains(&register.to_owned()), "{declared:?}");
        let declared = program.declared(1);
        assert!(declared.contains(&register.to_owned()), "{declared:?}");
    }
    // A caller for which the register is not known stays complete:
    // mov rax, [rdi]; call rax; call f1; ret.
    let program = Program::new(
        X86_64,
        &[
            &[Code(&[0x48, 0x8b, 0x07, 0xff, 0xd0]), Call(1), RET],
            &[X86, RET],
        ],
    )
    .asking();
    program.text(0);
}

#[test]
fn a_save_is_no_read_and_nothing_behind_it_is() {
    let program = Program::new(
        X86_64,
        &[
            // push rbx; mov rbx, rdi; call; pop rbx; ret
            &[PUSH_RBX, RBX_IS_RDI, Call(1), POP_RBX, RET],
            &[RET],
            // push rbx; test edi, edi; je out; mov rbx, rsi
            // out: mov [rdx], rbx; pop rbx; ret: where the jump is taken, the
            // variable the function keeps in RBX has no value.
            &[
                PUSH_RBX,
                Code(&[0x85, 0xff, 0x74, 0x03, 0x48, 0x89, 0xf3]),
                Code(&[0x48, 0x89, 0x1a]),
                POP_RBX,
                RET,
            ],
            // xor ebx, ebx; mov [rdi], ebx; ret
            &[Code(&[0x31, 0xdb, 0x89, 0x1f]), RET],
            // The same without the save: the store may find what the caller
            // had there.
            &[
                Code(&[0x85, 0xff, 0x74, 0x03, 0x48, 0x89, 0xf3]),
                Code(&[0x48, 0x89, 0x1a]),
                RET,
            ],
        ],
    )
    .asking();
    let declares = |number| program.declared(number).contains(&"rbx".to_owned());
    for number in [0, 2, 3] {
        assert!(!declares(number), "{}", program.text(number));
    }
    assert!(declares(4), "{}", program.text(4));
    let text = program.text(2);
    assert!(
        text.contains("rbx is read as the function received it, and is not declared"),
        "{text}"
    );
    assert!(!program.text(0).contains(NOT_DECLARED));
}

/// What fills a function from its start, so that its last instruction stands
/// in front of the next one: nop, mov r0, r0 and nop.
const NOPS_A64: [u8; 108] = repeated(&[0x1f, 0x20, 0x03, 0xd5]);
const NOPS_A32: [u8; 108] = repeated(&[0, 0, 0xa0, 0xe1]);
const NOPS_X64: [u8; 113] = repeated(&[0x90]);

const fn repeated<const LENGTH: usize>(nop: &[u8]) -> [u8; LENGTH] {
    let mut code = [0; LENGTH];
    let mut at = 0;
    while at < LENGTH {
        code[at] = nop[at % nop.len()];
        at += 1;
    }
    code
}

/// `f0` up to the first byte of `f1`: it returns with its frame given up, or
/// calls `f2` with the frame there.
const ENDS_IN_A_CALL_A64: [Piece; 3] = [
    Code(&NOPS_A64),
    // stp x29, x30, [sp, #-16]!; cbz w0, +12; ldp x29, x30, [sp], #16; ret
    Code(&[
        0xfd, 0x7b, 0xbf, 0xa9, 0x60, 0, 0, 0x34, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03, 0x5f, 0xd6,
    ]),
    Call(2),
];
/// ldr x19, [x20]; ret
const X19_FROM_X20: Piece = Code(&[0x93, 0x02, 0x40, 0xf9, 0xc0, 0x03, 0x5f, 0xd6]);
/// stp x29, x30, [sp, #-16]! and ldp x29, x30, [sp], #16; ret
const OPEN_A64: Piece = Code(&[0xfd, 0x7b, 0xbf, 0xa9]);
const CLOSE_A64: Piece = Code(&[0xfd, 0x7b, 0xc1, 0xa8, 0xc0, 0x03, 0x5f, 0xd6]);

#[test]
fn a_call_that_never_returns_ends_a_body_as_it_does_in_its_own_text() {
    // f2 calls f3, f3 calls f4 and f4 calls f5, which is a loop without an
    // end. That is further than the analyzer of the callee answers looks.
    let program = Program::new(
        AARCH64,
        &[
            &ENDS_IN_A_CALL_A64,
            &[X19_FROM_X20],
            &[OPEN_A64, Call(3)],
            &[OPEN_A64, Call(4)],
            &[OPEN_A64, Call(5)],
            &[Jump(5)],
            &[OPEN_A64, Call(0), CLOSE_A64],
        ],
    );
    let aapcs = CallConvention::Aapcs64;
    let next = program.callees.side_registers(TEXT + SLOT, aapcs).unwrap();
    assert_eq!(names(aapcs, next.read).collect::<Vec<_>>(), ["x20"]);
    assert_eq!(names(aapcs, next.left.all).collect::<Vec<_>>(), ["x19"]);
    assert_eq!(program.callees.side_registers(TEXT, aapcs), None);
    assert_eq!(program.declared(0), ["x0"], "{}", program.text(0));
    let text = program.text(6);
    assert!(!text.contains("x19") && !text.contains("x20"), "{text}");
}

#[test]
fn a_return_with_the_frame_still_there_is_one_of_another_function() {
    // Nothing says that f2 never returns: it jumps to an address it loads.
    let a64: [&[Piece]; 3] = [
        &ENDS_IN_A_CALL_A64,
        &[X19_FROM_X20],
        // ldr x16, [x0]; br x16
        &[Code(&[0x10, 0, 0x40, 0xf9, 0, 0x02, 0x1f, 0xd6])],
    ];
    let a32: [&[Piece]; 3] = [
        &[
            Code(&NOPS_A32),
            // push {r4, lr}; cmp r0, #0; beq +8; pop {r4, pc}
            Code(&[
                0x10, 0x40, 0x2d, 0xe9, 0, 0, 0x50, 0xe3, 0, 0, 0, 0x0a, 0x10, 0x80, 0xbd, 0xe8,
            ]),
            Call(2),
        ],
        // ldr r5, [r7]; bx lr
        &[Code(&[0, 0x50, 0x97, 0xe5, 0x1e, 0xff, 0x2f, 0xe1])],
        // ldr r12, [r0]; bx r12
        &[Code(&[0, 0xc0, 0x90, 0xe5, 0x1c, 0xff, 0x2f, 0xe1])],
    ];
    let x64: [&[Piece]; 3] = [
        &[
            Code(&NOPS_X64),
            PUSH_RBX,
            RBX_IS_RDI,
            // test edi, edi; je +2; pop rbx; ret
            Code(&[0x85, 0xff, 0x74, 0x02, 0x5b, 0xc3]),
            Call(2),
        ],
        // mov rbx, [r12]; ret
        &[Code(&[0x49, 0x8b, 0x1c, 0x24]), RET],
        // mov rax, [rdi]; jmp rax
        &[Code(&[0x48, 0x8b, 0x07, 0xff, 0xe0])],
    ];
    let (aapcs, arm, sysv) = (
        CallConvention::Aapcs64,
        CallConvention::Aapcs32,
        CallConvention::SysvAmd64,
    );
    for (machine, functions, convention, read, left) in [
        (AARCH64, a64, aapcs, "x20", "x19"),
        (ARM, a32, arm, "arm_r7", "arm_r5"),
        (X86_64, x64, sysv, "r12", "rbx"),
    ] {
        let program = Program::new(machine, &functions);
        let answer = |number| {
            let entry = TEXT + number * SLOT;
            program.callees.side_registers(entry, convention)
        };
        let next = answer(1).unwrap();
        assert_eq!(names(convention, next.read).collect::<Vec<_>>(), [read]);
        assert_eq!(names(convention, next.left.all).collect::<Vec<_>>(), [left]);
        assert_eq!(answer(0), None, "{read}");
    }
}

/// Two ways out of f0 give up its frame and jump to f1, which saves a register
/// behind the stack pointer that the two hand it, uses it and gives it back.
#[test]
fn a_save_behind_two_ways_into_one_function_is_a_save() {
    let a64: [&[Piece]; 2] = [
        &[
            OPEN_A64,
            // cbz x0, +12
            Code(&[0x60, 0, 0, 0xb4]),
            // ldp x29, x30, [sp], #16
            Code(&[0xfd, 0x7b, 0xc1, 0xa8]),
            Jump(1),
            Code(&[0xfd, 0x7b, 0xc1, 0xa8]),
            Jump(1),
        ],
        // stp x29, x30, [sp, #-32]!; str x19, [sp, #16]; mov x19, x1
        // ldr x0, [x19]; ldr x19, [sp, #16]; ldp x29, x30, [sp], #32; ret
        &[Code(&[
            0xfd, 0x7b, 0xbe, 0xa9, 0xf3, 0x0b, 0, 0xf9, 0xf3, 0x03, 0x01, 0xaa, 0x60, 0x02, 0x40,
            0xf9, 0xf3, 0x0b, 0x40, 0xf9, 0xfd, 0x7b, 0xc2, 0xa8, 0xc0, 0x03, 0x5f, 0xd6,
        ])],
    ];
    let a32: [&[Piece]; 2] = [
        &[
            // push {r4, lr}; cmp r0, #0; beq +8; pop {r4, lr}
            Code(&[
                0x10, 0x40, 0x2d, 0xe9, 0, 0, 0x50, 0xe3, 0x01, 0, 0, 0x0a, 0x10, 0x40, 0xbd, 0xe8,
            ]),
            Jump(1),
            Code(&[0x10, 0x40, 0xbd, 0xe8]),
            Jump(1),
        ],
        // push {r5, lr}; mov r5, r1; ldr r0, [r5]; pop {r5, pc}
        &[Code(&[
            0x20, 0x40, 0x2d, 0xe9, 0x01, 0x50, 0xa0, 0xe1, 0, 0, 0x95, 0xe5, 0x20, 0x80, 0xbd,
            0xe8,
        ])],
    ];
    let x64: [&[Piece]; 2] = [
        &[
            // sub rsp, 8; test edi, edi; je +9; add rsp, 8
            Code(&[
                0x48, 0x83, 0xec, 8, 0x85, 0xff, 0x74, 9, 0x48, 0x83, 0xc4, 8,
            ]),
            Jump(1),
            Code(&[0x48, 0x83, 0xc4, 8]),
            Jump(1),
        ],
        // push rbx; mov rbx, rdi; mov rax, [rbx]; pop rbx; ret
        &[
            PUSH_RBX,
            RBX_IS_RDI,
            Code(&[0x48, 0x8b, 0x03]),
            POP_RBX,
            RET,
        ],
    ];
    for (machine, functions, convention) in [
        (AARCH64, a64, CallConvention::Aapcs64),
        (ARM, a32, CallConvention::Aapcs32),
        (X86_64, x64, CallConvention::SysvAmd64),
    ] {
        let program = Program::new(machine, &functions);
        for number in 0..2 {
            let entry = TEXT + number * SLOT;
            let found = program.callees.side_registers(entry, convention);
            assert_eq!(found, None, "f{number} of {machine}");
        }
    }
}

#[test]
fn a_dump_of_the_registers_asks_for_none() {
    let program = Program::new(
        X86_64,
        &[
            // As setjmp does: RBX, RBP and R12 to R15 to [rdi], and no result.
            &[
                Code(&[0x48, 0x89, 0x1f, 0x48, 0x89, 0x6f, 8]),
                Code(&[0x4c, 0x89, 0x67, 0x10, 0x4c, 0x89, 0x6f, 0x18]),
                Code(&[0x4c, 0x89, 0x77, 0x20, 0x4c, 0x89, 0x7f, 0x28]),
                Code(&[0x31, 0xc0]),
                RET,
            ],
            &[Call(0), RET],
            // Two of them are no dump.
            &[Code(&[0x48, 0x89, 0x1f, 0x48, 0x89, 0x6f, 8]), RET],
        ],
    )
    .asking();
    let text = program.text(0);
    assert_eq!(parameters(&text, 0), ["rdi"], "{text}");
    assert!(
        text.contains("the registers stored as received are those of the caller"),
        "{text}"
    );
    assert!(!text.contains("not declared as"), "{text}");
    assert!(!program.text(1).contains("rbx"));
    assert_eq!(program.declared(2), ["rdi", "rbx", "rbp"]);
    // stp x8, x9, [x0] to stp x16, x17, [x0, #64]; ret: all that a call may
    // overwrite, and the same without the last pair.
    const FOUR: Piece = Code(&[
        0x08, 0x24, 0x00, 0xa9, 0x0a, 0x2c, 0x01, 0xa9, 0x0c, 0x34, 0x02, 0xa9, 0x0e, 0x3c, 0x03,
        0xa9,
    ]);
    const LAST: Piece = Code(&[0x10, 0x44, 0x04, 0xa9]);
    const A64_RET: Piece = Code(&[0xc0, 0x03, 0x5f, 0xd6]);
    let program = Program::new(
        AARCH64,
        &[
            &[FOUR, LAST, A64_RET],
            &[Call(0), A64_RET],
            &[FOUR, A64_RET],
        ],
    )
    .asking();
    assert_eq!(program.declared(0), ["x0"]);
    assert!(!program.text(1).contains("x9"), "{}", program.text(1));
    assert!(program.declared(2).contains(&"x9".to_owned()));
}

#[test]
fn a_variadic_function_finds_the_number_of_vector_registers_in_al() {
    // push rbp; mov rbp, rsp; sub rsp, 0xd0; mov [rbp-0xa8], rsi
    // test al, al; je behind; movaps [rbp-0x80+0x10*N], xmmN for N = 0..7
    // behind: lea rax, [rbp-0xb0]; mov [rbp-0xb8], rax; leave; ret
    let program = Program::new(
        X86_64,
        &[&[
            Code(&[0x55, 0x48, 0x89, 0xe5, 0x48, 0x81, 0xec, 0xd0, 0, 0, 0]),
            Code(&[0x48, 0x89, 0xb5, 0x58, 0xff, 0xff, 0xff]),
            Code(&[0x84, 0xc0, 0x74, 0x20]),
            Code(&[0x0f, 0x29, 0x45, 0x80, 0x0f, 0x29, 0x4d, 0x90]),
            Code(&[0x0f, 0x29, 0x55, 0xa0, 0x0f, 0x29, 0x5d, 0xb0]),
            Code(&[0x0f, 0x29, 0x65, 0xc0, 0x0f, 0x29, 0x6d, 0xd0]),
            Code(&[0x0f, 0x29, 0x75, 0xe0, 0x0f, 0x29, 0x7d, 0xf0]),
            Code(&[0x48, 0x8d, 0x85, 0x50, 0xff, 0xff, 0xff]),
            Code(&[0x48, 0x89, 0x85, 0x48, 0xff, 0xff, 0xff]),
            Code(&[0xc9, 0xc3]),
        ]],
    );
    let entry = TEXT;
    let answer = program
        .callees
        .side_registers(entry, CallConvention::SysvAmd64)
        .unwrap();
    assert!(answer.variadic && answer.read == 0, "{answer:?}");
    let answer = program.answer(0, profile::current()).text();
    assert!(
        !parameters(&answer, 0).contains(&"rax".to_owned()),
        "{answer}"
    );
    assert!(
        answer
            .contains("al holds how many vector registers the call of this variadic function used"),
        "{answer}"
    );
}

/// The one function of the program is the stack probe, or is not.
struct Probe<'a>(&'a CalleeNames, bool);

impl CalleeSource for Probe<'_> {
    fn msvc_x64_helper(&self, _: u64) -> Option<MsvcX64Helper> {
        self.1.then_some(MsvcX64Helper::StackProbe)
    }

    fn side_registers(&self, address: u64, convention: CallConvention) -> Option<SideRegisters> {
        self.0.side_registers(address, convention)
    }
}

#[test]
fn the_stack_probe_finds_a_size_in_rax() {
    // mov [rdi], rax; ret
    let program = Program::new(X86_64, &[&[Code(&[0x48, 0x89, 0x07]), RET]]);
    let blocks: &[(&[&[u8]], &[usize])] = &[(&[&[0x48, 0x89, 0x07], &[0xc3]], &[])];
    let graph = super::system_float_values_tests::graph("elf", "x86_64", TEXT, blocks);
    for probe in [false, true] {
        let context = pipeline::Context::for_profile(profile::current());
        let source = Probe(&program.callees, probe);
        let run = || pipeline::run_with(&graph, &context, &source);
        let text = asking_callees(run).decompilation.text();
        let header = text.lines().find(|line| line.ends_with(") {")).unwrap();
        assert_eq!(header.contains("rax"), !probe, "{text}");
        assert_eq!(
            text.contains("rax holds the size of the frame to probe"),
            probe,
            "{text}"
        );
    }
}

#[test]
fn an_answer_ends_where_the_registers_are_changed_and_at_the_bound() {
    let body = |read: u32, handed: &[(u64, u32)]| {
        Some(EntryReads {
            read,
            handed: handed.to_vec(),
            ..EntryReads::default()
        })
    };
    // The third is reached with the first register only, and jumps back.
    let bodies = |address| match address {
        1 => body(0, &[(2, 0b011)]),
        2 => body(0b110, &[(3, 0b001), (9, 0b111)]),
        3 => body(0b101, &[(1, 0b111)]),
        _ => None,
    };
    let read = |entry| resolve(entry, bodies).read;
    assert_eq!(read(1), 0b011);
    assert_eq!(read(2), 0b111);
    assert_eq!(read(3), 0b111);
    assert_eq!(resolve(9, bodies), SideRegisters::default());
    // Each jumps to the next, and the last of them reads.
    let chain = |end: u64| {
        resolve(0, |address| {
            if address == end {
                body(1, &[])
            } else {
                body(0, &[(address + 1, 1)])
            }
        })
    };
    assert_eq!(chain(63).read, 1);
    assert_eq!(chain(64).read, 0);
    // What only the first one says of itself.
    let dumped = |entry| {
        resolve(entry, |address| {
            Some(EntryReads {
                dumped: address == 1,
                handed: vec![(1, 1)],
                ..EntryReads::default()
            })
        })
    };
    assert!(dumped(1).dumped);
    assert!(!dumped(2).dumped);
}

#[test]
fn no_register_of_this_layer_passes_an_argument() {
    for convention in [
        CallConvention::SysvAmd64,
        CallConvention::MicrosoftX64,
        CallConvention::Aapcs64,
        CallConvention::Aapcs32,
        CallConvention::Aapcs32Vfp,
    ] {
        let registers = registers(convention);
        assert!(!registers.is_empty() && registers.len() < 32);
        for root in registers {
            assert!(
                !argument_registers(convention).contains(root),
                "{convention:?} {root}"
            );
        }
    }
    for convention in [
        CallConvention::GoInternalAmd64,
        CallConvention::GoInternalArm64,
        CallConvention::MipsO32,
    ] {
        assert!(registers(convention).is_empty());
    }
}
