use super::reads as reads_one;
use super::*;
use crate::analysis::AnalysisProfile;
use crate::decompile::callee_reads::StoredReads;
use crate::decompile::entry_registers::any_kind;
use crate::decompile::entry_registers_tests::{I386, Piece, Program, X86_64, program_32};
use crate::decompile::float_look::tests::program;

const X64: [&[u8]; 6] = [
    include_bytes!("../../tests/fixtures/float_results/float_results.x64"),
    include_bytes!("../../tests/fixtures/noreturn/chain-clang-O2.x64"),
    include_bytes!("../../tests/fixtures/noreturn/cycles-gcc-O1.x64"),
    include_bytes!("../../tests/fixtures/void_callees/x86_64.so"),
    include_bytes!("../../tests/fixtures/stack_guard/reused-x64.so"),
    include_bytes!("../../tests/fixtures/result_table/x86_64"),
];
const X86: [&[u8]; 3] = [
    include_bytes!("../../tests/fixtures/second_half/halves.i386"),
    include_bytes!("../../tests/fixtures/void_callees/i686.so"),
    include_bytes!("../../tests/fixtures/result_table/i386"),
];

pub(super) fn i386() -> CallConvention {
    CallConvention::I386(crate::ir::I386Call {
        kind: crate::ir::I386Kind::Cdecl,
        callee_pops: 0,
        stack_words: None,
        basis: crate::ir::I386Basis::OwnReturns,
        reads: None,
        edx_alone: false,
        extra_regs: 0,
        kept_regs: 0,
    })
}

/// Where the look says that there is nothing, the bodies say so as well.
#[test]
fn no_register_that_the_bodies_tell_of_is_ruled_out() {
    let mut found = 0;
    for (files, convention) in [(&X64[..], CallConvention::SysvAmd64), (&X86, i386())] {
        let convention = any_kind(convention);
        let (mut without, mut with) = (0, 0);
        for bytes in files {
            let open = || Image::open_snapshot_bytes("look".as_ref(), (*bytes).into()).unwrap();
            let image = open();
            let reads = StoredReads::of_image(open());
            for &entry in image.function_extents().keys() {
                if !image.is_executable_address(entry) {
                    continue;
                }
                let nothing = nothing(&image, entry, convention);
                let profile = AnalysisProfile::Current;
                let full = reads.side_answer_of_bodies(&image, entry, convention, profile);
                assert!(!nothing || full.is_none(), "0x{entry:x} {full:?}");
                assert!(!nothing || !reads_one(&image, entry, convention));
                without += usize::from(nothing);
                with += usize::from(full.is_some());
            }
        }
        assert!(without > 40, "{convention:?} {without}");
        found += with;
    }
    assert!(found > 0);
}

fn says_nothing(code: &'static [u8], convention: CallConvention) -> bool {
    let machine = match convention {
        CallConvention::I386(_) => I386,
        _ => X86_64,
    };
    let program = Program::new(machine, &[&[Piece::Code(code)]]);
    nothing(program.image(), 0x1000, convention)
}

#[test]
fn a_register_that_is_saved_and_given_back_is_no_question() {
    let sysv = |code: &'static [u8]| says_nothing(code, CallConvention::SysvAmd64);
    // ret
    assert!(sysv(&[0xc3]));
    // push rbx; mov rbx, rdi; pop rbx; ret
    assert!(sysv(&[0x53, 0x48, 0x89, 0xfb, 0x5b, 0xc3]));
    // Without the pop, RBX is left changed; without the push, too.
    assert!(!sysv(&[0x53, 0x48, 0x89, 0xfb, 0xc3]));
    assert!(!sysv(&[0x48, 0x89, 0xfb, 0x5b, 0xc3]));
    // push rbx; pop rbx; ret: put on the stack, but not to use it.
    assert!(!sysv(&[0x53, 0x5b, 0xc3]));
    // push rbp; mov rbp, rsp; mov [rbp-8], rbx; mov ebx, edi; mov rbx,
    // [rbp-8]; leave; ret
    const FRAMED: [u8; 16] = [
        0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0x5d, 0xf8, 0x89, 0xfb, 0x48, 0x8b, 0x5d, 0xf8, 0xc9,
        0xc3,
    ];
    assert!(sysv(&FRAMED));
    // mov [rdi], rbx; mov ebx, edi; mov rbx, [rdi]; ret: not its frame.
    assert!(!sysv(&[
        0x48, 0x89, 0x1f, 0x89, 0xfb, 0x48, 0x8b, 0x1f, 0xc3
    ]));
    // test edi, edi; je +3; push rbx; mov ebx, edi; pop rbx; ret: on one
    // path only.
    assert!(sysv(&[
        0x85, 0xff, 0x74, 0x04, 0x53, 0x89, 0xfb, 0x5b, 0xc3
    ]));
    // test edi, edi; je +2; mov ebx, edi; ret
    assert!(!sysv(&[0x85, 0xff, 0x74, 0x02, 0x89, 0xfb, 0xc3]));
}

#[test]
fn a_register_that_is_read_is_a_question() {
    let sysv = |code: &'static [u8]| says_nothing(code, CallConvention::SysvAmd64);
    // xor eax, eax; ret, and or eax, -1; ret
    assert!(sysv(&[0x31, 0xc0, 0xc3]));
    assert!(sysv(&[0x83, 0xc8, 0xff, 0xc3]));
    // mov rcx, rax; ret, and or eax, 1; ret
    assert!(!sysv(&[0x48, 0x89, 0xc1, 0xc3]));
    assert!(!sysv(&[0x83, 0xc8, 0x01, 0xc3]));
    // test al, al
    assert!(!sysv(&[0x84, 0xc0, 0xc3]));
    // sete al; movzx eax, al; ret, and sete al; mov ecx, eax; ret
    assert!(sysv(&[0x0f, 0x94, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3]));
    assert!(!sysv(&[0x0f, 0x94, 0xc0, 0x89, 0xc1, 0xc3]));
    // cmove eax, edi; ret, and mov ecx, eax behind it
    assert!(sysv(&[0x0f, 0x44, 0xc7, 0xc3]));
    assert!(!sysv(&[0x0f, 0x44, 0xc7, 0x89, 0xc1, 0xc3]));
    // call +1; ret; ret; and mov ecx, eax behind the call: its result
    assert!(sysv(&[0xe8, 1, 0, 0, 0, 0xc3, 0xc3]));
    assert!(sysv(&[0xe8, 3, 0, 0, 0, 0x89, 0xc1, 0xc3, 0xc3]));
    // jmp rax may be a `switch`, and jmp [rip+0] an import.
    assert!(!sysv(&[0x31, 0xc0, 0xff, 0xe0]));
    assert!(sysv(&[0xff, 0x25, 0, 0, 0, 0]));
}

#[test]
fn what_32_bit_code_pushes_can_be_an_argument() {
    let i386 = |code: &'static [u8]| says_nothing(code, i386());
    // push esi; mov esi, [esp+8]; mov eax, esi; pop esi; ret 4
    assert!(i386(&[
        0x56, 0x8b, 0x74, 0x24, 0x08, 0x89, 0xf0, 0x5e, 0xc2, 4, 0
    ]));
    // push esi; mov esi, 1; mov [esp], esi; pop esi; ret: something else is
    // where the register was.
    assert!(!i386(&[
        0x56, 0xbe, 1, 0, 0, 0, 0x89, 0x34, 0x24, 0x5e, 0xc3
    ]));
    // push esi; push 5; pop esi; mov eax, esi; pop esi; ret
    assert!(i386(&[0x56, 0x6a, 5, 0x5e, 0x89, 0xf0, 0x5e, 0xc3]));
    // push esi; pop esi; push 5; pop esi; ret
    assert!(!i386(&[0x56, 0x5e, 0x6a, 5, 0x5e, 0xc3]));
    // push esi; push edi; mov esi, 1; mov edi, 1; pop esi; pop edi; ret
    assert!(!i386(&[
        0x56, 0x57, 0xbe, 1, 0, 0, 0, 0xbf, 1, 0, 0, 0, 0x5e, 0x5f, 0xc3
    ]));
    // push ebp; mov ebp, esp; push esi; mov esi, 1; call f; mov esi, [ebp-4];
    // leave; ret; f: ret
    assert!(i386(&[
        0x55, 0x89, 0xe5, 0x56, 0xbe, 1, 0, 0, 0, 0xe8, 5, 0, 0, 0, 0x8b, 0x75, 0xfc, 0xc9, 0xc3,
        0xc3
    ]));
    // push ebp; mov ebp, esp; push ecx; push esi; mov esi, 1; call f;
    // mov [ebp-4], eax; mov eax, [ebp-4]; pop esi; leave; ret; f: ret: ECX makes
    // room for a local.
    assert!(i386(&[
        0x55, 0x89, 0xe5, 0x51, 0x56, 0xbe, 1, 0, 0, 0, 0xe8, 9, 0, 0, 0, 0x89, 0x45, 0xfc, 0x8b,
        0x45, 0xfc, 0x5e, 0xc9, 0xc3, 0xc3
    ]));
    // push ebp; mov ebp, esp; push ecx; and dword [ebp-4], 0; mov eax, [ebp-4];
    // leave; ret: the AND sets it.
    // The bodies say the same.
    let sets: &'static [u8] = &[
        0x55, 0x89, 0xe5, 0x51, 0x83, 0x65, 0xfc, 0, 0x8b, 0x45, 0xfc, 0xc9, 0xc3,
    ];
    assert!(i386(sets));
    let file = program_32(I386, &[&[Piece::Code(sets)]], |_| "f".to_owned());
    let image = Image::open_snapshot_bytes("look".as_ref(), file.into()).unwrap();
    let convention = any_kind(self::i386());
    let full = StoredReads::of_image(image).side_answer_of_bodies(
        Program::new(I386, &[&[Piece::Code(sets)]]).image(),
        0x1000,
        convention,
        AnalysisProfile::Current,
    );
    assert_eq!(full, None);
    // push ecx; push ecx; movsd [esp], xmm0; call f; pop ecx; pop ecx; ret;
    // f: ret: the number is written over it.
    assert!(i386(&[
        0x51, 0x51, 0xf2, 0x0f, 0x11, 0x04, 0x24, 0xe8, 3, 0, 0, 0, 0x59, 0x59, 0xc3, 0xc3
    ]));
    // push ecx; push ecx; movss [esp], xmm0; call f; pop ecx; pop ecx; ret;
    // f: ret: one word is an argument.
    assert!(!i386(&[
        0x51, 0x51, 0xf3, 0x0f, 0x11, 0x04, 0x24, 0xe8, 3, 0, 0, 0, 0x59, 0x59, 0xc3, 0xc3
    ]));
    // push ecx; call f; pop ecx; ret; f: ret
    assert!(!i386(&[0x51, 0xe8, 2, 0, 0, 0, 0x59, 0xc3, 0xc3]));
    // push ebp; mov ebp, esp; push ecx; mov eax, [ebp-4]; leave; ret
    assert!(!i386(&[
        0x55, 0x89, 0xe5, 0x51, 0x8b, 0x45, 0xfc, 0xc9, 0xc3
    ]));
    // push ecx; mov eax, [esp]; pop edx; ret
    assert!(!i386(&[0x51, 0x8b, 0x04, 0x24, 0x5a, 0xc3]));
    // push ebp; mov ebp, esp; mov eax, [ebp+8]; pop ebp; ret
    assert!(i386(&[0x55, 0x89, 0xe5, 0x8b, 0x45, 0x08, 0x5d, 0xc3]));
    // mov eax, ecx; ret, and push ecx; pop ecx; ret
    assert!(!i386(&[0x89, 0xc8, 0xc3]));
    assert!(!i386(&[0x51, 0x59, 0xc3]));
    // push esi; push 5; pop esi; pop esi; ret
    assert!(i386(&[0x56, 0x6a, 0x05, 0x5e, 0x5e, 0xc3]));
    // mov edi, edi; ret
    assert!(i386(&[0x8b, 0xff, 0xc3]));
    // cmp dword [esp+4], 1; sbb eax, eax; ret, and sbb eax, ecx
    assert!(i386(&[0x83, 0x7c, 0x24, 4, 1, 0x1b, 0xc0, 0xc3]));
    assert!(!i386(&[0x83, 0x7c, 0x24, 4, 1, 0x1b, 0xc1, 0xc3]));
}

/// The look has no end of its own: too long a function is left open.
#[test]
fn a_long_function_is_left_open() {
    let mut code = vec![0x90; MAX_INSTRUCTIONS - 1];
    code.push(0xc3);
    let nothing_of = |code: &[u8]| {
        let image = program(code, 62, &[]);
        nothing(&image, 0x1000, CallConvention::SysvAmd64)
    };
    assert!(nothing_of(&code));
    code.insert(0, 0x90);
    assert!(!nothing_of(&code));
}

/// What a function jumps to at its end saves registers of its own, at places
/// where this one had others.
#[test]
fn a_function_behind_a_tail_jump_is_looked_at_alone() {
    let says = |second: &[u8]| {
        // push rbx; mov ebx, 1; pop rbx; jmp second
        let mut code = vec![0x53, 0xbb, 1, 0, 0, 0, 0x5b, 0xeb, 0];
        code.extend(second);
        let size = second.len() as u64;
        let image = program(&code, 62, &[(0x1000, 9), (0x1009, size)]);
        nothing(&image, 0x1000, CallConvention::SysvAmd64)
    };
    // push rbp; mov ebp, 1; pop rbp; ret
    assert!(says(&[0x55, 0xbd, 1, 0, 0, 0, 0x5d, 0xc3]));
    // mov rax, rbx; ret
    assert!(!says(&[0x48, 0x89, 0xd8, 0xc3]));
    // mov ebx, 1; ret
    assert!(!says(&[0xbb, 1, 0, 0, 0, 0xc3]));
}

/// `__SEH_prolog4` makes the frame of the function that calls it, and
/// `__SEH_epilog4` ends it.
#[test]
fn a_helper_saves_for_the_function_that_calls_it() {
    const PROLOG: [u8; 30] = [
        // push 0; push [fs:0]; mov eax, [esp+16]; mov [esp+16], ebp
        0x6a, 0, 0x64, 0xff, 0x35, 0, 0, 0, 0, 0x8b, 0x44, 0x24, 0x10, 0x89, 0x6c, 0x24, 0x10,
        // lea ebp, [esp+16]; sub esp, eax; push ebx; push esi; push edi
        0x8d, 0x6c, 0x24, 0x10, 0x29, 0xc4, 0x53, 0x56, 0x57, // push [ebp-8]; ret
        0xff, 0x75, 0xf8, 0xc3,
    ];
    // pop ecx; pop edi; pop esi; pop ebx; mov esp, ebp; pop ebp; push ecx; ret
    const EPILOG: [u8; 9] = [0x59, 0x5f, 0x5e, 0x5b, 0x89, 0xec, 0x5d, 0x51, 0xc3];
    let program = |body: &[u8]| -> &'static [u8] {
        // push 12; push 0; call prolog; the body; call epilog; ret
        let mut code = vec![0x6a, 12, 0x6a, 0, 0xe8];
        let behind = body.len() as u8 + 6;
        code.extend([behind, 0, 0, 0]);
        code.extend(body);
        code.extend([0xe8, 1 + PROLOG.len() as u8, 0, 0, 0, 0xc3]);
        code.extend(PROLOG);
        code.extend(EPILOG);
        code.leak()
    };
    // mov esi, [ebp+8]; mov [ebp-28], esi; mov edi, 1
    let uses = [0x8b, 0x75, 8, 0x89, 0x75, 0xe4, 0xbf, 1, 0, 0, 0];
    assert!(says_nothing(program(&uses), i386()));
    // mov [ebp-28], esi: what it got there.
    assert!(!says_nothing(
        program(&[0x89, 0x75, 0xe4, 0x89, 0xf0]),
        i386()
    ));
    // mov eax, ecx
    assert!(!says_nothing(program(&[0x89, 0xc8]), i386()));
}
