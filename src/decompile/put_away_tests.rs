//! Tests of the words of the stack that a register is put away in
//! (`put_away`), where the place of the word is not known from the entry.

use super::entry_registers_tests::Piece::{self, Call, Code, Jump};
use super::entry_registers_tests::{
    AARCH64, ARM, I386, NOT_DECLARED, PE32, Program, RET, X86_64, parameters,
};
use super::profile;
use crate::ir::{CallConvention, I386Basis, I386Call, I386Kind};

const CDECL: CallConvention = CallConvention::I386(I386Call {
    kind: I386Kind::Cdecl,
    callee_pops: 0,
    stack_words: None,
    basis: I386Basis::OwnReturns,
    reads: None,
    edx_alone: false,
    extra_regs: 0,
    kept_regs: 0,
});

/// push ebp; mov ebp, esp; and esp, -8
const ALIGNED: Piece = Code(&[0x55, 0x89, 0xe5, 0x83, 0xe4, 0xf8]);
/// mov esp, ebp; pop ebp; ret
const LEAVE: Piece = Code(&[0x89, 0xec, 0x5d, 0xc3]);
const PUSH_EBX: Piece = Code(&[0x53]);
const POP_EBX: Piece = Code(&[0x5b]);
/// mov ebx, [ebp + 8]; mov [ebx], ebx
const USES_EBX: Piece = Code(&[0x8b, 0x5d, 0x08, 0x89, 0x1b]);
/// add esp, 4
const DROP: Piece = Code(&[0x83, 0xc4, 0x04]);
/// mov eax, [esp + 4]; mov eax, [eax]; ret
const LOADS_ITS_ARGUMENT: Piece = Code(&[0x8b, 0x44, 0x24, 0x04, 0x8b, 0x00, 0xc3]);

/// What the first function of `functions` reads, in both kinds of file.
fn reads(functions: &[&[Piece]]) -> Vec<&'static str> {
    let elf = Program::new(I386, functions).reads(0, CDECL);
    assert_eq!(elf, Program::new(PE32, functions).reads(0, CDECL));
    elf
}

/// The shape of `PyLong_FromLong` in a 32-bit `python.dll`.
#[test]
fn a_save_in_a_frame_the_function_aligns_is_no_read() {
    let i386: &[Piece] = &[
        ALIGNED,
        // push ebx; push esi; mov ebx, [ebp + 8]; mov esi, [ebx]
        // mov [ebx + 4], esi; pop esi; pop ebx
        Code(&[
            0x53, 0x56, 0x8b, 0x5d, 0x08, 0x8b, 0x33, 0x89, 0x73, 0x04, 0x5e, 0x5b,
        ]),
        LEAVE,
    ];
    assert!(reads(&[i386]).is_empty());
    let program = Program::new(I386, &[i386]);
    let text = program.answer(0, profile::current()).text();
    let declared = parameters(&text, 0);
    let kept = |name: &String| ["ebx", "esi", "ebp"].contains(&name.as_str());
    assert!(!declared.iter().any(kept), "{text}");
    assert!(!text.contains(NOT_DECLARED), "{text}");
}

#[test]
fn every_convention_that_keeps_registers_has_such_saves() {
    // push rbp; mov rbp, rsp; and rsp, -32; push rbx; push r12; mov rbx, rdi
    // mov r12, [rbx]; mov [rbx + 8], r12; pop r12; pop rbx; mov rsp, rbp
    // pop rbp; ret
    let x64 = Code(&[
        0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xe4, 0xe0, 0x53, 0x41, 0x54, 0x48, 0x89, 0xfb, 0x4c,
        0x8b, 0x23, 0x4c, 0x89, 0x63, 0x08, 0x41, 0x5c, 0x5b, 0x48, 0x89, 0xec, 0x5d, 0xc3,
    ]);
    // stp x29, x30, [sp, #-16]!; mov x29, sp; sub x9, sp, #32
    // and sp, x9, #-32; str x19, [sp, #16]; mov x19, x0; ldr x8, [x19]
    // str x8, [x19, #8]; ldr x19, [sp, #16]; mov sp, x29
    // ldp x29, x30, [sp], #16; ret
    let a64 = Code(&[
        0xfd, 0x7b, 0xbf, 0xa9, 0xfd, 0x03, 0x00, 0x91, 0xe9, 0x83, 0x00, 0xd1, 0x3f, 0xe9, 0x7b,
        0x92, 0xf3, 0x0b, 0x00, 0xf9, 0xf3, 0x03, 0x00, 0xaa, 0x68, 0x02, 0x40, 0xf9, 0x68, 0x06,
        0x00, 0xf9, 0xf3, 0x0b, 0x40, 0xf9, 0xbf, 0x03, 0x00, 0x91, 0xfd, 0x7b, 0xc1, 0xa8, 0xc0,
        0x03, 0x5f, 0xd6,
    ]);
    // push {r11, lr}; mov r11, sp; bic sp, sp, #7; push {r4, r5}; mov r4, r0
    // ldr r5, [r4]; str r5, [r4, #4]; pop {r4, r5}; mov sp, r11; pop {r11, pc}
    let a32 = Code(&[
        0x00, 0x48, 0x2d, 0xe9, 0x0d, 0xb0, 0xa0, 0xe1, 0x07, 0xd0, 0xcd, 0xe3, 0x30, 0x00, 0x2d,
        0xe9, 0x00, 0x40, 0xa0, 0xe1, 0x00, 0x50, 0x94, 0xe5, 0x04, 0x50, 0x84, 0xe5, 0x30, 0x00,
        0xbd, 0xe8, 0x0b, 0xd0, 0xa0, 0xe1, 0x00, 0x88, 0xbd, 0xe8,
    ]);
    for (machine, code, convention) in [
        (X86_64, x64, CallConvention::SysvAmd64),
        (AARCH64, a64, CallConvention::Aapcs64),
        (ARM, a32, CallConvention::Aapcs32),
    ] {
        let read = Program::new(machine, &[&[code]]).reads(0, convention);
        assert!(read.is_empty(), "{machine}: {read:?}");
    }
}

#[test]
fn a_word_that_an_instruction_reads_as_a_value_is_a_read() {
    // push ebx; push esi; mov eax, [esp + 4]; pop esi; pop ebx: it returns what
    // was in EBX.
    let again = Code(&[0x53, 0x56, 0x8b, 0x44, 0x24, 0x04, 0x5e, 0x5b]);
    assert_eq!(reads(&[&[ALIGNED, again, LEAVE]]), ["ebx"]);
    // push ebx; pop ebx; push ebx, and then a new value, or [esp] in EAX.
    let twice = [
        ALIGNED, PUSH_EBX, POP_EBX, PUSH_EBX, USES_EBX, POP_EBX, LEAVE,
    ];
    assert!(reads(&[&twice]).is_empty());
    let loads = Code(&[0x8b, 0x04, 0x24]);
    let read = [ALIGNED, PUSH_EBX, POP_EBX, PUSH_EBX, loads, POP_EBX, LEAVE];
    assert_eq!(reads(&[&read]), ["ebx"]);
}

#[test]
fn a_word_whose_address_is_passed_is_a_read() {
    // lea eax, [esp]; push eax
    let address = Code(&[0x8d, 0x04, 0x24, 0x50]);
    // sub esp, 8, and add esp, 12 behind the call
    let (room, drop) = (Code(&[0x83, 0xec, 0x08]), Code(&[0x83, 0xc4, 0x0c]));
    let passes = [ALIGNED, PUSH_EBX, address, Call(1), DROP, POP_EBX, LEAVE];
    assert_eq!(reads(&[&passes, &[LOADS_ITS_ARGUMENT]]), ["ebx"]);
    // The address of a local variable below the word.
    let local = [
        ALIGNED,
        PUSH_EBX,
        room,
        address,
        Call(1),
        drop,
        POP_EBX,
        LEAVE,
    ];
    assert!(reads(&[&local, &[LOADS_ITS_ARGUMENT]]).is_empty());
    // push ebp; mov ebp, esp; sub esp, 32; and esp, -8; push ebx
    // mov [ebp - 24], esp: the stack pointer is kept for a handler.
    let kept = Code(&[
        0x55, 0x89, 0xe5, 0x83, 0xec, 0x20, 0x83, 0xe4, 0xf8, 0x53, 0x89, 0x65, 0xe8,
    ]);
    assert!(reads(&[&[kept, USES_EBX, POP_EBX, LEAVE]]).is_empty());
    // The same in the aligned frame: sub esp, 8; push ebx; mov [esp + 4], esp
    let kept = Code(&[0x83, 0xec, 0x08, 0x53, 0x89, 0x64, 0x24, 0x04]);
    assert!(reads(&[&[ALIGNED, kept, USES_EBX, POP_EBX, LEAVE]]).is_empty());
}

/// Behind `pop ebx` the word is free, and other values go there.
#[test]
fn a_word_that_is_filled_again_says_nothing_of_the_register() {
    // push 5; pop eax
    let number = Code(&[0x6a, 0x05, 0x58]);
    let code = [ALIGNED, PUSH_EBX, USES_EBX, POP_EBX, number, LEAVE];
    assert!(reads(&[&code]).is_empty());
    // push 5; call f1; add esp, 4
    let code = [
        ALIGNED,
        PUSH_EBX,
        USES_EBX,
        POP_EBX,
        Code(&[0x6a, 0x05]),
        Call(1),
        DROP,
        LEAVE,
    ];
    assert!(reads(&[&code, &[LOADS_ITS_ARGUMENT]]).is_empty());
}

#[test]
fn a_word_that_a_ret_takes_is_a_read() {
    let push_ecx = Code(&[0x51]);
    assert_eq!(reads(&[&[ALIGNED, push_ecx, RET]]), ["ecx"]);
    assert_eq!(reads(&[&[ALIGNED, PUSH_EBX, RET]]), ["ebx"]);
    // mov dword [esp], 1: the function returns to that.
    let filled = Code(&[0xc7, 0x04, 0x24, 1, 0, 0, 0]);
    assert!(reads(&[&[ALIGNED, PUSH_EBX, filled, RET]]).is_empty());
    // push ebx; push 1; ret: EBX stays on the stack, as in `__SEH_prolog4`.
    let above = Code(&[0x53, 0x6a, 0x01]);
    assert!(reads(&[&[ALIGNED, above, RET]]).is_empty());
    // push rbp; mov rbp, rsp; and rsp, -32; push rbx; ret
    let x64 = Code(&[0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xe4, 0xe0, 0x53, 0xc3]);
    // push {r11, lr}; mov r11, sp; bic sp, sp, #7; push {r4, r5}; pop {r4, pc}
    let a32 = Code(&[
        0x00, 0x48, 0x2d, 0xe9, 0x0d, 0xb0, 0xa0, 0xe1, 0x07, 0xd0, 0xcd, 0xe3, 0x30, 0x00, 0x2d,
        0xe9, 0x10, 0x80, 0xbd, 0xe8,
    ]);
    for (machine, code, convention, name) in [
        (X86_64, x64, CallConvention::SysvAmd64, "rbx"),
        (ARM, a32, CallConvention::Aapcs32, "arm_r5"),
    ] {
        let read = Program::new(machine, &[&[code]]).reads(0, convention);
        assert!(read.contains(&name), "{machine}: {read:?}");
    }
}

#[test]
fn a_word_that_is_read_behind_a_join_is_a_read() {
    let code = [
        ALIGNED,
        PUSH_EBX,
        // mov ebx, [ebp + 8]; test ebx, ebx; je +2; mov [ebx], ebx
        Code(&[0x8b, 0x5d, 0x08, 0x85, 0xdb, 0x74, 0x02, 0x89, 0x1b]),
        // mov eax, [esp]
        Code(&[0x8b, 0x04, 0x24]),
        POP_EBX,
        LEAVE,
    ];
    assert_eq!(reads(&[&code]), ["ebx"]);
}

/// EBP points at the word it was saved in.
#[test]
fn a_frame_pointer_that_is_passed_is_no_read_of_the_one_before() {
    let code = [
        // push ebx; mov ebx, esp; and esp, -8; push ebp; mov ebp, esp
        // push ebp
        Code(&[0x53, 0x89, 0xe3, 0x83, 0xe4, 0xf8, 0x55, 0x89, 0xe5, 0x55]),
        Call(1),
        // mov esp, ebp; pop ebp; mov esp, ebx; pop ebx; ret
        Code(&[0x89, 0xec, 0x5d, 0x89, 0xdc, 0x5b, 0xc3]),
    ];
    assert!(reads(&[&code, &[LOADS_ITS_ARGUMENT]]).is_empty());
}

/// Only calls in PE32 code say how many words of the stack they read. The
/// function itself declares the register, and its callers are told of it.
#[test]
fn a_word_that_is_an_argument_of_a_call_is_a_read() {
    let program = Program::new(
        PE32,
        &[
            &[ALIGNED, PUSH_EBX, Call(2), DROP, LEAVE],
            &[ALIGNED, PUSH_EBX, Call(3), USES_EBX, POP_EBX, LEAVE],
            &[LOADS_ITS_ARGUMENT],
            // xor eax, eax; ret
            &[Code(&[0x31, 0xc0]), RET],
        ],
    )
    .asking();
    assert_eq!(program.reads(0, CDECL), ["ebx"]);
    assert!(program.reads(1, CDECL).is_empty());
    for (number, input) in [(0, true), (1, false)] {
        let text = program.answer(number, profile::current()).text();
        let header = text.lines().find(|line| line.ends_with(") {"));
        let named = header.is_some_and(|header| header.contains("ebx"));
        assert_eq!(named, input, "{text}");
    }
}

#[test]
fn a_save_below_a_frame_of_a_computed_size_is_no_read() {
    // push ebp; mov ebp, esp; sub esp, [ebp + 12]; push ebx
    let of_a_size = [
        Code(&[0x55, 0x89, 0xe5, 0x2b, 0x65, 0x0c, 0x53]),
        USES_EBX,
        POP_EBX,
        LEAVE,
    ];
    assert!(reads(&[&of_a_size]).is_empty());
    // The text shows the store, and says what the name is.
    let program = Program::new(I386, &[&of_a_size]);
    let text = program.answer(0, profile::current()).text();
    let says = "ebx is only stored on the stack as the function received it";
    assert!(text.contains("= ebx;"), "{text}");
    assert!(text.contains(says), "{text}");
    assert!(!text.contains(NOT_DECLARED), "{text}");
    let declared = parameters(&text, 0);
    assert!(!declared.contains(&"ebx".to_owned()), "{text}");
}

#[test]
fn a_register_that_an_aligned_function_uses_stays_an_input() {
    // push esi; mov esi, [ebx]; mov [esi], esi; pop esi
    let input = Code(&[0x56, 0x8b, 0x33, 0x89, 0x36, 0x5e]);
    assert_eq!(reads(&[&[ALIGNED, input, LEAVE]]), ["ebx"]);
    let program = Program::new(I386, &[&[ALIGNED, input, LEAVE]]).asking();
    let text = program.answer(0, profile::current()).text();
    assert!(parameters(&text, 0).contains(&"ebx".to_owned()), "{text}");
}

/// `push ecx` makes room for one word.
#[test]
fn a_push_for_room_in_an_aligned_frame_is_no_read() {
    let room = Code(&[0x51, 0x53]);
    assert!(reads(&[&[ALIGNED, room, USES_EBX, POP_EBX, LEAVE]]).is_empty());
    // push ecx; mov eax, [esp]
    let spilled = Code(&[0x51, 0x8b, 0x04, 0x24]);
    assert_eq!(reads(&[&[ALIGNED, spilled, LEAVE]]), ["ecx"]);
}

/// `__security_check_cookie` and `__report_gsfailure` of a Windows program.
#[test]
fn a_check_that_jumps_to_a_report_asks_for_no_register_of_the_report() {
    // cmp ecx, [0x3000]; jne +1; ret; jmp f1
    let check = [
        Code(&[0x3b, 0x0d, 0x00, 0x30, 0x00, 0x00, 0x75, 0x01, 0xc3]),
        Jump(1),
    ];
    // push ebp; mov ebp, esp; then EAX, ECX, EDX, EBX, ESI and EDI to 0x3110,
    // 0x310c, 0x3108, 0x3104, 0x3100 and 0x30fc
    let report = [
        Code(&[0x55, 0x89, 0xe5, 0xa3, 0x10, 0x31, 0x00, 0x00]),
        Code(&[
            0x89, 0x0d, 0x0c, 0x31, 0x00, 0x00, 0x89, 0x15, 0x08, 0x31, 0x00, 0x00,
        ]),
        Code(&[
            0x89, 0x1d, 0x04, 0x31, 0x00, 0x00, 0x89, 0x35, 0x00, 0x31, 0x00, 0x00,
        ]),
        Code(&[0x89, 0x3d, 0xfc, 0x30, 0x00, 0x00]),
        Call(2),
        LEAVE,
    ];
    let forever = [Code(&[0xeb, 0xfe])];
    // mov ecx, [esp + 4]; call f0; ret
    let caller = [Code(&[0x8b, 0x4c, 0x24, 0x04]), Call(0), RET];
    for machine in [I386, PE32] {
        let program = Program::new(machine, &[&check, &report, &forever, &caller]);
        assert_eq!(program.reads(0, CDECL), ["ecx"]);
        assert!(program.reads(1, CDECL).is_empty());
        assert!(program.reads(3, CDECL).is_empty());
        let text = program.answer(3, profile::current()).text();
        for name in ["ebx", "esi", "edi"] {
            assert!(!text.contains(name), "{text}");
        }
    }
}

#[test]
fn three_registers_through_a_pointer_or_two_at_an_address_are_no_dump() {
    // mov [0x3104], ebx; mov [0x3100], esi; ret
    let two = Code(&[
        0x89, 0x1d, 0x04, 0x31, 0x00, 0x00, 0x89, 0x35, 0x00, 0x31, 0x00, 0x00, 0xc3,
    ]);
    assert_eq!(reads(&[&[two]]), ["ebx", "esi"]);
    // mov [eax], ebx; mov [eax + 4], esi; mov [eax + 8], edi; ret
    let pointer = Code(&[0x89, 0x18, 0x89, 0x70, 0x04, 0x89, 0x78, 0x08, 0xc3]);
    assert_eq!(reads(&[&[pointer]]), ["eax", "ebx", "esi", "edi"]);
    // The third one far away from the first two.
    let apart = Code(&[
        0x89, 0x1d, 0x04, 0x31, 0x00, 0x00, 0x89, 0x35, 0x00, 0x31, 0x00, 0x00, 0x89, 0x3d, 0x00,
        0x41, 0x00, 0x00, 0xc3,
    ]);
    assert_eq!(reads(&[&[apart]]), ["ebx", "esi", "edi"]);
}
