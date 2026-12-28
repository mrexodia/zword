use super::super::super::x86_eval::{Flags, Machine};
use super::super::{Layers, lift_record_with_layers};
use super::*;
use crate::decompile::DecompilationStatus;
use crate::decompile::pipeline::{Context, run};
use crate::ir::{I386_ABI_IR_SCHEMA_VERSION, lift_record_for_schema};
use crate::x86_32_abi::tests::{block, graph};

/// The effects of the bytes in 32-bit code, as 0.2.5 (`true`) or an earlier
/// output lifts them.
fn lift_bytes(code: &[u8], outputs_025: bool) -> (LiftStatus, Vec<Effect>) {
    let block = block(0x401000, code, &[]);
    let [record] = block.instructions.as_slice() else {
        panic!("one instruction: {:?}", block.instructions);
    };
    let layers = Layers {
        outputs_025,
        ..Layers::default()
    };
    let ir = lift_record_with_layers(record, I386_ABI_IR_SCHEMA_VERSION, layers);
    (ir.status, ir.effects)
}

/// The same bytes in 64-bit code.
fn lift_as_64_bit(code: &[u8]) -> Vec<Effect> {
    let mut block = block(0x401000, code, &[]);
    let ir = lift_record_for_schema(&block.instructions.remove(0), SCHEMA);
    assert_eq!(ir.status, LiftStatus::Exact, "{code:02x?}");
    ir.effects
}

const NAMES: [(&str, &str); 8] = [
    ("rax", "eax"),
    ("rcx", "ecx"),
    ("rdx", "edx"),
    ("rbx", "ebx"),
    ("rsp", "esp"),
    ("rbp", "ebp"),
    ("rsi", "esi"),
    ("rdi", "edi"),
];

/// Run the instruction in 32-bit and in 64-bit code from states with the
/// same low halves of the registers and the same memory below 4 GiB. The
/// bytes mean the same instruction in both, so the results must agree: in
/// the registers it writes, in memory and in the flags.
fn agrees_with_64_bit_code(name: &str, code: &[u8]) {
    let (status, narrow) = lift_bytes(code, true);
    assert_eq!(status, LiftStatus::Exact, "{name}");
    assert_eq!(lift_bytes(code, false).0, LiftStatus::Opaque, "{name}");
    let wide = lift_as_64_bit(code);
    for seed in 0..24u32 {
        let value = |index: u32| {
            let mixed = (seed * 8 + index + 1).wrapping_mul(0x9e37_79b9);
            // Addresses stay clear of the top, where 64-bit ones do not wrap.
            u64::from(if index == 3 { mixed >> 4 } else { mixed })
        };
        let flags = Flags {
            cf: Some(seed & 1 != 0),
            zf: Some(seed & 2 != 0),
            sf: Some(seed & 4 != 0),
            af: Some(seed & 8 != 0),
            pf: Some(seed & 16 != 0),
            ..Flags::clear()
        };
        let mut machines = [false, true].map(|is_narrow| {
            let registers: Vec<(&str, u64)> = NAMES
                .iter()
                .zip(0..)
                .map(|((wide, narrow), index)| {
                    (if is_narrow { *narrow } else { *wide }, value(index))
                })
                .collect();
            let mut machine = Machine::new(&registers).with_flags(flags);
            machine.store(value(3) + 8, 64, 0x0123_4567_89ab_cdef ^ value(9));
            machine
        });
        machines[0].run(&wide);
        machines[1].run(&narrow);
        let [wide, narrow] = &machines;
        for (long, short) in NAMES {
            assert_eq!(
                wide.register(long),
                narrow.register(short),
                "{name}: {short} from state {seed}"
            );
            assert!(!narrow.registers.contains_key(long), "{name}: {long}");
            assert_eq!(
                wide.undefined.contains(long),
                narrow.undefined.contains(short)
            );
        }
        assert_eq!(wide.memory, narrow.memory, "{name} from state {seed}");
        assert_eq!(wide.flags, narrow.flags, "{name} from state {seed}");
    }
}

#[test]
fn shifts_and_bit_instructions_do_what_they_do_in_64_bit_code() {
    for (name, code) in [
        ("rol eax, 5", &[0xc1, 0xc0, 0x05][..]),
        ("ror cx, 3", &[0x66, 0xc1, 0xc9, 0x03]),
        ("rol dh, 1", &[0xd0, 0xc6]),
        ("ror edx, cl", &[0xd3, 0xca]),
        ("rol dword ptr [ebx+8], 7", &[0xc1, 0x43, 0x08, 0x07]),
        ("rcl eax, 1", &[0xd1, 0xd0]),
        ("rcr edx, 1", &[0xd1, 0xda]),
        ("shld edx, eax, 4", &[0x0f, 0xa4, 0xc2, 0x04]),
        ("shrd eax, edx, cl", &[0x0f, 0xad, 0xd0]),
        ("shld [ebx+8], ecx, 9", &[0x0f, 0xa4, 0x4b, 0x08, 0x09]),
        ("bt eax, 7", &[0x0f, 0xba, 0xe0, 0x07]),
        ("bt edx, ecx", &[0x0f, 0xa3, 0xca]),
        ("bts eax, edx", &[0x0f, 0xab, 0xd0]),
        ("btr dword ptr [ebx+8], 3", &[0x0f, 0xba, 0x73, 0x08, 0x03]),
        ("btc esi, 31", &[0x0f, 0xba, 0xfe, 0x1f]),
        ("bswap edi", &[0x0f, 0xcf]),
        ("popcnt eax, [ebx+8]", &[0xf3, 0x0f, 0xb8, 0x43, 0x08]),
        ("lzcnt ecx, edx", &[0xf3, 0x0f, 0xbd, 0xca]),
        ("tzcnt ecx, edx", &[0xf3, 0x0f, 0xbc, 0xca]),
        ("lahf", &[0x9f]),
        ("sahf", &[0x9e]),
    ] {
        agrees_with_64_bit_code(name, code);
    }
}

#[test]
fn exchanges_with_memory_do_what_they_do_in_64_bit_code() {
    for (name, code) in [
        ("xchg [ebx+8], eax", &[0x87, 0x43, 0x08][..]),
        ("xchg [ebx+8], dl", &[0x86, 0x53, 0x08]),
        ("lock xadd [ebx+8], ecx", &[0xf0, 0x0f, 0xc1, 0x4b, 0x08]),
        ("xadd edx, ecx", &[0x0f, 0xc1, 0xca]),
        ("lock cmpxchg [ebx+8], ecx", &[0xf0, 0x0f, 0xb1, 0x4b, 0x08]),
        ("cmpxchg [ebx+8], dl", &[0x0f, 0xb0, 0x53, 0x08]),
        (
            "lock add dword ptr [ebx+8], 5",
            &[0xf0, 0x83, 0x43, 0x08, 0x05],
        ),
        ("lock inc dword ptr [ebx+8]", &[0xf0, 0xff, 0x43, 0x08]),
        ("lock dec word ptr [ebx+8]", &[0x66, 0xf0, 0xff, 0x4b, 0x08]),
        ("lock or [ebx+8], esi", &[0xf0, 0x09, 0x73, 0x08]),
        ("lock neg dword ptr [ebx+8]", &[0xf0, 0xf7, 0x5b, 0x08]),
        (
            "lock btr dword ptr [ebx+8], 4",
            &[0xf0, 0x0f, 0xba, 0x73, 0x08, 0x04],
        ),
    ] {
        agrees_with_64_bit_code(name, code);
    }
}

/// The word equals the accumulator: `cmpxchg` stores the source.
#[test]
fn an_equal_accumulator_stores_the_source() {
    let (_, effects) = lift_bytes(&[0xf0, 0x0f, 0xb1, 0x4b, 0x08], true);
    for (word, stored, eax) in [(5, 9, 5), (6, 6, 6)] {
        let mut machine = Machine::new(&[("ebx", 0x1000), ("eax", 5), ("ecx", 9)]);
        machine.store(0x1008, 32, word);
        machine.run(&effects);
        assert_eq!(machine.load(0x1008, 32), stored);
        assert_eq!(machine.register("eax"), eax);
        assert_eq!(machine.flags.zf, Some(word == 5));
    }
}

#[test]
fn an_atomic_form_without_a_lift_stays_opaque() {
    for (name, code) in [
        (
            "lock cmpxchg8b [ebx+8]",
            &[0xf0, 0x0f, 0xc7, 0x4b, 0x08][..],
        ),
        ("cmpxchg ecx, edx", &[0x0f, 0xb1, 0xd1]),
        ("lock bts [ebx+8], ecx", &[0xf0, 0x0f, 0xab, 0x4b, 0x08]),
    ] {
        assert_eq!(lift_bytes(code, true).0, LiftStatus::Opaque, "{name}");
    }
}

/// The vector instructions of 32-bit code have the effects of 64-bit code:
/// the same XMM registers, and the general registers and the address by the
/// names of 32-bit code.
#[test]
fn vector_instructions_keep_their_effects() {
    let renamed = |effects: &[Effect]| {
        let mut text = serde_json::to_string(effects).expect("effects");
        for (long, short) in NAMES {
            text = text.replace(
                &format!("\"{long}\",\"low_bit\":0,\"bits\":64"),
                &format!("\"{short}\",\"low_bit\":0,\"bits\":32"),
            );
            text = text.replace(&format!("\"{long}\""), &format!("\"{short}\""));
        }
        text.replace("\"address_bits\":64", "\"address_bits\":32")
            .replace("\"zero_extend_upper\":true", "\"zero_extend_upper\":false")
    };
    for (name, code) in [
        ("movaps xmm0, xmm1", &[0x0f, 0x28, 0xc1][..]),
        ("movups [ebx+8], xmm2", &[0x0f, 0x11, 0x53, 0x08]),
        ("movdqu xmm3, [ebx+8]", &[0xf3, 0x0f, 0x6f, 0x5b, 0x08]),
        (
            "movq xmm1, qword ptr [ebx+8]",
            &[0xf3, 0x0f, 0x7e, 0x4b, 0x08],
        ),
        (
            "movq qword ptr [ebx+8], xmm1",
            &[0x66, 0x0f, 0xd6, 0x4b, 0x08],
        ),
        ("movd xmm0, eax", &[0x66, 0x0f, 0x6e, 0xc0]),
        ("movd ecx, xmm0", &[0x66, 0x0f, 0x7e, 0xc1]),
        (
            "movsd xmm0, qword ptr [ebx+8]",
            &[0xf2, 0x0f, 0x10, 0x43, 0x08],
        ),
        ("pxor xmm0, xmm0", &[0x66, 0x0f, 0xef, 0xc0]),
        ("paddd xmm0, xmm1", &[0x66, 0x0f, 0xfe, 0xc1]),
        ("pshufd xmm0, xmm1, 0", &[0x66, 0x0f, 0x70, 0xc1, 0x00]),
        ("addsd xmm0, xmm1", &[0xf2, 0x0f, 0x58, 0xc1]),
        (
            "mulsd xmm0, qword ptr [ebx+8]",
            &[0xf2, 0x0f, 0x59, 0x43, 0x08],
        ),
        ("cvtsi2sd xmm0, eax", &[0xf2, 0x0f, 0x2a, 0xc0]),
        ("cvttsd2si eax, xmm0", &[0xf2, 0x0f, 0x2c, 0xc0]),
        ("ucomisd xmm0, xmm1", &[0x66, 0x0f, 0x2e, 0xc1]),
        ("cvtdq2pd xmm0, xmm1", &[0xf3, 0x0f, 0xe6, 0xc1]),
    ] {
        assert_eq!(lift_bytes(code, false).0, LiftStatus::Opaque, "{name}");
        let (status, effects) = lift_bytes(code, true);
        assert_eq!(status, LiftStatus::Exact, "{name}");
        let text = serde_json::to_string(&effects).expect("effects");
        assert_eq!(text, renamed(&lift_as_64_bit(code)), "{name}");
    }
}

/// What an instruction without a lift can change: registers by their names in
/// 32-bit code, flags and memory.
#[test]
fn an_opaque_instruction_changes_only_what_the_decoder_reports() {
    for (name, code, changed, is_flags, is_memory) in [
        (
            "fld qword ptr [ebx+8]",
            &[0xdd, 0x43, 0x08][..],
            &[][..],
            false,
            false,
        ),
        (
            "fstp qword ptr [ebx+8]",
            &[0xdd, 0x5b, 0x08],
            &[],
            false,
            true,
        ),
        ("fnstsw ax", &[0xdf, 0xe0], &["eax"], false, false),
        ("fucomip st, st(1)", &[0xdf, 0xe9], &[], true, false),
        (
            "cpuid",
            &[0x0f, 0xa2],
            &["eax", "ebx", "ecx", "edx"],
            false,
            false,
        ),
        (
            "rdtscp",
            &[0x0f, 0x01, 0xf9],
            &["eax", "ecx", "edx"],
            false,
            false,
        ),
        (
            "lock cmpxchg8b [ebx+8]",
            &[0xf0, 0x0f, 0xc7, 0x4b, 0x08],
            &["eax", "edx"],
            true,
            true,
        ),
        (
            "cmpxchg ecx, edx",
            &[0x0f, 0xb1, 0xd1],
            &["eax", "ecx"],
            true,
            false,
        ),
        ("popfd", &[0x9d], &["esp"], true, false),
        (
            "rep movsd, 16-bit addresses",
            &[0x67, 0xf3, 0xa5],
            &["ecx", "edi", "esi"],
            false,
            true,
        ),
    ] {
        let (status, effects) = lift_bytes(code, false);
        assert_eq!(status, LiftStatus::Opaque, "{name}");
        assert!(
            matches!(effects.as_slice(), [Effect::Opaque { .. }]),
            "{name}"
        );
        let (status, effects) = lift_bytes(code, true);
        assert_eq!(status, LiftStatus::Opaque, "{name}");
        let [
            Effect::BoundedOpaque {
                registers,
                segment_bases,
                flags,
                memory,
                ..
            },
        ] = effects.as_slice()
        else {
            panic!("{name}: {effects:?}");
        };
        assert_eq!(registers, changed, "{name}");
        assert!(segment_bases.is_empty(), "{name}");
        assert_eq!((*flags, *memory), (is_flags, is_memory), "{name}");
    }
    // `sysenter` leaves the function: nothing is known after it.
    let (_, effects) = lift_bytes(&[0x0f, 0x34], true);
    assert!(matches!(effects.as_slice(), [Effect::Opaque { .. }]));
}

#[test]
fn lifts_rdtsc_and_mxcsr_in_32_bit_mode() {
    let (status, effects) = lift_bytes(&[0x0f, 0x31], true);
    assert_eq!(status, LiftStatus::Exact);
    assert_eq!(
        effects,
        vec![Effect::X86System {
            op: crate::ir::X86SystemOp::Rdtsc32,
        }]
    );
    // stmxcsr [ebp-4] / ldmxcsr [ebp-4]
    let (st_status, _) = lift_bytes(&[0x0f, 0xae, 0x5d, 0xfc], true);
    let (ld_status, _) = lift_bytes(&[0x0f, 0xae, 0x55, 0xfc], true);
    assert_eq!(st_status, LiftStatus::Exact);
    assert_eq!(ld_status, LiftStatus::Exact);
}

/// A function with such an instruction stays partial. Its text names the
/// instruction and the memory it writes, and keeps what it cannot change.
#[test]
fn a_function_with_an_opaque_instruction_is_partial_and_names_it() {
    // push ebx; push esi; mov esi, [esp+0Ch]; mov ebx, 7
    const BEFORE: [u8; 11] = [0x53, 0x56, 0x8b, 0x74, 0x24, 0x0c, 0xbb, 7, 0, 0, 0];
    // pop esi; pop ebx; ret
    const AFTER: [u8; 3] = [0x5e, 0x5b, 0xc3];
    // mov eax, ebx, of which cpuid leaves nothing.
    const RESULT: [u8; 2] = [0x8b, 0xc3];
    for (instruction, name, is_memory, keeps_ebx) in [
        (
            &[0xdd, 0x5e, 0x08][..],
            "fstp qword ptr [esi+8]",
            true,
            true,
        ),
        (&[0x0f, 0xa2], "cpuid", false, false),
        (
            &[0xf0, 0x0f, 0xc7, 0x0e],
            "lock cmpxchg8b qword ptr [esi]",
            true,
            true,
        ),
    ] {
        let code = [&BEFORE[..], instruction, &RESULT, &AFTER].concat();
        let output = run(
            &graph(vec![block(0x401000, &code, &[])]),
            &Context::current(),
        );
        let text = output.decompilation.text();
        assert_eq!(
            output.decompilation.status,
            DecompilationStatus::Partial,
            "{text}"
        );
        let line = text
            .lines()
            .find(|line| line.contains(name))
            .unwrap_or_else(|| panic!("{name}\n{text}"));
        assert!(line.contains("not modeled for 32-bit x86"), "{line}");
        assert_eq!(line.contains(", memory)"), is_memory, "{line}");
        assert_eq!(text.contains("return 7;"), keeps_ebx, "{name}\n{text}");
    }
}

/// An address of 32-bit code: a word above 2 GiB, which 64-bit code would
/// sign-extend, and FS with its own base.
#[test]
fn an_address_is_the_one_of_32_bit_code() {
    let read = |code: &[u8]| {
        let (status, effects) = lift_bytes(code, true);
        assert_eq!(status, LiftStatus::Exact, "{code:02x?}");
        effects
            .into_iter()
            .find_map(|effect| match effect {
                Effect::X86BitTest {
                    target: Location::Memory { address, bits: 32 },
                    ..
                } => Some(address),
                _ => None,
            })
            .expect("a memory operand")
    };
    // bt dword ptr [80401000h], 1
    let address = read(&[0x0f, 0xba, 0x25, 0x00, 0x10, 0x40, 0x80, 0x01]);
    assert_eq!(
        (address.absolute, address.address_bits),
        (Some(0x8040_1000), 32)
    );
    // bt dword ptr fs:[eax-4], 1
    let address = read(&[0x64, 0x0f, 0xba, 0x60, 0xfc, 0x01]);
    assert_eq!(address.segment.as_deref(), Some("fs"));
    assert_eq!((address.displacement, address.address_bits), (-4, 32));
    assert_eq!(&*address.base.as_ref().expect("a base").root, "eax");
}
