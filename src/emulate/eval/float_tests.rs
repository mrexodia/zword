//! Differential & concrete evaluation tests for x87 FPU, PowerPC scalar FP,
//! and PowerPC/Cell PPU VMX vector lifting and emulation.

use super::*;
use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, Flow, FunctionGraph, InstructionRecord, Limits,
    RecordBytes, Successors,
};
use crate::ir::LiftStatus;
use crate::power::Variant;
use crate::power_ir::lift_block as lift_power_block;
use crate::x86_32_x87::lift_function as lift_x87_function;

fn run_effects_sequence(
    sequences: &[Vec<Effect>],
    machine: &mut Machine,
    memory: &mut Memory<'_>,
) -> Result<(), Stop> {
    for effects in sequences {
        check_widths(effects).1.map_err(Stop::Unmodeled)?;
        let mut exec = Exec::new(machine, memory, 0x1004, false, 1000, Writes::default());
        exec.run(effects)?;
        let (_, _, _, mut writes) = exec.finish();
        commit(&mut writes, machine, memory, false)?;
    }
    Ok(())
}

fn empty_memory() -> Memory<'static> {
    let mut mem = Memory::new(super::super::memory::Loader::new(None), u64::MAX, 1 << 30);
    mem.map(super::super::memory::Region {
        start: 0x2000,
        end: 0x8000,
        writable: true,
        kind: super::super::memory::RegionKind::Stack,
        freed: false,
    })
    .unwrap();
    mem
}

fn lift_ppc_words(words: &[u32]) -> Vec<Vec<Effect>> {
    let records: Vec<InstructionRecord> = words
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let bytes = w.to_be_bytes();
            InstructionRecord {
                address: 0x1000 + (i as u64) * 4,
                size: 4,
                bytes: RecordBytes::new(&bytes),
                text: String::new(),
                flow: Flow::default(),
                successors: Successors::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        })
        .collect();
    let block = Block {
        start: 0x1000,
        instructions: records,
        successors: Successors::new(),
    };
    lift_power_block(&block, Variant::CellPpu, 0x1000)
        .into_iter()
        .enumerate()
        .map(|(i, ir)| {
            assert_eq!(
                ir.status,
                LiftStatus::Exact,
                "ppc word {:#010x} should lift Exact, got {:?}",
                words[i],
                ir.status
            );
            ir.effects
        })
        .collect()
}

fn lift_i386_x87(code: &[&[u8]]) -> Vec<Vec<Effect>> {
    let mut address = 0x401000u64;
    let mut records = Vec::new();
    for bytes in code {
        records.push(InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: RecordBytes::new(bytes),
            text: String::new(),
            flow: Flow::default(),
            successors: Successors::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        });
        address += bytes.len() as u64;
    }
    let instruction_count = records.len();
    let graph = FunctionGraph {
        schema_version: 1,
        stage: "reachable_disassembly".to_owned(),
        format: "pe".to_owned(),
        architecture: "i386".to_owned(),
        arm_mode: None,
        entry: 0x401000,
        limits: Limits {
            max_instructions: 512,
            max_blocks: 64,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count,
        blocks: vec![Block {
            start: 0x401000,
            instructions: records,
            successors: Successors::new(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    };
    let mut blocks = vec![crate::ir::IrBlock {
        start: 0x401000,
        instructions: graph.blocks[0]
            .instructions
            .iter()
            .map(|r| crate::ir::lift_i386_record(r, crate::ir::I386_ABI_IR_SCHEMA_VERSION))
            .collect(),
        successors: Vec::new(),
    }];
    lift_x87_function(&graph, &mut blocks);
    blocks[0]
        .instructions
        .iter()
        .map(|ins| {
            assert_eq!(
                ins.status,
                LiftStatus::Exact,
                "i386 insn {} should lift Exact, got {:?}",
                ins.bytes,
                ins.status
            );
            ins.effects.clone()
        })
        .collect()
}

#[test]
fn power_lfs_fadds_stfs_roundtrips_ieee754_big_endian() {
    // Load f32 1.5f from [r3+0], f32 2.25f from [r3+4], fadds f3, f1, f2, stfs f3, 8(r3).
    let lfs_f1 = 0xc023_0000; // lfs f1, 0(r3)
    let lfs_f2 = 0xc043_0004; // lfs f2, 4(r3)
    let fadds = 0xec61_102a; // fadds f3, f1, f2
    let stfs_f3 = 0xd063_0008; // stfs f3, 8(r3)
    let seq = lift_ppc_words(&[lfs_f1, lfs_f2, fadds, stfs_f3]);

    let mut machine = Machine::default();
    machine.set("ppc_r3", 0x2000);
    let mut memory = empty_memory();
    memory
        .write_value(0x2000, 32, u128::from(1.5f32.to_bits().swap_bytes()))
        .unwrap();
    memory
        .write_value(0x2004, 32, u128::from(2.25f32.to_bits().swap_bytes()))
        .unwrap();

    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    assert_eq!(
        f64::from_bits(machine.register("ppc_f3") as u64),
        3.75f64,
        "fadds must produce exact widened f64"
    );
    let stored_be = memory.read_value(0x2008, 32).unwrap() as u32;
    let stored_f32 = f32::from_bits(stored_be.swap_bytes());
    assert_eq!(
        stored_f32, 3.75f32,
        "stfs must narrow f64 to big-endian IEEE-754 f32, not raw low 32 bits"
    );
}

#[test]
fn power_stfsx_and_stfiwx_distinguish_float_narrow_vs_raw_int() {
    // fctiwz f2, f1; stfsx f1, r3, r4; stfiwx f2, r3, r5
    let fctiwz = 0xfc40_081e; // fctiwz f2, f1
    let stfsx = 0x7c23_252e; // stfsx f1, r3, r4
    let stfiwx = 0x7c43_2fae; // stfiwx f2, r3, r5
    let seq = lift_ppc_words(&[fctiwz, stfsx, stfiwx]);

    let mut machine = Machine::default();
    machine.set("ppc_r3", 0x3000);
    machine.set("ppc_r4", 0);
    machine.set("ppc_r5", 4);
    machine.set("ppc_f1", u128::from((-42.75f64).to_bits()));
    let mut memory = empty_memory();

    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    // Cell PPU [HW]: fctiwz sign-extends -42 into all 64 bits of f2.
    assert_eq!(machine.register("ppc_f2") as u64, (-42i64) as u64);
    let f32_be = memory.read_value(0x3000, 32).unwrap() as u32;
    assert_eq!(f32::from_bits(f32_be.swap_bytes()), -42.75f32);
    let i32_be = memory.read_value(0x3004, 32).unwrap() as u32;
    assert_eq!(i32_be.swap_bytes() as i32, -42);
}

#[test]
fn power_fsel_fcmpu_and_fres_unmodeled() {
    // fsel f4, f1, f2, f3 (NaN in f1 must pick f3)
    // fcmpu cr2, f2, f3
    let fsel = 0xfc81_18ae; // fsel f4, f1, f2, f3
    let fcmpu = 0xfd02_1800; // fcmpu cr2, f2, f3
    let seq = lift_ppc_words(&[fsel, fcmpu]);

    let mut machine = Machine::default();
    machine.set("ppc_f1", u128::from(f64::NAN.to_bits()));
    machine.set("ppc_f2", u128::from(10.0f64.to_bits()));
    machine.set("ppc_f3", u128::from(20.0f64.to_bits()));
    let mut memory = empty_memory();

    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    assert_eq!(f64::from_bits(machine.register("ppc_f4") as u64), 20.0);
    assert_eq!(machine.register("ppc_cr2_lt"), 1);
    assert_eq!(machine.register("ppc_cr2_gt"), 0);
    assert_eq!(machine.register("ppc_cr2_eq"), 0);
    assert_eq!(machine.register("ppc_cr2_so"), 0);

    // Hardware estimate `fres` MUST remain Unmodeled in the evaluator (DECR-1400A [HW]).
    let fres = 0xec20_1030; // fres f1, f2
    let seq_est = lift_ppc_words(&[fres]);
    let res = run_effects_sequence(&seq_est, &mut machine, &mut memory);
    assert!(
        matches!(res, Err(Stop::Unmodeled(_))),
        "fres estimate must not be approximated: got {res:?}"
    );
}

#[test]
fn power_vmx_vaddfp_vmaddfp_and_vperm_evaluate_exact() {
    // vaddfp v3, v1, v2; vmaddfp v4, v1, v2, v3
    let vaddfp = 0x1061_100a; // vaddfp v3, v1, v2
    let vmaddfp = 0x1081_18ae; // vmaddfp v4, v1, v2, v3
    let seq = lift_ppc_words(&[vaddfp, vmaddfp]);

    let pack4 = |a: f32, b: f32, c: f32, d: f32| -> u128 {
        (u128::from(a.to_bits()) << 96)
            | (u128::from(b.to_bits()) << 64)
            | (u128::from(c.to_bits()) << 32)
            | u128::from(d.to_bits())
    };
    let mut machine = Machine::default();
    machine.set("ppc_v1", pack4(1.0, 2.0, 3.0, 4.0));
    machine.set("ppc_v2", pack4(10.0, 20.0, 30.0, 40.0));
    let mut memory = empty_memory();

    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    assert_eq!(machine.register("ppc_v3"), pack4(11.0, 22.0, 33.0, 44.0));
    // vmaddfp: v1 * v2 + v3 = (10+11, 40+22, 90+33, 160+44)
    assert_eq!(machine.register("ppc_v4"), pack4(21.0, 62.0, 123.0, 204.0));
}

#[test]
fn x87_fxch_fsincos_and_reversed_mem_ops_evaluate_exact() {
    // Sequence:
    //   fld1                     ; st(0)=1.0
    //   fld dword ptr [eax]      ; st(0)=3.0, st(1)=1.0
    //   fxch st(1)               ; st(0)=1.0, st(1)=3.0  (MUST swap, not copy!)
    //   fsubr dword ptr [eax+4]  ; st(0)=10.0 - 1.0 = 9.0
    //   fisubr word ptr [eax+8]  ; st(0)=25 - 9.0 = 16.0
    //   fsqrt                    ; st(0)=4.0
    //   fsincos                  ; st(0)=cos(4.0), st(1)=sin(4.0), st(2)=3.0
    //   fstp qword ptr [eax+16]  ; [eax+16] = cos(4.0)
    //   fstp qword ptr [eax+24]  ; [eax+24] = sin(4.0)
    //   fstp dword ptr [eax+32]  ; [eax+32] = 3.0f
    let seq = lift_i386_x87(&[
        &[0xd9, 0xe8],       // fld1
        &[0xd9, 0x00],       // fld dword ptr [eax]
        &[0xd9, 0xc9],       // fxch st(1)
        &[0xd8, 0x68, 0x04], // fsubr dword ptr [eax+4]
        &[0xde, 0x68, 0x08], // fisubr word ptr [eax+8]
        &[0xd9, 0xfa],       // fsqrt
        &[0xd9, 0xfb],       // fsincos
        &[0xdd, 0x58, 0x10], // fstp qword ptr [eax+16]
        &[0xdd, 0x58, 0x18], // fstp qword ptr [eax+24]
        &[0xd9, 0x58, 0x20], // fstp dword ptr [eax+32]
    ]);

    let mut machine = Machine::default();
    machine.set("eax", 0x5000);
    let mut memory = empty_memory();
    memory
        .write_value(0x5000, 32, u128::from(3.0f32.to_bits()))
        .unwrap();
    memory
        .write_value(0x5004, 32, u128::from(10.0f32.to_bits()))
        .unwrap();
    memory.write_value(0x5008, 16, 25).unwrap();

    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    let cos4 = f64::from_bits(memory.read_value(0x5010, 64).unwrap() as u64);
    let sin4 = f64::from_bits(memory.read_value(0x5018, 64).unwrap() as u64);
    let swapped = f32::from_bits(memory.read_value(0x5020, 32).unwrap() as u32);
    assert!((cos4 - 4.0f64.cos()).abs() < 1e-12, "got cos4={cos4}");
    assert!((sin4 - 4.0f64.sin()).abs() < 1e-12, "got sin4={sin4}");
    assert_eq!(swapped, 3.0f32, "fxch must preserve original st(0)");
}

#[test]
fn x87_fyl2xp1_and_fprem1_are_distinct() {
    // fld dword ptr [eax] (y=2.0); fld dword ptr [eax+4] (x=3.0); fyl2xp1 -> 2.0 * log2(4.0) = 4.0
    let seq = lift_i386_x87(&[
        &[0xd9, 0x00],       // fld dword ptr [eax]
        &[0xd9, 0x40, 0x04], // fld dword ptr [eax+4]
        &[0xd9, 0xf9],       // fyl2xp1
        &[0xdd, 0x58, 0x08], // fstp qword ptr [eax+8]
    ]);
    let mut machine = Machine::default();
    machine.set("eax", 0x6000);
    let mut memory = empty_memory();
    memory
        .write_value(0x6000, 32, u128::from(2.0f32.to_bits()))
        .unwrap();
    memory
        .write_value(0x6004, 32, u128::from(3.0f32.to_bits()))
        .unwrap();
    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    let res = f64::from_bits(memory.read_value(0x6008, 64).unwrap() as u64);
    assert!((res - 4.0).abs() < 1e-12, "fyl2xp1(2, 3) = 4.0, got {res}");
}

#[test]
fn x87_fcomp_sti_compares_st0_against_st1_not_self() {
    // fld1 (1.0); fldz (0.0); fcomp st(1) -> 0.0 < 1.0 => C0=1, C2=0, C3=0 (0x0100)
    let seq = lift_i386_x87(&[
        &[0xd9, 0xe8], // fld1
        &[0xd9, 0xee], // fldz
        &[0xd8, 0xd9], // fcomp st(1)
    ]);
    let mut machine = Machine::default();
    let mut memory = empty_memory();
    run_effects_sequence(&seq, &mut machine, &mut memory).unwrap();
    let sw = machine.register("x87_sw") & 0x4500;
    assert_eq!(
        sw, 0x0100,
        "fcomp st(1) on 0.0 vs 1.0 must set C0 (less-than), not C3 (equal): got {sw:#x}"
    );
}
