//! Small, straight-line C++ accessor shapes. These are syntactic hints, not
//! evidence of a particular type, function boundary or tail-call destination.

use crate::cell_ppu::Word;
use iced_x86::{Code, Decoder, DecoderOptions, Instruction, Mnemonic, OpKind, Register};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Abi {
    CellPpu,
    Win32,
    Win64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Shape {
    /// `load`, `store`, `address`, `constant` or `tail`.
    pub kind: &'static str,
    /// Access, pointer or constant result width in bytes; zero for a jump.
    pub width: u8,
    /// Signed byte displacement or signed literal; zero for a jump.
    pub value: i64,
}

impl Shape {
    const TAIL: Self = Self {
        kind: "tail",
        width: 0,
        value: 0,
    };
}

/// Recognize a complete sequence at offset zero, ignoring bytes beyond its
/// terminal instruction. No prologue skipping, target lookup or text rendering.
pub fn classify(abi: Abi, bytes: &[u8]) -> Option<Shape> {
    match abi {
        Abi::CellPpu => ppu(bytes),
        Abi::Win32 => x86(32, bytes),
        Abi::Win64 => x86(64, bytes),
    }
}

fn ppu(bytes: &[u8]) -> Option<Shape> {
    // Exact inert entry marker: nop; cror 16,16,16.
    let marker = bytes.strip_prefix(&[0x60, 0, 0, 0, 0x4e, 0x10, 0x83, 0x82]);
    let (raw, rest) = marker.unwrap_or(bytes).split_first_chunk::<4>()?;
    let w = Word(u32::from_be_bytes(*raw));
    if w.primary() == 18 && !w.lk() {
        // Exclude relative branches into the marker, to self or to fallthrough.
        let local = matches!(w.0, 0x4800_0000 | 0x4800_0004)
            || marker.is_some() && matches!(w.0, 0x4bff_fff8 | 0x4bff_fffc);
        return (!local).then_some(Shape::TAIL);
    }
    // A literal setter uses li r4,imm instead of the incoming argument.
    // Keep the field displacement, not the value being stored.
    let (w, rest) = if (w.primary(), w.rt(), w.ra()) == (14, 4, 0) {
        let (raw, rest) = rest.split_first_chunk::<4>()?;
        let store = Word(u32::from_be_bytes(*raw));
        if store.rt() != 4 {
            return None;
        }
        (store, rest)
    } else {
        (w, rest)
    };
    if !rest.starts_with(&0x4e80_0020u32.to_be_bytes()) {
        return None;
    }
    // Cell uses 32-bit pointers. r3 is both this and the integer result;
    // the first explicit argument is r4 (integer) or f1 (floating point).
    let (kind, width) = match (w.primary(), w.rt(), w.ra()) {
        (14, 3, 0) => ("constant", 4),     // li
        (12 | 14, 3, 3) => ("address", 4), // addic / addi
        (34, 3, 3) => ("load", 1),
        (40 | 42, 3, 3) => ("load", 2),
        (32, 3, 3) | (48, 1, 3) => ("load", 4),
        (50, 1, 3) => ("load", 8),
        (38, 4, 3) => ("store", 1),
        (44, 4, 3) => ("store", 2),
        (36, 4, 3) | (52, 1, 3) => ("store", 4),
        (54, 1, 3) => ("store", 8),
        // DS-form: reject update forms and remove the opcode bits of lwa.
        (58, 3, 3) if w.0 & 3 == 2 => {
            return Some(Shape {
                kind: "load",
                width: 4,
                value: i64::from(w.signed() & !3),
            });
        }
        (58, 3, 3) if w.0 & 3 == 0 => ("load", 8),
        (62, 4, 3) if w.0 & 3 == 0 => ("store", 8),
        _ => return None,
    };
    Some(Shape {
        kind,
        width,
        value: i64::from(w.signed()),
    })
}

fn plain_memory(i: &Instruction, base: Register) -> bool {
    i.memory_base() == base && i.memory_index() == Register::None && !i.has_segment_prefix()
}

fn x86(bits: u32, bytes: &[u8]) -> Option<Shape> {
    use Register::{AL, AX, DL, DX, EAX, ECX, EDX, ESP, RAX, RCX, RDX, XMM0, XMM1};

    let mut decoder = Decoder::new(bits, bytes, DecoderOptions::NONE);
    let mut i = decoder.decode();
    match i.code() {
        Code::Jmp_rel8_32 | Code::Jmp_rel8_64 | Code::Jmp_rel32_32 | Code::Jmp_rel32_64 => {
            let target = i.near_branch_target();
            return (target > i.next_ip()).then_some(Shape::TAIL);
        }
        Code::INVALID => return None,
        _ => {}
    }

    // Win32 thiscall passes the setter value in the first stack slot. Track
    // only a direct copy through a volatile register, never a stack getter.
    if bits == 32 && plain_memory(&i, ESP) && i.memory_displacement32() == 4 {
        if !matches!(
            i.mnemonic(),
            Mnemonic::Mov | Mnemonic::Movsx | Mnemonic::Movzx
        ) || !matches!(i.op0_register(), AL | AX | EAX | DL | DX | EDX)
        {
            return None;
        }
        let source = i.op0_register().full_register32();
        let arg_width = i.memory_size().size();
        decoder.decode_out(&mut i);
        let src = i.op1_register();
        if i.mnemonic() != Mnemonic::Mov
            || i.op0_kind() != OpKind::Memory
            || !plain_memory(&i, ECX)
            || !matches!(src, AL | AX | EAX | DL | DX | EDX)
            || src.full_register32() != source
            || src.size() > arg_width
            || !bytes[decoder.position()..].starts_with(&[0xc2, 4, 0])
        {
            return None;
        }
        return Some(Shape {
            kind: "store",
            width: src.size() as u8,
            value: i.memory_displacement32() as i32 as i64,
        });
    }
    if !bytes[decoder.position()..].starts_with(&[0xc3]) {
        return None;
    }

    let dst = i.op0_register();
    let src = i.op1_register();
    if matches!(dst, AL | AX | EAX | RAX) {
        let literal = match i.mnemonic() {
            Mnemonic::Xor | Mnemonic::Sub if src == dst => Some(0),
            Mnemonic::Mov => match i.op1_kind() {
                OpKind::Immediate8 => Some(i.immediate8() as i8 as i64),
                OpKind::Immediate16 => Some(i.immediate16() as i16 as i64),
                OpKind::Immediate32 => Some(i.immediate32() as i32 as i64),
                OpKind::Immediate32to64 => Some(i.immediate32to64()),
                OpKind::Immediate64 => Some(i.immediate64() as i64),
                _ => None,
            },
            _ => None,
        };
        if let Some(value) = literal {
            return Some(Shape {
                kind: "constant",
                width: dst.size() as u8,
                value,
            });
        }
    }

    let (this, result) = if bits == 32 { (ECX, EAX) } else { (RCX, RAX) };
    if !plain_memory(&i, this) {
        return None;
    }
    let value = i.memory_displacement64() as i32 as i64;
    let width = i.memory_size().size() as u8;
    let kind = match i.mnemonic() {
        Mnemonic::Lea if dst == result => {
            return Some(Shape {
                kind: "address",
                width: (bits / 8) as u8,
                value,
            });
        }
        Mnemonic::Mov | Mnemonic::Movsx | Mnemonic::Movzx | Mnemonic::Movsxd
            if matches!(dst, AL | AX | EAX | RAX) && i.op1_kind() == OpKind::Memory =>
        {
            "load"
        }
        Mnemonic::Fld if bits == 32 && matches!(width, 4 | 8) => "load",
        Mnemonic::Movss | Mnemonic::Movsd if bits == 64 && dst == XMM0 => "load",
        Mnemonic::Movss | Mnemonic::Movsd if bits == 64 && src == XMM1 => "store",
        Mnemonic::Mov
            if bits == 64
                && i.op0_kind() == OpKind::Memory
                && matches!(src, DL | DX | EDX | RDX) =>
        {
            "store"
        }
        _ => return None,
    };
    Some(Shape { kind, width, value })
}

#[cfg(test)]
mod tests {
    use super::{Abi::*, Shape, classify};

    #[test]
    fn ppu_entry_marker_and_literal_setters() {
        let check = |words: &[u32]| {
            let mut bytes = [0; 20];
            for (dst, word) in bytes.chunks_exact_mut(4).zip(words) {
                dst.copy_from_slice(&word.to_be_bytes());
            }
            classify(CellPpu, &bytes[..words.len() * 4])
        };
        let blr = 0x4e80_0020;
        let nop = 0x6000_0000;
        let cror = 0x4e10_8382;
        assert_eq!(
            check(&[nop, cror, 0x8063_00d8, blr]),
            Some(Shape {
                kind: "load",
                width: 4,
                value: 0xd8
            })
        );
        assert_eq!(
            check(&[0x3063_00c0, blr]),
            Some(Shape {
                kind: "address",
                width: 4,
                value: 0xc0
            })
        );
        assert_eq!(
            check(&[nop, cror, 0x3880_0001, 0x9883_005d, blr]),
            Some(Shape {
                kind: "store",
                width: 1,
                value: 0x5d
            })
        );
        assert_eq!(check(&[nop, cror ^ 0x800, 0x8063_00d8, blr]), None);
        assert_eq!(check(&[nop, cror, 0x4bff_fff8]), None);
        assert_eq!(check(&[0x3880_0001, 0x9863_005d, blr]), None);
        assert_eq!(check(&[0x3880_0001, 0x9883_005d]), None);
        assert_eq!(check(&[0x3061_00c0, blr]), None);
    }

    #[test]
    fn matching_fields_across_abis() {
        for (abi, getter, setter) in [
            (
                CellPpu,
                &[0x80, 0x63, 0xff, 0xfc, 0x4e, 0x80, 0, 0x20][..],
                &[0x90, 0x83, 0xff, 0xfc, 0x4e, 0x80, 0, 0x20][..],
            ),
            (
                Win32,
                &[0x8b, 0x41, 0xfc, 0xc3],
                &[0x8b, 0x44, 0x24, 4, 0x89, 0x41, 0xfc, 0xc2, 4, 0],
            ),
            (
                Win64,
                &[0x8b, 0x41, 0xfc, 0xc3, 0xcc],
                &[0x89, 0x51, 0xfc, 0xc3],
            ),
        ] {
            for (kind, bytes) in [("load", getter), ("store", setter)] {
                assert_eq!(
                    classify(abi, bytes),
                    Some(Shape {
                        kind,
                        width: 4,
                        value: -4
                    })
                );
            }
        }
    }

    #[test]
    fn result_width_and_signed_values() {
        for (abi, bytes, kind, width, value) in [
            (
                CellPpu,
                &[0xe8, 0x63, 0xff, 0xfa, 0x4e, 0x80, 0, 0x20][..],
                "load",
                4,
                -8,
            ),
            (
                CellPpu,
                &[0x38, 0x63, 0, 16, 0x4e, 0x80, 0, 0x20],
                "address",
                4,
                16,
            ),
            (
                CellPpu,
                &[0x38, 0x60, 0xff, 0xff, 0x4e, 0x80, 0, 0x20],
                "constant",
                4,
                -1,
            ),
            (Win32, &[0x0f, 0xb6, 0x41, 8, 0xc3], "load", 1, 8),
            (Win64, &[0xf2, 0x0f, 0x11, 0x49, 8, 0xc3], "store", 8, 8),
            (Win64, &[0x48, 0x8d, 0x41, 16, 0xc3], "address", 8, 16),
            (Win64, &[0x33, 0xc0, 0xc3], "constant", 4, 0),
            (
                Win32,
                &[0xb8, 0xff, 0xff, 0xff, 0xff, 0xc3],
                "constant",
                4,
                -1,
            ),
            (Win32, &[0xeb, 0xf0], "tail", 0, 0),
            (Win64, &[0xe9, 8, 0, 0, 0], "tail", 0, 0),
            (CellPpu, &[0x48, 0, 0, 8], "tail", 0, 0),
        ] {
            assert_eq!(classify(abi, bytes), Some(Shape { kind, width, value }));
        }
    }

    #[test]
    fn rejects_wrong_data_flow_and_incomplete_sequences() {
        for (abi, bytes) in [
            (CellPpu, &[0x80, 0x61, 0, 4, 0x4e, 0x80, 0, 0x20][..]), // stack
            (CellPpu, &[0x80, 0x83, 0, 4, 0x4e, 0x80, 0, 0x20]),     // wrong result
            (CellPpu, &[0xe8, 0x63, 0, 5, 0x4e, 0x80, 0, 0x20]),     // update
            (CellPpu, &[0x38, 0x60, 0, 1, 0x4e, 0x80, 0]),
            (CellPpu, &[0x48, 0, 0, 9]), // bl
            (Win32, &[0x8b, 0x44, 0x24, 4, 0xc3]),
            (Win32, &[0x8b, 0x44, 0x24, 4, 0x89, 0x11, 0xc2, 4, 0]), // unrelated edx
            (Win32, &[0x89, 0x11, 0xc3]),
            (Win64, &[0x8b, 0x04, 0x51, 0xc3]), // indexed
            (Win64, &[0x65, 0x8b, 1, 0xc3]),    // gs
            (Win64, &[0x8b, 0x11, 0xc3]),
            (Win64, &[0x8b, 1, 0x90, 0xc3]),
            (Win64, &[0xff, 0xe0]), // indirect
            (Win64, &[0xeb, 0xfe]), // self
            (Win64, &[0xe9, 1, 2]),
        ] {
            assert_eq!(classify(abi, bytes), None, "{abi:?}: {bytes:x?}");
        }
    }
}
