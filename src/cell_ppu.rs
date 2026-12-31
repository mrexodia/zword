//! Big-endian PowerPC 2.02 instruction decoding for the Cell OS PPU.
//!
//! Encodings follow the Power ISA instruction forms and IBM's PowerPC
//! instruction reference. Unrecognized words do not get a fallthrough edge.

use iced_x86::FlowControl;

use crate::cell_decode::Decoded;

mod ir;
pub(crate) use ir::lift_record;

const WORD_BYTES: usize = 4;

#[derive(Clone, Copy)]
pub(crate) struct Word(pub(crate) u32);

impl Word {
    pub(crate) fn primary(self) -> u32 {
        self.0 >> 26
    }

    pub(crate) fn rt(self) -> u32 {
        (self.0 >> 21) & 31
    }

    pub(crate) fn ra(self) -> u32 {
        (self.0 >> 16) & 31
    }

    fn rb(self) -> u32 {
        (self.0 >> 11) & 31
    }

    fn xo(self) -> u32 {
        (self.0 >> 1) & 1023
    }

    pub(crate) fn signed(self) -> i16 {
        self.0 as i16
    }

    fn unsigned(self) -> u16 {
        self.0 as u16
    }

    fn record(self) -> &'static str {
        if self.lk() { "." } else { "" }
    }

    pub(crate) fn lk(self) -> bool {
        self.0 & 1 != 0
    }

    fn aa(self) -> bool {
        self.0 & 2 != 0
    }

    fn bf(self) -> u32 {
        (self.0 >> 23) & 7
    }

    fn l(self) -> bool {
        self.0 & (1 << 21) != 0
    }

    fn special_register(self) -> u32 {
        self.ra() | (self.rb() << 5)
    }

    fn address_base(self) -> String {
        if self.ra() == 0 {
            "0".to_owned()
        } else {
            format!("r{}", self.ra())
        }
    }
}

/// Reports the next 4-byte instruction, if it is a recognized and valid form.
pub(crate) fn decode(address: u64, bytes: &[u8]) -> (Option<Decoded>, usize) {
    let Some(raw) = bytes.first_chunk::<WORD_BYTES>() else {
        return (None, bytes.len());
    };
    let decoded = address
        .is_multiple_of(WORD_BYTES as u64)
        .then(|| decode_word(address, Word(u32::from_be_bytes(*raw))))
        .flatten();
    (decoded, WORD_BYTES)
}

fn decode_word(address: u64, word: Word) -> Option<Decoded> {
    let rt = word.rt();
    let ra = word.ra();
    let signed = word.signed();
    let unsigned = word.unsigned();
    let next = |text| make(text, FlowControl::Next, None);
    let decoded = match word.primary() {
        2 | 3 => {
            let name = if word.primary() == 2 { "tdi" } else { "twi" };
            trap(format!("{name} {rt}, r{ra}, {signed}"), rt)
        }
        7 => next(format!("mulli r{rt}, r{ra}, {signed}")),
        8 => next(format!("subfic r{rt}, r{ra}, {signed}")),
        10 | 11 if word.0 & (1 << 22) == 0 => {
            let width = if word.l() { 'd' } else { 'w' };
            let bf = word.bf();
            let text = if word.primary() == 10 {
                format!("cmpl{width}i cr{bf}, r{ra}, {unsigned}")
            } else {
                format!("cmp{width}i cr{bf}, r{ra}, {signed}")
            };
            next(text)
        }
        12 => next(format!("addic r{rt}, r{ra}, {signed}")),
        13 => next(format!("addic. r{rt}, r{ra}, {signed}")),
        14 | 15 if ra == 0 => {
            let name = if word.primary() == 14 { "li" } else { "lis" };
            next(format!("{name} r{rt}, {signed}"))
        }
        14 => next(format!("addi r{rt}, r{ra}, {signed}")),
        15 => next(format!("addis r{rt}, r{ra}, {signed}")),
        16 => branch_conditional(address, word)?,
        17 if word.0 & !0x0000_0fe0 == 0x4400_0002 => {
            let level = (word.0 >> 5) & 127;
            let text = if level == 0 {
                "sc".to_owned()
            } else {
                format!("sc {level}")
            };
            make(text, FlowControl::Interrupt, None)
        }
        18 => branch_direct(address, word),
        19 => extended_branch(word)?,
        20 | 21 | 23 => next(rotate_word(word)),
        24 if word.0 == 0x6000_0000 => next("nop".to_owned()),
        24..=29 => {
            let mnemonics = ["ori", "oris", "xori", "xoris", "andi.", "andis."];
            let name = mnemonics[(word.primary() - 24) as usize];
            next(format!("{name} r{ra}, r{rt}, {unsigned}"))
        }
        30 => next(rotate_double(word)?),
        31 => extended_integer(word)?,
        32..=55 | 58 | 62 => next(memory(word)?),
        _ => return None,
    };
    Some(decoded)
}

fn make(text: String, flow: FlowControl, target: Option<u64>) -> Decoded {
    Decoded { text, flow, target }
}

fn trap(text: String, options: u32) -> Decoded {
    let flow = match options {
        0 => FlowControl::Next,
        31 => FlowControl::Exception,
        _ => FlowControl::ConditionalBranch,
    };
    make(text, flow, None)
}

fn branch_target(address: u64, word: Word, offset: i64) -> u64 {
    if word.aa() {
        offset as u64
    } else {
        address.wrapping_add_signed(offset)
    }
}

fn branch_direct(address: u64, word: Word) -> Decoded {
    // LI is 24 bits. Its low two implicit zero bits are part of the
    // sign-extended displacement, and AA uses the same signed field.
    let offset = i64::from(((word.0 << 6) as i32) >> 6) & !3;
    let target = branch_target(address, word, offset);
    let name = ["b", "bl", "ba", "bla"][(word.0 & 3) as usize];
    make(
        format!("{name} {target:#x}"),
        direct_flow(address, target, word),
        Some(target),
    )
}

fn direct_flow(address: u64, target: u64, word: Word) -> FlowControl {
    if word.lk() && target != address.wrapping_add(4) {
        FlowControl::Call
    } else {
        FlowControl::UnconditionalBranch
    }
}

fn valid_branch_option(bo: u32) -> bool {
    matches!(
        bo,
        0 | 2 | 4 | 6 | 7 | 8 | 10 | 12 | 14 | 15 | 16 | 18 | 20 | 24..=27
    )
}

fn unconditional(bo: u32) -> bool {
    bo == 20
}

fn branch_conditional(address: u64, word: Word) -> Option<Decoded> {
    let bo = word.rt();
    let bi = word.ra();
    if !valid_branch_option(bo) {
        return None;
    }
    let target = branch_target(address, word, i64::from(word.signed() & !3));
    let flow = if unconditional(bo) {
        direct_flow(address, target, word)
    } else {
        FlowControl::ConditionalBranch
    };
    let name = ["bc", "bcl", "bca", "bcla"][(word.0 & 3) as usize];
    let alias = if word.0 & 3 == 0 {
        match bo {
            4 => Some(("bf", true)),
            6 => Some(("bf-", true)),
            7 => Some(("bf+", true)),
            12 => Some(("bt", true)),
            14 => Some(("bt-", true)),
            15 => Some(("bt+", true)),
            16 if bi == 0 => Some(("bdnz", false)),
            18 if bi == 0 => Some(("bdz", false)),
            24 if bi == 0 => Some(("bdnz-", false)),
            25 if bi == 0 => Some(("bdnz+", false)),
            26 if bi == 0 => Some(("bdz-", false)),
            27 if bi == 0 => Some(("bdz+", false)),
            _ => None,
        }
    } else {
        None
    };
    let text = match alias {
        Some((alias, true)) => format!("{alias} {bi}, {target:#x}"),
        Some((alias, false)) => format!("{alias} {target:#x}"),
        None => format!("{name} {bo}, {bi}, {target:#x}"),
    };
    Some(make(text, flow, Some(target)))
}

fn extended_branch(word: Word) -> Option<Decoded> {
    let bo = word.rt();
    let bi = word.ra();
    let bh = word.rb();
    let next = |text| Some(make(text, FlowControl::Next, None));
    match word.xo() {
        16 | 528 => {
            let ctr = word.xo() == 528;
            if !valid_branch_option(bo) || bh > 3 || (ctr && bo & 4 == 0) {
                return None;
            }
            let (name, flow) = match word.0 {
                0x4e80_0020 => ("blr", FlowControl::Return),
                0x4e80_0420 => ("bctr", FlowControl::IndirectBranch),
                0x4e80_0421 => ("bctrl", FlowControl::IndirectCall),
                _ => {
                    let name = match (ctr, word.lk()) {
                        (false, false) => "bclr",
                        (false, true) => "bclrl",
                        (true, false) => "bcctr",
                        (true, true) => "bcctrl",
                    };
                    let text = if bh == 0 {
                        format!("{name} {bo}, {bi}")
                    } else {
                        format!("{name} {bo}, {bi}, {bh}")
                    };
                    let flow = if word.lk() {
                        FlowControl::IndirectCall
                    } else if unconditional(bo) {
                        FlowControl::IndirectBranch
                    } else {
                        FlowControl::ConditionalBranch
                    };
                    return Some(make(text, flow, None));
                }
            };
            Some(make(name.to_owned(), flow, None))
        }
        0 if word.0 & 0x0063_f801 == 0 => {
            next(format!("mcrf cr{}, cr{}", word.bf(), (word.0 >> 18) & 7))
        }
        150 if word.0 == 0x4c00_012c => next("isync".to_owned()),
        xo if !word.lk() => {
            let name = match xo {
                33 => "crnor",
                129 => "crandc",
                193 => "crxor",
                225 => "crnand",
                257 => "crand",
                289 => "creqv",
                417 => "crorc",
                449 => "cror",
                _ => return None,
            };
            next(format!("{name} {bo}, {bi}, {bh}"))
        }
        _ => None,
    }
}

fn rotate_word(word: Word) -> String {
    let rs = word.rt();
    let ra = word.ra();
    let shift = word.rb();
    let start = (word.0 >> 6) & 31;
    let end = (word.0 >> 1) & 31;
    let rc = word.record();
    match word.primary() {
        20 => format!("rlwimi{rc} r{ra}, r{rs}, {shift}, {start}, {end}"),
        23 if start == 0 && end == 31 => format!("rotlw{rc} r{ra}, r{rs}, r{shift}"),
        23 => format!("rlwnm{rc} r{ra}, r{rs}, r{shift}, {start}, {end}"),
        21 if start == 0 && end == 31 => format!("rotlwi{rc} r{ra}, r{rs}, {shift}"),
        21 if start == 0 && end + shift == 31 => format!("slwi{rc} r{ra}, r{rs}, {shift}"),
        21 if end == 31 && shift + start == 32 => format!("srwi{rc} r{ra}, r{rs}, {start}"),
        21 if end == 31 && shift == 0 => format!("clrlwi{rc} r{ra}, r{rs}, {start}"),
        21 => format!("rlwinm{rc} r{ra}, r{rs}, {shift}, {start}, {end}"),
        _ => unreachable!("word rotate dispatch"),
    }
}

fn rotate_double(word: Word) -> Option<String> {
    let rs = word.rt();
    let ra = word.ra();
    let sh = word.rb() | ((word.0 & 2) << 4);
    let mask = ((word.0 >> 6) & 31) | (word.0 & 32);
    let rc = word.record();
    let text = match (word.0 >> 2) & 7 {
        0 if sh == 0 => format!("clrldi{rc} r{ra}, r{rs}, {mask}"),
        0 => format!("rldicl{rc} r{ra}, r{rs}, {sh}, {mask}"),
        1 if mask + sh == 63 => format!("sldi{rc} r{ra}, r{rs}, {sh}"),
        1 => format!("rldicr{rc} r{ra}, r{rs}, {sh}, {mask}"),
        2 => format!("rldic{rc} r{ra}, r{rs}, {sh}, {mask}"),
        3 => format!("rldimi{rc} r{ra}, r{rs}, {sh}, {mask}"),
        4 => {
            let name = if word.0 & 2 == 0 { "rldcl" } else { "rldcr" };
            format!("{name}{rc} r{ra}, r{rs}, r{}, {mask}", word.rb())
        }
        _ => return None,
    };
    Some(text)
}

fn memory(word: Word) -> Option<String> {
    let rt = word.rt();
    let ra = word.ra();
    let opcode = word.primary();
    let (name, displacement) = match opcode {
        32..=55 => {
            let d_names = [
                "lwz", "lwzu", "lbz", "lbzu", "stw", "stwu", "stb", "stbu", "lhz", "lhzu", "lha",
                "lhau", "sth", "sthu", "lmw", "stmw", "lfs", "lfsu", "lfd", "lfdu", "stfs",
                "stfsu", "stfd", "stfdu",
            ];
            let uses_update = opcode != 47 && opcode & 1 != 0;
            let loads_gpr = matches!(opcode, 33 | 35 | 41 | 43);
            if uses_update && (ra == 0 || (loads_gpr && ra == rt)) {
                return None;
            }
            if opcode == 46 && ra != 0 && ra >= rt {
                return None;
            }
            (d_names[(opcode - 32) as usize], word.signed())
        }
        58 | 62 => {
            let name = match (opcode, word.0 & 3) {
                (58, 0) => "ld",
                (58, 1) if ra != 0 && ra != rt => "ldu",
                (58, 2) => "lwa",
                (62, 0) => "std",
                (62, 1) if ra != 0 => "stdu",
                _ => return None,
            };
            (name, word.signed() & !3)
        }
        _ => return None,
    };
    let reg = if (48..=55).contains(&opcode) {
        'f'
    } else {
        'r'
    };
    Some(format!(
        "{name} {reg}{rt}, {displacement}({})",
        word.address_base()
    ))
}

fn extended_integer(word: Word) -> Option<Decoded> {
    let rt = word.rt();
    let ra = word.ra();
    let rb = word.rb();
    let rc = word.record();
    let xo = word.xo();
    let text = match xo {
        4 | 68 if !word.lk() => {
            let name = if xo == 4 { "tw" } else { "td" };
            let text = if word.0 == 0x7fe0_0008 {
                "trap".to_owned()
            } else {
                format!("{name} {rt}, r{ra}, r{rb}")
            };
            return Some(trap(text, rt));
        }
        0 | 32 if !word.lk() && word.0 & (1 << 22) == 0 => {
            let name = if xo == 0 { "cmp" } else { "cmpl" };
            let width = if word.l() { 'd' } else { 'w' };
            format!("{name}{width} cr{}, r{ra}, r{rb}", word.bf())
        }
        19 if !word.lk() => {
            let mask = (word.0 >> 12) & 255;
            match (word.0 & (1 << 20) != 0, word.0 & (1 << 11) == 0) {
                (false, true) if mask == 0 => format!("mfcr r{rt}"),
                (true, true) if mask.count_ones() == 1 => format!("mfocrf r{rt}, {mask}"),
                _ => return None,
            }
        }
        144 if !word.lk() && word.0 & (1 << 11) == 0 => {
            let mask = (word.0 >> 12) & 255;
            let name = if word.0 & (1 << 20) == 0 {
                "mtcrf"
            } else if mask.count_ones() == 1 {
                "mtocrf"
            } else {
                return None;
            };
            format!("{name} {mask}, r{rt}")
        }
        339 | 371 | 467 if !word.lk() => special_register_text(word)?,
        24 | 27 | 28 | 60 | 124 | 284 | 316 | 412 | 444 | 476 | 536 | 539 | 792 | 794 => {
            let name = match xo {
                24 => "slw",
                27 => "sld",
                28 => "and",
                60 => "andc",
                124 if rt == rb => {
                    return Some(make(
                        format!("not{rc} r{ra}, r{rt}"),
                        FlowControl::Next,
                        None,
                    ));
                }
                124 => "nor",
                284 => "eqv",
                316 => "xor",
                412 => "orc",
                444 if rt == rb => {
                    return Some(make(
                        format!("mr{rc} r{ra}, r{rt}"),
                        FlowControl::Next,
                        None,
                    ));
                }
                444 => "or",
                476 => "nand",
                536 => "srw",
                539 => "srd",
                792 => "sraw",
                794 => "srad",
                _ => unreachable!("logical operation dispatch"),
            };
            format!("{name}{rc} r{ra}, r{rt}, r{rb}")
        }
        26 | 58 | 922 | 954 | 986 if rb == 0 => {
            let name = match xo {
                26 => "cntlzw",
                58 => "cntlzd",
                922 => "extsh",
                954 => "extsb",
                _ => "extsw",
            };
            format!("{name}{rc} r{ra}, r{rt}")
        }
        824 => format!("srawi{rc} r{ra}, r{rt}, {rb}"),
        826 | 827 => {
            let shift = rb | ((xo & 1) << 5);
            format!("sradi{rc} r{ra}, r{rt}, {shift}")
        }
        278 if !word.lk() => {
            let base = word.address_base();
            if rt == 0 {
                format!("dcbt {base}, r{rb}")
            } else {
                format!("dcbt {base}, r{rb}, {rt}")
            }
        }
        xo if !word.lk() && indexed_memory_name(xo).is_some() => indexed_memory(word)?,
        _ => arithmetic_extended(word)?,
    };
    Some(make(text, FlowControl::Next, None))
}

fn special_register_text(word: Word) -> Option<String> {
    let index = word.special_register();
    let register = word.rt();
    let text = match (word.xo(), index) {
        (339, 1) => format!("mfxer r{register}"),
        (339, 8) => format!("mflr r{register}"),
        (339, 9) => format!("mfctr r{register}"),
        (339, _) => format!("mfspr r{register}, {index}"),
        (371, 268 | 269) => format!("mftb r{register}, {index}"),
        (467, 1) => format!("mtxer r{register}"),
        (467, 8) => format!("mtlr r{register}"),
        (467, 9) => format!("mtctr r{register}"),
        (467, _) => format!("mtspr {index}, r{register}"),
        _ => return None,
    };
    Some(text)
}

fn indexed_memory_name(xo: u32) -> Option<(&'static str, bool, bool)> {
    Some(match xo {
        21 => ("ldx", false, false),
        23 => ("lwzx", false, false),
        53 => ("ldux", true, true),
        55 => ("lwzux", true, true),
        87 => ("lbzx", false, false),
        119 => ("lbzux", true, true),
        149 => ("stdx", false, false),
        151 => ("stwx", false, false),
        181 => ("stdux", true, false),
        183 => ("stwux", true, false),
        215 => ("stbx", false, false),
        247 => ("stbux", true, false),
        279 => ("lhzx", false, false),
        311 => ("lhzux", true, true),
        341 => ("lwax", false, false),
        343 => ("lhax", false, false),
        373 => ("lwaux", true, true),
        375 => ("lhaux", true, true),
        407 => ("sthx", false, false),
        439 => ("sthux", true, false),
        _ => return None,
    })
}

fn indexed_memory(word: Word) -> Option<String> {
    let (name, update, load) = indexed_memory_name(word.xo())?;
    let rt = word.rt();
    let ra = word.ra();
    if update && (ra == 0 || (load && ra == rt)) {
        return None;
    }
    Some(format!(
        "{name} r{rt}, {}, r{}",
        word.address_base(),
        word.rb()
    ))
}

fn arithmetic_extended(word: Word) -> Option<String> {
    // XO-form integer arithmetic gives OE its own field. Do not erase that
    // bit from X-form comparisons, register operations, or memory encodings.
    let xo = word.xo() & 511;
    let oe = if word.xo() & 512 != 0 { "o" } else { "" };
    let (name, unary) = match xo {
        8 => ("subfc", false),
        10 => ("addc", false),
        40 => ("sub", false),
        104 => ("neg", true),
        136 => ("subfe", false),
        138 => ("adde", false),
        200 => ("subfze", true),
        202 => ("addze", true),
        232 => ("subfme", true),
        233 => ("mulld", false),
        234 => ("addme", true),
        235 => ("mullw", false),
        266 => ("add", false),
        457 => ("divdu", false),
        459 => ("divwu", false),
        489 => ("divd", false),
        491 => ("divw", false),
        _ => return None,
    };
    let rt = word.rt();
    let ra = word.ra();
    let rb = word.rb();
    let rc = word.record();
    if unary {
        return (rb == 0).then(|| format!("{name}{oe}{rc} r{rt}, r{ra}"));
    }
    let (left, right) = if xo == 40 { (rb, ra) } else { (ra, rb) };
    Some(format!("{name}{oe}{rc} r{rt}, r{left}, r{right}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(address: u64, word: u32) -> Decoded {
        decode(address, &word.to_be_bytes()).0.unwrap()
    }

    #[test]
    fn preserves_signed_branches_indirect_paths_and_pc_link_idiom() {
        let call = known(0x10248, 0x4800_0109);
        assert_eq!(call.flow, FlowControl::Call);
        assert_eq!(call.target, Some(0x10350));
        let back = known(0x10314, 0x4bff_ff80);
        assert_eq!(back.flow, FlowControl::UnconditionalBranch);
        assert_eq!(back.target, Some(0x10294));
        assert_eq!(known(0x1000, 0x4bff_fffe).target, Some(u64::MAX - 3));
        assert_eq!(
            known(0x10300, 0x4800_0005).flow,
            FlowControl::UnconditionalBranch
        );
        let conditional = known(0x103d4, 0x409c_ffe0);
        assert_eq!(conditional.flow, FlowControl::ConditionalBranch);
        assert_eq!(conditional.target, Some(0x103b4));
        let conditional_link_register = known(0x104a0, 0x4d82_0020);
        assert_eq!(
            conditional_link_register.flow,
            FlowControl::ConditionalBranch
        );
        assert_eq!(conditional_link_register.target, None);
        assert_eq!(known(0x10228, 0x4e80_0020).flow, FlowControl::Return);
        assert_eq!(known(0x10300, 0x4e80_0421).flow, FlowControl::IndirectCall);
    }

    #[test]
    fn rejects_reserved_and_misaligned_words_and_keeps_original_operand_roles() {
        for invalid in [0, 0x4e00_0420_u32, 0xe801_0083, 0xe821_0081, 0x7c60_0041] {
            let (result, len) = decode(0x1000, &invalid.to_be_bytes());
            assert!(result.is_none(), "accepted {invalid:08x}");
            assert_eq!(len, 4);
        }
        assert!(decode(0x1001, &0x6000_0000_u32.to_be_bytes()).0.is_none());
        assert!(decode(0x1000, &[0x44, 0, 0]).0.is_none());
        assert_eq!(known(0x1023c, 0xf821_ff91).text, "stdu r1, -112(r1)");
        assert_eq!(known(0x10220, 0x7c08_03a6).text, "mtlr r0");
        assert_eq!(known(0x10200, 0x7d23_ee14).text, "addo r9, r3, r29");
    }
}
