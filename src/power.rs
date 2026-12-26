//! PowerPC ELF images: 32-bit big-endian (`ppc`), 64-bit big-endian
//! (`ppc64`, ELFv1 or ELFv2) and 64-bit little-endian (`ppc64le`, ELFv2).
//!
//! The decoder (`decode.rs`) is a pure function of the instruction words.
//! This module reads the words in the image's byte order, maps decoder flow
//! to the analysis' control-flow kinds, and recognizes linker call stubs.
//! Cell OS executables (`cell_ppu`) have their own module and profiles.

use iced_x86::FlowControl;

#[path = "power/decode.rs"]
pub(crate) mod decode;
#[path = "power/espresso.rs"]
pub(crate) mod espresso;

pub(crate) use decode::{Flow, Insn, Op};

pub(crate) const PPC32_ARCHITECTURE: &str = "ppc";
/// The Wii U's Espresso, a PowerPC 750 with paired singles: 32-bit code
/// like `ppc`, with its own opcode 4 and 56 to 61 instructions
/// (`espresso.rs`). Only a Cafe OS file (`wiiu_rpx`) has this architecture.
pub(crate) const ESPRESSO_ARCHITECTURE: &str = "ppc_espresso";
pub(crate) const PPC64_ARCHITECTURE: &str = "ppc64";
pub(crate) const PPC64LE_ARCHITECTURE: &str = "ppc64le";
pub(crate) const CELL_PPU_ARCHITECTURE: &str = "cell_ppu";
/// ELF `e_machine` values.
pub(crate) const EM_PPC: u16 = 20;
pub(crate) const EM_PPC64: u16 = 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Variant {
    /// 32-bit big-endian, System V PowerPC ABI.
    Ppc32,
    /// 32-bit big-endian with the paired-single instructions of the
    /// PowerPC 750CL family.
    Espresso,
    /// 64-bit big-endian.
    Ppc64,
    /// 64-bit little-endian, ELFv2.
    Ppc64Le,
    /// PlayStation 3 Cell OS PPU: 64-bit big-endian PowerPC ISA with a 32-bit
    /// address space and ILP32 pointer/data model.
    CellPpu,
}

impl Variant {
    pub(crate) fn for_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            PPC32_ARCHITECTURE => Some(Self::Ppc32),
            ESPRESSO_ARCHITECTURE => Some(Self::Espresso),
            PPC64_ARCHITECTURE => Some(Self::Ppc64),
            PPC64LE_ARCHITECTURE => Some(Self::Ppc64Le),
            CELL_PPU_ARCHITECTURE => Some(Self::CellPpu),
            _ => None,
        }
    }

    /// The architecture name of a supported ELF header: machine, class
    /// (1 = 32-bit, 2 = 64-bit) and data encoding (1 = little-endian).
    pub(crate) fn for_elf(machine: u16, class: u8, endian: u8) -> Option<Self> {
        match (machine, class, endian) {
            (EM_PPC, 1, 2) => Some(Self::Ppc32),
            (EM_PPC64, 2, 2) => Some(Self::Ppc64),
            (EM_PPC64, 2, 1) => Some(Self::Ppc64Le),
            _ => None,
        }
    }

    /// Recognize a PowerPC ELF header (at least 20 bytes). Cell OS images
    /// (OSABI 0x66) are not this variant.
    pub(crate) fn for_elf_header(header: &[u8]) -> Option<Self> {
        if header.len() < 20 || !header.starts_with(b"\x7fELF") || header[7] == 0x66 {
            return None;
        }
        if crate::wiiu_rpx::is_rpx(header) {
            return Some(Self::Espresso);
        }
        let machine = if header[5] == 1 {
            u16::from_le_bytes([header[18], header[19]])
        } else {
            u16::from_be_bytes([header[18], header[19]])
        };
        Self::for_elf(machine, header[4], header[5])
    }

    /// [`Self::for_elf_header`] of the image `file`, which also knows the
    /// image zword lays out from a Wii U RPX/RPL: its header alone does not
    /// say so. Nothing is read of any other file.
    pub(crate) fn for_elf_image(
        header: &[u8],
        file: &mut (impl std::io::Read + std::io::Seek),
    ) -> Option<Self> {
        match Self::for_elf_header(header) {
            Some(Self::Ppc32) if crate::wiiu_rpx::is_laid_out(header, file) => Some(Self::Espresso),
            variant => variant,
        }
    }

    pub(crate) const fn architecture(self) -> &'static str {
        match self {
            Self::Ppc32 => PPC32_ARCHITECTURE,
            Self::Espresso => ESPRESSO_ARCHITECTURE,
            Self::Ppc64 => PPC64_ARCHITECTURE,
            Self::Ppc64Le => PPC64LE_ARCHITECTURE,
            Self::CellPpu => CELL_PPU_ARCHITECTURE,
        }
    }

    pub(crate) const fn wide(self) -> bool {
        !matches!(self, Self::Ppc32 | Self::Espresso)
    }

    pub(crate) const fn little_endian(self) -> bool {
        matches!(self, Self::Ppc64Le)
    }

    /// One past the highest address.
    pub(crate) const fn address_space_end(self) -> u64 {
        match self {
            Self::Ppc32 | Self::Espresso | Self::CellPpu => 1 << 32,
            _ => u64::MAX,
        }
    }

    pub(crate) fn wrap(self, address: u64) -> u64 {
        match self {
            Self::Ppc32 | Self::Espresso | Self::CellPpu => address & 0xffff_ffff,
            _ => address,
        }
    }

    pub(crate) fn word(self, bytes: [u8; 4]) -> u32 {
        if self.little_endian() {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        }
    }
}

/// Decode the instruction at `address`. The length is 4, 8 for a Power10
/// prefixed instruction whose suffix is present, or the remaining length
/// when fewer than 4 bytes are left.
pub(crate) fn decode(variant: Variant, address: u64, bytes: &[u8]) -> (Option<Insn>, usize) {
    let Some(first) = bytes.first_chunk::<4>() else {
        return (None, bytes.len().max(1));
    };
    if !address.is_multiple_of(4) {
        return (None, 4);
    }
    let word = variant.word(*first);
    // A prefixed instruction must not cross a 64-byte boundary.
    let next = bytes
        .get(4..8)
        .filter(|_| address % 64 != 60)
        .map(|next| variant.word(next.try_into().expect("four bytes")));
    match decode_words(variant, word, next, address) {
        Some(mut instruction) => {
            if let Some(target) = instruction.target {
                instruction.target = Some(variant.wrap(target));
            }
            let len = usize::from(instruction.len);
            (Some(instruction), len)
        }
        None => (None, 4),
    }
}

/// Decode one instruction from its words. Espresso shares every encoding
/// with `ppc` but the opcodes that its paired-single unit uses.
pub(crate) fn decode_words(
    variant: Variant,
    word: u32,
    next: Option<u32>,
    address: u64,
) -> Option<Insn> {
    if variant == Variant::Espresso && espresso::owns(word) {
        return espresso::decode(word);
    }
    decode::decode(word, next, address, variant.wide())
}

pub(crate) fn flow_control(flow: Flow) -> FlowControl {
    match flow {
        Flow::Next => FlowControl::Next,
        Flow::Branch => FlowControl::UnconditionalBranch,
        Flow::Conditional => FlowControl::ConditionalBranch,
        // A conditional trap continues when its condition fails; the trap
        // itself stays an opaque effect of the instruction.
        Flow::ConditionalTrap => FlowControl::Next,
        Flow::Call => FlowControl::Call,
        Flow::IndirectBranch => FlowControl::IndirectBranch,
        Flow::IndirectCall => FlowControl::IndirectCall,
        Flow::Return => FlowControl::Return,
        Flow::Trap => FlowControl::Exception,
        // The kernel returns to the next instruction (as RISC-V `ecall`).
        Flow::Syscall => FlowControl::Next,
    }
}

/// A compact copy of one decode for the analysis' instruction stream; the
/// text is decoded again from the stored words.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Compact {
    pub address: u64,
    pub words: [u32; 2],
    pub len: u8,
    pub variant: Variant,
    /// The bytes held at least one whole word.
    pub complete: bool,
    pub decoded: bool,
    flow: FlowControl,
    pub target: Option<u64>,
}

impl Compact {
    pub(crate) fn decode(variant: Variant, address: u64, bytes: &[u8]) -> Self {
        let (decoded, len) = decode(variant, address, bytes);
        let len = len.clamp(1, bytes.len().max(1));
        let mut words = [0; 2];
        for (index, chunk) in bytes.chunks_exact(4).take(len / 4).enumerate() {
            words[index] = variant.word(chunk.try_into().expect("four bytes"));
        }
        Self {
            address,
            words,
            len: len as u8,
            variant,
            complete: bytes.len() >= 4,
            decoded: decoded.is_some(),
            flow: decoded.map_or(FlowControl::Next, |i| flow_control(i.flow)),
            target: decoded.and_then(|i| i.target),
        }
    }

    pub(crate) fn flow(&self) -> Option<FlowControl> {
        self.decoded.then_some(self.flow)
    }

    pub(crate) fn unknown_flow(&self) -> bool {
        !self.decoded && self.complete
    }

    pub(crate) fn next_ip(&self, address: u64) -> u64 {
        self.variant.wrap(address.wrapping_add(u64::from(self.len)))
    }

    pub(crate) fn instruction(&self) -> Option<Insn> {
        if !self.decoded {
            return None;
        }
        let next = (self.len == 8).then_some(self.words[1]);
        decode_words(self.variant, self.words[0], next, self.address)
    }

    pub(crate) fn text(&self) -> String {
        match self.instruction() {
            Some(instruction) => instruction.to_string(),
            None if self.complete => format!("unrecognized {} word", self.variant.architecture()),
            None => format!("truncated {} word", self.variant.architecture()),
        }
    }
}

/// `bcl 20,31,$+4`: a branch that always goes to the next instruction and
/// leaves its address in the link register, and that a processor does not take
/// for a call.
pub(crate) const BCL_NEXT: u32 = 0x429f_0005;
/// `bl .+4`, with which Clang's code reads its own address. It is also the call
/// of a function laid out right behind it, where one is declared there.
pub(crate) const BL_NEXT: u32 = 0x4800_0005;

/// Whether two words are an ELFv2 global entry's TOC setup from r12:
/// `addis r2,r12,hi ; addi r2,r2,lo`, or the large-model
/// `ld r2,-8(r12) ; add r2,r2,r12`. A call through the local entry point
/// lands right after them.
pub(crate) fn is_global_entry_setup(words: [u32; 2]) -> bool {
    (words[0] & 0xffff_0000 == 0x3c4c_0000 && words[1] & 0xffff_0000 == 0x3842_0000)
        || words == [0xe84c_fff8, 0x7c42_6214]
}

/// The TOC pointer an ELFv2 function that starts at `entry` with `words` puts
/// into r2: r12 holds the address of the global entry point there. Only the
/// form that computes it from constants (see [`is_global_entry_setup`]).
pub(crate) fn toc_set_at_entry(entry: u64, words: [u32; 2]) -> Option<u64> {
    let constants = words[0] >> 16 == 0x3c4c && words[1] >> 16 == 0x3842;
    let half = |word: u32| i64::from(word as u16 as i16);
    constants.then(|| {
        entry
            .wrapping_add_signed(half(words[0]) << 16)
            .wrapping_add_signed(half(words[1]))
    })
}

/// For 64-bit code: the global entry point of a function whose local entry
/// point is `target`, when the two words before `target` are the TOC setup
/// (`before` holds those 8 bytes in file order). Inferred from the code
/// pattern the ELFv2 ABI prescribes.
pub(crate) fn global_entry(variant: Variant, target: u64, before: &[u8]) -> Option<u64> {
    if !variant.wide() || before.len() != 8 || target < 8 {
        return None;
    }
    let words = [
        variant.word(before[..4].try_into().ok()?),
        variant.word(before[4..].try_into().ok()?),
    ];
    is_global_entry_setup(words).then(|| target - 8)
}

/// A call target in `image`, moved from an ELFv2 local entry point to its
/// global entry point when the TOC setup precedes it (see
/// [`global_entry`]); any other target is returned as is.
pub(crate) fn call_target(image: &crate::image::Image, variant: Variant, target: u64) -> u64 {
    if !variant.wide() || image.is_power_elfv1() || target < 8 {
        return target;
    }
    image
        .read_code(target - 8, 8)
        .ok()
        .and_then(|bytes| global_entry(variant, target, &bytes))
        .unwrap_or(target)
}

/// The instruction words of a record's hex bytes (file order), for the
/// lifter and scanners.
pub(crate) fn record_words(variant: Variant, hex: &str) -> Option<(u32, Option<u32>)> {
    let mut raw = [0_u8; 8];
    let len = crate::ir::decode_hex_into(hex, &mut raw)?;
    match len {
        4 => Some((variant.word(raw[..4].try_into().ok()?), None)),
        8 => Some((
            variant.word(raw[..4].try_into().ok()?),
            Some(variant.word(raw[4..8].try_into().ok()?)),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_words_in_each_byte_order() {
        let be = 0x3884_ffff_u32.to_be_bytes();
        let le = 0x3884_ffff_u32.to_le_bytes();
        let (a, len) = decode(Variant::Ppc64, 0x1000, &be);
        assert_eq!(len, 4);
        assert_eq!(a.unwrap().to_string(), "addi r4, r4, -1");
        let (b, _) = decode(Variant::Ppc64Le, 0x1000, &le);
        assert_eq!(b.unwrap().to_string(), "addi r4, r4, -1");
        assert!(decode(Variant::Ppc32, 0x1002, &be).0.is_none());
        assert_eq!(decode(Variant::Ppc32, 0x1000, &be[..2]).1, 2);
    }

    #[test]
    fn prefixed_instructions_take_eight_bytes_and_respect_the_boundary() {
        let mut bytes = Vec::new();
        bytes.extend(0x0600_aaaa_u32.to_le_bytes());
        bytes.extend(0x38c0_aaaa_u32.to_le_bytes());
        let (i, len) = decode(Variant::Ppc64Le, 0x1000, &bytes);
        assert_eq!(len, 8);
        assert_eq!(i.unwrap().mnemonic, "pli");
        // At offset 60 of a 64-byte block the suffix would cross it.
        assert!(decode(Variant::Ppc64Le, 0x103c, &bytes).0.is_none());
        let compact = Compact::decode(Variant::Ppc64Le, 0x1000, &bytes);
        assert_eq!(compact.len, 8);
        assert_eq!(compact.text(), "pli r6, 2863311530");
    }

    #[test]
    fn recognizes_headers() {
        let mut header = [0_u8; 20];
        header[..4].copy_from_slice(b"\x7fELF");
        header[4] = 2;
        header[5] = 1;
        header[18] = 21;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc64Le));
        header[5] = 2;
        header[18] = 0;
        header[19] = 21;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc64));
        header[7] = 0x66;
        assert_eq!(Variant::for_elf_header(&header), None);
        header[7] = 0;
        header[4] = 1;
        header[19] = 20;
        assert_eq!(Variant::for_elf_header(&header), Some(Variant::Ppc32));
        header[5] = 1;
        assert_eq!(Variant::for_elf_header(&header), None);
    }

    #[test]
    fn the_toc_pointer_of_a_global_entry_is_a_constant() {
        let toc = |words| toc_set_at_entry(0xc280, words);
        assert_eq!(toc([0x3c4c_0007, 0x3842_bc80]), Some(0x7_7f00));
        // The large model loads the distance; `li r2,5` sets another value.
        assert_eq!(toc([0xe84c_fff8, 0x7c42_6214]), None);
        assert_eq!(toc([0x3840_0005, 0x3842_bc80]), None);
    }

    #[test]
    fn maps_local_entry_points_to_global_entries() {
        // addis r2,r12,2 ; addi r2,r2,-27152 before 0x1010_02e8.
        let before: Vec<u8> = [0x3c4c_0002_u32, 0x3842_95f0]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        assert_eq!(
            global_entry(Variant::Ppc64Le, 0x1001_02e8, &before),
            Some(0x1001_02e0)
        );
        // Other words, or 32-bit code, keep the target.
        assert_eq!(global_entry(Variant::Ppc64Le, 0x1001_02e8, &[0; 8]), None);
        assert_eq!(global_entry(Variant::Ppc32, 0x1001_02e8, &before), None);
    }
}
