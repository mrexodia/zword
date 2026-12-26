use iced_x86::FlowControl;
use std::{fs::File, io::Read, path::Path};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CellIsa {
    Ppu,
    Spu,
}

pub(crate) struct Decoded {
    pub text: String,
    pub flow: FlowControl,
    pub target: Option<u64>,
}

impl CellIsa {
    pub(crate) fn architecture(self) -> &'static str {
        match self {
            Self::Ppu => "cell_ppu",
            Self::Spu => "cell_spu",
        }
    }

    pub(crate) fn for_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            "cell_ppu" => Some(Self::Ppu),
            "cell_spu" => Some(Self::Spu),
            _ => None,
        }
    }

    pub(crate) fn for_elf_header(header: &[u8]) -> Option<Self> {
        let kind = header.get(16..24)?;
        if header.starts_with(b"\x7fELF\x02\x02\x01\x66\x00") && kind == [0, 2, 0, 21, 0, 0, 0, 1] {
            return Some(Self::Ppu);
        }
        if header.starts_with(b"\x7fELF\x01\x02\x01\x00\x00")
            && kind == [0, 2, 0, 23, 0, 0, 0, 1]
            && header.get(36..40)? == [0; 4]
        {
            return Some(Self::Spu);
        }
        None
    }

    pub(crate) fn address_space_end(self) -> u64 {
        match self {
            Self::Ppu => 1 << 32,
            Self::Spu => 1 << 18,
        }
    }

    pub(crate) fn for_elf_file(path: &Path) -> Option<Self> {
        let mut header = [0; 40];
        File::open(path).ok()?.read_exact(&mut header).ok()?;
        Self::for_elf_header(&header)
    }

    pub(crate) fn decode(self, address: u64, bytes: &[u8]) -> (Option<Decoded>, usize) {
        match self {
            Self::Ppu => {
                let (insn, len) =
                    crate::power::decode(crate::power::Variant::CellPpu, address, bytes);
                let decoded = insn.map(|insn| Decoded {
                    text: insn.to_string(),
                    flow: crate::power::flow_control(insn.flow),
                    target: insn.target,
                });
                (decoded, len)
            }
            Self::Spu => crate::cell_spu::decode(address, bytes),
        }
    }
}
