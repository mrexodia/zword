//! Function entries from modern Go runtime tables.
//!
//! The Go linker writes one PC/record-offset pair per function, then a
//! terminal PC and the variable-size runtime `_func` records.

use std::ops::Range;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

pub(crate) const MAX_TABLE_BYTES: usize = 16 * 1024 * 1024;
const HEADER_PREFIX_BYTES: usize = 8;
const ROW_BYTES: usize = 8;
const MAX_NAME_BYTES: usize = 512;
/// Total copied name bytes one table may allocate. Real Go binaries name
/// every function in a few MiB; a crafted table can otherwise duplicate one
/// 512-byte name once per row.
const MAX_TOTAL_NAME_BYTES: usize = 16 * 1024 * 1024;
const FUNC_ARGS_OFFSET: usize = 8;
const FUNC_DEFER_RETURN_OFFSET: usize = 12;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GoPclnLayout {
    Go102,
    Go116,
    Go118,
    Go120,
}

impl GoPclnLayout {
    fn func_bytes(self) -> usize {
        match self {
            Self::Go102 | Self::Go116 => 0,
            Self::Go118 => 40,
            Self::Go120 => 44,
        }
    }
}

pub(crate) struct GoTable {
    pub layout: GoPclnLayout,
    pub entries: Vec<GoFunction>,
    pub total: usize,
    pub truncated: bool,
    pub invalid_names: bool,
}

pub(crate) struct GoFunction {
    pub address: u64,
    /// The next table PC, which can include padding after the function.
    pub end: u64,
    pub table_offset: u64,
    pub name: Option<String>,
    pub func_id: u8,
    /// Byte offset relative to the supplied pclntab.
    pub func_id_offset: u64,
    pub flag: u8,
    /// Byte offset relative to the supplied pclntab.
    pub flag_offset: u64,
    /// Nonnegative `_func.args`, the combined input and output area in bytes.
    pub args_size: Option<u32>,
    /// Byte offset relative to the supplied pclntab.
    pub args_size_offset: u64,
    /// A nonzero Go 1.20+ field. The consumer must verify the call and owner.
    pub defer_return: Option<GoDeferReturn>,
    pub arg_liveness: Option<GoArgLiveness>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GoDeferReturn {
    /// Byte offset of the original four-byte field relative to the pclntab.
    pub table_offset: u64,
    /// Unsigned offset of a deferreturn call from the function entry.
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GoArgLiveness {
    pub flag: u8,
    /// Location of the FUNCDATA word relative to the pclntab section.
    pub reference_offset: u64,
    /// Go runtime-relative value as recorded in the word (`moduledata.gofunc`).
    pub reference: u32,
}

/// Read the release version from an aligned Go build info blob. Go 1.18 and
/// later use the inline format and record the assembly flag in `_func`.
pub(crate) fn i386_stack_abi_version(build_info: &[u8]) -> Option<&str> {
    let header = build_info.get(..32)?;
    if !header.starts_with(b"\xff Go buildinf:\x04\x02") {
        return None;
    }
    // A canonical unsigned varint for a length of at most 64 uses one byte.
    let length = usize::from(*build_info.get(32)?);
    if !(1..=64).contains(&length) {
        return None;
    }
    let version = std::str::from_utf8(build_info.get(33..33 + length)?).ok()?;
    let mut parts = version.strip_prefix("go1.")?.split('.');
    if release_number(parts.next()?)? < 18 {
        return None;
    }
    if let Some(patch) = parts.next() {
        release_number(patch)?;
    }
    parts.next().is_none().then_some(version)
}

fn release_number(value: &str) -> Option<u32> {
    if (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    value.parse().ok()
}

/// Decode the table against one verified linear region of executable text.
/// If the header does not record a base, the caller must establish that the
/// range starts at `runtime.text`.
pub(crate) fn parse(bytes: &[u8], text: Range<u64>, limit: usize) -> Result<GoTable> {
    ensure!(
        bytes.len() <= MAX_TABLE_BYTES,
        "Go pclntab exceeds the metadata limit"
    );
    let prefix = bytes
        .get(..HEADER_PREFIX_BYTES)
        .context("truncated Go pclntab header")?;
    let layout = match u32_at(prefix, 0) {
        0xffff_fffb => GoPclnLayout::Go102,
        0xffff_fffa => GoPclnLayout::Go116,
        0xffff_fff0 => GoPclnLayout::Go118,
        0xffff_fff1 => GoPclnLayout::Go120,
        _ => bail!("unsupported Go pclntab magic or byte order"),
    };
    let quantum = u32::from(prefix[6]);
    let pointer_size = usize::from(prefix[7]);
    ensure!(
        prefix[4..6] == [0, 0] && matches!(quantum, 1 | 2 | 4) && matches!(pointer_size, 4 | 8),
        "unsupported Go pclntab padding, instruction quantum, or pointer size"
    );
    if matches!(layout, GoPclnLayout::Go102 | GoPclnLayout::Go116) {
        return parse_legacy(bytes, layout, quantum, pointer_size, text, limit);
    }
    let header_bytes = HEADER_PREFIX_BYTES + 8 * pointer_size;
    let header = bytes
        .get(..header_bytes)
        .context("truncated Go pclntab header")?;
    let word = |index: usize| {
        let offset = HEADER_PREFIX_BYTES + index * pointer_size;
        if pointer_size == 4 {
            u64::from(u32_at(header, offset))
        } else {
            u64::from_le_bytes(header[offset..offset + 8].try_into().unwrap())
        }
    };
    let total = usize::try_from(word(0)).context("Go pclntab function count overflow")?;
    let file_count = word(1);
    let header_base = word(2);
    let base = if header_base == 0 {
        text.start
    } else {
        header_base
    };
    ensure!(
        text.contains(&base) && base.is_multiple_of(u64::from(quantum)),
        "Go pclntab text base is outside or unaligned in the verified text region"
    );

    let offsets = [word(3), word(4), word(5), word(6), word(7)];
    ensure!(
        offsets[0] >= header_bytes as u64
            && offsets[0] < offsets[1]
            && offsets.windows(2).all(|pair| pair[0] <= pair[1])
            && offsets[4] < bytes.len() as u64,
        "invalid Go pclntab subtable offsets"
    );
    let [names, cu, files, pc_data, functab] = offsets.map(|offset| offset as usize);
    ensure!(
        file_count <= (pc_data - files) as u64,
        "Go pclntab file count exceeds its file table"
    );
    let names = &bytes[names..cu];
    let pctab = &bytes[pc_data..functab];
    let table = &bytes[functab..];
    let terminal = total
        .checked_mul(ROW_BYTES)
        .filter(|&offset| offset <= table.len().saturating_sub(4))
        .context("Go pclntab function rows exceed the table")?;
    ensure!(
        total != 0 && table.len() >= 4,
        "empty Go pclntab function rows"
    );
    let terminal_pc = u32_at(table, terminal);
    ensure!(
        u64::from(terminal_pc) <= text.end - base,
        "Go pclntab terminal PC extends outside the verified text region"
    );

    let fixed_bytes = layout.func_bytes();
    ensure!(
        total <= (table.len() - terminal - 4) / fixed_bytes,
        "Go pclntab function records exceed the table"
    );
    let count = total.min(limit);
    let mut entries = Vec::with_capacity(count);
    let mut invalid_names = false;
    let mut name_bytes = 0usize;
    let mut record_end = terminal + 4;
    for index in 0..total {
        let row = index * ROW_BYTES;
        let pc = u32_at(table, row);
        let next_pc = u32_at(table, row + ROW_BYTES);
        ensure!(
            pc < next_pc && pc.is_multiple_of(quantum),
            "unordered or unaligned Go pclntab function PC at row {index}"
        );
        let record = u32_at(table, row + 4) as usize;
        ensure!(
            record >= record_end && record.is_multiple_of(pointer_size),
            "overlapping or unaligned Go pclntab function record at row {index}"
        );
        let fixed = table
            .get(record..)
            .and_then(|tail| tail.get(..fixed_bytes))
            .with_context(|| format!("truncated Go pclntab function record at row {index}"))?;
        ensure!(
            u32_at(fixed, 0) == pc,
            "Go pclntab entry PC disagrees with its function record at row {index}"
        );
        let pc_count = u32_at(fixed, 28);
        let func_data_count = fixed[fixed_bytes - 1];
        let aux = u64::from(pc_count) + u64::from(func_data_count);
        let end = record as u64 + fixed_bytes as u64 + aux * 4;
        ensure!(
            end <= table.len() as u64,
            "Go pclntab function record extends beyond the table at row {index}"
        );
        record_end = end as usize;

        if entries.len() < count {
            let name = read_name(names, u32_at(fixed, 4));
            invalid_names |= name.is_none();
            // A crafted table can point every row at one long name; without
            // a total budget the entry list would copy it once per row.
            // Names past the budget are left unset and reported invalid,
            // while every function row stays available.
            let name = name.and_then(|name| {
                let next = name_bytes.checked_add(name.len())?;
                if next > MAX_TOTAL_NAME_BYTES {
                    invalid_names = true;
                    return None;
                }
                name_bytes = next;
                Some(name.to_owned())
            });
            let record_offset = functab + record;
            let func_id_at = fixed_bytes - 4;
            let flag_at = fixed_bytes - 3;
            let defer_return = if layout == GoPclnLayout::Go120 {
                let offset = u32_at(fixed, FUNC_DEFER_RETURN_OFFSET);
                (offset != 0).then_some(GoDeferReturn {
                    table_offset: (record_offset + FUNC_DEFER_RETURN_OFFSET) as u64,
                    offset,
                })
            } else {
                None
            };
            entries.push(GoFunction {
                address: base + u64::from(pc),
                end: base + u64::from(next_pc),
                table_offset: (functab + row) as u64,
                name,
                func_id: fixed[func_id_at],
                func_id_offset: (record_offset + func_id_at) as u64,
                flag: fixed[flag_at],
                flag_offset: (record_offset + flag_at) as u64,
                args_size: u32::try_from(u32_at(fixed, FUNC_ARGS_OFFSET) as i32).ok(),
                args_size_offset: (record_offset + FUNC_ARGS_OFFSET) as u64,
                defer_return,
                arg_liveness: arg_liveness(
                    fixed,
                    &table[record + fixed_bytes..record_end],
                    pctab,
                    record_offset + fixed_bytes,
                    (next_pc - pc) / quantum,
                ),
            });
        }
    }
    Ok(GoTable {
        layout,
        entries,
        total,
        truncated: total > count,
        invalid_names,
    })
}

fn arg_liveness(
    fixed: &[u8],
    auxiliary: &[u8],
    pctab: &[u8],
    auxiliary_offset: usize,
    pc_extent: u32,
) -> Option<GoArgLiveness> {
    const PCDATA_ARG_LIVE_INDEX: usize = 3;
    const FUNCDATA_ARG_LIVE_INFO: usize = 6;
    let func_id = fixed[fixed.len() - 4];
    let flag = fixed[fixed.len() - 3];
    let func_data_count = usize::from(fixed[fixed.len() - 1]);
    let pc_count = u32_at(fixed, 28) as usize;
    if func_id != 0
        || flag != 0
        || pc_count <= PCDATA_ARG_LIVE_INDEX
        || func_data_count <= FUNCDATA_ARG_LIVE_INFO
    {
        return None;
    }
    let pc_offset = u32_at(auxiliary, PCDATA_ARG_LIVE_INDEX * 4) as usize;
    let reference_at = (pc_count + FUNCDATA_ARG_LIVE_INFO) * 4;
    let reference = u32_at(auxiliary, reference_at);
    if reference == u32::MAX
        || pc_offset == 0
        || !pctab
            .get(pc_offset..)
            .is_some_and(|tail| positive_arg_liveness(tail, pc_extent))
    {
        return None;
    }
    Some(GoArgLiveness {
        flag,
        reference_offset: (auxiliary_offset + reference_at) as u64,
        reference,
    })
}

// Go's pc-value streams encode a signed value delta and an unsigned PC delta.
// A positive value is the offset of a spill bitmap. -1 denotes all slots live.
fn positive_arg_liveness(mut encoded: &[u8], mut pc_extent: u32) -> bool {
    let mut value = -1_i32;
    for row in 0..64 {
        let Some(delta) = pc_varint(&mut encoded) else {
            return false;
        };
        if delta == 0 && row != 0 {
            return false;
        }
        let signed_delta = ((delta >> 1) as i32) ^ -((delta & 1) as i32);
        let Some(next) = value.checked_add(signed_delta) else {
            return false;
        };
        let Some(pc_delta) =
            pc_varint(&mut encoded).filter(|&delta| (1..=pc_extent).contains(&delta))
        else {
            return false;
        };
        if next > 0 {
            return true;
        }
        if next < -1 {
            return false;
        }
        value = next;
        pc_extent -= pc_delta;
    }
    false
}

fn pc_varint(encoded: &mut &[u8]) -> Option<u32> {
    let mut value = 0;
    for shift in (0..32).step_by(7) {
        let (&byte, tail) = encoded.split_first()?;
        *encoded = tail;
        if shift == 28 && byte >= 16 {
            return None;
        }
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Some(value);
        }
    }
    None
}

fn parse_legacy(
    bytes: &[u8],
    layout: GoPclnLayout,
    quantum: u32,
    pointer_size: usize,
    text: Range<u64>,
    limit: usize,
) -> Result<GoTable> {
    let read_word = |buf: &[u8], off: usize| -> Option<u64> {
        if pointer_size == 4 {
            Some(u64::from(u32::from_le_bytes(
                buf.get(off..off + 4)?.try_into().ok()?,
            )))
        } else {
            Some(u64::from_le_bytes(buf.get(off..off + 8)?.try_into().ok()?))
        }
    };
    let (total, names, functab_off, table) = match layout {
        GoPclnLayout::Go102 => {
            let nfunc = usize::try_from(
                read_word(bytes, HEADER_PREFIX_BYTES)
                    .context("truncated Go 1.2 pclntab function count")?,
            )
            .context("Go 1.2 pclntab function count overflow")?;
            let ftab_off = HEADER_PREFIX_BYTES + pointer_size;
            (
                nfunc,
                bytes,
                ftab_off,
                bytes.get(ftab_off..).context("truncated Go 1.2 functab")?,
            )
        }
        GoPclnLayout::Go116 => {
            // Go 1.16/1.17 header: magic(4), pad(2), minLC(1), ptrSize(1),
            // nfunc, nfiles, funcnameOffset, cuOffset, filetabOffset, pctabOffset, pclnOffset
            let header_bytes = HEADER_PREFIX_BYTES + 7 * pointer_size;
            let header = bytes
                .get(..header_bytes)
                .context("truncated Go 1.16 pclntab header")?;
            let nfunc = usize::try_from(read_word(header, HEADER_PREFIX_BYTES).unwrap())
                .context("Go 1.16 pclntab function count overflow")?;
            let names_off =
                read_word(header, HEADER_PREFIX_BYTES + 2 * pointer_size).unwrap() as usize;
            let cu_off =
                read_word(header, HEADER_PREFIX_BYTES + 3 * pointer_size).unwrap() as usize;
            let ftab_off =
                read_word(header, HEADER_PREFIX_BYTES + 6 * pointer_size).unwrap() as usize;
            ensure!(
                names_off >= header_bytes
                    && names_off <= cu_off
                    && cu_off <= bytes.len()
                    && ftab_off < bytes.len(),
                "invalid Go 1.16 pclntab subtable offsets"
            );
            (
                nfunc,
                &bytes[names_off..cu_off],
                ftab_off,
                &bytes[ftab_off..],
            )
        }
        GoPclnLayout::Go118 | GoPclnLayout::Go120 => unreachable!(),
    };

    let row_bytes = 2 * pointer_size;
    let terminal = total
        .checked_mul(row_bytes)
        .filter(|&off| off <= table.len().saturating_sub(pointer_size))
        .context("Go legacy pclntab function rows exceed the table")?;
    ensure!(total != 0, "empty Go legacy pclntab function rows");
    let terminal_pc = read_word(table, terminal).context("truncated Go legacy terminal PC")?;
    ensure!(
        terminal_pc <= text.end,
        "Go legacy pclntab terminal PC extends outside verified text region"
    );

    let count = total.min(limit);
    let mut entries = Vec::with_capacity(count);
    let mut invalid_names = false;
    let mut name_bytes = 0usize;
    let name_base = match layout {
        GoPclnLayout::Go102 => bytes,
        GoPclnLayout::Go116 => table,
        _ => unreachable!(),
    };
    for index in 0..total {
        let row = index * row_bytes;
        let pc = read_word(table, row).context("truncated Go legacy PC")?;
        let next_pc = read_word(table, row + row_bytes).context("truncated Go legacy next PC")?;
        ensure!(
            pc >= text.start
                && pc < next_pc
                && next_pc <= text.end
                && pc.is_multiple_of(u64::from(quantum)),
            "unordered, out-of-range, or unaligned Go legacy pclntab PC at row {index}"
        );
        if entries.len() < count {
            let funcoff = read_word(table, row + pointer_size).unwrap() as usize;
            let name = name_base
                .get(funcoff + pointer_size..funcoff + pointer_size + 4)
                .and_then(|raw| {
                    let nameoff = u32::from_le_bytes(raw.try_into().ok()?);
                    read_name(names, nameoff)
                });
            invalid_names |= name.is_none();
            let name = name.and_then(|n| {
                let next = name_bytes.checked_add(n.len())?;
                if next > MAX_TOTAL_NAME_BYTES {
                    invalid_names = true;
                    return None;
                }
                name_bytes = next;
                Some(n.to_owned())
            });
            entries.push(GoFunction {
                address: pc,
                end: next_pc,
                table_offset: (functab_off + row) as u64,
                name,
                func_id: 0,
                func_id_offset: 0,
                flag: 0,
                flag_offset: 0,
                args_size: None,
                args_size_offset: 0,
                defer_return: None,
                arg_liveness: None,
            });
        }
    }
    Ok(GoTable {
        layout,
        entries,
        total,
        truncated: total > count,
        invalid_names,
    })
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_name(names: &[u8], offset: u32) -> Option<&str> {
    let offset = usize::try_from(i32::try_from(offset).ok()?).ok()?;
    if offset != 0 && names.get(offset - 1) != Some(&0) {
        return None;
    }
    let tail = names.get(offset..)?;
    let end = tail
        .iter()
        .take(MAX_NAME_BYTES + 1)
        .position(|&byte| byte == 0)?;
    let name = std::str::from_utf8(&tail[..end]).ok()?;
    (!name.is_empty() && !name.chars().any(char::is_control)).then_some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FUNCTAB: usize = 96;

    fn put32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn fixture(layout: GoPclnLayout, text_base: u64, pointer_size: usize) -> (Vec<u8>, usize) {
        let first = 20_usize.next_multiple_of(pointer_size);
        let second = (first + layout.func_bytes()).next_multiple_of(pointer_size);
        let mut bytes = vec![0; FUNCTAB + second + layout.func_bytes()];
        let magic = match layout {
            GoPclnLayout::Go102 => 0xffff_fffb,
            GoPclnLayout::Go116 => 0xffff_fffa,
            GoPclnLayout::Go118 => 0xffff_fff0,
            GoPclnLayout::Go120 => 0xffff_fff1,
        };
        put32(&mut bytes, 0, magic);
        bytes[6..8].copy_from_slice(&[4, pointer_size as u8]);
        let names_offset = HEADER_PREFIX_BYTES + 8 * pointer_size;
        for (index, word) in [
            2,
            0,
            text_base,
            names_offset as u64,
            88,
            88,
            88,
            FUNCTAB as u64,
        ]
        .into_iter()
        .enumerate()
        {
            let start = HEADER_PREFIX_BYTES + index * pointer_size;
            bytes[start..start + pointer_size].copy_from_slice(&word.to_le_bytes()[..pointer_size]);
        }
        let names = "alpha\0βeta\0".as_bytes();
        bytes[names_offset..names_offset + names.len()].copy_from_slice(names);
        put32(&mut bytes, FUNCTAB + 4, first as u32);
        put32(&mut bytes, FUNCTAB + 8, 16);
        put32(&mut bytes, FUNCTAB + 12, second as u32);
        put32(&mut bytes, FUNCTAB + 16, 32);
        put32(&mut bytes, FUNCTAB + second, 16);
        put32(&mut bytes, FUNCTAB + second + 4, 6);
        (bytes, FUNCTAB + second)
    }

    #[test]
    fn recovers_both_layouts_and_preserves_relative_row_offsets() -> Result<()> {
        for (layout, anchor, pointer_size) in [
            (GoPclnLayout::Go118, 0x1010, 8),
            (GoPclnLayout::Go120, 0, 8),
            (GoPclnLayout::Go118, 0, 4),
            (GoPclnLayout::Go120, 0x1010, 4),
        ] {
            let (bytes, _) = fixture(layout, anchor, pointer_size);
            let table = parse(&bytes, 0x1000..0x1030, 2)?;
            assert_eq!(table.layout, layout);
            assert_eq!(table.total, 2);
            assert!(!table.truncated && !table.invalid_names);
            let base = anchor.max(0x1000);
            for (i, entry) in table.entries.iter().enumerate() {
                assert_eq!(entry.address, base + 16 * i as u64);
                assert_eq!(entry.end, entry.address + 16);
                assert_eq!(entry.table_offset, (FUNCTAB + i * ROW_BYTES) as u64);
                assert_eq!(entry.name.as_deref(), Some(["alpha", "βeta"][i]));
            }
            let limited = parse(&bytes, 0x1000..0x1030, 1)?;
            assert_eq!(limited.total, 2);
            assert_eq!(limited.entries.len(), 1);
            assert!(limited.truncated);
        }
        Ok(())
    }

    #[test]
    fn validates_all_rows_even_when_only_a_prefix_is_returned() -> Result<()> {
        let (baseline, second) = fixture(GoPclnLayout::Go120, 0, 8);
        for (offset, value) in [
            (FUNCTAB + 8, 0),
            (FUNCTAB + 12, 24),
            (FUNCTAB + 16, 0x100),
            (second, 20),
            (second + 28, u32::MAX),
        ] {
            let mut bytes = baseline.clone();
            put32(&mut bytes, offset, value);
            assert!(parse(&bytes, 0x1000..0x1030, 1).is_err(), "{offset}");
        }
        let mut invalid_name = baseline;
        put32(&mut invalid_name, second + 4, 2);
        let table = parse(&invalid_name, 0x1000..0x1030, 2)?;
        assert!(table.invalid_names);
        assert!(table.entries[1].name.is_none());
        Ok(())
    }

    #[test]
    fn reads_function_metadata_with_section_relative_offsets() -> Result<()> {
        for layout in [GoPclnLayout::Go118, GoPclnLayout::Go120] {
            let (mut bytes, second) = fixture(layout, 0, 4);
            let metadata_at = second + layout.func_bytes() - 4;
            bytes[metadata_at..metadata_at + 2].copy_from_slice(&[13, 7]);

            for (encoded_size, expected) in [
                (0, Some(0)),
                (20, Some(20)),
                (i32::MIN as u32, None),
                (u32::MAX, None),
            ] {
                put32(&mut bytes, second + 8, encoded_size);
                let table = parse(&bytes, 0x1000..0x1030, 2)?;
                let function = &table.entries[1];
                assert_eq!(function.func_id, 13);
                assert_eq!(function.func_id_offset, metadata_at as u64);
                assert_eq!(function.flag, 7);
                assert_eq!(function.flag_offset, metadata_at as u64 + 1);
                assert_eq!(function.args_size, expected);
                assert_eq!(function.args_size_offset, second as u64 + 8);
            }
        }
        Ok(())
    }

    #[test]
    fn reads_only_bounded_go120_defer_return_fields() -> Result<()> {
        for layout in [GoPclnLayout::Go118, GoPclnLayout::Go120] {
            let (mut bytes, second) = fixture(layout, 0, 8);
            let field = second + FUNC_DEFER_RETURN_OFFSET;
            put32(&mut bytes, field, 0x8033_2211);
            let table = parse(&bytes, 0x1000..0x1030, 2)?;
            assert_eq!(
                table.entries[1].defer_return,
                (layout == GoPclnLayout::Go120).then_some(GoDeferReturn {
                    table_offset: field as u64,
                    offset: 0x8033_2211,
                })
            );
            assert_eq!(table.entries[0].defer_return, None);
            assert!(parse(&bytes[..field + 3], 0x1000..0x1030, 2).is_err());
        }
        Ok(())
    }

    #[test]
    fn requires_inline_i386_build_info_with_a_supported_release() {
        for (version, expected) in [
            ("go1.18", Some("go1.18")),
            ("go1.20.14", Some("go1.20.14")),
            ("go1.27.4", Some("go1.27.4")),
            ("go1.17.13", None),
            ("devel go1.27", None),
            ("go1.27rc1", None),
            ("go1.27.4-custom", None),
            ("go1.27.4.1", None),
            ("go1.27.", None),
            ("go1.27.+4", None),
            ("go1.027.4", None),
        ] {
            let mut blob = [0; 96];
            blob[..16].copy_from_slice(b"\xff Go buildinf:\x04\x02");
            blob[32] = version.len() as u8;
            let end = 33 + version.len();
            blob[33..end].copy_from_slice(version.as_bytes());
            assert_eq!(i386_stack_abi_version(&blob[..end]), expected);
            assert_eq!(i386_stack_abi_version(&blob[..end - 1]), None);
            for (at, value) in [(0, 0), (14, 8), (15, 0), (15, 3), (32, 65), (32, 128)] {
                let mut malformed = blob;
                malformed[at] = value;
                assert_eq!(i386_stack_abi_version(&malformed), None);
            }
        }
    }

    #[test]
    fn rejects_malformed_32_bit_headers_and_unaligned_records() {
        let (baseline, _) = fixture(GoPclnLayout::Go120, 0, 4);
        assert!(parse(&baseline[..39], 0x1000..0x1030, 1).is_err());
        for (offset, value) in [(8, u32::MAX), (20, 36), (36, u32::MAX), (FUNCTAB + 4, 21)] {
            let mut bytes = baseline.clone();
            put32(&mut bytes, offset, value);
            assert!(parse(&bytes, 0x1000..0x1030, 1).is_err(), "{offset}");
        }
    }

    #[test]
    fn argument_spill_evidence_requires_a_positive_pc_interval_and_normal_function() -> Result<()> {
        for layout in [GoPclnLayout::Go118, GoPclnLayout::Go120] {
            let (mut bytes, second) = fixture(layout, 0, 8);
            let fixed = layout.func_bytes();
            let auxiliary = second + fixed;
            let reference_at = auxiliary + (4 + 6) * 4;
            bytes.resize(auxiliary + (4 + 7) * 4, 0xff);
            put32(&mut bytes, second + 28, 4);
            bytes[auxiliary - 1] = 7;
            put32(&mut bytes, auxiliary + 3 * 4, 1);
            put32(&mut bytes, reference_at, 0x1234);
            bytes[89..92].copy_from_slice(&[4, 2, 0]); // -1 + 2, two instruction quanta
            let table = parse(&bytes, 0x1000..0x1030, 2)?;
            assert_eq!(table.entries[0].arg_liveness, None);
            assert_eq!(
                table.entries[1].arg_liveness,
                Some(GoArgLiveness {
                    flag: 0,
                    reference_offset: reference_at as u64,
                    reference: 0x1234,
                })
            );
            for (offset, value) in [(auxiliary - 3, 4), (auxiliary - 4, 1), (89, 0), (90, 64)] {
                let mut malformed = bytes.clone();
                malformed[offset] = value;
                assert!(
                    parse(&malformed, 0x1000..0x1030, 2)?.entries[1]
                        .arg_liveness
                        .is_none()
                );
            }
            put32(&mut bytes, reference_at, u32::MAX);
            assert!(
                parse(&bytes, 0x1000..0x1030, 2)?.entries[1]
                    .arg_liveness
                    .is_none()
            );
        }
        Ok(())
    }

    /// A Go 1.20 table of `count` functions whose records all name the one
    /// string `name` stored at the start of the name table.
    fn fixture_with_name(count: usize, name: &str) -> Vec<u8> {
        const POINTER: usize = 8;
        let names = HEADER_PREFIX_BYTES + 8 * POINTER;
        let cu = names + name.len() + 1;
        let functab = cu.next_multiple_of(POINTER);
        let record_start = (count * ROW_BYTES + 4).next_multiple_of(POINTER);
        let mut bytes = vec![0; functab + record_start + 48 * count];
        put32(&mut bytes, 0, 0xffff_fff1);
        bytes[6..8].copy_from_slice(&[1, POINTER as u8]);
        for (index, word) in [
            count as u64,
            0,
            0,
            names as u64,
            cu as u64,
            functab as u64,
            functab as u64,
            functab as u64,
        ]
        .into_iter()
        .enumerate()
        {
            let start = HEADER_PREFIX_BYTES + index * POINTER;
            bytes[start..start + POINTER].copy_from_slice(&word.to_le_bytes());
        }
        bytes[names..names + name.len()].copy_from_slice(name.as_bytes());
        for index in 0..count {
            let pc = 0x10 + 16 * index;
            let row = functab + index * ROW_BYTES;
            put32(&mut bytes, row, pc as u32);
            put32(&mut bytes, row + 4, (record_start + 48 * index) as u32);
            put32(&mut bytes, functab + record_start + 48 * index, pc as u32);
        }
        let terminal = 0x10 + 16 * count;
        put32(&mut bytes, functab + count * ROW_BYTES, terminal as u32);
        bytes
    }

    /// Raising the row cap must not let a crafted table duplicate one long
    /// name once per row without bound. Names past the budget are dropped
    /// and reported invalid; the function rows stay available.
    #[test]
    fn total_copied_name_bytes_are_bounded() -> Result<()> {
        let name = "n".repeat(MAX_NAME_BYTES);
        let count = MAX_TOTAL_NAME_BYTES / MAX_NAME_BYTES + 1;
        let bytes = fixture_with_name(count, &name);
        let text_end = 0x1000 + 0x10 + 16 * count as u64 + 0x10;
        let table = parse(&bytes, 0x1000..text_end, count)?;
        assert_eq!(table.total, count);
        assert_eq!(table.entries.len(), count);
        assert!(table.invalid_names);
        assert!(!table.truncated);
        assert_eq!(
            table.entries[count - 2].name.as_deref(),
            Some(name.as_str())
        );
        assert_eq!(table.entries[count - 1].name, None);
        Ok(())
    }

    #[test]
    fn recovers_legacy_go102_and_go116_layouts() -> Result<()> {
        // Go 1.2 (0xfffffffb), 64-bit, quantum 1, 2 functions: [0x1000, 0x1020) and [0x1020, 0x1050)
        let mut g102 = vec![0u8; 256];
        put32(&mut g102, 0, 0xffff_fffb);
        g102[6..8].copy_from_slice(&[1, 8]);
        g102[8..16].copy_from_slice(&2u64.to_le_bytes());
        // ftab at offset 16: 2 rows of (pc, funcoff) + terminal pc
        g102[16..24].copy_from_slice(&0x1000u64.to_le_bytes());
        g102[24..32].copy_from_slice(&80u64.to_le_bytes());
        g102[32..40].copy_from_slice(&0x1020u64.to_le_bytes());
        g102[40..48].copy_from_slice(&112u64.to_le_bytes());
        g102[48..56].copy_from_slice(&0x1050u64.to_le_bytes());
        // _func records with nameoff at +8
        g102[80..88].copy_from_slice(&0x1000u64.to_le_bytes());
        put32(&mut g102, 88, 160);
        g102[112..120].copy_from_slice(&0x1020u64.to_le_bytes());
        put32(&mut g102, 120, 172);
        g102[160..171].copy_from_slice(b"main.first\0");
        g102[172..184].copy_from_slice(b"main.second\0");

        let t102 = parse(&g102, 0x1000..0x2000, 16)?;
        assert_eq!(t102.layout, GoPclnLayout::Go102);
        assert_eq!(t102.entries.len(), 2);
        assert_eq!(t102.entries[0].address, 0x1000);
        assert_eq!(t102.entries[0].end, 0x1020);
        assert_eq!(t102.entries[0].name.as_deref(), Some("main.first"));
        assert_eq!(t102.entries[1].name.as_deref(), Some("main.second"));

        // Go 1.16 (0xfffffffa), 32-bit, quantum 1, 1 function: [0x2000, 0x2040)
        let mut g116 = vec![0u8; 256];
        put32(&mut g116, 0, 0xffff_fffa);
        g116[6..8].copy_from_slice(&[1, 4]);
        // header words: nfunc=1, nfiles=0, funcname=64, cu=96, filetab=96, pctab=96, pcln=112
        for (i, w) in [1u32, 0, 64, 96, 96, 96, 112].into_iter().enumerate() {
            put32(&mut g116, 8 + i * 4, w);
        }
        g116[64..74].copy_from_slice(b"main.only\0");
        // functab at 112: (pc=0x2000, funcoff=32), terminal pc=0x2040
        put32(&mut g116, 112, 0x2000);
        put32(&mut g116, 116, 32);
        put32(&mut g116, 120, 0x2040);
        // _func at 112+32 = 144: entry=0x2000, nameoff=0
        put32(&mut g116, 144, 0x2000);
        put32(&mut g116, 148, 0);

        let t116 = parse(&g116, 0x2000..0x3000, 16)?;
        assert_eq!(t116.layout, GoPclnLayout::Go116);
        assert_eq!(t116.entries.len(), 1);
        assert_eq!(t116.entries[0].address, 0x2000);
        assert_eq!(t116.entries[0].end, 0x2040);
        assert_eq!(t116.entries[0].name.as_deref(), Some("main.only"));
        Ok(())
    }
}
