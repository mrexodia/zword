//! Recover Go runtime metadata from linked Windows PE32 and PE32+ images.

use std::ops::Range;

use anyhow::{Context, Result, anyhow, ensure};
use object::{
    FileKind, LittleEndian, pe,
    read::{
        ReadCache, ReadRef,
        pe::{ImageNtHeaders, ImageOptionalHeader},
    },
};

use crate::{
    go_moduledata, go_pclntab,
    image::{GoImageFunctions, Segment, input::ImageInput},
    pe_metadata::Layout,
};

const BUILD_INFO_MAGIC: &[u8] = b"\xff Go buildinf:";
const MAX_BUILD_INFO_PROBE: u64 = 64 * 1024;
/// One streamed read of the Go module search. The search never holds more
/// than this much of `.data`, whatever the section's size.
const MODULE_SEARCH_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Ceiling on the streamed module search, so a declared section cannot force
/// an unbounded scan. Exceeding it is an explicit error, never a silent skip.
const MAX_MODULE_SEARCH_BYTES: u64 = 256 * 1024 * 1024;
const MAX_TABLE_BYTES_READ: u64 = 32 * 1024 * 1024;
const MAX_MODULE_CANDIDATES: usize = 16;
const MODULE_PREFIX_WORDS: usize = 24;
const PC_HEADER_PREFIX_BYTES: usize = 8;
const PC_HEADER_WORDS: usize = 8;

struct Section {
    name: [u8; 8],
    vm: Range<u64>,
    raw: Range<u64>,
    backed: u64,
    flags: pe::SectionFlags,
}

impl Section {
    fn backed_vm(&self) -> Range<u64> {
        self.vm.start..self.vm.start + self.backed
    }

    fn file_offset(&self, address: u64, size: u64) -> Option<u64> {
        let delta = address.checked_sub(self.vm.start)?;
        (delta.checked_add(size)? <= self.backed).then(|| self.raw.start + delta)
    }

    fn is_in(&self, segments: &[Segment]) -> bool {
        segments.iter().any(|segment| {
            segment.address == self.vm.start
                && segment.file_offset == self.raw.start
                && segment.file_size.min(segment.memory_size) >= self.backed
                && segment.readable == self.flags.contains(pe::IMAGE_SCN_MEM_READ)
                && segment.writable == self.flags.contains(pe::IMAGE_SCN_MEM_WRITE)
                && segment.executable == self.flags.contains(pe::IMAGE_SCN_MEM_EXECUTE)
        })
    }
}

/// `layout` sizes the sections (see [`Layout`]). The Go tables feed
/// discovery, graphs and names, so analysis reads [`Layout::Declared`].
pub(crate) fn parse(
    file: ImageInput,
    segments: &[Segment],
    limit: usize,
    layout: Layout,
) -> Result<Option<GoImageFunctions>> {
    let length = file.len()?;
    // The module search streams the section through its own reader, so the
    // cached parser reads stay small however large `.data` is.
    let scan = file.try_clone()?;
    let cache = ReadCache::new(file);
    match FileKind::parse(&cache).ok() {
        Some(FileKind::Pe32) => {
            parse_image::<pe::ImageNtHeaders32>(&cache, scan, length, segments, limit, layout)
        }
        Some(FileKind::Pe64) => {
            parse_image::<pe::ImageNtHeaders64>(&cache, scan, length, segments, limit, layout)
        }
        _ => Ok(None),
    }
}

fn parse_image<'data, Headers: ImageNtHeaders>(
    data: impl ReadRef<'data>,
    scan: ImageInput,
    length: u64,
    segments: &[Segment],
    limit: usize,
    layout: Layout,
) -> Result<Option<GoImageFunctions>> {
    let dos = pe::ImageDosHeader::parse(data)?;
    let mut offset = u64::from(dos.nt_headers_offset());
    let (headers, _) = Headers::parse(data, &mut offset)?;
    let endian = LittleEndian;
    let file_header = headers.file_header();
    let optional_header = headers.optional_header();
    let (pointer_size, quantum) = match (headers.is_type_64(), file_header.machine.get(endian)) {
        (false, pe::IMAGE_FILE_MACHINE_I386) => (4, 1),
        (true, pe::IMAGE_FILE_MACHINE_AMD64) => (8, 1),
        (true, pe::IMAGE_FILE_MACHINE_ARM64) => (8, 4),
        _ => return Ok(None),
    };
    let coff = file_header.characteristics.get(endian);
    if !coff.contains(pe::IMAGE_FILE_EXECUTABLE_IMAGE) {
        return Ok(None);
    }
    let num_sections = u64::from(file_header.number_of_sections.get(endian));
    let header_size = u64::from(optional_header.size_of_headers());
    ensure!(
        num_sections <= 96 && offset + num_sections * 40 <= header_size && header_size <= length,
        "invalid PE section header extent"
    );
    let image_base = optional_header.image_base();
    let image_size = u64::from(optional_header.size_of_image());
    let sections = headers.sections(data, offset)?;
    let mut mapped = Vec::with_capacity(sections.len());
    for section in sections.iter() {
        let rva = u64::from(section.virtual_address.get(endian));
        let virtual_size = u64::from(section.virtual_size.get(endian));
        let raw_start = u64::from(section.pointer_to_raw_data.get(endian));
        let raw_size = u64::from(section.size_of_raw_data.get(endian));
        let mapped_size = match layout {
            Layout::Declared => virtual_size.max(raw_size),
            // Sized as the loader maps the section (see `pe_metadata`): raw
            // data longer than VirtualSize, as in an image dumped from
            // memory, is not part of it and cannot overlap the next section.
            Layout::Loaded if virtual_size == 0 => raw_size,
            Layout::Loaded => virtual_size,
        };
        if mapped_size == 0 {
            continue;
        }
        ensure!(
            rva >= header_size
                && rva + mapped_size <= image_size
                && (raw_size == 0 || raw_start >= header_size && raw_start + raw_size <= length),
            "invalid PE section bounds"
        );
        let vm_start = image_base
            .checked_add(rva)
            .context("PE section address overflow")?;
        let vm_end = vm_start
            .checked_add(mapped_size)
            .context("PE section address overflow")?;
        mapped.push(Section {
            name: section.name,
            vm: vm_start..vm_end,
            raw: raw_start..raw_start + raw_size.min(mapped_size),
            backed: virtual_size.min(raw_size),
            flags: section.characteristics.get(endian),
        });
    }
    mapped.sort_unstable_by_key(|section| section.vm.start);
    ensure!(
        mapped
            .windows(2)
            .all(|pair| pair[0].vm.end <= pair[1].vm.start),
        "overlapping PE virtual sections"
    );
    let mut raw: Vec<_> = mapped
        .iter()
        .filter(|section| !section.raw.is_empty())
        .collect();
    raw.sort_unstable_by_key(|section| section.raw.start);
    ensure!(
        raw.windows(2)
            .all(|pair| pair[0].raw.end <= pair[1].raw.start),
        "overlapping PE file sections"
    );

    let named = |name| {
        let mut sections = mapped.iter().filter(|section| section.name == name);
        let section = sections.next()?;
        (section.backed != 0 && sections.next().is_none() && section.is_in(segments))
            .then_some(section)
    };
    let Some((text, readonly, module)) = named(*b".text\0\0\0")
        .zip(named(*b".rdata\0\0"))
        .zip(named(*b".data\0\0\0"))
        .map(|((text, readonly), module)| (text, readonly, module))
    else {
        return Ok(None);
    };
    let read = pe::IMAGE_SCN_MEM_READ;
    let write = pe::IMAGE_SCN_MEM_WRITE;
    let execute = pe::IMAGE_SCN_MEM_EXECUTE;
    let initialized = pe::IMAGE_SCN_CNT_INITIALIZED_DATA;
    if !text.flags.contains(read | execute)
        || text.flags.contains(write)
        || !readonly.flags.contains(read | initialized)
        || readonly.flags.0 & (write | execute).0 != 0
        || !module.flags.contains(read | write | initialized)
        || module.flags.contains(execute)
    {
        return Ok(None);
    }
    let probe = bytes(
        data,
        module.raw.start,
        module.backed.min(MAX_BUILD_INFO_PROBE),
    )?;
    // This marker avoids scanning arbitrary writable data in non-Go PEs. It
    // never supplies an address or establishes that any runtime table is valid.
    let mut markers = probe
        .windows(BUILD_INFO_MAGIC.len())
        .step_by(16)
        .enumerate()
        .filter(|(_, bytes)| *bytes == BUILD_INFO_MAGIC);
    let Some((marker, _)) = markers.next() else {
        return Ok(None);
    };
    let stack_abi_version = if pointer_size == 4
        && module.raw.start.is_multiple_of(16)
        && module.vm.start.is_multiple_of(16)
        && markers.next().is_none()
    {
        go_pclntab::i386_stack_abi_version(&probe[marker * 16..]).map(str::to_owned)
    } else {
        None
    };
    ensure!(
        module.backed <= MAX_MODULE_SEARCH_BYTES,
        "Go PE module search exceeds its data limit"
    );
    let found = find_index(
        data,
        scan,
        module.raw.start..module.raw.start + module.backed,
        readonly,
        text,
        pointer_size,
        quantum,
        limit,
    )?;
    let mut functions = match found {
        Some(table) => table,
        None => find_legacy_index(data, readonly, text, pointer_size, quantum, limit)?
            .context("Go PE build info found without a verified module and function table")?,
    };
    functions.stack_abi_version = stack_abi_version;
    Ok(Some(functions))
}

#[allow(clippy::too_many_arguments)]
fn find_index<'data>(
    data: impl ReadRef<'data>,
    mut scan: ImageInput,
    module: Range<u64>,
    readonly: &Section,
    executable: &Section,
    pointer_size: usize,
    quantum: u8,
    limit: usize,
) -> Result<Option<GoImageFunctions>> {
    let code = executable.backed_vm();
    let mut found = None;
    let mut candidates = 0;
    let mut table_bytes = 0;
    let window_bytes = MODULE_PREFIX_WORDS * pointer_size;
    // Each read overlaps the previous one by every word but the last, so
    // every pointer-aligned window of the section is scanned exactly once
    // without holding the whole section in memory. A 4 MiB `.data` section
    // used to be the hard limit (H5); only the search chunk is bounded now.
    let overlap = window_bytes - pointer_size;
    let mut buffer = Vec::new();
    let mut start = 0u64;
    let length = module.end - module.start;
    while start < length {
        let chunk_bytes = (length - start).min(MODULE_SEARCH_CHUNK_BYTES);
        buffer.resize(chunk_bytes as usize, 0);
        scan.read_exact_at(module.start + start, &mut buffer)
            .map_err(|_| anyhow!("reading bounded Go PE module search"))?;
        for window in buffer[..chunk_bytes as usize]
            .windows(window_bytes)
            .step_by(pointer_size)
        {
            let Some((address, offset, size)) = candidate(window, readonly, &code, pointer_size)
            else {
                continue;
            };
            candidates += 1;
            ensure!(
                candidates <= MAX_MODULE_CANDIDATES,
                "Go PE module candidate limit reached"
            );
            let header = bytes(data, offset, pc_header_bytes(pointer_size))?;
            if !matches!(&header[..PC_HEADER_PREFIX_BYTES], [0xf0 | 0xf1, 0xff, 0xff, 0xff, 0, 0, q, size] if *q == quantum && usize::from(*size) == pointer_size)
            {
                continue;
            }
            table_bytes += size;
            ensure!(
                table_bytes <= MAX_TABLE_BYTES_READ,
                "Go PE table search exceeds its read limit"
            );
            let table = bytes(data, offset, size)?;
            let Some(text) = go_moduledata::find_text(window, address, table, code.clone())? else {
                continue;
            };
            let recorded_base = word(&header[PC_HEADER_PREFIX_BYTES..], 2, pointer_size);
            if recorded_base != 0 && recorded_base != text.start {
                continue;
            }
            let Ok(table) = go_pclntab::parse(table, text.clone(), limit) else {
                continue;
            };
            ensure!(found.is_none(), "ambiguous Go PE module and function table");
            let build_id_range = table.entries.first().and_then(|entry| {
                let size = entry.end.checked_sub(entry.address)?;
                if entry.name.as_deref() != Some("go:buildid")
                    || entry.address != text.start
                    || size > 4096
                {
                    return None;
                }
                let offset = executable.file_offset(entry.address, size)?;
                let raw = bytes(data, offset, size).ok()?;
                crate::image::go_build_id_bytes(raw).then_some(entry.address..entry.end)
            });
            found = Some(GoImageFunctions {
                table_file_offset: offset,
                table,
                build_id_range,
                stack_abi_version: None,
                recovery_non_code: Ok(Vec::new()),
            });
        }
        if chunk_bytes < MODULE_SEARCH_CHUNK_BYTES {
            break;
        }
        start += chunk_bytes - overlap as u64;
    }
    Ok(found)
}

fn find_legacy_index<'data>(
    data: impl ReadRef<'data>,
    readonly: &Section,
    executable: &Section,
    pointer_size: usize,
    quantum: u8,
    limit: usize,
) -> Result<Option<GoImageFunctions>> {
    let code = executable.backed_vm();
    let scan_len = readonly.backed.min(go_pclntab::MAX_TABLE_BYTES as u64);
    let rdata = bytes(data, readonly.raw.start, scan_len)?;
    let mut off = 0usize;
    while off + PC_HEADER_PREFIX_BYTES <= rdata.len() {
        if matches!(
            &rdata[off..off + PC_HEADER_PREFIX_BYTES],
            [0xfa | 0xfb, 0xff, 0xff, 0xff, 0, 0, q, ps]
                if *q == quantum && usize::from(*ps) == pointer_size
        ) {
            let slice = &rdata[off..];
            if let Ok(table) = go_pclntab::parse(slice, code.clone(), limit) {
                return Ok(Some(GoImageFunctions {
                    table_file_offset: readonly.raw.start + off as u64,
                    table,
                    build_id_range: None,
                    stack_abi_version: None,
                    recovery_non_code: Ok(Vec::new()),
                }));
            }
        }
        off += pointer_size;
    }
    Ok(None)
}

fn candidate(
    module: &[u8],
    readonly: &Section,
    code: &Range<u64>,
    pointer_size: usize,
) -> Option<(u64, u64, u64)> {
    let module_word = |index| word(module, index, pointer_size);
    let table = module_word(0);
    let pcln = module_word(13);
    let count = module_word(17);
    if table % pointer_size as u64 != 0
        || pcln % 4 != 0
        || count < 2
        || module_word(16) != pcln
        || module_word(18) != count
        || module_word(14) != module_word(15)
        || module_word(22) < code.start
        || module_word(23) > code.end
        || module_word(22) >= module_word(23)
    {
        return None;
    }
    let pcln_delta = pcln.checked_sub(table)?;
    let pcln_size = module_word(14);
    let size = pcln_delta.checked_add(pcln_size)?;
    if pcln_delta < pc_header_bytes(pointer_size)
        || count.checked_mul(8)?.checked_sub(4)? > pcln_size
        || size > go_pclntab::MAX_TABLE_BYTES as u64
    {
        return None;
    }
    Some((table, readonly.file_offset(table, size)?, size))
}

fn bytes<'data>(data: impl ReadRef<'data>, offset: u64, size: u64) -> Result<&'data [u8]> {
    data.read_bytes_at(offset, size)
        .map_err(|_| anyhow!("reading bounded Go PE metadata"))
}

fn pc_header_bytes(pointer_size: usize) -> u64 {
    (PC_HEADER_PREFIX_BYTES + PC_HEADER_WORDS * pointer_size) as u64
}

fn word(data: &[u8], index: usize, pointer_size: usize) -> u64 {
    let start = index * pointer_size;
    let mut bytes = [0; 8];
    bytes[..pointer_size].copy_from_slice(&data[start..start + pointer_size]);
    u64::from_le_bytes(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_word(bytes: &mut [u8], index: usize, pointer_size: usize, value: u64) {
        let start = index * pointer_size;
        bytes[start..start + pointer_size].copy_from_slice(&value.to_le_bytes()[..pointer_size]);
    }

    #[test]
    fn verifies_unique_linked_table_and_requires_matching_nonzero_text_anchor() -> Result<()> {
        for pointer_size in [4, 8] {
            verify_table(pointer_size)?;
        }
        Ok(())
    }

    fn verify_table(pointer_size: usize) -> Result<()> {
        let readonly = Section {
            name: *b".rdata\0\0",
            vm: 0x4000..0x4200,
            raw: 0x20..0x220,
            backed: 0x200,
            flags: pe::IMAGE_SCN_MEM_READ,
        };
        let code = Section {
            name: *b".text\0\0\0",
            vm: 0x1000..0x2000,
            raw: 0x1000..0x2000,
            backed: 0x1000,
            flags: pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_MEM_EXECUTE,
        };
        let mut file = [0_u8; 0x220];
        let table = &mut file[0x20..];
        table[..8].copy_from_slice(&[0xf1, 0xff, 0xff, 0xff, 0, 0, 1, pointer_size as u8]);
        let name_offset = pc_header_bytes(pointer_size);
        put_word(&mut table[8..], 0, pointer_size, 1);
        let offsets = [name_offset, 80, 88, 88, 96];
        for (index, offset) in offsets.into_iter().enumerate() {
            put_word(&mut table[8..], 3 + index, pointer_size, offset);
        }
        let name_start = name_offset as usize;
        table[name_start..name_start + 4].copy_from_slice(b"foo\0");
        table[100..104].copy_from_slice(&16_u32.to_le_bytes());
        table[104..108].copy_from_slice(&32_u32.to_le_bytes());

        let mut contents = vec![0_u8; (1 + MODULE_PREFIX_WORDS) * pointer_size];
        let module = &mut contents[pointer_size..];
        put_word(module, 0, pointer_size, 0x4000);
        for (i, offset) in offsets.into_iter().enumerate() {
            let len = [8, 2, 0, 8, 60][i];
            put_word(module, 1 + i * 3, pointer_size, 0x4000 + offset);
            put_word(module, 2 + i * 3, pointer_size, len);
            put_word(module, 3 + i * 3, pointer_size, len);
        }
        for (index, value) in [
            (16, 0x4060),
            (17, 2),
            (18, 2),
            (20, 0x1020),
            (21, 0x1040),
            (22, 0x1020),
            (23, 0x1040),
        ] {
            put_word(module, index, pointer_size, value);
        }
        let index = |file: &[u8], contents: &[u8]| {
            // The search streams the section through an input of its own;
            // append the module bytes to the file that backs the table.
            let mut bytes = file.to_vec();
            bytes.extend_from_slice(contents);
            let scan = ImageInput::from_bytes(std::sync::Arc::from(bytes));
            let start = file.len() as u64;
            find_index(
                file,
                scan,
                start..start + contents.len() as u64,
                &readonly,
                &code,
                pointer_size,
                1,
                1,
            )
        };
        let parsed = index(&file, &contents)?.context("missing index")?;
        assert_eq!(parsed.table_file_offset, 0x20);
        assert_eq!(parsed.table.entries[0].address, 0x1020);
        assert_eq!(parsed.table.entries[0].end, 0x1040);
        assert_eq!(parsed.table.entries[0].name.as_deref(), Some("foo"));
        let duplicate = [&contents[..], &contents[..]].concat();
        assert!(index(&file, &duplicate).is_err());
        file[0x27] = if pointer_size == 4 { 8 } else { 4 };
        assert!(index(&file, &contents)?.is_none());
        file[0x27] = pointer_size as u8;
        put_word(&mut file[0x28..], 2, pointer_size, 0x1000);
        assert!(index(&file, &contents)?.is_none());
        put_word(&mut file[0x28..], 2, pointer_size, 0x1020);
        assert!(index(&file, &contents)?.is_some());
        put_word(&mut contents[pointer_size..], 1, pointer_size, 0x4010);
        assert!(index(&file, &contents)?.is_none());
        Ok(())
    }

    const IMAGE_BASE: u64 = 0x1_4000_0000;

    fn put16(bytes: &mut [u8], offset: usize, value: u16) {
        bytes[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    struct GoPeFixture {
        bytes: Vec<u8>,
        segments: Vec<Segment>,
    }

    /// A PE32+ image whose `.text`, `.rdata` and `.data` sections carry one
    /// verified Go 1.20 pclntab of `functions` rows (16-byte functions from
    /// the start of `.text`) and one runtime moduledata record at
    /// `module_offset` inside `.data`. The build info marker sits at the
    /// start of `.data`.
    fn go_pe_fixture(functions: usize, module_offset: u64, data_size: u64) -> GoPeFixture {
        const HEADER: u64 = 0x200;
        const OPTIONAL: usize = 0x98;
        const SECTIONS: usize = 0x188;
        let functab = 96u64;
        let terminal = 0x10 + 16 * functions as u64;
        let record_start = (8 * functions as u64 + 4).next_multiple_of(8);
        let pcln_len = functab + record_start + 48 * functions as u64;
        let text_size = (terminal + 0x100).max(0x1000);
        let rdata_rva = (0x1000 + text_size).next_multiple_of(0x1000);
        let pcln_vm = IMAGE_BASE + rdata_rva;
        let data_rva = (rdata_rva + pcln_len).next_multiple_of(0x1000);
        let image_size = data_rva + data_size;
        assert!(image_size <= u64::from(u32::MAX));
        assert!(module_offset + (MODULE_PREFIX_WORDS * 8) as u64 <= data_size);
        let text_raw = HEADER;
        let rdata_raw = text_raw + text_size;
        let data_raw = rdata_raw + pcln_len;
        let mut bytes = vec![0u8; (data_raw + data_size) as usize];
        bytes[..2].copy_from_slice(b"MZ");
        put32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        put16(&mut bytes, 0x84, pe::IMAGE_FILE_MACHINE_AMD64.0);
        put16(&mut bytes, 0x86, 3);
        put16(&mut bytes, 0x94, 240);
        put16(&mut bytes, 0x96, pe::IMAGE_FILE_EXECUTABLE_IMAGE.0);
        put16(&mut bytes, OPTIONAL, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
        put64(&mut bytes, OPTIONAL + 24, IMAGE_BASE);
        put32(&mut bytes, OPTIONAL + 32, 0x1000);
        put32(&mut bytes, OPTIONAL + 36, 0x200);
        put32(&mut bytes, OPTIONAL + 56, image_size as u32);
        put32(&mut bytes, OPTIONAL + 60, HEADER as u32);
        put32(&mut bytes, OPTIONAL + 108, 16);
        let code = pe::IMAGE_SCN_CNT_CODE | pe::IMAGE_SCN_MEM_READ | pe::IMAGE_SCN_MEM_EXECUTE;
        let readonly = pe::IMAGE_SCN_CNT_INITIALIZED_DATA | pe::IMAGE_SCN_MEM_READ;
        let writable = readonly | pe::IMAGE_SCN_MEM_WRITE;
        for (index, (name, rva, raw, size, flags)) in [
            (*b".text\0\0\0", 0x1000, text_raw, text_size, code),
            (*b".rdata\0\0", rdata_rva, rdata_raw, pcln_len, readonly),
            (*b".data\0\0\0", data_rva, data_raw, data_size, writable),
        ]
        .into_iter()
        .enumerate()
        {
            let at = SECTIONS + index * 40;
            bytes[at..at + 8].copy_from_slice(&name);
            put32(&mut bytes, at + 8, size as u32);
            put32(&mut bytes, at + 12, rva as u32);
            put32(&mut bytes, at + 16, size as u32);
            put32(&mut bytes, at + 20, raw as u32);
            put32(&mut bytes, at + 36, flags.0);
        }
        {
            let table = &mut bytes[rdata_raw as usize..data_raw as usize];
            table[..8].copy_from_slice(&[0xf1, 0xff, 0xff, 0xff, 0, 0, 1, 8]);
            let header = |index: usize| 8 + index * 8;
            put64(table, header(0), functions as u64);
            put64(table, header(3), 72);
            put64(table, header(4), 80);
            put64(table, header(5), 88);
            put64(table, header(6), 88);
            put64(table, header(7), functab);
            table[72..76].copy_from_slice(b"foo\0");
            for index in 0..functions as u64 {
                let pc = 0x10 + 16 * index;
                let at = (functab + 8 * index) as usize;
                put32(table, at, pc as u32);
                put32(table, at + 4, (record_start + 48 * index) as u32);
                let record = (functab + record_start + 48 * index) as usize;
                put32(table, record, pc as u32);
            }
            put32(
                table,
                (functab + 8 * functions as u64) as usize,
                terminal as u32,
            );
        }
        bytes[data_raw as usize..data_raw as usize + BUILD_INFO_MAGIC.len()]
            .copy_from_slice(BUILD_INFO_MAGIC);
        {
            let at = (data_raw + module_offset) as usize;
            let module = &mut bytes[at..at + MODULE_PREFIX_WORDS * 8];
            let mut word = |index: usize, value: u64| put64(module, index * 8, value);
            word(0, pcln_vm);
            word(1, pcln_vm + 72);
            word(2, 8);
            word(3, 8);
            word(4, pcln_vm + 80);
            word(7, pcln_vm + 88);
            word(10, pcln_vm + 88);
            word(13, pcln_vm + functab);
            word(14, pcln_len - functab);
            word(15, pcln_len - functab);
            word(16, pcln_vm + functab);
            word(17, functions as u64 + 1);
            word(18, functions as u64 + 1);
            word(20, IMAGE_BASE + 0x1000 + 0x10);
            word(21, IMAGE_BASE + 0x1000 + terminal);
            word(22, IMAGE_BASE + 0x1000);
            word(23, IMAGE_BASE + 0x1000 + terminal);
        }
        let segment = |address, raw, size, readable, writable, executable| Segment {
            name: None,
            address,
            memory_size: size,
            file_offset: raw,
            file_size: size,
            readable,
            writable,
            executable,
        };
        GoPeFixture {
            bytes,
            segments: vec![
                segment(IMAGE_BASE + 0x1000, text_raw, text_size, true, false, true),
                segment(pcln_vm, rdata_raw, pcln_len, true, false, false),
                segment(
                    IMAGE_BASE + data_rva,
                    data_raw,
                    data_size,
                    true,
                    true,
                    false,
                ),
            ],
        }
    }

    fn parse_fixture(fixture: GoPeFixture, limit: usize) -> Result<Option<GoImageFunctions>> {
        parse_fixture_as(fixture, limit, Layout::Declared)
    }

    fn parse_fixture_as(
        fixture: GoPeFixture,
        limit: usize,
        layout: Layout,
    ) -> Result<Option<GoImageFunctions>> {
        let input = ImageInput::from_bytes(std::sync::Arc::from(fixture.bytes));
        parse(input, &fixture.segments, limit, layout)
    }

    /// H5: a fixed 20,000-function cap hid every later Go function from
    /// discovery and naming. The pclntab's own row checks bound the count.
    #[test]
    fn h5_go_tables_keep_functions_past_the_old_cap() -> Result<()> {
        let functions = 20_001;
        let fixture = go_pe_fixture(functions, 0x100, 0x1000);
        let parsed =
            parse_fixture(fixture, crate::image::MAX_GO_FUNCTIONS)?.context("missing Go image")?;
        assert_eq!(parsed.table.total, functions);
        assert_eq!(parsed.table.entries.len(), functions);
        assert!(!parsed.table.truncated);
        let last = parsed.table.entries.last().context("missing last entry")?;
        assert_eq!(
            last.address,
            IMAGE_BASE + 0x1000 + 0x10 + 16 * (functions as u64 - 1)
        );
        assert_eq!(last.end, last.address + 0x10);
        assert_eq!(last.name.as_deref(), Some("foo"));
        Ok(())
    }

    /// An image dumped from memory: raw data longer than VirtualSize is not
    /// part of the section, in memory or in the file.
    #[test]
    fn raw_data_past_virtual_size_does_not_overlap_the_next_section() -> Result<()> {
        const TEXT: usize = 0x188;
        let loaded =
            |fixture| parse_fixture_as(fixture, crate::image::MAX_GO_FUNCTIONS, Layout::Loaded);
        let mut fixture = go_pe_fixture(2, 0x100, 0x1000);
        // `.text` (VirtualSize 0x1000 at RVA 0x1000, file 0x200) declares
        // 0x40 more raw bytes: past `.rdata`'s RVA and into its file bytes.
        put32(&mut fixture.bytes, TEXT + 16, 0x1040);
        let parsed = loaded(fixture)?.context("missing Go image")?;
        assert_eq!(parsed.table.total, 2);
        // Analysis reads the section table as 0.2.2 did and finds no tables.
        let mut fixture = go_pe_fixture(2, 0x100, 0x1000);
        put32(&mut fixture.bytes, TEXT + 16, 0x1040);
        let error = parse_fixture(fixture, crate::image::MAX_GO_FUNCTIONS)
            .err()
            .context("accepted the image")?;
        assert_eq!(error.to_string(), "overlapping PE virtual sections");

        // Sections whose VirtualSize overlaps are still refused.
        let mut fixture = go_pe_fixture(2, 0x100, 0x1000);
        put32(&mut fixture.bytes, TEXT + 8, 0x1001);
        let error = loaded(fixture).err().context("accepted the image")?;
        assert!(
            error
                .to_string()
                .contains("overlapping PE virtual sections")
        );

        // And so is raw data past the end of the file, clipped or not.
        let mut fixture = go_pe_fixture(2, 0x100, 0x1000);
        let length = fixture.bytes.len() as u32;
        put32(&mut fixture.bytes, TEXT + 16, length);
        let error = loaded(fixture).err().context("accepted the image")?;
        assert!(error.to_string().contains("invalid PE section bounds"));
        Ok(())
    }

    /// H5: a `.data` section over 4 MiB refused the whole Go image before the
    /// module search began, although the runtime moduledata record can sit
    /// anywhere in the section.
    #[test]
    fn h5_go_module_search_reaches_beyond_the_old_section_limit() -> Result<()> {
        let functions = 2;
        let module_offset = 5 * 1024 * 1024;
        let fixture = go_pe_fixture(functions, module_offset, 6 * 1024 * 1024);
        let parsed =
            parse_fixture(fixture, crate::image::MAX_GO_FUNCTIONS)?.context("missing Go image")?;
        assert_eq!(parsed.table.total, functions);
        assert_eq!(parsed.table.entries.len(), functions);
        assert_eq!(parsed.table.entries[0].address, IMAGE_BASE + 0x1000 + 0x10);
        assert!(!parsed.table.truncated);
        Ok(())
    }

    /// H5: the streamed module search must cover a record whose 24-word
    /// window crosses a chunk boundary and one at the very end of the
    /// section. Dropping the per-chunk overlap would miss the first.
    #[test]
    fn h5_go_module_search_covers_chunk_boundaries() -> Result<()> {
        let functions = 2;
        let window = (MODULE_PREFIX_WORDS * 8) as u64;
        for (module_offset, data_size) in [
            // The first window past the one chunk 0 can hold: only the full
            // per-chunk overlap recovers it.
            (
                MODULE_SEARCH_CHUNK_BYTES - window + 8,
                MODULE_SEARCH_CHUNK_BYTES + 0x100,
            ),
            // The last window of the section, in a partial final chunk.
            (
                2 * MODULE_SEARCH_CHUNK_BYTES + 0x2000 - window,
                2 * MODULE_SEARCH_CHUNK_BYTES + 0x2000,
            ),
        ] {
            let fixture = go_pe_fixture(functions, module_offset, data_size);
            let parsed = parse_fixture(fixture, crate::image::MAX_GO_FUNCTIONS)?
                .context("missing Go image")?;
            assert_eq!(parsed.table.entries.len(), functions);
        }
        Ok(())
    }
}
