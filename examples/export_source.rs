use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use object::{Object, ObjectSection, ObjectSymbol, SymbolKind};

struct FuncJob {
    address: u64,
    size: u64,
    symbol_name: Option<String>,
    source_file: String,
    compile_unit: Option<String>,
    decl_line: Option<u32>,
    dwarf_signature: Option<String>,
}

struct DecompResult {
    index: usize,
    status: String,
    opaque_count: usize,
    types_applied: bool,
    header_rewritten: bool,
    substitutions: usize,
    lines: Vec<String>,
    line_count: usize,
}

fn sanitize_segment(seg: &str) -> String {
    let mut out = String::with_capacity(seg.len().min(96));
    for c in seg.chars() {
        let mapped = match c {
            '<' | '>' | ':' | '"' | '|' | '?' | '*' | '/' | '\\' | ' ' => '_',
            c if c.is_control() => '_',
            c => c,
        };
        out.push(mapped);
        if out.len() >= 96 {
            break;
        }
    }
    out.trim_matches(|c| c == '.' || c == '_' || c == ' ')
        .to_owned()
}

fn normalize_rel_path(raw: &str) -> String {
    let s = raw.replace('\\', "/");
    let trimmed = if let Some(pos) = s.to_ascii_lowercase().find("/trunk/") {
        &s[pos + "/trunk/".len()..]
    } else if let Some(pos) = s.to_ascii_lowercase().find("/usr/local/cell/") {
        &s[pos + 1..]
    } else if s.len() >= 3 && s.as_bytes()[1] == b':' && s.as_bytes()[2] == b'/' {
        &s[3..]
    } else {
        s.trim_start_matches('/')
    };
    let mut parts = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            continue;
        }
        let clean: String = seg
            .chars()
            .map(|c| match c {
                '<' | '>' | ':' | '"' | '|' | '?' | '*' => '_',
                c if c.is_control() => '_',
                c => c,
            })
            .collect();
        if !clean.is_empty() {
            parts.push(clean);
        }
    }
    if parts.is_empty() {
        "_unattributed/misc.c".to_owned()
    } else {
        parts.join("/")
    }
}

/// Ensures exported source file paths have a clean C/C++ extension without
/// appending `.decompiled.c` onto files that already have a source extension.
fn clean_source_rel_path(rel: &str) -> String {
    let lower = rel.to_ascii_lowercase();
    if lower.ends_with(".c")
        || lower.ends_with(".cpp")
        || lower.ends_with(".cc")
        || lower.ends_with(".cxx")
        || lower.ends_with(".h")
        || lower.ends_with(".hpp")
        || lower.ends_with(".hxx")
        || lower.ends_with(".inl")
        || lower.ends_with(".s")
        || lower.ends_with(".asm")
    {
        rel.to_owned()
    } else {
        // Extensionless C++ standard headers like `usr/local/cell/.../include/vector`
        format!("{rel}.hpp")
    }
}

/// Ensures exported header paths under `headers/` end in `.h` without doubling `.h.h`.
fn clean_header_rel_path(rel: &str) -> String {
    let lower = rel.to_ascii_lowercase();
    if lower.ends_with(".h") || lower.ends_with(".hpp") || lower.ends_with(".hxx") {
        rel.to_owned()
    } else {
        format!("{rel}.h")
    }
}

/// Splits a demangled C++ qualified name into scope segments, ignoring `::`
/// inside template `<...>` arguments and parameter `(...)` lists.
fn split_cpp_scopes(demangled: &str) -> Vec<String> {
    // Strip leading return type if present before the function name, and strip `(...)` params.
    let mut depth_angle = 0i32;
    let mut paren_pos = None;
    for (i, ch) in demangled.char_indices() {
        match ch {
            '<' => depth_angle += 1,
            '>' => depth_angle = (depth_angle - 1).max(0),
            '(' if depth_angle == 0 => {
                paren_pos = Some(i);
                break;
            }
            _ => {}
        }
    }
    let head = paren_pos.map_or(demangled, |p| &demangled[..p]).trim();
    // Skip leading `non-virtual thunk to ` / `virtual thunk to ` / `vtable for ` prefixes.
    let head = head
        .strip_prefix("non-virtual thunk to ")
        .or_else(|| head.strip_prefix("virtual thunk to "))
        .or_else(|| head.strip_prefix("construction vtable for "))
        .or_else(|| head.strip_prefix("typeinfo for "))
        .or_else(|| head.strip_prefix("vtable for "))
        .unwrap_or(head)
        .trim();
    // Drop leading return type tokens if space appears outside `<...>` before the qualified name.
    let mut last_space = None;
    depth_angle = 0;
    for (i, ch) in head.char_indices() {
        match ch {
            '<' => depth_angle += 1,
            '>' => depth_angle = (depth_angle - 1).max(0),
            ' ' if depth_angle == 0 => {
                // Keep `operator new`, `operator delete`, etc. attached to the name.
                if !head[i + 1..].starts_with("new")
                    && !head[i + 1..].starts_with("delete")
                    && !head[..i].ends_with("operator")
                {
                    last_space = Some(i);
                }
            }
            _ => {}
        }
    }
    let qual = last_space.map_or(head, |p| head[p + 1..].trim());
    // Split on top-level `::` and strip template argument lists `<...>` from each segment.
    let mut segs = Vec::new();
    let mut cur = String::new();
    let bytes = qual.as_bytes();
    let mut i = 0;
    depth_angle = 0;
    while i < bytes.len() {
        let ch = qual[i..].chars().next().unwrap();
        if ch == '<' {
            depth_angle += 1;
            i += ch.len_utf8();
        } else if ch == '>' {
            depth_angle = (depth_angle - 1).max(0);
            i += ch.len_utf8();
        } else if depth_angle == 0 && qual[i..].starts_with("::") {
            if !cur.trim().is_empty() {
                segs.push(cur.trim().to_owned());
            }
            cur.clear();
            i += 2;
        } else {
            if depth_angle == 0 {
                cur.push(ch);
            }
            i += ch.len_utf8();
        }
    }
    if !cur.trim().is_empty() {
        segs.push(cur.trim().to_owned());
    }
    segs
}

/// Derives a clean hierarchical file path from namespace / class / SDK prefix
/// for functions that have no DWARF `source_file` or enclosing compile unit.
fn classify_by_namespace(raw_sym: Option<&str>) -> String {
    let Some(raw) = raw_sym.filter(|s| !s.is_empty()) else {
        return "_unattributed/unnamed.c".to_owned();
    };
    let demangled = zword::decompile::callees::display_name(raw, "elf");
    let scopes = split_cpp_scopes(&demangled);
    // C++ qualified symbol: `Ns1::Ns2::Class::Method` -> `_by_namespace/Ns1/Ns2/Class.cpp`
    if scopes.len() >= 2 {
        let owner = &scopes[..scopes.len() - 1];
        let mut path_parts: Vec<String> = Vec::with_capacity(owner.len() + 1);
        path_parts.push("_by_namespace".to_owned());
        // Cap directory depth at 5 so deeply nested templates stay readable.
        for seg in owner.iter().take(5) {
            let clean = sanitize_segment(seg);
            if !clean.is_empty() {
                path_parts.push(clean);
            }
        }
        if path_parts.len() >= 2 {
            let last = path_parts.pop().unwrap();
            path_parts.push(format!("{last}.cpp"));
            return path_parts.join("/");
        }
    }

    // Flat C / SDK / middleware symbols: group by recognizable subsystem prefix.
    let base = raw.trim_start_matches('.');
    let lower = base.to_ascii_lowercase();
    if let Some(rest) = base
        .strip_prefix("cell")
        .or_else(|| base.strip_prefix("_cell"))
    {
        let module: String = rest
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric())
            .take(16)
            .collect();
        let group = if module.starts_with("Gcm") {
            "cellGcm"
        } else if module.starts_with("Spurs") {
            "cellSpurs"
        } else if module.starts_with("Fs") {
            "cellFs"
        } else if module.starts_with("Audio") || module.starts_with("Voice") {
            "cellAudio"
        } else if module.starts_with("Sysutil") {
            "cellSysutil"
        } else if module.starts_with("Font") {
            "cellFont"
        } else if module.starts_with("Net")
            || module.starts_with("Http")
            || module.starts_with("Ssl")
        {
            "cellNet"
        } else if module.starts_with("Pad")
            || module.starts_with("Kb")
            || module.starts_with("Mouse")
        {
            "cellInput"
        } else if module.starts_with("Resc") || module.starts_with("Video") {
            "cellVideo"
        } else if module.starts_with("Dmux")
            || module.starts_with("Vdec")
            || module.starts_with("Adec")
        {
            "cellMedia"
        } else if module.starts_with("Sync") {
            "cellSync"
        } else {
            "cellMisc"
        };
        return format!("_by_namespace/cell/{group}.c");
    }
    if base.starts_with("sce") || base.starts_with("_sce") {
        let group = if lower.contains("np") {
            "sceNp"
        } else {
            "sceMisc"
        };
        return format!("_by_namespace/sce/{group}.c");
    }
    if base.starts_with("sys_") || base.starts_with("_sys_") {
        return "_by_namespace/lv2/sys.c".to_owned();
    }
    if base.starts_with("hk") || base.starts_with("HK") {
        return "_by_namespace/havok/hkMisc.cpp".to_owned();
    }
    if base.starts_with("lua") || base.starts_with("luaL_") || base.starts_with("luaO_") {
        return "_by_namespace/lua/lua.c".to_owned();
    }
    if base.starts_with("zlib")
        || base.starts_with("inflate")
        || base.starts_with("deflate")
        || base.starts_with("crc32")
        || base.starts_with("adler32")
    {
        return "_by_namespace/zlib/zlib.c".to_owned();
    }
    if base.starts_with("png_")
        || base.starts_with("jpeg_")
        || base.starts_with("ogg_")
        || base.starts_with("vorbis_")
    {
        let prefix = base.split('_').next().unwrap_or("codec");
        return format!("_by_namespace/thirdparty/{prefix}.c");
    }
    if base.starts_with("_savegpr")
        || base.starts_with("_restgpr")
        || base.starts_with("_savefpr")
        || base.starts_with("_restfpr")
        || base.starts_with("_savevmx")
        || base.starts_with("_restvmx")
        || base.starts_with("__")
        || base.starts_with("_Sn")
        || base.starts_with("_sn")
    {
        return "_by_namespace/crt/runtime.c".to_owned();
    }
    if let Some(prefix) = base
        .split('_')
        .next()
        .filter(|p| p.len() >= 3 && p.len() <= 24)
        && base.contains('_')
    {
        let clean = sanitize_segment(prefix);
        if !clean.is_empty() {
            return format!("_by_namespace/c/{clean}.c");
        }
    }
    "_unattributed/misc.c".to_owned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: export_source <input.elf> <output_dir> [threads]");
        std::process::exit(2);
    }
    let elf_path = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let threads: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        })
        .max(1);

    let t_total = Instant::now();
    eprintln!(
        "[export] input={} output={} threads={threads}",
        elf_path.display(),
        out_dir.display()
    );

    // ------------------------------------------------------------------
    // Phase 0: Image Open + CalleeNames (symbols, strings, SNC millicode)
    // ------------------------------------------------------------------
    let t_open = Instant::now();
    let img = Arc::new(zword::image::Image::open(&elf_path).expect("zword Image::open failed"));
    let parent = elf_path.parent().unwrap_or_else(|| Path::new("."));
    let mut callees =
        zword::decompile::callees::CalleeNames::build(&img, Some((parent, elf_path.as_path())));
    let file_bytes = fs::read(&elf_path).expect("read elf failed");
    let open_secs = t_open.elapsed().as_secs_f64();
    eprintln!(
        "[phase 0] image open + symbol/string/millicode tables: {:.2}s (arch={}, format={})",
        open_secs, img.info.architecture, img.info.format
    );

    // ------------------------------------------------------------------
    // Phase 1: Full DWARF + .debug_line Parse + In-Memory Type Index
    // ------------------------------------------------------------------
    let t_dwarf = Instant::now();
    let obj = object::File::parse(&*file_bytes).expect("object parse failed");
    let get_sec = |name: &str| obj.section_by_name(name).and_then(|s| s.data().ok());
    let sections = zword::types::dwarf::Sections {
        info: get_sec(".debug_info"),
        abbrev: get_sec(".debug_abbrev"),
        str: get_sec(".debug_str"),
        line_str: get_sec(".debug_line_str"),
        str_offsets: get_sec(".debug_str_offsets"),
        addr: get_sec(".debug_addr"),
        ranges: get_sec(".debug_ranges"),
        rnglists: get_sec(".debug_rnglists"),
        loc: get_sec(".debug_loc"),
        loclists: get_sec(".debug_loclists"),
        types: get_sec(".debug_types"),
        line: get_sec(".debug_line"),
        relocated: None,
        symbols: None,
    };
    let dwarf_arch = match img.info.architecture.as_str() {
        "cell_ppu" | "ppc64" | "ppc64le" => zword::types::dwarf::Arch::PowerPc64,
        "ppc" => zword::types::dwarf::Arch::PowerPc32,
        "x86_64" => zword::types::dwarf::Arch::X86_64,
        "i386" => zword::types::dwarf::Arch::X86,
        "aarch64" => zword::types::dwarf::Arch::Aarch64,
        "arm" => zword::types::dwarf::Arch::Arm,
        _ => zword::types::dwarf::Arch::Other,
    };
    let little_endian = matches!(
        img.info.architecture.as_str(),
        "x86_64" | "i386" | "aarch64" | "arm" | "ppc64le"
    );
    let dinfo = zword::types::dwarf::read(
        &sections,
        little_endian,
        dwarf_arch,
        &zword::types::model::DebugLimits::default(),
    );
    let dwarf_secs = t_dwarf.elapsed().as_secs_f64();
    eprintln!(
        "[phase 1a] DWARF parse: {:.2}s (CUs={}, types={}, funcs={}, globals={}, truncated={})",
        dwarf_secs,
        dinfo.compile_units.len(),
        dinfo.types.len(),
        dinfo.functions.len(),
        dinfo.globals.len(),
        dinfo.truncated
    );

    let t_type_index = Instant::now();
    let (abi, platform) = zword::types::store::abi_for(&img.info.format, &img.info.architecture)
        .unwrap_or((
            zword::types::model::Abi::CELL_PPU_ILP32,
            zword::types::builtin::Platform::Posix,
        ));
    let ann_set = zword::types::store::annotation_set_from_debug_info(
        &dinfo,
        &abi,
        platform,
        &img.info.format,
        &img.info.architecture,
    );
    let mut tls_symbols: HashMap<i64, String> = HashMap::new();
    let mut data_symbols: HashMap<u64, String> = HashMap::new();
    let mut vtable_slots: HashMap<(String, u64), String> = HashMap::new();
    let is_ppc = matches!(
        img.info.architecture.as_str(),
        "cell_ppu" | "cell-ppu" | "ppc64" | "ppc64le" | "powerpc64" | "powerpc64le"
    );
    let short_method_name = |demangled: &str| -> String {
        // Strip parameter list `(args...)` (and trailing `const`) before taking the last `::` component.
        let no_params = if let Some(paren) = demangled.find('(') {
            &demangled[..paren]
        } else {
            demangled
        };
        let trimmed = no_params
            .strip_prefix("non-virtual thunk to ")
            .or_else(|| no_params.strip_prefix("virtual thunk to "))
            .unwrap_or(no_params)
            .trim();
        trimmed.rsplit("::").next().unwrap_or(trimmed).to_owned()
    };
    let mut code_short_names: HashMap<u64, String> = HashMap::new();
    for f in &dinfo.functions {
        if f.low != 0 && !f.name.is_empty() {
            let short = short_method_name(&f.name);
            if !short.is_empty() {
                code_short_names.entry(f.low).or_insert(short);
            }
        }
    }
    for sym in obj.symbols() {
        if sym.kind() == SymbolKind::Text
            && sym.address() != 0
            && let Ok(raw) = sym.name()
            && !raw.is_empty()
        {
            let stripped = raw.strip_prefix('.').unwrap_or(raw);
            let full = zword::symbols::demangle(stripped)
                .map(|(s, _)| s)
                .unwrap_or_else(|| zword::decompile::callees::display_name(stripped, "elf"));
            let short = short_method_name(&full);
            if !short.is_empty() {
                code_short_names.entry(sym.address()).or_insert(short);
            }
        }
    }
    let read_be_u32 = |addr: u64| -> Option<u32> {
        for sec in obj.sections() {
            let start = sec.address();
            let size = sec.size();
            if addr >= start && addr + 4 <= start + size {
                let data = sec.data().ok()?;
                let off = usize::try_from(addr - start).ok()?;
                let slice = data.get(off..off + 4)?;
                return Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]));
            }
        }
        None
    };
    // Pre-index class inheritance offsets `(derived_class, byte_offset) -> base_class`
    // so secondary vtables (`offset_to_top < 0`) inside `_ZTV...` map directly
    // to their secondary base interfaces (e.g. `Button` at +0xec -> `IButton`).
    let mut direct_bases: HashMap<String, Vec<(u64, String)>> = HashMap::new();
    let mut primary_base: HashMap<String, String> = HashMap::new();
    for td in &dinfo.types {
        if td.kind == zword::types::model::DefKind::Struct {
            for f in &td.fields {
                if f.name.starts_with("__base_")
                    && let zword::types::model::Ty::Named {
                        kind: zword::types::model::DefKind::Struct,
                        name: base_name,
                    } = &f.ty
                {
                    direct_bases
                        .entry(td.name.clone())
                        .or_default()
                        .push((f.offset, base_name.clone()));
                    if f.name == "__base_0" && f.offset == 0 {
                        primary_base.insert(td.name.clone(), base_name.clone());
                    }
                }
            }
        }
    }
    let resolve_base_at_offset = |root: &str, target_off: u64| -> Option<String> {
        let mut stack: Vec<(&str, u64)> = vec![(root, 0)];
        let mut visited = 0usize;
        while let Some((cls, cur_off)) = stack.pop() {
            if visited >= 64 {
                break;
            }
            visited += 1;
            if let Some(bases) = direct_bases.get(cls) {
                for (off, base_name) in bases {
                    let total = cur_off.saturating_add(*off);
                    if total == target_off && *off > 0 {
                        return Some(base_name.clone());
                    }
                    if total <= target_off {
                        stack.push((base_name.as_str(), total));
                    }
                }
            }
        }
        None
    };

    let is_cell_ppu = matches!(img.info.architecture.as_str(), "cell_ppu" | "cell-ppu");
    for sym in obj.symbols() {
        let Ok(raw) = sym.name() else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        if is_ppc
            && sym.kind() == SymbolKind::Tls
            && let Ok(tls_off) = i64::try_from(sym.address())
        {
            let disp = tls_off - 0x7000;
            let shown = zword::decompile::callees::display_name(raw, "elf");
            tls_symbols.entry(disp).or_insert(shown);
            continue;
        }
        if sym.address() == 0 {
            continue;
        }
        if raw.starts_with("_ZTV") {
            let demangled = zword::symbols::demangle(raw)
                .map(|(s, _)| s)
                .unwrap_or_else(|| zword::decompile::callees::display_name(raw, "elf"));
            let class_name = demangled
                .strip_prefix("vtable for ")
                .unwrap_or(&demangled)
                .trim();
            if !class_name.is_empty() {
                let ptr_sz: u64 = if is_cell_ppu { 4 } else { 8 };
                let vptr_addr = sym.address() + 2 * ptr_sz;
                data_symbols
                    .entry(vptr_addr)
                    .or_insert_with(|| format!("&{class_name}::vftable"));
                data_symbols
                    .entry(sym.address())
                    .or_insert_with(|| format!("&{class_name}::vftable_base"));
                if is_cell_ppu && sym.size() > 8 {
                    let opd_range = obj
                        .section_by_name(".opd")
                        .map(|s| (s.address(), s.address() + s.size()));
                    let primary_ti = read_be_u32(sym.address() + 4).unwrap_or(0);
                    let total_bytes = sym.size().min(16384);
                    let mut pos = 8u64;
                    let mut slot_off = 0u64;
                    let mut cur_class: Option<String> = Some(class_name.to_owned());
                    while pos + 4 <= total_bytes {
                        // Detect start of a secondary sub-vtable:
                        // `[offset_to_top: i32 (< 0), typeinfo_ptr: u32 (== primary_ti)]`.
                        if pos + 8 <= total_bytes
                            && let Some(raw_ott) = read_be_u32(sym.address() + pos)
                            && let Some(raw_ti) = read_be_u32(sym.address() + pos + 4)
                        {
                            let ott = raw_ott as i32;
                            if ott < 0
                                && ott >= -0x10_0000
                                && raw_ti == primary_ti
                                && (primary_ti != 0
                                    || resolve_base_at_offset(class_name, (-ott) as u64).is_some())
                            {
                                let delta = (-ott) as u64;
                                cur_class = resolve_base_at_offset(class_name, delta);
                                slot_off = 0;
                                pos += 8;
                                continue;
                            }
                        }
                        if let Some(target_class) = &cur_class
                            && let Some(opd_ptr) = read_be_u32(sym.address() + pos)
                            && opd_ptr != 0
                        {
                            let ptr = u64::from(opd_ptr);
                            let code = if let Some((lo, hi)) = opd_range
                                && ptr >= lo
                                && ptr + 8 <= hi
                                && let Some(target) = read_be_u32(ptr)
                            {
                                u64::from(target)
                            } else {
                                ptr
                            };
                            if let Some(method) = code_short_names.get(&code) {
                                let key = (target_class.clone(), slot_off);
                                if method != "__cxa_pure_virtual"
                                    || !vtable_slots.contains_key(&key)
                                {
                                    vtable_slots.insert(key, method.clone());
                                }
                            }
                        }
                        slot_off += 4;
                        pos += 4;
                    }
                }
            }
        } else if sym.kind() == SymbolKind::Data && !raw.starts_with(".L") {
            let shown = zword::decompile::callees::display_name(raw, "elf");
            if !shown.is_empty() {
                data_symbols
                    .entry(sym.address())
                    .or_insert_with(|| format!("&{shown}"));
            }
        }
    }
    let mut ro_segments: Vec<(u64, Vec<u8>)> = Vec::new();
    for sec in obj.sections() {
        let name = sec.name().unwrap_or("");
        if matches!(
            sec.kind(),
            object::SectionKind::Text | object::SectionKind::ReadOnlyData
        ) || name == ".rodata"
            || name == ".text"
        {
            if let Ok(data) = sec.data()
                && !data.is_empty()
                && sec.address() != 0
            {
                ro_segments.push((sec.address(), data.to_vec()));
            }
        }
    }
    // Seed DWARF `DW_AT_vtable_elem_location` virtual methods (covers pure-virtual
    // interfaces where `_ZTV` only holds `__cxa_pure_virtual` and classes without `_ZTV`).
    let vptr_slot_stride: u64 = if is_cell_ppu { 4 } else { 8 };
    for ((class_name, slot), method) in &dinfo.vtable_methods {
        let key = (class_name.clone(), slot * vptr_slot_stride);
        let replace = match vtable_slots.get(&key) {
            None => true,
            Some(existing) => existing == "__cxa_pure_virtual",
        };
        if replace {
            vtable_slots.insert(key, method.clone());
        }
    }
    // Propagate concrete derived-class vtable method names up to primary-base
    // (`__base_0` at offset 0) slots:
    // 1. Overwrite explicit `__cxa_pure_virtual` slots on bases that have `_ZTV`.
    // 2. For abstract bases without `_ZTV`, fill missing slots when all derived
    //    classes providing a concrete method at `(base, off)` agree on the name.
    let concrete_slots: Vec<(String, u64, String)> = vtable_slots
        .iter()
        .filter(|(_, m)| !m.is_empty() && *m != "__cxa_pure_virtual" && !m.starts_with('~'))
        .map(|((c, off), m)| (c.clone(), *off, m.clone()))
        .collect();
    let mut consensus: HashMap<(String, u64), Option<String>> = HashMap::new();
    for (derived, off, method) in &concrete_slots {
        let mut cur = derived.as_str();
        for _ in 0..8 {
            let Some(base) = primary_base.get(cur) else {
                break;
            };
            let key = (base.clone(), *off);
            if vtable_slots
                .get(&key)
                .is_some_and(|existing| existing == "__cxa_pure_virtual")
            {
                vtable_slots.insert(key.clone(), method.clone());
            } else if !vtable_slots.contains_key(&key) {
                consensus
                    .entry(key)
                    .and_modify(|slot| {
                        if slot.as_deref() != Some(method.as_str()) {
                            *slot = None;
                        }
                    })
                    .or_insert_with(|| Some(method.clone()));
            }
            cur = base.as_str();
        }
    }
    for (key, method_opt) in consensus {
        if let Some(method) = method_opt {
            vtable_slots.entry(key).or_insert(method);
        }
    }
    let batch_types = zword::types::present::BatchContext::new(&ann_set).map(|bt| {
        bt.with_tls_symbols(tls_symbols)
            .with_data_symbols(data_symbols)
            .with_vtable_slots(vtable_slots)
            .with_ro_segments(ro_segments)
    });
    callees.set_dwarf_prototypes(&dinfo, &abi);
    let type_index_secs = t_type_index.elapsed().as_secs_f64();
    eprintln!(
        "[phase 1b] in-memory type index (abi={}): {:.2}s (entries={})",
        abi.name,
        type_index_secs,
        ann_set.len()
    );

    // Index DWARF functions by address and CU address ranges for fallback attribution.
    let mut dwarf_fn_by_addr: HashMap<u64, &zword::types::model::Function> =
        HashMap::with_capacity(dinfo.functions.len());
    for f in &dinfo.functions {
        if f.low != 0 {
            dwarf_fn_by_addr.entry(f.low).or_insert(f);
        }
    }
    let mut cu_ranges: Vec<(u64, u64, &str)> = dinfo
        .compile_units
        .iter()
        .filter_map(|cu| Some((cu.low_pc?, cu.high_pc?, cu.name.as_str())))
        .filter(|(lo, hi, _)| hi > lo)
        .collect();
    cu_ranges.sort_unstable_by_key(|(lo, hi, _)| (*lo, *hi));

    let find_cu_for_addr = |addr: u64| -> Option<&str> {
        let idx = cu_ranges.partition_point(|(lo, _, _)| *lo <= addr);
        for &(lo, hi, name) in cu_ranges[..idx].iter().rev().take(8) {
            if addr >= lo && addr < hi {
                return Some(name);
            }
        }
        None
    };

    let stub_range = obj
        .section_by_name(".sceStub.text")
        .map(|s| (s.address(), s.address() + s.size()));

    // Gather all unique executable function starts from ELF STT_FUNC + DWARF functions.
    let mut func_map: BTreeMap<u64, (u64, Option<String>)> = BTreeMap::new();
    for sym in obj.symbols() {
        if sym.kind() == SymbolKind::Text && sym.address() != 0 {
            let addr = sym.address();
            if img.is_executable_address(addr) {
                let name = sym.name().ok().filter(|n| !n.is_empty()).map(str::to_owned);
                let entry = func_map.entry(addr).or_insert((sym.size(), name.clone()));
                if entry.0 == 0 && sym.size() > 0 {
                    entry.0 = sym.size();
                }
                if entry.1.is_none() {
                    entry.1 = name;
                }
            }
        }
    }
    for f in &dinfo.functions {
        if f.low != 0 && img.is_executable_address(f.low) {
            func_map
                .entry(f.low)
                .or_insert_with(|| (0, Some(f.name.clone())));
        }
    }

    let mut attributed_dwarf = 0usize;
    let mut attributed_stub = 0usize;
    let mut attributed_namespace = 0usize;
    let mut attributed_misc = 0usize;

    let jobs: Vec<FuncJob> = func_map
        .into_iter()
        .map(|(address, (size, symbol_name))| {
            let dfn = dwarf_fn_by_addr.get(&address).copied();
            let raw_src = dfn
                .and_then(|f| f.source_file.as_deref())
                .or_else(|| dfn.and_then(|f| f.compile_unit.as_deref()))
                .or_else(|| find_cu_for_addr(address));
            let source_file = if let Some(src) = raw_src {
                attributed_dwarf += 1;
                clean_source_rel_path(&normalize_rel_path(src))
            } else if stub_range.is_some_and(|(lo, hi)| address >= lo && address < hi) {
                attributed_stub += 1;
                "_stubs/sceStub.c".to_owned()
            } else {
                let ns_path = classify_by_namespace(symbol_name.as_deref());
                if ns_path.starts_with("_by_namespace/") {
                    attributed_namespace += 1;
                } else {
                    attributed_misc += 1;
                }
                ns_path
            };
            let compile_unit = dfn
                .and_then(|f| f.compile_unit.clone())
                .or_else(|| find_cu_for_addr(address).map(str::to_owned));
            let decl_line = dfn.and_then(|f| f.decl_line);
            let dwarf_signature = dfn.map(|f| {
                let display = f.name.as_str();
                zword::types::c::render_signature(display, &f.signature)
            });
            FuncJob {
                address,
                size,
                symbol_name,
                source_file,
                compile_unit,
                decl_line,
                dwarf_signature,
            }
        })
        .collect();

    let total_funcs = jobs.len();
    drop(obj);
    drop(file_bytes);
    eprintln!(
        "[prep] queued={total_funcs} (dwarf_src={attributed_dwarf}, namespace={attributed_namespace}, stubs={attributed_stub}, misc={attributed_misc})"
    );

    // ------------------------------------------------------------------
    // Phase 2: Parallel CFG Analysis (timed separately)
    // ------------------------------------------------------------------
    let t_analysis = Instant::now();
    let limits = zword::analysis::Limits {
        max_instructions: 65_536,
        max_blocks: 16_384,
    };
    let next_idx = AtomicUsize::new(0);
    let done_analysis = AtomicUsize::new(0);
    let analysis_failed = AtomicUsize::new(0);
    let total_blocks = AtomicUsize::new(0);
    let total_insns = AtomicUsize::new(0);
    let total_jts = AtomicUsize::new(0);

    let mut graphs: Vec<Option<zword::analysis::FunctionGraph>> =
        (0..total_funcs).map(|_| None).collect();
    let per_thread_graphs: Vec<Vec<(usize, zword::analysis::FunctionGraph)>> =
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let img = &img;
                let jobs = &jobs;
                let next_idx = &next_idx;
                let done_analysis = &done_analysis;
                let analysis_failed = &analysis_failed;
                let total_blocks = &total_blocks;
                let total_insns = &total_insns;
                let total_jts = &total_jts;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(total_funcs / threads + 64);
                    loop {
                        let i = next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= jobs.len() {
                            break;
                        }
                        match zword::analysis::analyze_function(img, jobs[i].address, limits) {
                            Ok(graph) => {
                                total_blocks.fetch_add(graph.blocks.len(), Ordering::Relaxed);
                                let insns: usize =
                                    graph.blocks.iter().map(|b| b.instructions.len()).sum();
                                total_insns.fetch_add(insns, Ordering::Relaxed);
                                let jts: usize = graph
                                    .blocks
                                    .iter()
                                    .flat_map(|b| &b.instructions)
                                    .filter(|r| r.jump_table.is_some())
                                    .count();
                                total_jts.fetch_add(jts, Ordering::Relaxed);
                                local.push((i, graph));
                            }
                            Err(_) => {
                                analysis_failed.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let d = done_analysis.fetch_add(1, Ordering::Relaxed) + 1;
                        if d % 10_000 == 0 || d == jobs.len() {
                            eprintln!(
                                "  [analysis] {d}/{total_funcs} ({:.1}s)",
                                t_analysis.elapsed().as_secs_f64()
                            );
                        }
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("analysis worker panicked"))
                .collect()
        });
    for batch in per_thread_graphs {
        for (i, g) in batch {
            graphs[i] = Some(g);
        }
    }
    let analysis_secs = t_analysis.elapsed().as_secs_f64();
    let analyzed_ok = total_funcs - analysis_failed.load(Ordering::Relaxed);
    eprintln!(
        "[phase 2] CFG analysis: {:.2}s (ok={analyzed_ok}, failed={}, blocks={}, insns={}, jump_tables={}, {:.0} funcs/s)",
        analysis_secs,
        analysis_failed.load(Ordering::Relaxed),
        total_blocks.load(Ordering::Relaxed),
        total_insns.load(Ordering::Relaxed),
        total_jts.load(Ordering::Relaxed),
        (total_funcs as f64) / analysis_secs.max(0.001)
    );

    // Fill in stripped interprocedural summaries for the ~18k non-DWARF functions
    // (CRT, middleware, SDK) while keeping DWARF prototypes authoritative.
    let analyzed_pairs: Vec<(u64, zword::analysis::FunctionGraph)> = graphs
        .iter()
        .enumerate()
        .filter_map(|(i, g)| g.as_ref().map(|g| (jobs[i].address, g.clone())))
        .collect();
    callees.infer_stripped_summaries(&analyzed_pairs);
    let callees = Arc::new(callees);

    // ------------------------------------------------------------------
    // Phase 3: Parallel Decompilation + Type Application (timed separately)
    // ------------------------------------------------------------------
    let t_decomp = Instant::now();
    let ctx = Arc::new(zword::decompile::pipeline::Context::for_profile(
        zword::decompile::profile::current(),
    ));
    let next_idx = AtomicUsize::new(0);
    let done_decomp = AtomicUsize::new(0);
    let count_complete = AtomicUsize::new(0);
    let count_partial = AtomicUsize::new(0);
    let count_other = AtomicUsize::new(0);
    let count_typed = AtomicUsize::new(0);
    let count_headers_rewritten = AtomicUsize::new(0);
    let total_substitutions = AtomicUsize::new(0);
    let total_lines = AtomicUsize::new(0);
    let total_opaques = AtomicUsize::new(0);

    let per_thread_results: Vec<Vec<DecompResult>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let graphs = &graphs;
            let jobs = &jobs;
            let ctx = &ctx;
            let callees = &callees;
            let batch_types = &batch_types;
            let next_idx = &next_idx;
            let done_decomp = &done_decomp;
            let count_complete = &count_complete;
            let count_partial = &count_partial;
            let count_other = &count_other;
            let count_typed = &count_typed;
            let count_headers_rewritten = &count_headers_rewritten;
            let total_substitutions = &total_substitutions;
            let total_lines = &total_lines;
            let total_opaques = &total_opaques;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(total_funcs / threads + 64);
                loop {
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= graphs.len() {
                        break;
                    }
                    if let Some(graph) = &graphs[i] {
                        let out =
                            zword::decompile::pipeline::run_with(graph, ctx, callees.as_ref());
                        let status_str = format!("{:?}", out.decompilation.status);
                        match status_str.as_str() {
                            "Complete" => {
                                count_complete.fetch_add(1, Ordering::Relaxed);
                            }
                            "Partial" => {
                                count_partial.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                count_other.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let mut types_applied = false;
                        let mut header_rewritten = false;
                        let frame_size = zword::power_prologue_frame_size(graph);
                        let mut substitutions = 0usize;
                        let lines: Vec<String> = if let Some(bt) = batch_types
                            && let Some(applied) = bt.apply_with_frame(
                                jobs[i].address,
                                &out.decompilation.lines,
                                &[],
                                true,
                                frame_size,
                            ) {
                            let edit_count: usize = applied.edits.iter().map(Vec::len).sum();
                            if edit_count > 0 {
                                types_applied = true;
                                substitutions = edit_count;
                                count_typed.fetch_add(1, Ordering::Relaxed);
                                total_substitutions.fetch_add(edit_count, Ordering::Relaxed);
                            }
                            if applied
                                .edits
                                .iter()
                                .flatten()
                                .any(|edit| edit.kind == "signature")
                            {
                                header_rewritten = true;
                                count_headers_rewritten.fetch_add(1, Ordering::Relaxed);
                            }
                            zword::types::present::render_lines(
                                &out.decompilation.lines,
                                &applied.edits,
                            )
                        } else {
                            out.decompilation
                                .lines
                                .into_iter()
                                .map(|l| l.text)
                                .collect()
                        };
                        let opaques = lines.iter().filter(|l| l.contains("__opaque(")).count();
                        let lcnt = lines.len();
                        total_lines.fetch_add(lcnt, Ordering::Relaxed);
                        total_opaques.fetch_add(opaques, Ordering::Relaxed);
                        local.push(DecompResult {
                            index: i,
                            status: status_str,
                            opaque_count: opaques,
                            types_applied,
                            header_rewritten,
                            substitutions,
                            lines,
                            line_count: lcnt,
                        });
                    }
                    let d = done_decomp.fetch_add(1, Ordering::Relaxed) + 1;
                    if d % 10_000 == 0 || d == graphs.len() {
                        eprintln!(
                            "  [decompile+types] {d}/{total_funcs} ({:.1}s)",
                            t_decomp.elapsed().as_secs_f64()
                        );
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("decompile worker panicked"))
            .collect()
    });
    drop(graphs);
    let decomp_secs = t_decomp.elapsed().as_secs_f64();
    eprintln!(
        "[phase 3] decompile + types: {:.2}s (complete={}, partial={}, typed_funcs={}, headers_rewritten={}, substitutions={}, lines={}, opaques={}, {:.0} funcs/s)",
        decomp_secs,
        count_complete.load(Ordering::Relaxed),
        count_partial.load(Ordering::Relaxed),
        count_typed.load(Ordering::Relaxed),
        count_headers_rewritten.load(Ordering::Relaxed),
        total_substitutions.load(Ordering::Relaxed),
        total_lines.load(Ordering::Relaxed),
        total_opaques.load(Ordering::Relaxed),
        (analyzed_ok as f64) / decomp_secs.max(0.001)
    );

    // ------------------------------------------------------------------
    // Phase 4: Write Source-File-Grouped Export (clean paths, no .decompiled.c)
    // ------------------------------------------------------------------
    let t_write = Instant::now();
    let src_root = out_dir.join("src");
    let hdr_root = out_dir.join("headers");
    let _ = fs::remove_dir_all(&src_root);
    let _ = fs::remove_dir_all(&hdr_root);
    fs::create_dir_all(&src_root).expect("create src dir");
    fs::create_dir_all(&hdr_root).expect("create headers dir");

    // 4a. Group and write all DWARF struct/class/union/enum/typedef headers by source_file.
    let mut types_by_file: BTreeMap<String, Vec<&zword::types::model::TypeDef>> = BTreeMap::new();
    for td in &dinfo.types {
        let rel = td
            .source_file
            .as_deref()
            .or(td.compile_unit.as_deref())
            .map(normalize_rel_path)
            .map(|p| clean_header_rel_path(&p))
            .unwrap_or_else(|| "_unattributed/types.h".to_owned());
        types_by_file.entry(rel).or_default().push(td);
    }
    let mut header_files_written = 0usize;
    let mut total_types_written = 0usize;
    for (rel, mut defs) in types_by_file {
        defs.sort_by(|a, b| {
            a.decl_line
                .cmp(&b.decl_line)
                .then_with(|| a.name.cmp(&b.name))
        });
        let path = hdr_root.join(&rel);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).expect("mkdir header parent");
        }
        let f = File::create(&path).expect("create header file");
        let mut w = BufWriter::new(f);
        writeln!(
            w,
            "// Auto-generated DWARF type declarations from {}\n// Source: {rel} ({} definitions)\n#pragma once\n#include <stdint.h>\n",
            elf_path.file_name().unwrap_or_default().to_string_lossy(),
            defs.len()
        )
        .expect("write header banner");
        for td in defs {
            if let Some(line) = td.decl_line {
                let _ = writeln!(w, "// {rel}:{line}");
            }
            if !td.virtual_bases.is_empty() {
                let _ = writeln!(w, "// virtual bases: {}", td.virtual_bases.join(", "));
            }
            let rendered = zword::types::c::render_def(td);
            let _ = writeln!(w, "{rendered}\n");
            total_types_written += 1;
        }
        header_files_written += 1;
    }

    // 4b. Group decompiled functions by clean source_file / namespace path.
    let mut results_by_file: BTreeMap<String, Vec<DecompResult>> = BTreeMap::new();
    for batch in per_thread_results {
        for r in batch {
            let file_key = jobs[r.index].source_file.clone();
            results_by_file.entry(file_key).or_default().push(r);
        }
    }

    let mut source_files_written = 0usize;
    let mut funcs_written = 0usize;
    for (rel, mut items) in results_by_file {
        items.sort_by(|a, b| {
            let ja = &jobs[a.index];
            let jb = &jobs[b.index];
            ja.decl_line
                .unwrap_or(u32::MAX)
                .cmp(&jb.decl_line.unwrap_or(u32::MAX))
                .then_with(|| ja.address.cmp(&jb.address))
        });
        let path = src_root.join(&rel);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p).expect("mkdir src parent");
        }
        let f = File::create(&path).expect("create src file");
        let mut w = BufWriter::new(f);
        let mut cus: BTreeSet<&str> = BTreeSet::new();
        let mut f_complete = 0usize;
        let mut f_typed = 0usize;
        for it in &items {
            if let Some(cu) = jobs[it.index].compile_unit.as_deref() {
                cus.insert(cu);
            }
            if it.status == "Complete" {
                f_complete += 1;
            }
            if it.types_applied {
                f_typed += 1;
            }
        }
        writeln!(
            w,
            "// Decompiled from {}\n// Source file: {rel}\n// Functions: {} (Complete: {f_complete}, Typed: {f_typed})\n// Compile units: {}\n",
            elf_path.file_name().unwrap_or_default().to_string_lossy(),
            items.len(),
            cus.into_iter().take(4).collect::<Vec<_>>().join(", ")
        )
        .expect("write src banner");

        for it in items {
            let job = &jobs[it.index];
            let sym = job.symbol_name.as_deref().unwrap_or("<unnamed>");
            let _ = writeln!(
                w,
                "// ============================================================================"
            );
            let _ = writeln!(
                w,
                "// Address: 0x{:08x} | Size: 0x{:x} | Status: {} | Typed: {} ({} edits) | Opaques: {}",
                job.address,
                job.size,
                it.status,
                it.types_applied,
                it.substitutions,
                it.opaque_count
            );
            if let Some(line) = job.decl_line {
                let _ = writeln!(w, "// Source:  {rel}:{line}");
            }
            let _ = writeln!(w, "// Symbol:  {sym}");
            if let Some(sig) = &job.dwarf_signature {
                let _ = writeln!(w, "// DWARF:   {sig}");
            }
            let _ = writeln!(
                w,
                "// ============================================================================"
            );
            for line in &it.lines {
                let _ = writeln!(w, "{line}");
            }
            let _ = writeln!(w);
            funcs_written += 1;
        }
        source_files_written += 1;
    }

    let write_secs = t_write.elapsed().as_secs_f64();
    let total_secs = t_total.elapsed().as_secs_f64();
    let manifest = serde_json::json!({
        "input": elf_path.to_string_lossy(),
        "output": out_dir.to_string_lossy(),
        "architecture": img.info.architecture,
        "abi": abi.name,
        "threads": threads,
        "timings_sec": {
            "phase0_open_and_tables": open_secs,
            "phase1a_dwarf_parse": dwarf_secs,
            "phase1b_type_index": type_index_secs,
            "phase2_cfg_analysis": analysis_secs,
            "phase3_decompilation_and_types": decomp_secs,
            "phase4_export_write": write_secs,
            "total": total_secs,
        },
        "attribution": {
            "dwarf_source_file": attributed_dwarf,
            "cpp_namespace_or_sdk": attributed_namespace,
            "sce_stub": attributed_stub,
            "unattributed_misc": attributed_misc,
        },
        "dwarf": {
            "compile_units": dinfo.compile_units.len(),
            "types": dinfo.types.len(),
            "functions": dinfo.functions.len(),
            "globals": dinfo.globals.len(),
            "truncated": dinfo.truncated,
        },
        "analysis": {
            "queued_functions": total_funcs,
            "analyzed_ok": analyzed_ok,
            "analysis_failed": analysis_failed.load(Ordering::Relaxed),
            "total_blocks": total_blocks.load(Ordering::Relaxed),
            "total_instructions": total_insns.load(Ordering::Relaxed),
            "jump_tables_recovered": total_jts.load(Ordering::Relaxed),
        },
        "decompilation": {
            "complete": count_complete.load(Ordering::Relaxed),
            "partial": count_partial.load(Ordering::Relaxed),
            "other": count_other.load(Ordering::Relaxed),
            "typed_functions": count_typed.load(Ordering::Relaxed),
            "headers_rewritten": count_headers_rewritten.load(Ordering::Relaxed),
            "type_substitutions": total_substitutions.load(Ordering::Relaxed),
            "total_lines": total_lines.load(Ordering::Relaxed),
            "opaque_lines": total_opaques.load(Ordering::Relaxed),
        },
        "export": {
            "source_files_written": source_files_written,
            "header_files_written": header_files_written,
            "functions_written": funcs_written,
            "types_written": total_types_written,
        },
    });
    fs::write(
        out_dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("json pretty"),
    )
    .expect("write manifest.json");

    eprintln!(
        "[phase 4] export write: {:.2}s ({source_files_written} src files, {header_files_written} header files, {funcs_written} funcs, {total_types_written} types)",
        write_secs
    );
    eprintln!("[DONE] total wall-clock: {:.2}s", total_secs);
    println!("{}", serde_json::to_string_pretty(&manifest).unwrap());
}
