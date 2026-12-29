use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("Usage: dump_cfg_snapshot <binary_path> <out_jsonl>");
        std::process::exit(2);
    }
    let bin_path = &args[1];
    let out_path = &args[2];

    let t0 = Instant::now();
    let img = zword::image::Image::open(std::path::Path::new(bin_path))?;
    let t_open = t0.elapsed().as_secs_f64();

    let t_disc = Instant::now();
    let disc = zword::discovery::discover(&img, zword::discovery::DiscoveryLimits::default());
    let disc_secs = t_disc.elapsed().as_secs_f64();

    let candidates = &disc.candidates;
    let total = candidates.len();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    eprintln!(
        "[zword] opened {bin_path} ({} / {}) in {t_open:.2}s; discovered {total} candidates (status={:?}) in {disc_secs:.2}s",
        img.info.format, img.info.architecture, disc.status
    );

    let limits = zword::analysis::Limits {
        max_instructions: 65_536,
        max_blocks: 16_384,
    };

    let t_ana = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let total_blocks = AtomicUsize::new(0);
    let total_insns = AtomicUsize::new(0);
    let total_switches = AtomicUsize::new(0);

    let per_thread: Vec<Vec<(usize, String)>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let img = &img;
            let candidates = candidates;
            let next_idx = &next_idx;
            let failed = &failed;
            let total_blocks = &total_blocks;
            let total_insns = &total_insns;
            let total_switches = &total_switches;
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity(total / threads + 64);
                loop {
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    let cand = &candidates[idx];
                    let ext_end = cand.extent.map(|e| e.end);
                    let conf = format!("{:?}", cand.confidence);
                    match zword::analysis::analyze_function(img, cand.address, limits) {
                        Ok(g) => {
                            total_blocks.fetch_add(g.blocks.len(), Ordering::Relaxed);
                            let mut blocks_json = Vec::with_capacity(g.blocks.len());
                            let mut insns_json = Vec::new();
                            let mut switches_json = Vec::new();
                            for b in &g.blocks {
                                let b_end = b
                                    .instructions
                                    .last()
                                    .map(|r| r.address + u64::from(r.size))
                                    .unwrap_or(b.start);
                                let succs: Vec<u64> = b.successors.iter().copied().collect();
                                blocks_json.push(serde_json::json!([b.start, b_end, succs]));
                                for r in &b.instructions {
                                    let isuccs: Vec<u64> = r.successors.iter().copied().collect();
                                    let mnem = r.text.split_whitespace().next().unwrap_or("");
                                    insns_json.push(serde_json::json!([
                                        r.address,
                                        r.size,
                                        mnem,
                                        r.flow.as_str(),
                                        isuccs,
                                        r.text
                                    ]));
                                    if let Some(jt) = &r.jump_table {
                                        let targets: Vec<u64> = jt
                                            .entries
                                            .iter()
                                            .map(|e| e.target_address)
                                            .collect::<BTreeSet<_>>()
                                            .into_iter()
                                            .collect();
                                        switches_json.push(serde_json::json!([
                                            r.address,
                                            jt.entries.len(),
                                            jt.table_address,
                                            targets
                                        ]));
                                    }
                                }
                            }
                            total_insns.fetch_add(insns_json.len(), Ordering::Relaxed);
                            total_switches.fetch_add(switches_json.len(), Ordering::Relaxed);
                            let st = match g.status {
                                zword::analysis::AnalysisStatus::Complete => "complete",
                                zword::analysis::AnalysisStatus::Partial => "partial",
                            };
                            let line = serde_json::json!({
                                "e": cand.address,
                                "conf": conf,
                                "ext": ext_end,
                                "st": st,
                                "b": blocks_json,
                                "ct": g.call_targets,
                                "sw": switches_json,
                                "i": insns_json,
                                "w": g.warnings,
                            })
                            .to_string();
                            local.push((idx, line));
                        }
                        Err(err) => {
                            failed.fetch_add(1, Ordering::Relaxed);
                            let line = serde_json::json!({
                                "e": cand.address,
                                "conf": conf,
                                "ext": ext_end,
                                "st": "failed",
                                "err": err.to_string(),
                                "b": [],
                                "ct": [],
                                "sw": [],
                                "i": [],
                                "w": [],
                            })
                            .to_string();
                            local.push((idx, line));
                        }
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("worker panicked"))
            .collect()
    });

    let mut ordered: Vec<String> = vec![String::new(); total];
    for batch in per_thread {
        for (idx, line) in batch {
            ordered[idx] = line;
        }
    }
    let ana_secs = t_ana.elapsed().as_secs_f64();

    let t_write = Instant::now();
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(out_path)?);
    let meta = serde_json::json!({
        "_meta": true,
        "format": img.info.format,
        "arch": img.info.architecture,
        "candidates": total,
        "failed": failed.load(Ordering::Relaxed),
        "blocks": total_blocks.load(Ordering::Relaxed),
        "insns": total_insns.load(Ordering::Relaxed),
        "switches": total_switches.load(Ordering::Relaxed),
        "unexplored_ranges": disc.unexplored_ranges.len(),
    });
    writeln!(w, "{meta}")?;
    for line in &ordered {
        writeln!(w, "{line}")?;
    }
    w.flush()?;

    eprintln!(
        "[zword] analyzed {total} funcs (failed={}, blocks={}, insns={}, switches={}) in {ana_secs:.2}s; wrote {out_path} in {:.2}s",
        failed.load(Ordering::Relaxed),
        total_blocks.load(Ordering::Relaxed),
        total_insns.load(Ordering::Relaxed),
        total_switches.load(Ordering::Relaxed),
        t_write.elapsed().as_secs_f64(),
    );
    Ok(())
}
