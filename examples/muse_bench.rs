//! Greedy Muse Glimmer chat replay with warm weights and fresh KV per request.
use inferrax::{
    Checkpoint, DFlash2, QuantFormat,
    scheduler::Scheduler,
    server::{ChatDelta, ChatFormatter, ChatTurn},
};
use serde_json::json;
use std::{env, path::Path, time::Instant};

const USAGE: &str = "usage: muse_bench CHECKPOINT_DIR TRIALS MAX_TOKENS PROMPT [--draft DIR [--draft-format int4] [--lookahead N]]";
const MODEL: &str = "muse_glimmer_text";
const GIB: usize = 1 << 30;

fn has_text(deltas: &[ChatDelta]) -> bool {
    deltas
        .iter()
        .any(|d| matches!(d, ChatDelta::Text(s) if !s.is_empty()))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [path, trials, max_tokens, prompt, options @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let positive = |s: &std::ffi::OsStr| {
        s.to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or(USAGE)
    };
    let trials = positive(trials)?;
    let max_tokens = positive(max_tokens)?;
    let (mut draft_dir, mut format, mut lookahead) = (None, None, None);
    for pair in options.chunks(2) {
        let [flag, value] = pair else {
            return Err(USAGE.into());
        };
        match flag.to_str() {
            Some("--draft") if draft_dir.is_none() => draft_dir = Some(Path::new(value)),
            Some("--draft-format") if format.is_none() => {
                format = Some(QuantFormat::parse(value.to_str().ok_or(USAGE)?)?);
            }
            Some("--lookahead") if lookahead.is_none() => lookahead = Some(positive(value)?),
            _ => return Err(USAGE.into()),
        }
    }
    if draft_dir.is_none() && !options.is_empty() {
        return Err("--draft-format and --lookahead require --draft".into());
    }
    let turns = [ChatTurn {
        role: "user".into(),
        content: prompt.to_str().ok_or(USAGE)?.into(),
        reasoning: String::new(),
    }];

    let setup = Instant::now();
    let dir = Path::new(path);
    // SAFETY: the caller keeps the local checkpoint immutable for the entire benchmark.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    if model.text()["model_type"] != MODEL {
        return Err("expected a Muse Glimmer checkpoint".into());
    }
    model.set_shared_cache_bytes(14 * GIB);
    model.set_expert_cache_bytes(0)?;
    model.set_kv_fp16(false);
    let formatter = ChatFormatter::load(dir, MODEL, model.eos_ids().to_vec())?;
    let draft = if let Some(dir) = draft_dir {
        // SAFETY: the draft checkpoint must also remain immutable for the benchmark.
        let fmt = format.unwrap_or(QuantFormat::Int4Affine);
        let mut d = unsafe { DFlash2::open_with_format(dir, &model, fmt) }?;
        d.set_use_selector(true);
        d.set_throughput_sizing(true, 0);
        lookahead.get_or_insert(5.min(d.max_drafts()));
        Some(d)
    } else {
        None
    };
    // Both constructors disable prefix reuse while keeping the checkpoint warm.
    let mut scheduler = match &draft {
        Some(d) => Scheduler::with_dflash2(&model, d, 1, 8192, lookahead.unwrap())?,
        None => Scheduler::new(&model, 1, 8192)?,
    };
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    let run = |scheduler: &mut Scheduler<'_>, trial: usize| -> Result<_, String> {
        let (prompt, mut stream) = formatter.render(&turns, "low")?;
        let prompt_tokens = prompt.len();
        if prompt_tokens.saturating_add(max_tokens - 1) > scheduler.max_model_len() {
            return Err(format!(
                "prompt ({prompt_tokens} tokens) and generation exceed the context limit"
            ));
        }
        let mut ids = Vec::with_capacity(max_tokens);
        let mut first = None;
        let mut first_text = None;
        let mut decode_rounds = 0usize;
        let start = Instant::now();
        scheduler.submit("muse", prompt, max_tokens)?;
        while !scheduler.is_empty() {
            if first.is_some() {
                decode_rounds += 1;
            }
            for event in scheduler.tick()? {
                if let Some(error) = event.error {
                    return Err(error);
                }
                if let Some(id) = event.token {
                    // Private reasoning counts towards decode, even before any answer is visible.
                    first.get_or_insert_with(|| start.elapsed());
                    ids.push(id);
                    if !formatter.is_eos(id) && has_text(&stream.push_token(&formatter, id)?) {
                        first_text.get_or_insert_with(|| start.elapsed());
                    }
                }
            }
        }
        if has_text(&stream.finish(&formatter)?) {
            first_text.get_or_insert_with(|| start.elapsed());
        }
        let elapsed = start.elapsed();
        let ttft = first.ok_or("no token generated")?;
        let decode_s = (elapsed - ttft).as_secs_f64();
        let row = json!({
            "trial": trial, "phase": if trial == 0 { "warmup" } else { "warm" },
            "prompt_tokens": prompt_tokens, "output_tokens": ids.len(),
            "ttft_ms": ttft.as_secs_f64() * 1000.,
            "first_text_ms": first_text.map(|t| t.as_secs_f64() * 1000.),
            "elapsed_ms": elapsed.as_secs_f64() * 1000.,
            "decode_tok_s": (ids.len() > 1 && decode_s > 0.).then(|| (ids.len() - 1) as f64 / decode_s),
        });
        Ok((ids, row, decode_rounds))
    };
    // Compare every speculative request, including its warmup, with ordinary greedy decoding.
    let mut reference = if draft.is_some() {
        run(&mut Scheduler::new(&model, 1, 8192)?, 0)?.0
    } else {
        Vec::new()
    };
    let mut rows = Vec::new();
    for trial in 0..=trials {
        if let Some(d) = &draft {
            d.reset_stats();
        }
        let before = scheduler.draft_stats();
        let (ids, mut row, rounds) = run(&mut scheduler, trial)?;
        if trial == 0 && draft.is_none() {
            reference = ids;
        } else if ids != reference {
            let pos = ids
                .iter()
                .zip(&reference)
                .position(|(a, b)| a != b)
                .unwrap_or(ids.len().min(reference.len()));
            return Err(format!(
                "greedy mismatch at trial {trial}, position {pos}: expected {:?}, got {:?}",
                reference.get(pos),
                ids.get(pos)
            ));
        }
        if let Some(d) = &draft {
            let stats = d.stats();
            let after = scheduler.draft_stats();
            let verified = after.verified - before.verified;
            let accepted = after.accepted - before.accepted;
            row["decode_rounds"] = json!(rounds);
            row["draft_calls"] = json!(stats.calls);
            row["draft_total_ms"] = json!(stats.total_ms);
            row["drafted_tokens"] = json!(stats.drafted_tokens);
            row["ingest_tokens"] = json!(stats.ingest_tokens);
            row["verified"] = json!(verified);
            row["accepted"] = json!(accepted);
            row["replayed"] = json!(after.replayed - before.replayed);
            row["accept_rate"] = json!((verified > 0).then(|| accepted as f64 / verified as f64));
            row["avg_draft_ms"] =
                json!((stats.calls > 0).then(|| stats.total_ms / stats.calls as f64));
        }
        rows.push(row);
    }
    let mut report = json!({
        "engine": "inferrax", "model": MODEL, "thinking": "low", "max_tokens": max_tokens,
        "setup_ms": setup_ms, "trials": rows,
        "shared_gib": model.shared_cache_bytes() as f64 / GIB as f64,
        "peak_phys_gib": model.memory_stats().phys_footprint_peak_bytes as f64 / GIB as f64,
    });
    if let Some(d) = &draft {
        report["draft_format"] = json!(d.weight_format().name());
        report["draft_weight_mib"] = json!(d.stats().weight_bytes as f64 / (1 << 20) as f64);
        report["lookahead"] = json!(lookahead);
        report["greedy_parity"] = json!(true);
    }
    println!("{report}");
    Ok(())
}
