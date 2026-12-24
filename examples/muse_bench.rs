//! Greedy Muse Glimmer chat replay with warm weights and fresh KV per request.
use inferrax::{
    Checkpoint,
    scheduler::Scheduler,
    server::{ChatDelta, ChatFormatter, ChatTurn},
};
use serde_json::json;
use std::{env, path::Path, time::Instant};

const USAGE: &str = "usage: muse_bench CHECKPOINT_DIR TRIALS MAX_TOKENS PROMPT";
const MODEL: &str = "muse_glimmer_text";
const GIB: usize = 1 << 30;

fn has_text(deltas: &[ChatDelta]) -> bool {
    deltas
        .iter()
        .any(|d| matches!(d, ChatDelta::Text(s) if !s.is_empty()))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [path, trials, max_tokens, prompt] = args.as_slice() else {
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
    // Scheduler::new disables speculation and prefix reuse, retaining the checkpoint.
    let mut scheduler = Scheduler::new(&model, 1, 8192)?;
    let setup_ms = setup.elapsed().as_secs_f64() * 1000.;
    let mut rows = Vec::new();
    let mut reference = Vec::new();
    for trial in 0..=trials {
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
        let start = Instant::now();
        scheduler.submit("muse", prompt, max_tokens)?;
        while !scheduler.is_empty() {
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
        rows.push(json!({
            "trial": trial, "phase": if trial == 0 { "warmup" } else { "warm" },
            "prompt_tokens": prompt_tokens, "output_tokens": ids.len(),
            "ttft_ms": ttft.as_secs_f64() * 1000.,
            "first_text_ms": first_text.map(|t| t.as_secs_f64() * 1000.),
            "elapsed_ms": elapsed.as_secs_f64() * 1000.,
            "decode_tok_s": (ids.len() > 1 && decode_s > 0.).then(|| (ids.len() - 1) as f64 / decode_s),
        }));
        if trial == 0 {
            reference = ids;
        } else if ids != reference {
            return Err(format!("greedy output changed at trial {trial}"));
        }
    }
    println!(
        "{}",
        json!({
            "engine": "inferrax", "model": MODEL, "thinking": "low", "max_tokens": max_tokens,
            "setup_ms": setup_ms, "trials": rows,
            "shared_gib": model.shared_cache_bytes() as f64 / GIB as f64,
            "peak_phys_gib": model.memory_stats().phys_footprint_peak_bytes as f64 / GIB as f64,
        })
    );
    Ok(())
}
