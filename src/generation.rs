//! CLI text/token conversion, interactive chat, serving dashboard, and measurement.
//! Model execution stays in the library.

use inferrax::{
    ActQuantMode, Checkpoint, DFlash2, QuantFormat, Server, ServerConfig, greedy_token,
    scheduler::{Scheduler, SchedulerOptions},
    server::{ChatDelta, ChatFormatter, ChatTurn},
    ui,
};
use serde_json::json;
use std::ffi::OsString;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};
use tokenizers::Tokenizer;

// Minimal async-signal-safe SIGINT handler so `inferrax serve` interrupts any
// in-flight prefill and exits cleanly on first Ctrl-C, and forces immediate
// POSIX `_exit(130)` on a second Ctrl-C so it can never hang.
static SIGINT_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

extern "C" fn handle_sigint(_sig: i32) {
    let n = SIGINT_COUNT.fetch_add(1, Ordering::Relaxed);
    inferrax::request_interrupt();
    if n >= 1 {
        // SAFETY: `_exit` is async-signal-safe per POSIX.
        unsafe { _exit(130); }
    }
}

unsafe extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn _exit(status: i32) -> !;
}

fn install_sigint_bridge(shutdown: Arc<AtomicBool>) -> thread::JoinHandle<()> {
    const SIGINT: i32 = 2;
    SIGINT_COUNT.store(0, Ordering::Relaxed);
    inferrax::clear_interrupt();
    // SAFETY: `handle_sigint` only performs lock-free atomic ops and async-signal-safe `_exit`.
    unsafe {
        signal(SIGINT, handle_sigint);
    }
    thread::spawn(move || {
        while !shutdown.load(Ordering::Relaxed) {
            if SIGINT_COUNT.load(Ordering::Relaxed) > 0 {
                shutdown.store(true, Ordering::Relaxed);
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
    })
}

fn tokenizer(dir: &Path) -> Result<Tokenizer, String> {
    let mut t = Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| format!("tokenizer.json: {e}"))?;
    t.with_padding(None);
    t.with_truncation(None)
        .map_err(|e| format!("disabling truncation: {e}"))?;
    Ok(t)
}

fn encode(t: &Tokenizer, prompt: &str) -> Result<Vec<u32>, String> {
    t.encode(prompt, false)
        .map(|encoding| encoding.get_ids().to_vec())
        .map_err(|e| format!("encoding prompt: {e}"))
}

fn decode(t: &Tokenizer, ids: &[u32]) -> Result<String, String> {
    t.decode(ids, false)
        .map_err(|e| format!("decoding response: {e}"))
}

fn positive(name: &str, value: &str, max: usize) -> Result<usize, String> {
    value
        .parse()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("{name} must be between 1 and {max}"))
}

pub(super) fn run(cmd: &str, dir: &Path, args: &[OsString]) -> Result<(), String> {
    let args = args
        .iter()
        .map(|arg| arg.to_str().ok_or("expected UTF-8 argument"))
        .collect::<Result<Vec<_>, _>>()?;
    let mut args = args.as_slice();
    let is_batch = matches!(cmd, "batch" | "bench-batch");
    let (mut expert, mut shared, mut lookahead) = (None, None, None);
    let (mut draft_dir, mut draft_fmt, mut draft_clip): (
        Option<&str>,
        Option<QuantFormat>,
        Option<Option<f32>>,
    ) = (None, None, None);
    let mut target_quant: Option<Option<QuantFormat>> = None;
    let mut act_quant: Option<ActQuantMode> = None;
    while let [rest @ .., flag, n] = args {
        match *flag {
            "--quant" | "--model-format" => {
                if target_quant.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                if n.eq_ignore_ascii_case("native") || n.eq_ignore_ascii_case("auto") {
                    target_quant = Some(None);
                } else {
                    target_quant = Some(Some(QuantFormat::parse(n)?));
                }
            }
            "--act-quant" => {
                if act_quant.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                act_quant = Some(ActQuantMode::parse(n)?);
            }
            "--expert-cache-mib" => {
                if expert.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let v = n
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {flag} value: {n}"))?;
                expert = Some(
                    v.checked_mul(1 << 20)
                        .ok_or_else(|| format!("invalid {flag} size in MiB"))?,
                );
            }
            "--shared-cache-mib" => {
                if shared.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                let v = n
                    .parse::<usize>()
                    .map_err(|_| format!("invalid {flag} value: {n}"))?;
                shared = Some(
                    v.checked_mul(1 << 20)
                        .ok_or_else(|| format!("invalid {flag} size in MiB"))?,
                );
            }
            "--lookahead" if is_batch => {
                if lookahead.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                lookahead = Some(
                    n.parse::<usize>()
                        .map_err(|_| format!("invalid {flag} value: {n}"))?,
                );
            }
            "--draft" if is_batch => {
                if draft_dir.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                draft_dir = Some(*n);
            }
            "--draft-format" if is_batch => {
                if draft_fmt.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                draft_fmt = Some(QuantFormat::parse(n)?);
            }
            "--draft-clip" if is_batch => {
                if draft_clip.is_some() {
                    return Err(format!("duplicate {flag}"));
                }
                if n.eq_ignore_ascii_case("auto") {
                    draft_clip = Some(None);
                } else {
                    let v = n
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid {flag} value: {n}"))?;
                    draft_clip = Some(Some(v));
                }
            }
            _ => break,
        }
        args = rest;
    }
    let cache_bytes = expert.unwrap_or(0);
    let shared_bytes = shared.unwrap_or(0);
    let start = Instant::now();
    // SAFETY: all generation commands require completed, immutable checkpoints.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    if let Some(q) = target_quant {
        model.set_target_quant(q);
    }
    if let Some(aq) = act_quant {
        model.set_act_quant(aq);
    }
    model.set_expert_cache_bytes(cache_bytes)?;
    model.set_shared_cache_bytes(shared_bytes);
    if is_batch {
        let [count, slots, budget, prompts @ ..] = args else {
            return Err(super::USAGE.into());
        };
        if prompts.is_empty() {
            return Err("batch requires at least one prompt".into());
        }
        let count = positive("NEW_TOKENS", count, 65536)?;
        let slots = positive("MAX_SEQUENCES", slots, 4096)?;
        let budget = positive("TOKEN_BUDGET", budget, i32::MAX as usize)?;
        let t = tokenizer(dir)?;
        if let Some(dpath) = draft_dir {
            let fmt = draft_fmt.unwrap_or(QuantFormat::MxFp4);
            // SAFETY: immutable DFlash2 draft checkpoint directory.
            let mut draft = unsafe { DFlash2::open_with_format(Path::new(dpath), &model, fmt) }?;
            let max_drafts = lookahead
                .unwrap_or_else(|| 5.min(draft.max_drafts()))
                .min(draft.max_drafts());
            match draft_clip.unwrap_or(None) {
                None => draft.set_throughput_sizing(true, 0),
                Some(c) => draft.set_adaptive_clip(c, 0),
            }
            let scheduler = Scheduler::with_dflash2(&model, &draft, slots, budget, max_drafts)?;
            let measure = (cmd == "bench-batch").then_some((&model, max_drafts));
            return batch(scheduler, &t, prompts, count, measure);
        }
        let window = lookahead.unwrap_or(0);
        let mut scheduler = Scheduler::with_lookahead(&model, slots, budget, window)?;
        if window > 0 {
            scheduler.set_draft_tokenizer(&t);
        }
        let measure = (cmd == "bench-batch").then_some((&model, window));
        return batch(scheduler, &t, prompts, count, measure);
    }
    let [prompt, count] = args else {
        return Err(super::USAGE.into());
    };
    let count = positive("NEW_TOKENS", count, 65536)?;
    let t = (cmd != "decode").then(|| tokenizer(dir)).transpose()?;
    let tokens = if let Some(t) = &t {
        encode(t, prompt)?
    } else {
        prompt
            .split(',')
            .map(|s| s.parse().map_err(|_| format!("invalid token ID: {s:?}")))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut decoder = model.decoder()?;
    let ready = Instant::now();
    let logits = decoder.prefill(&tokens)?;
    let prefilled = Instant::now();
    let prefill_waits = model.metal_waits();
    let mut token = greedy_token(&logits)?;
    let first = Instant::now();
    let mut generated = vec![token];

    // Live incremental streaming to stdout when running `generate` on a TTY.
    let live_stream = cmd == "generate" && io::stdout().is_terminal();
    let mut emitted_bytes = 0usize;
    let flush_live = |tok: &Tokenizer, ids: &[u32], emitted: &mut usize, eof: bool| -> Result<(), String> {
        let full = decode(tok, ids)?;
        if full.len() > *emitted {
            let delta = &full[*emitted..];
            let safe_end = if !eof && delta.ends_with('\u{FFFD}') {
                delta
                    .char_indices()
                    .rev()
                    .find(|&(_, ch)| ch != '\u{FFFD}')
                    .map(|(i, ch)| i + ch.len_utf8())
                    .unwrap_or(0)
            } else {
                delta.len()
            };
            if safe_end > 0 {
                let mut out = io::stdout();
                let _ = out.write_all(delta[..safe_end].as_bytes());
                let _ = out.flush();
                *emitted += safe_end;
            }
        }
        Ok(())
    };
    if live_stream {
        if let Some(tok) = &t {
            flush_live(tok, &generated, &mut emitted_bytes, false)?;
        }
    }

    while generated.len() < count && !model.is_eos(token) {
        token = decoder.greedy(&[token])?;
        generated.push(token);
        if live_stream {
            if let Some(tok) = &t {
                flush_live(tok, &generated, &mut emitted_bytes, false)?;
            }
        }
    }
    let end = Instant::now();
    let Some(t) = t else {
        println!("tokens={generated:?}");
        return Ok(());
    };
    if cmd != "bench-decode" {
        if live_stream {
            flush_live(&t, &generated, &mut emitted_bytes, true)?;
            println!();
            let err_st = ui::Style::stderr();
            if err_st.tty {
                let steps = generated.len().saturating_sub(1);
                let decode_s = (end - first).as_secs_f64();
                let ttft_ms = (first - ready).as_secs_f64() * 1000.0;
                let tok_s = if steps > 0 && decode_s > 0.0 {
                    steps as f64 / decode_s
                } else {
                    0.0
                };
                eprintln!(
                    "\n  {} {}  {}  {} tok  {}  ttft {:.0} ms",
                    err_st.cyan_bold("⚡"),
                    err_st.cyan_bold(&format!("{tok_s:.1} tok/s")),
                    err_st.muted("•"),
                    generated.len(),
                    err_st.muted("•"),
                    ttft_ms
                );
            }
        } else {
            let output = decode(&t, &generated)?;
            println!("{output}");
        }
        return Ok(());
    }
    let output = decode(&t, &generated)?;
    // The prefill result supplies the first token; it is not a decode step.
    let steps = generated.len() - 1;
    let decode_secs = (end - first).as_secs_f64();
    let prefill = (prefilled - ready).as_secs_f64();
    let cache = model.expert_stats().map(|s| {
        json!({
            "budget_bytes": cache_bytes, "hits": s.hits, "misses": s.misses,
            "bytes_read": s.bytes_read, "resident_bytes": s.resident_bytes, "evictions": s.evictions,
        })
    });
    println!(
        "{}",
        json!({
            "setup_ms": (ready - start).as_secs_f64() * 1000.,
            "prompt_ids": tokens, "output_ids": generated, "text": output,
            "prefill_ms": prefill * 1000., "prefill_tok_s": tokens.len() as f64 / prefill,
            "ttft_ms": (first - ready).as_secs_f64() * 1000.,
            "decode_tokens": steps, "decode_ms": decode_secs * 1000.,
            "decode_tok_s": (steps > 0 && decode_secs > 0.).then(|| steps as f64 / decode_secs),
            "prefill_waits": prefill_waits, "decode_waits": model.metal_waits() - prefill_waits,
            "expert_cache": cache,
            "shared_cache": (shared_bytes > 0).then(|| json!({
                "budget_bytes": shared_bytes, "resident_bytes": model.shared_cache_bytes(),
            })),
        })
    );
    Ok(())
}

fn batch(
    mut scheduler: Scheduler<'_>,
    t: &Tokenizer,
    prompts: &[&str],
    count: usize,
    measure: Option<(&Checkpoint, usize)>,
) -> Result<(), String> {
    let mut outputs = vec![Vec::new(); prompts.len()];
    let mut errors = vec![None; prompts.len()];
    for (i, prompt) in prompts.iter().enumerate() {
        scheduler.submit(&i.to_string(), encode(t, prompt)?, count)?;
    }
    // Measure scheduler execution including prompt processing, first-token
    // sampling and draining the queue. Tokenization and printing are outside.
    let start = Instant::now();
    while !scheduler.is_empty() {
        for event in scheduler.tick()? {
            let i: usize = event.id.parse().map_err(|_| "invalid scheduler ID")?;
            if let Some(token) = event.token {
                outputs[i].push(token);
            }
            errors[i] = event.error;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    let mut requests = Vec::new();
    for (i, ids) in outputs.iter().enumerate() {
        let row = json!({"id": i, "output_ids": ids, "text": decode(t, ids)?, "error": errors[i]});
        if measure.is_some() {
            requests.push(row);
        } else {
            println!("{row}");
        }
    }
    if let Some((model, window)) = measure {
        let tokens: usize = outputs.iter().map(Vec::len).sum();
        let mem = model.memory_stats();
        let mut report = json!({
            "requests": requests, "output_tokens": tokens, "elapsed_ms": seconds * 1000.,
            "output_tok_s": (seconds > 0.).then(|| tokens as f64 / seconds),
            "metal_waits": model.metal_waits(), "batched_dispatches": model.batched_dispatches(),
            "shared_cache_bytes": model.shared_cache_bytes(),
            "expert_resident_bytes": model.expert_stats().map_or(0, |s| s.resident_bytes),
            "peak_phys_bytes": mem.phys_footprint_peak_bytes,
            "phys_bytes": mem.phys_footprint_bytes,
            "peak_rss_bytes": mem.rss_peak_bytes,
            "metal_allocated_bytes": mem.metal_allocated_bytes,
        });
        if window > 0 {
            let stats = scheduler.draft_stats();
            report["lookahead"] = json!(window);
            report["drafts"] = json!({
                "verified": stats.verified, "accepted": stats.accepted, "replayed": stats.replayed,
            });
        }
        println!("{report}");
    }
    if errors.iter().any(Option::is_some) {
        return Err("batch contains failed requests".into());
    }
    Ok(())
}

pub(super) fn serve(dir: &Path, raw_args: &[OsString]) -> Result<(), String> {
    let args = raw_args
        .iter()
        .map(|arg| arg.to_str().ok_or("expected UTF-8 argument"))
        .collect::<Result<Vec<_>, _>>()?;
    if args.iter().any(|&a| a == "-h" || a == "--help") {
        ui::print_subcommand_help("serve");
        return Ok(());
    }
    let mut cfg = ServerConfig::new(dir.to_path_buf());
    let mut plain_mode = false;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i];
        if matches!(flag, "--plain" | "--no-tui") {
            plain_mode = true;
            i += 1;
            continue;
        }
        let val = *args
            .get(i + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--host" => cfg.host = val.to_owned(),
            "--port" => {
                cfg.port = val
                    .parse()
                    .map_err(|_| format!("invalid --port value: {val}"))?;
            }
            "--model-name" => cfg.model_name = val.to_owned(),
            "--shared-cache-mib" => {
                let mib: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --shared-cache-mib: {val}"))?;
                cfg.shared_cache_bytes = mib
                    .checked_mul(1 << 20)
                    .ok_or("invalid --shared-cache-mib size")?;
            }
            "--expert-cache-mib" => {
                let mib: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --expert-cache-mib: {val}"))?;
                cfg.expert_cache_bytes = mib
                    .checked_mul(1 << 20)
                    .ok_or("invalid --expert-cache-mib size")?;
            }
            "--max-sequences" | "--concurrency" | "--cc" => {
                cfg.max_sequences = positive(flag, val, 4096)?;
            }
            "--max-model-len" => {
                cfg.max_model_len = Some(positive("--max-model-len", val, i32::MAX as usize - 1)?);
            }
            "--token-budget" => {
                cfg.token_budget = positive("--token-budget", val, i32::MAX as usize)?
            }
            "--lookahead" => {
                cfg.lookahead = val
                    .parse()
                    .map_err(|_| format!("invalid --lookahead: {val}"))?;
            }
            "--draft" => cfg.draft_dir = Some(PathBuf::from(val)),
            "--draft-format" => cfg.draft_format = QuantFormat::parse(val)?,
            "--draft-clip" => {
                if val.eq_ignore_ascii_case("auto") {
                    cfg.draft_clip = None;
                } else {
                    let v = val
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid --draft-clip: {val}"))?;
                    cfg.draft_clip = Some(v);
                }
            }
            "--thinking" => {
                if !matches!(val, "off" | "low" | "high" | "xhigh") {
                    return Err(format!(
                        "invalid --thinking value: {val} (expected off, low, high, xhigh)"
                    ));
                }
                cfg.default_thinking = val.to_owned();
            }
            "--prefix-cache-entries" => {
                cfg.prefix_cache_entries = val
                    .parse()
                    .map_err(|_| format!("invalid --prefix-cache-entries: {val}"))?;
            }
            "--kv-cache" => match val.to_ascii_lowercase().as_str() {
                "fp16" | "f16" | "half" => cfg.kv_fp16 = true,
                "fp32" | "f32" | "float" => cfg.kv_fp16 = false,
                _ => return Err(format!("invalid --kv-cache value: {val} (expected fp16 or fp32)")),
            },
            "--quant" | "--model-format" => {
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    cfg.target_quant = None;
                } else {
                    cfg.target_quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--act-quant" => {
                cfg.act_quant = ActQuantMode::parse(val)?;
            }
            other => return Err(format!("unknown serve option: {other}")),
        }
        i += 2;
    }

    let st = ui::Style::stderr();
    let use_tui = st.tty && st.color && !plain_mode;
    cfg.log_requests = !use_tui;
    eprint!("{}", ui::banner(st));
    let load_label = if cfg.draft_dir.is_some() {
        format!(
            "Booting {} + DFlash2 ({})...",
            cfg.model_name,
            cfg.draft_format.name()
        )
    } else {
        format!("Booting {}...", cfg.model_name)
    };
    let spinner = ui::Spinner::start(load_label);

    // SAFETY: local immutable checkpoint directories.
    let server = match unsafe { Server::start(cfg.clone()) } {
        Ok(s) => {
            spinner.finish_ok(&format!("Mounted {}", st.white_bold(&cfg.model_name)));
            s
        }
        Err(e) => {
            spinner.finish_err(&e);
            return Err(e);
        }
    };

    let addr = server.local_addr();
    let spec_label_plain = if let Some(fmt) = server.spec_format() {
        fmt.to_owned()
    } else if cfg.lookahead > 0 {
        format!("lookahead={}", cfg.lookahead)
    } else {
        "off".to_owned()
    };
    let spec_badge = if let Some(fmt) = server.spec_format() {
        if fmt.starts_with("mtp") {
            format!("{} {}", st.badge_green("MTP"), st.muted(fmt))
        } else {
            let clip = match cfg.draft_clip {
                None => "adaptive".to_owned(),
                Some(c) => format!("clip={c:.2}"),
            };
            format!(
                "{} {}",
                st.badge_green(&format!("DFLASH2 {}", fmt.to_uppercase())),
                st.muted(&clip)
            )
        }
    } else if cfg.lookahead > 0 {
        st.amber(&format!("lookahead={}", cfg.lookahead))
    } else {
        st.muted("off")
    };

    let shutdown = server.shutdown_handle();
    let bridge = install_sigint_bridge(Arc::clone(&shutdown));

    let mut final_tps_hist: Vec<f64> = Vec::new();
    let mut final_peak_tps: f64 = 0.0;

    let res = if use_tui {
        let meta = ui::DashboardMeta {
            addr: addr.to_string(),
            model_name: cfg.model_name.clone(),
            template: server.template_name().to_owned(),
            thinking: cfg.default_thinking.clone(),
            weights_fmt: cfg.target_quant.map_or("native", QuantFormat::name).to_owned(),
            act_quant: cfg.act_quant.name().to_owned(),
            max_model_len: server.max_model_len(),
            concurrency: server.concurrency(),
            token_budget: cfg.token_budget,
            spec_label: spec_label_plain,
            kv_fmt: server.kv_cache_format().to_owned(),
            expert_budget_bytes: cfg.expert_cache_bytes,
            total_ram_bytes: inferrax::server::total_memory_bytes(),
        };
        let telemetry = server.telemetry();
        let tui_stop = Arc::clone(&shutdown);
        let mut guard = ui::TuiGuard::enter();
        let ui_thread = std::thread::Builder::new()
            .name("inferrax-hud".into())
            .spawn(move || -> (Vec<f64>, f64) {
                let mut dash = ui::DashboardState::new();
                let mut err = io::stderr();
                while !tui_stop.load(Ordering::Relaxed) {
                    let sample = telemetry.dashboard_sample();
                    dash.push_sample(&sample);
                    let (cols, rows) = ui::term_size();
                    let frame = dash.render_frame(st, &meta, &sample, cols, rows);
                    let _ = err.write_all(frame.as_bytes());
                    let _ = err.flush();
                    for _ in 0..5 {
                        if tui_stop.load(Ordering::Relaxed) {
                            break;
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
                (dash.tps_history.into_iter().collect(), dash.peak_tps)
            })
            .ok();

        let r = server.run();
        shutdown.store(true, Ordering::Relaxed);
        if let Some(h) = ui_thread {
            if let Ok((hist, pk)) = h.join() {
                final_tps_hist = hist;
                final_peak_tps = pk;
            }
        }
        guard.leave();
        r
    } else {
        let card_lines = vec![
            format!(
                "{}  {}   {} {}   {} {}",
                st.muted("Model:     "),
                st.white_bold(&cfg.model_name),
                st.muted("template:"),
                st.indigo(server.template_name()),
                st.muted("thinking:"),
                if cfg.default_thinking == "off" {
                    st.muted("off")
                } else {
                    st.amber(&cfg.default_thinking)
                }
            ),
            format!(
                "{}  weights {}   {} {}",
                st.muted("Precision: "),
                st.cyan_bold(cfg.target_quant.map_or("native", QuantFormat::name)),
                st.muted("act-quant:"),
                st.amber(cfg.act_quant.name()),
            ),
            format!(
                "{}  {} tok   {} {}   {} {}",
                st.muted("Context:   "),
                st.cyan_bold(&ui::fmt_num(server.max_model_len())),
                st.muted("cc:"),
                st.cyan_bold(&server.concurrency().to_string()),
                st.muted("budget:"),
                st.white_bold(&cfg.token_budget.to_string())
            ),
            format!("{}  {spec_badge}", st.muted("Speculate: ")),
            format!(
                "{}  shared {}  •  expert {}  •  kv {}  •  prefix {} slots",
                st.muted("Memory:    "),
                st.white_bold(&ui::fmt_bytes(
                    server.stats().shared_cache_bytes.max(cfg.shared_cache_bytes)
                )),
                st.white_bold(&ui::fmt_bytes(cfg.expert_cache_bytes)),
                st.cyan_bold(server.kv_cache_format()),
                st.green_bold(&cfg.prefix_cache_entries.to_string()),
            ),
            String::new(),
            format!(
                "{}  {}",
                st.cyan_bold("OpenAI:    "),
                st.white_bold(&format!("http://{addr}/v1"))
            ),
            format!(
                "{}  {}",
                st.muted("           "),
                st.muted("/v1/chat/completions  •  /v1/completions  •  /v1/models")
            ),
            format!(
                "{}  {}",
                st.indigo_bold("Anthropic: "),
                st.white_bold(&format!("http://{addr}"))
            ),
            format!(
                "{}  {}",
                st.muted("           "),
                st.muted("/v1/messages  •  /v1/messages/count_tokens  •  /health")
            ),
            String::new(),
            format!(
                "{}  {}",
                st.muted("Claude Code:"),
                st.dim(&format!(
                    "ANTHROPIC_BASE_URL=http://{addr} ANTHROPIC_API_KEY=local"
                ))
            ),
        ];
        eprint!(
            "\n{}",
            ui::render_card(
                st,
                &format!("{} {}", st.green_bold("◈ LIVE"), st.white_bold(&format!("http://{addr}"))),
                &card_lines,
                68
            )
        );
        eprintln!(
            "  {} {}\n",
            st.muted("Live telemetry:"),
            st.dim("press Ctrl-C to stop")
        );
        let r = server.run();
        shutdown.store(true, Ordering::Relaxed);
        r
    };
    let _ = bridge.join();

    let stats = server.stats();
    let acc_pct = if stats.draft.verified > 0 {
        format!(
            "{:.1}% ({}/{})",
            100.0 * stats.draft.accepted as f64 / stats.draft.verified as f64,
            stats.draft.accepted,
            stats.draft.verified
        )
    } else {
        "—".into()
    };
    let mut summary_lines = vec![
        format!(
            "{}  {}   {} {} hits ({} cached tok)",
            st.muted("Requests:  "),
            st.white_bold(&stats.total_requests.to_string()),
            st.muted("prefix cache:"),
            st.green_bold(&stats.prefix.hits.to_string()),
            st.green(&ui::fmt_num(stats.prefix.cached_tokens_read)),
        ),
        format!(
            "{}  {}   {} {}",
            st.muted("Drafting:  "),
            st.cyan(&acc_pct),
            st.muted("expert resident:"),
            st.white_bold(&ui::fmt_bytes(stats.expert_resident_bytes)),
        ),
        format!(
            "{}  {} peak phys  •  {} peak rss  •  {} Metal",
            st.muted("Memory:    "),
            st.cyan_bold(&ui::fmt_bytes(stats.memory.phys_footprint_peak_bytes as usize)),
            st.white_bold(&ui::fmt_bytes(stats.memory.rss_peak_bytes as usize)),
            st.white_bold(&ui::fmt_bytes(stats.memory.metal_allocated_bytes as usize)),
        ),
    ];
    if final_peak_tps > 0.5 {
        summary_lines.push(format!(
            "{}  {}  {}",
            st.muted("Velocity:  "),
            st.magenta_bold(&format!("peak {:.1} tok/s", final_peak_tps)),
            ui::render_sparkline(st, &final_tps_hist, 32),
        ));
    }
    eprint!(
        "\n{}",
        ui::render_card(st, &st.magenta_bold("SESSION DEBRIEF"), &summary_lines, 62)
    );
    res
}

pub(super) fn chat(dir: &Path, raw_args: &[OsString]) -> Result<(), String> {
    let args = raw_args
        .iter()
        .map(|arg| arg.to_str().ok_or("expected UTF-8 argument"))
        .collect::<Result<Vec<_>, _>>()?;
    if args.iter().any(|&a| a == "-h" || a == "--help") {
        ui::print_subcommand_help("chat");
        return Ok(());
    }

    let mut shared_bytes: usize = 2048 << 20;
    let mut expert_bytes: usize = inferrax::server::default_expert_cache_bytes();
    let mut kv_fp16 = true;
    let mut max_model_len: Option<usize> = None;
    let mut max_tokens: usize = 2048;
    let mut lookahead: usize = 0;
    let mut draft_dir: Option<PathBuf> = None;
    let mut draft_format = QuantFormat::MxFp4;
    let mut draft_clip: Option<f32> = None;
    let mut thinking = "high".to_owned();
    let mut system_prompt: Option<String> = None;
    let mut target_quant: Option<QuantFormat> = None;
    let mut act_quant = ActQuantMode::Auto;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i];
        let val = *args
            .get(i + 1)
            .ok_or_else(|| format!("{flag} requires a value"))?;
        match flag {
            "--shared-cache-mib" => {
                let mib: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --shared-cache-mib: {val}"))?;
                shared_bytes = mib
                    .checked_mul(1 << 20)
                    .ok_or("invalid --shared-cache-mib size")?;
            }
            "--expert-cache-mib" => {
                let mib: usize = val
                    .parse()
                    .map_err(|_| format!("invalid --expert-cache-mib: {val}"))?;
                expert_bytes = mib
                    .checked_mul(1 << 20)
                    .ok_or("invalid --expert-cache-mib size")?;
            }
            "--max-model-len" => {
                max_model_len = Some(positive("--max-model-len", val, i32::MAX as usize - 1)?);
            }
            "--max-tokens" => {
                max_tokens = positive("--max-tokens", val, 65536)?;
            }
            "--lookahead" => {
                lookahead = val
                    .parse()
                    .map_err(|_| format!("invalid --lookahead: {val}"))?;
            }
            "--draft" => draft_dir = Some(PathBuf::from(val)),
            "--draft-format" => draft_format = QuantFormat::parse(val)?,
            "--draft-clip" => {
                if val.eq_ignore_ascii_case("auto") {
                    draft_clip = None;
                } else {
                    let v = val
                        .parse::<f32>()
                        .ok()
                        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                        .ok_or_else(|| format!("invalid --draft-clip: {val}"))?;
                    draft_clip = Some(v);
                }
            }
            "--thinking" => {
                if !matches!(val, "off" | "low" | "high" | "xhigh") {
                    return Err(format!(
                        "invalid --thinking value: {val} (expected off, low, high, xhigh)"
                    ));
                }
                thinking = val.to_owned();
            }
            "--system" => system_prompt = Some(val.to_owned()),
            "--kv-cache" => match val.to_ascii_lowercase().as_str() {
                "fp16" | "f16" | "half" => kv_fp16 = true,
                "fp32" | "f32" | "float" => kv_fp16 = false,
                _ => return Err(format!("invalid --kv-cache value: {val} (expected fp16 or fp32)")),
            },
            "--quant" | "--model-format" => {
                if val.eq_ignore_ascii_case("native") || val.eq_ignore_ascii_case("auto") {
                    target_quant = None;
                } else {
                    target_quant = Some(QuantFormat::parse(val)?);
                }
            }
            "--act-quant" => {
                act_quant = ActQuantMode::parse(val)?;
            }
            other => return Err(format!("unknown chat option: {other}")),
        }
        i += 2;
    }

    let model_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_owned();
    let st = ui::Style::stderr();
    let out_st = ui::Style::stdout();
    eprint!("{}", ui::banner(st));
    let spinner = ui::Spinner::start(if draft_dir.is_some() {
        format!("Loading {model_name} + DFlash2 ({})...", draft_format.name())
    } else {
        format!("Loading {model_name}...")
    });

    // SAFETY: local immutable checkpoint directories.
    let mut model = unsafe { Checkpoint::open(dir) }?;
    model.set_target_quant(target_quant);
    model.set_act_quant(act_quant);
    let model_type = model
        .text()
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_owned();
    let effective_shared = if model_type == "mistral_large5" && shared_bytes == (2048 << 20) {
        6144 << 20
    } else {
        shared_bytes
    };
    model.set_shared_cache_bytes(effective_shared);
    model.set_expert_cache_bytes(expert_bytes)?;
    model.set_kv_fp16(kv_fp16);
    let formatter = ChatFormatter::load(dir, &model_type, model.eos_ids().to_vec())?;
    let draft = if let Some(dpath) = &draft_dir {
        let mut d = unsafe { DFlash2::open_with_format(dpath, &model, draft_format) }?;
        d.set_use_selector(true);
        match draft_clip {
            None => d.set_throughput_sizing(true, 0),
            Some(c) => d.set_adaptive_clip(c, 0),
        }
        Some(d)
    } else {
        None
    };

    let effective_len = match max_model_len {
        Some(n) => Some(n),
        None if model_type == "qwen4_moe_text" || model_type == "mistral_large5" => {
            let model_max = model
                .text()
                .get("max_position_embeddings")
                .and_then(|v| v.as_u64())
                .unwrap_or(32768) as usize;
            Some(32768.min(model_max))
        }
        None => None,
    };

    let mut sched = match &draft {
        Some(df) => {
            let max_d = if lookahead > 0 {
                lookahead.min(df.max_drafts())
            } else {
                5.min(df.max_drafts())
            };
            Scheduler::with_options(
                &model,
                Some(df),
                SchedulerOptions {
                    max_sequences: 1,
                    token_budget: 24576,
                    lookahead: max_d,
                    max_model_len: effective_len,
                    prefix_cache_entries: 4,
                },
            )?
        }
        None => {
            let eff_la = if lookahead > 0 {
                lookahead
            } else if model.has_mistral5_mtp() {
                3
            } else {
                0
            };
            let mut s = Scheduler::with_options(
                &model,
                None,
                SchedulerOptions {
                    max_sequences: 1,
                    token_budget: 24576,
                    lookahead: eff_la,
                    max_model_len: effective_len,
                    prefix_cache_entries: 4,
                },
            )?;
            if eff_la > 0 && !model.has_mistral5_mtp() {
                s.set_draft_tokenizer(formatter.tokenizer());
            }
            s
        }
    };
    spinner.finish_ok(&format!("Ready — {}", st.white_bold(&model_name)));

    let spec_str = if draft.is_some() {
        st.badge_green(&format!("DFLASH2 {}", draft_format.name().to_uppercase()))
    } else if model.has_mistral5_mtp() {
        let d = if lookahead > 0 { lookahead } else { 3 };
        st.badge_green(&format!("MTP depth={d}"))
    } else {
        st.muted("off")
    };
    let card_lines = vec![
        format!(
            "{}  {}   {} {}",
            st.muted("Model:    "),
            st.white_bold(&model_name),
            st.muted("template:"),
            st.indigo(formatter.template_name())
        ),
        format!(
            "{}  {} tok   {} {}   {} {}",
            st.muted("Context:  "),
            st.cyan_bold(&ui::fmt_num(sched.max_model_len())),
            st.muted("thinking:"),
            st.amber(&thinking),
            st.muted("speculate:"),
            spec_str
        ),
        format!(
            "{}  {}",
            st.muted("Commands: "),
            st.cyan("/think <level>  •  /stats  •  /clear  •  /exit")
        ),
    ];
    eprint!(
        "\n{}",
        ui::render_card(st, &st.cyan_bold("Interactive Chat"), &card_lines, 62)
    );

    let mut history: Vec<ChatTurn> = Vec::new();
    if let Some(sys) = system_prompt {
        history.push(ChatTurn {
            role: "system".into(),
            content: sys,
            reasoning: String::new(),
        });
    }

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut turn_num: u64 = 0;
    let mut turn_tps: Vec<f64> = Vec::new();
    let mut turn_ttft: Vec<f64> = Vec::new();

    loop {
        eprint!(
            "\n{} {} {} ",
            st.magenta_bold(&format!("◢ T{:02}", turn_num + 1)),
            st.amber(&format!("◈{thinking}")),
            st.cyan_bold("❯")
        );
        let _ = io::stderr().flush();
        let mut line = String::new();
        let n = stdin_lock
            .read_line(&mut line)
            .map_err(|e| format!("reading stdin: {e}"))?;
        if n == 0 {
            eprintln!();
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if let Some(cmd) = input.strip_prefix('/') {
            let mut parts = cmd.split_whitespace();
            match parts.next().unwrap_or("") {
                "exit" | "quit" | "q" => break,
                "clear" | "reset" => {
                    history.retain(|m| m.role == "system");
                    sched.clear_prefix_cache();
                    eprintln!("  {} Conversation cleared.", st.green("✓"));
                }
                "think" => {
                    if let Some(lvl) = parts.next() {
                        if matches!(lvl, "off" | "low" | "high" | "xhigh") {
                            thinking = lvl.to_owned();
                            eprintln!("  {} Reasoning effort → {}", st.green("✓"), st.amber_bold(&thinking));
                        } else {
                            eprintln!("  {} Expected one of: off, low, high, xhigh", st.amber("!"));
                        }
                    } else {
                        eprintln!("  Current reasoning effort: {}", st.amber_bold(&thinking));
                    }
                }
                "stats" => {
                    let pc = sched.prefix_cache_stats();
                    let ds = sched.draft_stats();
                    let mem = model.memory_stats();
                    let mut stats_lines = Vec::new();
                    if !turn_tps.is_empty() {
                        stats_lines.extend(ui::render_braille_chart(
                            st,
                            &turn_tps,
                            60,
                            4,
                            ui::ChartTheme::CyberVelocity,
                            "tok/s",
                            true,
                        ));
                        let pk = turn_tps.iter().copied().fold(0.0f64, f64::max);
                        let avg = turn_tps.iter().sum::<f64>() / turn_tps.len() as f64;
                        stats_lines.push(format!(
                            "{} {}  {} {}  {} {}",
                            st.muted("AVG"),
                            st.cyan_bold(&format!("{avg:.1} tok/s")),
                            st.muted("PEAK"),
                            st.magenta_bold(&format!("{pk:.1} tok/s")),
                            st.muted("TTFT"),
                            ui::render_sparkline(st, &turn_ttft, 18),
                        ));
                    }
                    let pc_ratio = if pc.hits + pc.misses > 0 {
                        pc.hits as f64 / (pc.hits + pc.misses) as f64
                    } else {
                        0.0
                    };
                    stats_lines.push(format!(
                        "{} {} {} hits / {} misses ({} cached tok)",
                        st.green_bold("PREFIX "),
                        ui::render_hud_bar(st, pc_ratio, 14, ui::BarTheme::Emerald),
                        pc.hits,
                        pc.misses,
                        ui::fmt_num(pc.cached_tokens_read),
                    ));
                    let d_ratio = if ds.verified > 0 {
                        ds.accepted as f64 / ds.verified as f64
                    } else {
                        0.0
                    };
                    stats_lines.push(format!(
                        "{} {} {:.1}% ({}/{})",
                        st.indigo_bold("SPEC   "),
                        ui::render_hud_bar(st, d_ratio, 14, ui::BarTheme::Violet),
                        d_ratio * 100.0,
                        ds.accepted,
                        ds.verified,
                    ));
                    if let Some(e) = model.expert_stats() {
                        let er = if expert_bytes > 0 {
                            e.resident_bytes as f64 / expert_bytes as f64
                        } else {
                            0.0
                        };
                        stats_lines.push(format!(
                            "{} {} {}/{} ({} H / {} M)",
                            st.amber_bold("EXPERTS"),
                            ui::render_hud_bar(st, er, 14, ui::BarTheme::Thermal),
                            ui::fmt_bytes(e.resident_bytes),
                            ui::fmt_bytes(expert_bytes),
                            e.hits,
                            e.misses,
                        ));
                    }
                    stats_lines.push(format!(
                        "{} phys {} (peak {})  •  Metal {}",
                        st.cyan_bold("MEMORY "),
                        st.white_bold(&ui::fmt_bytes(mem.phys_footprint_bytes as usize)),
                        st.magenta(&ui::fmt_bytes(mem.phys_footprint_peak_bytes as usize)),
                        st.cyan(&ui::fmt_bytes(mem.metal_allocated_bytes as usize)),
                    ));
                    eprint!(
                        "\n{}",
                        ui::render_card(st, &st.cyan_bold("NEURAL SESSION TELEMETRY"), &stats_lines, 64)
                    );
                }
                "help" | "h" => {
                    eprintln!(
                        "  {} {}  •  {}  •  {}  •  {}",
                        st.muted("Commands:"),
                        st.cyan("/think off|low|high|xhigh"),
                        st.cyan("/stats"),
                        st.cyan("/clear"),
                        st.cyan("/exit")
                    );
                }
                other => {
                    eprintln!("  {} Unknown command /{other} (try /help)", st.amber("!"));
                }
            }
            continue;
        }

        history.push(ChatTurn {
            role: "user".into(),
            content: input.to_owned(),
            reasoning: String::new(),
        });

        let (prompt_ids, mut stream) = formatter.render(&history, &thinking)?;
        let prompt_len = prompt_ids.len();
        turn_num += 1;
        let req_id = format!("chat-{turn_num}");
        let draft_before = sched.draft_stats();
        let started = Instant::now();
        let cached = sched.submit_with_cache(&req_id, prompt_ids, max_tokens)?;

        let mut ttft: Option<Instant> = None;
        let mut out_tokens = 0usize;
        let mut think_acc = String::new();
        let mut text_acc = String::new();
        let mut in_think = false;
        let mut printed_any_text = false;
        let mut stdout = io::stdout();

        let emit_deltas = |deltas: Vec<ChatDelta>,
                           out: &mut io::Stdout,
                           think_acc: &mut String,
                           text_acc: &mut String,
                           in_think: &mut bool,
                           printed_any_text: &mut bool| {
            for d in deltas {
                match d {
                    ChatDelta::Thinking(s) => {
                        if !*in_think {
                            *in_think = true;
                            let _ = writeln!(out, "\n  {}", out_st.indigo("╭─ thinking"));
                            let _ = write!(out, "  {} ", out_st.indigo("│"));
                        }
                        think_acc.push_str(&s);
                        let formatted = s.replace('\n', &format!("\n  {} ", out_st.indigo("│")));
                        let _ = write!(out, "{}", out_st.wrap("2;3;38;5;141", &formatted));
                        let _ = out.flush();
                    }
                    ChatDelta::Text(s) => {
                        if *in_think {
                            *in_think = false;
                            let _ = writeln!(out, "\n  {}\n", out_st.indigo("╰─"));
                        } else if !*printed_any_text {
                            let _ = writeln!(out);
                        }
                        *printed_any_text = true;
                        text_acc.push_str(&s);
                        let _ = write!(out, "{s}");
                        let _ = out.flush();
                    }
                    ChatDelta::ToolCall { name, arguments_json } => {
                        if *in_think {
                            *in_think = false;
                            let _ = writeln!(out, "\n  {}\n", out_st.indigo("╰─"));
                        }
                        let _ = writeln!(
                            out,
                            "\n  {} {} {}",
                            out_st.amber_bold("⚙ tool_call"),
                            out_st.cyan_bold(&name),
                            out_st.muted(&arguments_json)
                        );
                        let _ = out.flush();
                    }
                }
            }
        };

        while !sched.is_empty() {
            for ev in sched.tick()? {
                if let Some(err) = ev.error {
                    history.pop();
                    return Err(err);
                }
                if let Some(tok) = ev.token {
                    if ttft.is_none() {
                        ttft = Some(Instant::now());
                    }
                    out_tokens += 1;
                    if !formatter.is_eos(tok) {
                        let deltas = stream.push_token(&formatter, tok)?;
                        emit_deltas(
                            deltas,
                            &mut stdout,
                            &mut think_acc,
                            &mut text_acc,
                            &mut in_think,
                            &mut printed_any_text,
                        );
                    }
                }
            }
        }
        let tail = stream.finish(&formatter)?;
        emit_deltas(
            tail,
            &mut stdout,
            &mut think_acc,
            &mut text_acc,
            &mut in_think,
            &mut printed_any_text,
        );
        if in_think {
            let _ = writeln!(stdout, "\n  {}", out_st.indigo("╰─"));
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();

        let ended = Instant::now();
        let draft_after = sched.draft_stats();
        let d_ver = draft_after.verified.saturating_sub(draft_before.verified);
        let d_acc = draft_after.accepted.saturating_sub(draft_before.accepted);

        let ttft_ms = ttft
            .map(|t| (t - started).as_secs_f64() * 1000.0)
            .unwrap_or_else(|| (ended - started).as_secs_f64() * 1000.0);
        let decode_s = ttft
            .map(|t| (ended - t).as_secs_f64())
            .unwrap_or_else(|| (ended - started).as_secs_f64());
        let tok_s = if out_tokens > 1 && decode_s > 0.0 {
            (out_tokens - 1) as f64 / decode_s
        } else if out_tokens > 0 {
            out_tokens as f64 / (ended - started).as_secs_f64().max(1e-6)
        } else {
            0.0
        };

        turn_tps.push(tok_s);
        turn_ttft.push(ttft_ms);

        let mut meta = format!(
            "  {} {}  {}  {} tok  {}  ttft {:.0} ms",
            st.magenta_bold("⚡"),
            st.cyan_bold(&format!("{tok_s:.1} tok/s")),
            st.muted("•"),
            out_tokens,
            st.muted("•"),
            ttft_ms
        );
        if turn_tps.len() > 1 {
            meta.push_str(&format!(
                "  {}  {}",
                st.muted("•"),
                ui::render_sparkline(st, &turn_tps, 14)
            ));
        }
        if d_ver > 0 {
            meta.push_str(&format!(
                "  {}  draft {:.0}% ({}/{})",
                st.muted("•"),
                100.0 * d_acc as f64 / d_ver as f64,
                d_acc,
                d_ver
            ));
        }
        if cached > 0 {
            meta.push_str(&format!(
                "  {}  {}",
                st.muted("•"),
                st.green_bold(&format!("⚡cache HIT {cached}/{prompt_len}"))
            ));
        }
        eprintln!("{meta}");

        history.push(ChatTurn {
            role: "assistant".into(),
            content: text_acc,
            reasoning: think_acc,
        });
    }

    eprintln!("  {}\n", st.muted("Bye!"));
    Ok(())
}
