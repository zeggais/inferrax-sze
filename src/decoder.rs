use crate::{
    Checkpoint,
    muse_glimmer::MuseGlimmer,
    mistral5::{Mistral5, Mistral5PromptSnap},
    qwen4::{Qwen4, Qwen4PromptSnap},
    qwen35::{Qwen35, Qwen35PromptSnap},
    vision::PromptMultimodal,
};
use std::sync::Arc;

pub(crate) enum PromptSnapshot {
    Mistral5(Mistral5PromptSnap),
    Qwen4(Qwen4PromptSnap),
    Qwen35(Qwen35PromptSnap),
}

impl PromptSnapshot {
    pub(crate) fn pos(&self) -> usize {
        match self {
            Self::Mistral5(s) => s.pos,
            Self::Qwen4(s) => s.pos,
            Self::Qwen35(s) => s.pos,
        }
    }
}

/// Deterministic greedy selection, with the lowest token ID winning ties.
pub fn greedy_token(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() || logits.len() > u32::MAX as usize {
        return Err("invalid vocabulary size".into());
    }
    // Independent maxima let the compiler vectorize the scan. Any invalid
    // logit becomes +infinity so it always survives the reduction.
    const LANES: usize = 16;
    let score = |v: f32| if v.is_finite() { v } else { f32::INFINITY };
    let chunks = logits.chunks_exact(LANES);
    let tail = chunks.remainder();
    let mut peaks = [f32::MIN; LANES];
    for chunk in chunks.clone() {
        for i in 0..LANES {
            peaks[i] = peaks[i].max(score(chunk[i]));
        }
    }
    let best = peaks.into_iter().chain(tail.iter().copied().map(score)).fold(f32::MIN, f32::max);
    if !best.is_finite() { return Err("non-finite logit".into()); }

    // Search in token order, comparing a whole chunk at once before resolving ties.
    let first = chunks.clone().position(|chunk| {
        chunk.iter().fold(false, |found, &v| found | (v == best))
    }).unwrap_or(chunks.len());
    let start = first * LANES;
    let offset = logits[start..].iter().position(|&v| v == best).expect("finite maximum exists");
    Ok((start + offset) as u32)
}

enum State {
    MuseGlimmer(MuseGlimmer),
    Qwen35(Qwen35),
    Qwen4(Qwen4),
    Mistral5(Mistral5),
}

/// A single text sequence. The checkpoint may be reused with a new decoder
/// to start an independent conversation or to recover after a GPU failure.
pub struct Decoder<'a> {
    checkpoint: &'a Checkpoint,
    state: State,
    vocab: usize,
    position: Option<usize>,
    limit: usize,
    multimodal: Option<Arc<PromptMultimodal>>,
}

impl Checkpoint {
    pub fn decoder(&self) -> Result<Decoder<'_>, String> {
        self.decoder_with_max_model_len(None)
    }

    /// Create a decoder with an optional explicit context length cap (`max_model_len`),
    /// bounded above by the checkpoint's `max_position_embeddings`.
    pub fn decoder_with_max_model_len(&self, max_model_len: Option<usize>) -> Result<Decoder<'_>, String> {
        let cfg = self.text();
        let kind = cfg["model_type"].as_str().ok_or("missing text model_type")?;
        let model_max = match cfg.get("max_position_embeddings") {
            Some(value) => value.as_u64().filter(|&n| n > 0)
                .ok_or("invalid max_position_embeddings")? as usize,
            None => usize::MAX,
        };
        if let Some(req) = max_model_len {
            if req == 0 || req > model_max {
                return Err(format!("max_model_len {req} must be between 1 and {model_max}"));
            }
        }
        let vocab = cfg["vocab_size"].as_u64().filter(|n| (1..=4_194_304).contains(n))
            .ok_or("invalid vocab_size")? as usize;
        let mut state = match kind {
            "qwen3_5_text" | "qwen3_5_moe_text" | "qwen3_5" | "qwen3_5_moe" | "qwen3_next" => {
                State::Qwen35(Qwen35::new(self)?)
            }
            "qwen4_moe_text" => State::Qwen4(Qwen4::new(self)?),
            "muse_glimmer_text" => {
                State::MuseGlimmer(MuseGlimmer::new(self, max_model_len.unwrap_or(model_max.min(8192)))?)
            }
            "mistral_large5" => State::Mistral5(Mistral5::new(self)?),
            _ => return Err(format!("unsupported text model_type: {kind}")),
        };
        let limit = match &mut state {
            State::MuseGlimmer(s) => s.limit,
            State::Qwen35(_) => max_model_len.unwrap_or(model_max),
            State::Qwen4(s) => {
                if let Some(req) = max_model_len {
                    s.set_context_limit(req);
                    req
                } else {
                    model_max.min(s.context_limit())
                }
            }
            State::Mistral5(s) => {
                let cap = model_max.min(s.context_limit());
                if let Some(req) = max_model_len {
                    if req > cap {
                        return Err(format!("max_model_len {req} exceeds Mistral5 context limit {cap}"));
                    }
                    req
                } else {
                    cap
                }
            }
        };
        Ok(Decoder { checkpoint: self, state, vocab, position: Some(0), limit, multimodal: None })
    }
}

impl Decoder<'_> {
    pub fn vocab_size(&self) -> usize { self.vocab }

    /// Attach optional multimodal image features and 3D MRoPE positions for the upcoming prompt.
    pub fn set_multimodal(&mut self, mm: Option<Arc<PromptMultimodal>>) {
        self.multimodal = mm.filter(|m| !m.is_empty());
    }

    /// Effective input positions, including any tighter attention implementation limit.
    pub fn context_limit(&self) -> usize { self.limit }

    /// Number of processed tokens if this decoder's state is valid (`None` after a failure).
    pub fn position(&self) -> Option<usize> { self.position }

    /// KV-only decoders can rewind without saving a copy at each prompt boundary.
    pub(crate) fn can_rewind_kv(&self, pos: usize) -> bool {
        self.position.is_some_and(|end| pos <= end)
            && matches!(&self.state, State::MuseGlimmer(s) if s.can_rewind(pos))
    }

    pub(crate) fn rewind_kv(&mut self, pos: usize) -> bool {
        if !self.can_rewind_kv(pos) { return false; }
        self.position = Some(pos);
        true
    }

    /// Snapshot only the fixed-size recurrent/convolution states at the current position
    /// so PrefixCache can rewind to a prompt boundary if the next turn mutates or strips
    /// the assistant's previous generated output (e.g. reasoning or tool-call JSON).
    pub(crate) fn snapshot_prompt(&mut self) -> Option<PromptSnapshot> {
        let pos = self.position?;
        if pos == 0 {
            return None;
        }
        match &mut self.state {
            State::MuseGlimmer(_) => None,
            State::Mistral5(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Mistral5),
            State::Qwen4(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Qwen4),
            State::Qwen35(s) => s.snapshot_prompt(self.checkpoint, pos).map(PromptSnapshot::Qwen35),
        }
    }

    /// Rewind this decoder to a previously captured prompt-boundary snapshot.
    pub(crate) fn restore_prompt_snapshot(&mut self, snap: &PromptSnapshot) -> bool {
        let ok = match (&mut self.state, snap) {
            (State::Mistral5(s), PromptSnapshot::Mistral5(ms)) => s.restore_prompt_snapshot(self.checkpoint, ms),
            (State::Qwen4(s), PromptSnapshot::Qwen4(qs)) => s.restore_prompt_snapshot(self.checkpoint, qs),
            (State::Qwen35(s), PromptSnapshot::Qwen35(qs)) => s.restore_prompt_snapshot(self.checkpoint, qs),
            _ => false,
        };
        if ok {
            self.position = Some(snap.pos());
        }
        ok
    }

    /// Advance the recurrent, convolution and KV caches by one token. The result
    /// contains a finite logit for each vocabulary entry, before sampling.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        self.prefill(std::slice::from_ref(&token))
    }

    /// Append a nonempty prompt, projecting only its last state to vocabulary logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let (end, hidden) = self.forward_chunk(tokens)?;
        let mut logits = self.checkpoint.linear(self.head(), &hidden)?;
        // Both logit transforms are monotonic, so greedy decoding can use the raw head.
        if let State::MuseGlimmer(s) = &self.state {
            s.scale_logits(&mut logits);
        }
        self.finish_projection(end, logits)
    }

    /// Append a nonempty chunk and choose its next greedy token without
    /// materializing packed vocabulary logits on the host. Ties use the lowest ID.
    pub fn greedy(&mut self, tokens: &[u32]) -> Result<u32, String> {
        let (end, hidden, _, pre_tok) = self.forward_chunk_capturing(tokens, None, true)?;
        let token = match pre_tok {
            Some(tok) => tok,
            None => self.checkpoint.greedy_head(self.head(), self.vocab, &[&hidden])?
                .pop().ok_or("missing greedy head output")?,
        };
        self.finish_advance(end);
        Ok(token)
    }

    /// Process one pending input and up to fifteen proposed successors. Return
    /// the matching greedy prefix and one target correction or bonus token.
    /// The last returned token is not yet in the decoder. As with `greedy`,
    /// the caller handles EOS. Nonempty drafts require a resident verifier.
    /// If scratch memory is unavailable, process just the known input.
    pub fn verify_greedy(&mut self, input: u32, drafts: &[u32]) -> Result<Vec<u32>, String> {
        if drafts.is_empty() { return self.greedy(&[input]).map(|id| vec![id]); }
        if drafts.len() >= Qwen4::BATCH_ROWS { return Err("too many draft tokens".into()); }
        let tokens: Vec<_> = std::iter::once(input).chain(drafts.iter().copied()).collect();
        Self::verify_chunks(&mut [(self, &tokens)]).pop().ok_or("missing verification result")?.map(|(ids, _, _)| ids)
    }

    pub(crate) fn can_verify(&mut self) -> bool {
        match &mut self.state {
            State::MuseGlimmer(s) => s.can_verify(self.checkpoint),
            State::Qwen4(s) => s.can_verify(),
            State::Mistral5(s) => s.can_verify(),
            _ => false,
        }
    }

    pub(crate) fn has_builtin_mtp(&self) -> bool {
        match &self.state {
            State::Mistral5(s) => s.has_mtp(),
            _ => false,
        }
    }

    pub(crate) fn enable_mtp(&mut self) {
        if let State::Mistral5(s) = &mut self.state {
            s.enable_mtp();
        }
    }

    pub(crate) fn propose_mtp(&mut self, anchor_token: u32, max_drafts: usize) -> Result<Vec<u32>, String> {
        match &mut self.state {
            State::Mistral5(s) => s.propose_mtp(self.checkpoint, anchor_token, max_drafts),
            _ => Ok(Vec::new()),
        }
    }

    // All chunks in one call are verification windows from the same model.
    // Snapshot only mutable histories; weights and the expert cache stay shared.
    // Report submitted drafts and inputs actually replayed, not just rejected tokens.
    pub(crate) fn verify_chunks(rows: &mut [(&mut Self, &[u32])]) -> Vec<Result<(Vec<u32>, usize, usize), String>> {
        Self::verify_chunks_capturing(rows, None)
            .into_iter()
            .map(|r| r.map(|(ids, sub, rep, _)| (ids, sub, rep)))
            .collect()
    }

    pub(crate) fn verify_chunks_capturing(
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
    ) -> Vec<Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>> {
        let Some((first, _)) = rows.first() else { return Vec::new() };
        let c = first.checkpoint;
        if matches!(first.state, State::MuseGlimmer(_)) {
            return rows.iter_mut().map(|(decoder, tokens)| {
                if !std::ptr::eq(decoder.checkpoint, c) {
                    return Err("mixed verification checkpoints".into());
                }
                decoder.verify_muse(tokens, capture_layers)
            }).collect();
        }
        if matches!(first.state, State::Mistral5(_)) {
            return rows.iter_mut().map(|(decoder, tokens)| {
                if !std::ptr::eq(decoder.checkpoint, c) {
                    return Err("mixed verification checkpoints".into());
                }
                let end = decoder.begin_chunk(tokens)?;
                let start = end - tokens.len();
                let submitted = tokens.len() - 1;
                let State::Mistral5(s) = &mut decoder.state else {
                    return Err("mixed verification model types".into());
                };
                let (ids, replayed) = s.verify_greedy_mtp(c, tokens, start)?;
                decoder.finish_advance(start + ids.len());
                Ok((ids, submitted, replayed, Vec::new()))
            }).collect();
        }
        let vocab = first.vocab;
        let head = first.head().to_owned();
        if rows.len() > 8 || rows.iter().any(|(_, x)| x.len() > Qwen4::BATCH_ROWS)
            || rows.iter().map(|(_, x)| x.len()).sum::<usize>() > Qwen4::BATCH_ROWS {
            return vec![Err("verification tile exceeds capacity".into()); rows.len()];
        }
        let saved: Vec<Result<_, String>> = rows.iter_mut().map(|(decoder, tokens)| {
            if !std::ptr::eq(decoder.checkpoint, c) { return Err("mixed verification checkpoints".into()); }
            let end = decoder.check_chunk(tokens)?;
            let State::Qwen4(s) = &mut decoder.state else { return Err("verification requires Qwen4".into()) };
            let snapshot = s.save(c, end - tokens.len(), tokens.len())?;
            if snapshot.is_some() { decoder.position = None; }
            Ok((end, snapshot))
        }).collect();
        let mut active: Vec<_> = rows.iter_mut().zip(&saved).filter_map(|((d, x), saved)| {
            let (end, Some(_)) = saved.as_ref().ok()? else { return None };
            let State::Qwen4(s) = &mut d.state else { unreachable!() };
            Some((s, *x, end - x.len(), d.multimodal.as_deref()))
        }).collect();
        let hidden = Qwen4::forward_batch_capturing(c, &mut active, capture_layers, Some((&head, false)));
        let inputs: Vec<_> = hidden.iter().filter_map(|r| {
            let out = r.as_ref().ok()?;
            out.greedy.is_none().then_some(&out.hidden)
        }).flatten().map(Vec::as_slice).collect();
        let mut projected = Vec::new();
        for tile in inputs.chunks((4_194_304 / vocab).min(Qwen4::BATCH_ROWS)) {
            match c.greedy_head(&head, vocab, tile) {
                Ok(ids) => projected.extend(ids.into_iter().map(Ok)),
                Err(_) => projected.extend(tile.iter().map(|x| c.greedy_head(&head, vocab, &[*x]).map(|ids| ids[0]))),
            }
        }
        let mut projected = projected.as_slice();
        let mut hidden = hidden.into_iter();
        rows.iter_mut().zip(saved).map(|((decoder, tokens), saved)| {
            let (end, snapshot) = saved?;
            let Some(snapshot) = snapshot else {
                // Reservation failed before any history was changed. Do not
                // count proposals skipped here as rejections or replay work.
                let (end1, h1, cap1, pre1) = decoder.forward_chunk_capturing(&tokens[..1], capture_layers, true)?;
                let id = match pre1 {
                    Some(tok) => tok,
                    None => c.greedy_head(&head, vocab, &[&h1])?.pop().ok_or("missing greedy head output")?,
                };
                decoder.finish_advance(end1);
                return Ok((vec![id], 0, 0, cap1));
            };
            let submitted = tokens.len() - 1;
            let result = hidden.next().expect("one mixer result per active window");
            let mut captured = Vec::new();
            let ids = result.and_then(|out| {
                captured = out.captured;
                if let Some(toks) = out.greedy {
                    return Ok(toks);
                }
                // Consume the entire window even if an early logit row failed.
                let (window, rest) = projected.split_at(out.hidden.len());
                projected = rest;
                window.iter().cloned().collect::<Result<Vec<_>, _>>()
            });
            let start = end - tokens.len();
            let mut ids = match ids {
                Ok(ids) if ids.len() == tokens.len() => ids,
                _ => {
                    // A bad speculative suffix must not fail a valid pending
                    // input. Restore before retrying only that known input.
                    decoder.restore(start, snapshot);
                    let (end1, h1, cap1, pre1) = decoder.forward_chunk_capturing(&tokens[..1], capture_layers, true)?;
                    let id = match pre1 {
                        Some(tok) => tok,
                        None => c.greedy_head(&head, vocab, &[&h1])?.pop().ok_or("missing greedy head output")?,
                    };
                    decoder.finish_advance(end1);
                    return Ok((vec![id], submitted, 1, cap1));
                }
            };
            let accepted = ids.iter().zip(&tokens[1..]).take_while(|(a, b)| a == b).count();
            ids.truncate(accepted + 1);
            let keep = ids.len();
            if capture_layers.is_some() {
                captured.truncate(keep);
            }
            if keep < tokens.len() && !snapshot.recorded {
                decoder.restore(start, snapshot);
                decoder.advance(&tokens[..keep])?;
                return Ok((ids, submitted, keep, captured));
            }
            let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
            state.accept(c, snapshot, &tokens[..keep])?;
            decoder.finish_advance(start + keep);
            Ok((ids, submitted, 0, captured))
        }).collect()
    }

    fn verify_muse(&mut self, tokens: &[u32], capture_layers: Option<&[usize]>)
        -> Result<(Vec<u32>, usize, usize, Vec<Vec<f32>>), String>
    {
        if tokens.len() > Qwen4::BATCH_ROWS {
            return Err("verification tile exceeds capacity".into());
        }
        if self.multimodal.is_some() {
            return Err("Muse Glimmer supports text input only".into());
        }
        let start = self.begin_chunk(tokens)? - tokens.len();
        let State::MuseGlimmer(s) = &mut self.state else {
            return Err("mixed verification model types".into());
        };
        let c = self.checkpoint;
        let (hidden, mut captured) = s.forward_capturing(c, tokens, start, capture_layers, true)?;
        if hidden.len() != tokens.len() || (capture_layers.is_some() && captured.len() != tokens.len()) {
            return Err("incomplete Muse verification window".into());
        }
        let mut ids = Vec::with_capacity(tokens.len());
        // Batched vocabulary projections can change the reduction order.
        // Use the ordinary greedy head and stop at the first mismatch.
        for (i, row) in hidden.iter().enumerate() {
            let id = c.greedy_head("language_model.lm_head", self.vocab, &[row])?
                .pop().ok_or("missing Muse verification logits")?;
            ids.push(id);
            if tokens.get(i + 1) != Some(&id) { break; }
        }
        let keep = ids.len();
        // The circular KV cache retains enough slack for a whole verification
        // window. Rejected positions are overwritten by the next causal pass.
        if keep < tokens.len() && !s.can_rewind(start + keep) {
            return Err("Muse verification evicted a required KV position".into());
        }
        captured.truncate(keep);
        self.finish_advance(start + keep);
        Ok((ids, tokens.len() - 1, 0, captured))
    }

    fn restore(&mut self, pos: usize, snapshot: crate::qwen4::Snapshot) {
        let State::Qwen4(state) = &mut self.state else { unreachable!() };
        state.restore(snapshot);
        self.position = Some(pos);
    }

    pub(crate) fn head(&self) -> &str {
        match &self.state {
            State::Qwen35(s) => s.head.as_str(),
            State::Qwen4(s) => s.head,
            State::Mistral5(_) | State::MuseGlimmer(_) => "language_model.lm_head",
        }
    }

    // The trunk leaves the decoder invalid until its own head row validates.
    fn finish_projection(&mut self, end: usize, logits: Vec<f32>) -> Result<Vec<f32>, String> {
        if logits.len() != self.vocab || !crate::linear::all_finite(&logits) {
            return Err(format!("invalid logits at position {}", end - 1));
        }
        self.position = Some(end);
        Ok(logits)
    }

    /// Append an intermediate prompt chunk without computing vocabulary logits.
    pub fn advance(&mut self, tokens: &[u32]) -> Result<(), String> {
        let (end, _) = self.forward_chunk(tokens)?;
        self.finish_advance(end);
        Ok(())
    }

    fn check_chunk(&self, tokens: &[u32]) -> Result<usize, String> {
        let pos = self.position.ok_or("decoder cache invalid after failed step; start a new decoder")?;
        if tokens.is_empty() {
            return Err("empty prompt".into());
        }
        if let Some(token) = tokens.iter().find(|&&id| id as usize >= self.vocab) {
            return Err(format!("token {token} outside vocabulary of size {}", self.vocab));
        }
        let end = pos.checked_add(tokens.len()).ok_or("context length overflow")?;
        match &self.state {
            State::Qwen35(_) | State::MuseGlimmer(_) => (),
            State::Qwen4(s) => s.check_position(end - 1)?,
            State::Mistral5(s) => s.check_position(end - 1)?,
        }
        if end > self.limit {
            return Err(format!("context limit of {} reached", self.limit));
        }
        Ok(end)
    }

    fn begin_chunk(&mut self, tokens: &[u32]) -> Result<usize, String> {
        let end = self.check_chunk(tokens)?;
        // A projection error can leave different layers at different positions.
        // Only a completely successful call makes this decoder reusable.
        self.position = None;
        Ok(end)
    }

    fn forward_chunk(&mut self, tokens: &[u32]) -> Result<(usize, Vec<f32>), String> {
        let (end, hidden, _, _) = self.forward_chunk_capturing(tokens, None, false)?;
        Ok((end, hidden))
    }

    fn forward_chunk_capturing(&mut self, tokens: &[u32], capture_layers: Option<&[usize]>, emit_greedy: bool)
        -> Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>
    {
        if matches!(self.state, State::Qwen4(_)) {
            return Self::qwen4_chunks_capturing(self.checkpoint, &mut [(self, tokens)], capture_layers, &[emit_greedy])
                .pop().ok_or("missing Qwen4 row")?;
        }
        if capture_layers.is_some() && !matches!(self.state, State::MuseGlimmer(_)) {
            return Err("DFlash2 target capture requires Qwen4 or Muse Glimmer".into());
        }
        let end = self.begin_chunk(tokens)?;
        let start = end - tokens.len();
        if let State::MuseGlimmer(s) = &mut self.state {
            if self.multimodal.is_some() {
                return Err("Muse Glimmer supports text input only".into());
            }
            let (mut hidden, captured) = s.forward_capturing(self.checkpoint, tokens, start, capture_layers, false)?;
            let last = hidden.pop().ok_or("missing Muse hidden state")?;
            return Ok((end, last, captured, None));
        }
        if let State::Mistral5(s) = &mut self.state {
            let (hidden, pre_tok) = s.forward_chunk(self.checkpoint, tokens, start, emit_greedy)?;
            return Ok((end, hidden, Vec::new(), pre_tok));
        }
        if let State::Qwen35(s) = &mut self.state {
            let (hidden, pre_tok) = s.forward_chunk(self.checkpoint, tokens, start, emit_greedy, self.multimodal.as_deref())?;
            return Ok((end, hidden, Vec::new(), pre_tok));
        }
        unreachable!()
    }

    /// Only decoders from the same checkpoint can share layer projections.
    pub(crate) fn forward_chunks_capturing(
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
        emits: &[bool],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>>
    {
        let Some((first, _)) = rows.first() else { return Vec::new() };
        let checkpoint = first.checkpoint;
        if rows.len() == 1 || !rows.iter().all(|(decoder, _)| {
            std::ptr::eq(decoder.checkpoint, checkpoint) && matches!(decoder.state, State::Qwen4(_))
        }) {
            return rows.iter_mut().zip(emits).map(|((decoder, tokens), &emit)| {
                decoder.forward_chunk_capturing(tokens, capture_layers, emit)
            }).collect();
        }
        Self::qwen4_chunks_capturing(checkpoint, rows, capture_layers, emits)
    }

    fn qwen4_chunks_capturing(
        checkpoint: &Checkpoint,
        rows: &mut [(&mut Self, &[u32])],
        capture_layers: Option<&[usize]>,
        emits: &[bool],
    ) -> Vec<Result<(usize, Vec<f32>, Vec<Vec<f32>>, Option<u32>), String>>
    {
        // Fast layer-major Metal 4.1 NAX prefill path for single long prompts (>= 64 tokens).
        if rows.len() == 1 {
            let (decoder, tokens) = &mut rows[0];
            let emit = emits[0];
            let begin = decoder.begin_chunk(tokens);
            let end = match begin {
                Ok(e) => e,
                Err(e) => return vec![Err(e)],
            };
            let start = end - tokens.len();
            let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
            let mm = decoder.multimodal.as_deref();
            match state.try_prefill(checkpoint, tokens, start, capture_layers, emit, mm) {
                Ok(Some(out)) => {
                    // Pad skipped_capture prefix with empty sentinels? No: Scheduler checks
                    // captured.len() vs advanced and calls skip_context(advanced - captured.len()).
                    return vec![Ok((end, out.hidden, out.captured, None))];
                }
                Ok(None) => {
                    // Restore position before falling through to the standard routed_span path.
                    decoder.position = Some(start);
                }
                Err(e) => return vec![Err(e)],
            }
        }
        let head = rows[0].0.head().to_owned();
        let mut results: Vec<_> = rows.iter_mut().map(|(decoder, tokens)| {
            decoder.begin_chunk(tokens).map(|end| (end, Vec::new(), Vec::new(), None))
        }).collect();
        // Pack consecutive spans, never padding a short row or materializing
        // residuals for an entire prompt. Keep caller-owned token slices intact.
        let mut pending: Vec<_> = rows.iter().map(|(_, tokens)| *tokens).collect();
        loop {
            let mut remaining = Qwen4::BATCH_ROWS;
            let mut active = Vec::new();
            let mut destinations = Vec::new();
            let mut all_final_emit = true;
            for ((((decoder, _), tokens), result), &emit) in rows.iter_mut().zip(&mut pending).zip(&mut results).zip(emits) {
                let Ok((end, _, _, _)) = &*result else { continue };
                if tokens.is_empty() { continue; }
                let State::Qwen4(state) = &mut decoder.state else { unreachable!() };
                let (span, rest) = tokens.split_at(remaining.min(Qwen4::BATCH_TOKENS).min(tokens.len()));
                if !emit || !rest.is_empty() { all_final_emit = false; }
                active.push((state, span, *end - tokens.len(), decoder.multimodal.as_deref()));
                destinations.push(result);
                *tokens = rest;
                remaining -= span.len();
                if remaining == 0 || active.len() == 8 { break; }
            }
            if active.is_empty() { break; }
            let greedy_head = all_final_emit.then_some((head.as_str(), true));
            let outputs = Qwen4::forward_batch_capturing(checkpoint, &mut active, capture_layers, greedy_head);
            for (result, output) in destinations.into_iter().zip(outputs) {
                match output {
                    Ok(mut out) => if let Ok((_, slot, cap_slot, tok_slot)) = result {
                        if let Some(mut toks) = out.greedy {
                            *tok_slot = toks.pop();
                        }
                        if let Some(h) = out.hidden.pop() {
                            *slot = h;
                        } else if tok_slot.is_none() {
                            *result = Err("nonempty Qwen4 chunk".into());
                            continue;
                        }
                        cap_slot.extend(out.captured);
                    },
                    Err(error) => *result = Err(error),
                }
            }
        }
        results
    }

    pub(crate) fn finish_advance(&mut self, end: usize) {
        self.position = Some(end);
        if let Some(mm) = &self.multimodal {
            if end >= mm.mrope_positions.len() {
                self.multimodal = None;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the local Muse Glimmer MLX 4-bit checkpoint and 16 GiB of available memory"]
    fn muse_verifies_drafts_and_discards_rejected_features() -> Result<(), String> {
        // SAFETY: the checkpoint files stay immutable throughout this test.
        let mut c = unsafe { Checkpoint::open(std::path::Path::new("scratch/Muse-Glimmer-1.5")) }?;
        c.set_shared_cache_bytes(14 << 30);
        let prompt: Vec<_> = [954, 7963, 323, 11698].into_iter().cycle().take(128).collect();
        let mut plain = c.decoder()?;
        let mut expected = vec![plain.greedy(&prompt)?];
        for i in 0..13 {
            expected.push(plain.greedy(&[expected[i]])?);
        }
        drop(plain);

        let layers = [1, 13, 25, 37, 49];
        let mut d = c.decoder()?;
        assert!(d.can_verify());
        let (end, last, captured, _) = d.forward_chunk_capturing(&prompt, Some(&layers), true)?;
        assert_eq!(captured.len(), prompt.len());
        assert_eq!(c.greedy_head(d.head(), d.vocab_size(), &[&last])?, expected[..1]);
        d.finish_advance(end);
        let mut pos = 0;
        // Force immediate rejection, a partial match, then a full match. Each
        // new window must overwrite exactly the previous speculative suffix.
        for hits in [0, 2, 7] {
            let mut chunk = expected[pos..pos + 8].to_vec();
            if hits < 7 {
                chunk[hits + 1] = (chunk[hits + 1] + 1) % d.vocab_size() as u32;
            }
            let (ids, submitted, replayed, rows) = d.verify_muse(&chunk, Some(&layers))?;
            assert_eq!(ids, expected[pos + 1..=pos + hits + 1]);
            assert_eq!((submitted, replayed, rows.len()), (7, 0, hits + 1));
            assert!(rows.iter().all(|row| row.len() == 6656 * layers.len()));
            pos += ids.len();
            assert_eq!(d.position(), Some(prompt.len() + pos));
        }
        assert_eq!(d.greedy(&[expected[pos]])?, expected[pos + 1]);
        Ok(())
    }
}
