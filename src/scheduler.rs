//! Synchronous execution of the upstream eSurge continuous scheduler.
//!
//! The core owns admission, token budgets, prompt chunking and committed token
//! histories. Model KV/recurrent state lives in one private `Decoder` per running
//! request, not in the core's page tables. One logical page covers a whole context
//! and one is reserved for every running slot: there is no memory-pressure
//! preemption, prefix sharing or cross-request speculation. Qwen4 rows
//! share layer projections; emitting rows also share vocabulary dispatches.
//! New requests can enter between any two ticks.

mod lookahead;

use crate::{Checkpoint, DFlash2, Decoder, dflash2, qwen4::Qwen4, vision::{ImageSpanKey, PromptMultimodal}};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use surgecore::{
    engine::{
        EngineConfig, EngineCore,
        plan::Plan,
        request::{FLAG_NO_PREFIX_HIT, FinishReason, Handle, NewRequest, Sampling},
        sched::{Policy, commit::Output},
    },
    kv::group::{Group, Kind},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    pub id: String,
    /// A sampled token, including EOS. Cancellation and errors have no token.
    pub token: Option<u32>,
    pub finished: bool,
    pub error: Option<String>,
}

struct Sequence<'a> {
    id: String,
    decoder: Option<Decoder<'a>>,
    dflash: Option<dflash2::Session>,
    prefix_offset: usize,
    prompt_len: usize,
    computed: usize,
    fed_tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    multimodal: Option<Arc<PromptMultimodal>>,
    snapshots: Vec<crate::decoder::PromptSnapshot>,
    pending_checkpoints: Vec<usize>,
    resume_drafting: usize,
    mtp_acc_ewma: f32,
}

struct PrefixEntry<'a> {
    tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    decoder: Decoder<'a>,
    dflash: Option<dflash2::Session>,
    snapshots: Vec<crate::decoder::PromptSnapshot>,
}

fn multimodal_lcp(
    tokens_a: &[u32],
    keys_a: &[ImageSpanKey],
    tokens_b: &[u32],
    keys_b: &[ImageSpanKey],
) -> usize {
    let mut lcp = tokens_a.iter().zip(tokens_b).take_while(|(a, b)| a == b).count();
    if keys_a.is_empty() && keys_b.is_empty() {
        return lcp;
    }
    let mut ia = keys_a.iter().filter(|k| k.start < lcp);
    let mut ib = keys_b.iter().filter(|k| k.start < lcp);
    loop {
        match (ia.next(), ib.next()) {
            (Some(a), Some(b)) => {
                if a != b {
                    lcp = lcp.min(a.start.min(b.start));
                    break;
                }
                if a.start + a.n_tokens > lcp {
                    lcp = a.start;
                    break;
                }
            }
            (Some(a), None) => {
                lcp = lcp.min(a.start);
                break;
            }
            (None, Some(b)) => {
                lcp = lcp.min(b.start);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

/// Outcome of a prefix-cache lookup when submitting a request.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CacheLookup {
    /// Prompt tokens served directly from a warm GPU prefix state (`0` on miss).
    pub cached_tokens: usize,
    /// On a miss with non-empty cache, the longest common prefix shared with any cached entry.
    pub miss_lcp: usize,
    /// On a miss with non-empty cache, the length of the cached entry achieving `miss_lcp`.
    pub miss_cached_len: usize,
}

/// Statistics for optional warm-decoder prefix reuse across requests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PrefixCacheStats {
    pub capacity: usize,
    pub entries: usize,
    pub hits: usize,
    pub misses: usize,
    pub cached_tokens_read: usize,
}

/// Work done by optional target-verified generation, summed across requests.
#[derive(Debug, Default, Clone, Copy)]
pub struct DraftStats {
    pub verified: usize,
    pub accepted: usize,
    /// Full model inputs repeated after a failure or a log-budget miss.
    /// A Delta-only state repair does not rerun the model.
    pub replayed: usize,
}

/// Configuration for constructing a [`Scheduler`] with explicit concurrency,
/// token budget, context length cap, speculation, and prefix cache capacity.
#[derive(Clone, Debug)]
pub struct SchedulerOptions {
    pub max_sequences: usize,
    pub token_budget: usize,
    pub lookahead: usize,
    pub max_model_len: Option<usize>,
    pub prefix_cache_entries: usize,
}

pub struct Scheduler<'a> {
    checkpoint: &'a Checkpoint,
    core: EngineCore,
    sequences: HashMap<Handle, Sequence<'a>>,
    ids: HashMap<String, Handle>,
    pending: Vec<Event>,
    stop_ids: Vec<i32>,
    vocab: u32,
    max_sequences: usize,
    max_model_len_override: Option<usize>,
    context_limit: usize,
    digits: Option<[i32; 10]>,
    dflash: Option<&'a DFlash2>,
    builtin_mtp: bool,
    draft_stats: DraftStats,
    prefix_cache_cap: usize,
    prefix_cache: VecDeque<PrefixEntry<'a>>,
    prefix_hits: usize,
    prefix_misses: usize,
    prefix_tokens_read: usize,
    // All decoders use this checkpoint, hence the same vocabulary head.
    head: String,
    // A core/integration failure may leave a scheduled plan partially applied.
    // Never retry it against model state that has already advanced.
    failure: Option<String>,
}

impl<'a> Scheduler<'a> {
    /// `max_sequences` bounds running decoders, not the waiting queue. `token_budget`
    /// bounds scheduled input positions per tick (prompt, decode and drafts).
    /// Replaying a rejected prefix restores state and is additional work,
    /// reported separately in `draft_stats().replayed`.
    /// Sampling is greedy, with the first vocabulary entry winning a tie.
    ///
    /// The context limit bounds *processed* tokens, as for `Decoder`: its final
    /// logits may emit one additional token which is not fed back into the model.
    pub fn new(checkpoint: &'a Checkpoint, max_sequences: usize, token_budget: usize) -> Result<Self, String> {
        Self::with_lookahead(checkpoint, max_sequences, token_budget, 0)
    }

    /// Opt in to proposing up to fifteen continuations from each request's own
    /// history. All proposals consume scheduler budget and are verified by the
    /// full model. A tick may deliver multiple tokens per request in order.
    pub fn with_lookahead(checkpoint: &'a Checkpoint, max_sequences: usize, token_budget: usize,
                          lookahead: usize) -> Result<Self, String> {
        Self::build(checkpoint, None, max_sequences, token_budget, lookahead, None, 0)
    }

    /// Run target-verified speculative decoding powered by a trained DFlash2
    /// draft model. Each request owns an independent draft KV cache; the target
    /// model remains authoritative for every emitted token.
    pub fn with_dflash2(checkpoint: &'a Checkpoint, draft: &'a DFlash2, max_sequences: usize,
                        token_budget: usize, max_drafts: usize) -> Result<Self, String> {
        if max_drafts == 0 || max_drafts > draft.max_drafts() {
            return Err(format!("DFlash2 max_drafts must be between 1 and {}", draft.max_drafts()));
        }
        Self::build(checkpoint, Some(draft), max_sequences, token_budget, max_drafts, None, 0)
    }

    /// Build a scheduler with explicit concurrency, token budget, optional
    /// `max_model_len` override, optional DFlash2 draft model, and prefix cache capacity.
    pub fn with_options(checkpoint: &'a Checkpoint, dflash: Option<&'a DFlash2>, opts: SchedulerOptions) -> Result<Self, String> {
        if let Some(df) = dflash {
            if opts.lookahead == 0 || opts.lookahead > df.max_drafts() {
                return Err(format!("DFlash2 max_drafts must be between 1 and {}", df.max_drafts()));
            }
        }
        Self::build(
            checkpoint,
            dflash,
            opts.max_sequences,
            opts.token_budget,
            opts.lookahead,
            opts.max_model_len,
            opts.prefix_cache_entries,
        )
    }

    fn build(checkpoint: &'a Checkpoint, dflash: Option<&'a DFlash2>, max_sequences: usize,
             token_budget: usize, lookahead: usize, max_model_len: Option<usize>,
             prefix_cache_cap: usize) -> Result<Self, String> {
        if max_sequences == 0 || max_sequences >= i32::MAX as usize {
            return Err("max_sequences must be between 1 and i32::MAX - 1".into());
        }
        if token_budget == 0 || token_budget > i32::MAX as usize {
            return Err("token_budget must be between 1 and i32::MAX".into());
        }
        // Validate architecture/configuration now; allocate individual state only
        // when the core admits a request, never for the whole waiting queue.
        let mut decoder = checkpoint.decoder_with_max_model_len(max_model_len)?;
        if lookahead >= Qwen4::BATCH_ROWS || (lookahead != 0 && !decoder.can_verify()) {
            return Err("lookahead requires resident Qwen4, Mistral5 or Muse Glimmer attention and at most fifteen drafts".into());
        }
        let builtin_mtp = dflash.is_none() && lookahead > 0 && decoder.has_builtin_mtp();
        let vocab = decoder.vocab_size() as u32;
        let head = decoder.head().to_owned();
        let context_limit = decoder.context_limit();
        let limit = context_limit as u64;
        drop(decoder);
        // Upstream plans store token positions in i32. A larger declared model
        // context remains usable up to that representable limit.
        let model_len = limit.min((i32::MAX - 1) as u64) as i64 + 1;
        let core = EngineCore::new(&EngineConfig {
            max_rows: max_sequences,
            max_model_len: model_len,
            // Page zero is upstream's null sentinel. A single Full page per
            // decoder reserves its entire logical context before it can run.
            num_pages: max_sequences + 1,
            dp_size: 1,
            groups: vec![Group { kind: Kind::Full, page_size: model_len, type_index: 0 }],
            token_budget: token_budget as i64,
            long_prefill_threshold: 0,
            chunked_prefill: true,
            token_safety_margin: None,
            policy: Policy::Fcfs,
            prefix_caching: false,
            snapshot_slots: 0,
            async_scheduling: false,
            req_buckets: vec![max_sequences as i64],
            num_spec_tokens: lookahead.min(token_budget - 1) as i64,
            use_eagle: false,
            include_finished_set: false,
            dp_admission_hold: 0,
            decode_snapshots: false,
            snapshot_routing: false,
        }).map_err(|e| e.to_string())?;
        let stop_ids = checkpoint.eos_ids().iter().copied()
            .filter(|&token| token < vocab).map(|token| token as i32).collect();
        Ok(Self {
            checkpoint, core, sequences: HashMap::new(), ids: HashMap::new(),
            pending: Vec::new(), stop_ids, vocab, max_sequences,
            max_model_len_override: max_model_len, context_limit, digits: None, dflash, builtin_mtp, head,
            failure: None, draft_stats: DraftStats::default(),
            prefix_cache_cap, prefix_cache: VecDeque::new(),
            prefix_hits: 0, prefix_misses: 0, prefix_tokens_read: 0,
        })
    }

    pub fn draft_stats(&self) -> DraftStats { self.draft_stats }

    /// Effective maximum input positions allowed per sequence.
    pub fn max_model_len(&self) -> usize { self.context_limit }

    /// Maximum concurrently active sequences (concurrency).
    pub fn max_sequences(&self) -> usize { self.max_sequences }

    /// Enable bounded LRU reuse of finished GPU decoder states when a subsequent
    /// request's prompt extends a previously processed token sequence. Disabled
    /// (`0`) by default so isolated callers keep fresh decoders per request.
    pub fn set_prefix_cache_capacity(&mut self, max_entries: usize) {
        self.prefix_cache_cap = max_entries;
        while self.prefix_cache.len() > self.prefix_cache_cap {
            self.prefix_cache.pop_front();
        }
    }

    /// Drop all cached warm prefix decoders immediately.
    pub fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
    }

    pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            capacity: self.prefix_cache_cap,
            entries: self.prefix_cache.len(),
            hits: self.prefix_hits,
            misses: self.prefix_misses,
            cached_tokens_read: self.prefix_tokens_read,
        }
    }

    /// Let prompt lookup continue variable-width counters when the tokenizer
    /// splits decimal digits. Retains only the ten IDs, never the tokenizer.
    /// Other vocabularies keep the ordinary token-based proposal rules.
    pub fn set_draft_tokenizer(&mut self, tokenizer: &tokenizers::Tokenizer) {
        self.digits = lookahead::digit_ids(tokenizer, self.vocab);
    }

    /// Queue a nonempty prompt and positive output limit. Rejected requests do not
    /// change the queue. An ID can be reused after its terminal event is delivered.
    pub fn submit(&mut self, id: &str, tokens: Vec<u32>, max_new: usize) -> Result<(), String> {
        self.submit_with_cache(id, tokens, max_new).map(|_| ())
    }

    /// Queue a request, reusing a cached warm GPU decoder if prefix caching is
    /// enabled and a cached entry matches a strict prefix of `tokens`. Returns
    /// the number of prompt tokens served from the warm GPU prefix cache (`0` on miss).
    pub fn submit_with_cache(&mut self, id: &str, tokens: Vec<u32>, max_new: usize) -> Result<usize, String> {
        self.submit_with_checkpoints(id, tokens, max_new, &[]).map(|r| r.cached_tokens)
    }

    /// Queue a request with semantic prefix checkpoint positions (e.g. end of system+tools
    /// and recent message boundaries) so future turns that mutate/strip images, reminders,
    /// reasoning, or tool calls rewind to the deepest matching snapshot instead of missing.
    pub fn submit_with_checkpoints(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
    ) -> Result<CacheLookup, String> {
        self.submit_multimodal(id, tokens, max_new, checkpoints, None)
    }

    /// Queue a request with optional multimodal image embeddings and 3D MRoPE metadata.
    /// Prefix cache lookups compare both token IDs and image content hashes/spans so
    /// multi-turn image conversations hit cache cleanly while edited/swapped images roll back.
    pub fn submit_multimodal(
        &mut self,
        id: &str,
        tokens: Vec<u32>,
        max_new: usize,
        checkpoints: &[usize],
        multimodal: Option<Arc<PromptMultimodal>>,
    ) -> Result<CacheLookup, String> {
        let multimodal = multimodal.filter(|m| !m.is_empty());
        let new_image_keys: Vec<ImageSpanKey> = multimodal.as_ref().map_or_else(Vec::new, |m| m.keys());
        self.healthy()?;
        if self.ids.contains_key(id) || self.pending.iter().any(|e| e.id == id) {
            return Err(format!("duplicate request id: {id}"));
        }
        if let Some(token) = tokens.iter().find(|&&token| token >= self.vocab) {
            return Err(format!("token {token} outside vocabulary of size {}", self.vocab));
        }
        let max_tokens = i64::try_from(max_new).map_err(|_| "max_new exceeds i64::MAX")?;
        let mut matched: Option<(PrefixEntry<'a>, bool)> = None;
        let mut best_miss_lcp = 0usize;
        let mut best_miss_len = 0usize;
        let mut best_miss_entry_idx: Option<usize> = None;

        if self.prefix_cache_cap > 0 && !tokens.is_empty() && max_new > 0 && tokens.len() <= self.context_limit {
            // (entry_idx, match_len, Option<snap_idx>)
            let mut best: Option<(usize, usize, Option<usize>)> = None;
            for (idx, e) in self.prefix_cache.iter().enumerate() {
                if e.decoder.position() != Some(e.tokens.len()) || e.tokens.is_empty() {
                    continue;
                }
                let lcp = multimodal_lcp(&tokens, &new_image_keys, &e.tokens, &e.image_keys);
                if lcp > best_miss_lcp || (lcp == best_miss_lcp && e.tokens.len() > best_miss_len) {
                    best_miss_lcp = lcp;
                    best_miss_len = e.tokens.len();
                    best_miss_entry_idx = Some(idx);
                }
                // 1) Exact match against full cached sequence (prompt + generated output).
                if lcp == e.tokens.len()
                    && e.tokens.len() < tokens.len()
                    && (self.dflash.is_none()
                        || e.dflash.as_ref().is_some_and(|s| s.fed_and_pending() == e.tokens.len()))
                {
                    if best.is_none_or(|(_, bl, _)| e.tokens.len() > bl) {
                        best = Some((idx, e.tokens.len(), None));
                    }
                    continue;
                }
                // Rewinding just the target would leave the DFlash2 session
                // without the accepted prefix's features. Strict extensions
                // above retain both sessions and are safe for speculation.
                let reuse = lcp.min(tokens.len() - 1);
                if self.dflash.is_none() && e.decoder.can_rewind_kv(reuse) {
                    if best.is_none_or(|(_, bl, _)| reuse > bl) {
                        best = Some((idx, reuse, None));
                    }
                    continue;
                }
                // 2) Deepest checkpoint snapshot rollback: handles stripped reasoning,
                //    reformatted tool calls, mutated/stripped multimodal attachments, or
                //    shared system+tools prefixes across turns/branches.
                let deepest = e.snapshots.iter().enumerate()
                    .filter(|(_, s)| {
                        let sp = s.pos();
                        sp > 0 && sp <= lcp && sp < tokens.len() && sp <= e.tokens.len()
                    })
                    .max_by_key(|(_, s)| s.pos());
                if let Some((sidx, snap)) = deepest {
                    let sp = snap.pos();
                    if best.is_none_or(|(_, bl, _)| sp > bl) {
                        best = Some((idx, sp, Some(sidx)));
                    }
                }
            }
            if let Some((idx, snap_pos, rewind_snap)) = best {
                if let Some(mut entry) = self.prefix_cache.remove(idx) {
                    if snap_pos < entry.tokens.len() || rewind_snap.is_some() {
                        let ok = match rewind_snap {
                            Some(sidx) => entry.decoder.restore_prompt_snapshot(&entry.snapshots[sidx]),
                            None => entry.decoder.rewind_kv(snap_pos),
                        };
                        if ok {
                            entry.tokens.truncate(snap_pos);
                            entry.image_keys.retain(|k| k.start + k.n_tokens <= snap_pos);
                            entry.snapshots.retain(|s| s.pos() <= snap_pos);
                            if let Some(df) = self.dflash {
                                entry.dflash = df.session().ok().map(|mut s| {
                                    s.skip_context(snap_pos);
                                    s
                                });
                            }
                            matched = Some((entry, true));
                        } else {
                            self.prefix_cache.push_back(entry);
                        }
                    } else {
                        matched = Some((entry, false));
                    }
                }
            }
        }
        let cached_len = matched.as_ref().map_or(0, |(e, _)| e.tokens.len());
        if std::env::var_os("EMLX_CACHE_DEBUG").is_some() {
            if cached_len == 0 && best_miss_len > 0 {
                if let Some(idx) = best_miss_entry_idx {
                    let e = &self.prefix_cache[idx];
                    let snaps: Vec<usize> = e.snapshots.iter().map(|s| s.pos()).collect();
                    let lo = best_miss_lcp.saturating_sub(4);
                    let hi_e = (best_miss_lcp + 8).min(e.tokens.len());
                    let hi_t = (best_miss_lcp + 8).min(tokens.len());
                    eprintln!(
                        "EMLX_CACHE_DEBUG miss id={id} lcp={best_miss_lcp}/{best_miss_len} new_len={} snaps={snaps:?} cached[{lo}..{hi_e}]={:?} new[{lo}..{hi_t}]={:?}",
                        tokens.len(),
                        &e.tokens[lo..hi_e],
                        &tokens[lo..hi_t]
                    );
                }
            } else if let Some((e, true)) = &matched {
                eprintln!(
                    "EMLX_CACHE_DEBUG rollback id={id} restored={} lcp={best_miss_lcp}/{best_miss_len} new_len={} kept_snaps={:?}",
                    e.tokens.len(),
                    tokens.len(),
                    e.snapshots.iter().map(|s| s.pos()).collect::<Vec<_>>()
                );
            }
        }
        let suffix_u32 = &tokens[cached_len..];
        let prompt: Vec<i32> = suffix_u32.iter().map(|&t| t as i32).collect();
        let effective_max = if cached_len > 0 {
            let allowed = self.context_limit.saturating_sub(tokens.len()).saturating_add(1);
            max_tokens.min(allowed as i64)
        } else {
            max_tokens
        };
        let handles = match self.core.add(&[NewRequest {
            prompt: &prompt, max_tokens: effective_max, min_tokens: 0, eos: None,
            ignore_eos: false, priority: 0, arrival: 0.0,
            flags: FLAG_NO_PREFIX_HIT, stop_ids: &self.stop_ids, spans: &[],
            dp_rank: None, hash_extra: 0,
            sampling: Sampling { temperature: 0.0, ..Sampling::default() },
        }]) {
            Ok(h) => h,
            Err(e) => {
                if let Some((entry, _)) = matched {
                    self.prefix_cache.push_back(entry);
                }
                return Err(e.to_string());
            }
        };
        let handle = handles[0];
        let (decoder, mut dflash, fed_tokens, snapshots) = match matched {
            Some((entry, _)) => {
                self.prefix_hits += 1;
                self.prefix_tokens_read += entry.tokens.len();
                (Some(entry.decoder), entry.dflash, entry.tokens, entry.snapshots)
            }
            None => {
                if self.prefix_cache_cap > 0 {
                    self.prefix_misses += 1;
                }
                (None, None, Vec::new(), Vec::new())
            }
        };
        if let Some(session) = &mut dflash {
            session.observe_tokens(suffix_u32);
        }
        let pending_checkpoints = if self.prefix_cache_cap > 0 {
            select_prefill_checkpoints(checkpoints, cached_len, tokens.len())
        } else {
            Vec::new()
        };
        self.ids.insert(id.to_owned(), handle);
        self.sequences.insert(handle, Sequence {
            id: id.to_owned(),
            decoder,
            dflash,
            prefix_offset: cached_len,
            prompt_len: tokens.len(),
            computed: cached_len,
            fed_tokens,
            image_keys: new_image_keys,
            multimodal,
            snapshots,
            pending_checkpoints,
            resume_drafting: 0,
            mtp_acc_ewma: 2.0,
        });
        Ok(CacheLookup {
            cached_tokens: cached_len,
            miss_lcp: if cached_len == 0 { best_miss_lcp } else { 0 },
            miss_cached_len: if cached_len == 0 { best_miss_len } else { 0 },
        })
    }

    fn maybe_cache_sequence(&mut self, mut seq: Sequence<'a>) {
        if self.prefix_cache_cap == 0 || seq.computed == 0 || seq.fed_tokens.len() != seq.computed {
            return;
        }
        let Some(decoder) = seq.decoder else { return };
        if decoder.position() != Some(seq.computed) {
            return;
        }
        if self.dflash.is_some()
            && !seq.dflash.as_ref().is_some_and(|s| s.fed_and_pending() == seq.computed)
        {
            return;
        }
        trim_entry_snapshots(&mut seq.snapshots, 6);
        let retained_keys: Vec<ImageSpanKey> = seq.image_keys.into_iter()
            .filter(|k| k.start + k.n_tokens <= seq.computed)
            .collect();
        if let Some(pos) = self.prefix_cache.iter().position(|e| e.tokens == seq.fed_tokens && e.image_keys == retained_keys) {
            self.prefix_cache.remove(pos);
        }
        while self.prefix_cache.len() >= self.prefix_cache_cap {
            self.prefix_cache.pop_front();
        }
        self.prefix_cache.push_back(PrefixEntry {
            tokens: seq.fed_tokens,
            image_keys: retained_keys,
            decoder,
            dflash: seq.dflash,
            snapshots: seq.snapshots,
        });
        // Bound total rolling snapshots across the prefix cache (<= 12 total -> ~380 MiB max
        // on Mistral 5 GDP) by keeping snapshots on the 2 most recent entries first.
        let mut budget = 12usize;
        for (rev_idx, e) in self.prefix_cache.iter_mut().rev().enumerate() {
            if rev_idx >= 2 || budget == 0 {
                e.snapshots.clear();
            } else {
                trim_entry_snapshots(&mut e.snapshots, budget.min(6));
                budget = budget.saturating_sub(e.snapshots.len());
            }
        }
    }

    /// Cancel either a waiting or running request immediately. Preserves any valid
    /// already-computed GPU prefix state in the bounded prefix cache so stop-sequence
    /// completions and aborts still hit cache on follow-up turns.
    pub fn cancel(&mut self, id: &str) -> Result<(), String> {
        self.healthy()?;
        let handle = *self.ids.get(id).ok_or_else(|| format!("unknown request id: {id}"))?;
        self.core.finish(&[handle], FinishReason::Abort).map_err(|e| e.to_string())?;
        if let Some(seq) = self.sequences.remove(&handle) {
            self.maybe_cache_sequence(seq);
        }
        self.ids.remove(id);
        self.pending.push(Event { id: id.to_owned(), token: None, finished: true, error: Some("cancelled".into()) });
        Ok(())
    }

    /// Pending cancellation events count as work, so a drain loop delivers them.
    pub fn is_empty(&self) -> bool {
        self.sequences.is_empty() && self.pending.is_empty()
    }

    /// Execute one upstream plan and commit its outputs. Partial prompt chunks
    /// emit nothing. A model failure terminates only its request; an internal
    /// core/integration error returns Err and permanently poisons this scheduler.
    pub fn tick(&mut self) -> Result<Vec<Event>, String> {
        self.healthy()?;
        let result = self.tick_inner();
        if let Err(error) = &result {
            self.failure = Some(error.clone());
        }
        result
    }

    fn healthy(&self) -> Result<(), String> {
        match &self.failure {
            Some(error) => Err(format!("scheduler invalid after internal failure: {error}")),
            None => Ok(()),
        }
    }

    fn tick_inner(&mut self) -> Result<Vec<Event>, String> {
        let plan = self.core.schedule().map_err(|e| e.to_string())?;
        if !plan.preempted.is_empty() || !plan.snapshot_restores.is_empty() {
            return Err("unexpected preemption or prefix restore without matching decoder state".into());
        }
        let mut events = std::mem::take(&mut self.pending);
        let mut sampled = Vec::new();
        let mut offsets = vec![0];
        let mut accepted = Vec::new();
        let mut drafts = Vec::new();
        let mut draft_offsets = vec![0];
        // Bound both row count and total logits (16 MiB of f32 output). A
        // partial prompt never contributes a row, nor is trunk state retried.
        let group_size = (4_194_304 / self.vocab as usize).clamp(1, 8);
        let mut first = 0;
        while first < plan.len() {
            // Keep verification windows intact. Unlike a prompt chunk, every
            // position projects a logit row and the whole window must fit.
            let verify = !plan.drafts(first).is_empty();
            let mut last = first + 1;
            let mut positions = plan.scheduled[first] as usize;
            while last < plan.len() && last - first < group_size && plan.drafts(last).is_empty() != verify {
                positions += plan.scheduled[last] as usize;
                if verify && positions > Qwen4::BATCH_ROWS { break; }
                last += 1;
            }
            // Temporarily own the admitted decoders in plan order so no two
            // rows can borrow the same mutable recurrent state.
            let mut chunks = Vec::with_capacity(last - first);
            for i in first..last {
                let handle = plan.handles[i];
                // These are integration invariants, not per-request model errors.
                let sequence = self.sequences.get(&handle).ok_or("core scheduled an unknown sequence")?;
                let expected_core_computed = sequence.computed.checked_sub(sequence.prefix_offset)
                    .ok_or("decoder position behind prefix offset")?;
                if usize::try_from(plan.computed[i]).ok() != Some(expected_core_computed) {
                    return Err(format!("decoder position disagrees with core for {}", sequence.id));
                }
                if verify && (plan.emits[i] == 0 || plan.scheduled[i] as usize != 1 + plan.drafts(i).len()) {
                    return Err("invalid verification window from scheduler".into());
                }
                chunks.push(self.take_chunk(&plan, i));
            }
            let emits = chunks.iter().zip(&plan.emits[first..last])
                .filter_map(|(chunk, &emit)| chunk.is_ok().then_some(emit != 0)).collect::<Vec<_>>();
            let mut active: Vec<_> = chunks.iter_mut().filter_map(|chunk| {
                chunk.as_mut().ok().map(|(decoder, tokens)| (decoder, tokens.as_slice()))
            }).collect();
            let capture_layers = self.dflash.map(DFlash2::target_layer_ids);
            let time_target = (self.dflash.is_some() || self.builtin_mtp)
                && (verify || (active.len() == 1 && active[0].1.len() == 1));
            let (misses_before, evictions_before) = if time_target {
                self.checkpoint.expert_stats().map_or((0, 0), |s| (s.misses, s.evictions))
            } else {
                (0, 0)
            };
            let target_start = time_target.then(std::time::Instant::now);
            let mut mid_snaps: Vec<crate::decoder::PromptSnapshot> = Vec::new();
            let mut outputs = if verify {
                Decoder::verify_chunks_capturing(&mut active, capture_layers)
            } else {
                let single_cps: Vec<usize> = if self.prefix_cache_cap > 0 && last - first == 1 && active.len() == 1 {
                    let h0 = plan.handles[first];
                    self.sequences.get(&h0).map_or_else(Vec::new, |seq| {
                        let c0 = seq.computed;
                        let c1 = c0 + active[0].1.len();
                        seq.pending_checkpoints
                            .iter()
                            .copied()
                            .filter(|&cp| cp > c0 && cp < c1)
                            .collect()
                    })
                } else {
                    Vec::new()
                };
                if !single_cps.is_empty() {
                    let (dec, toks) = &mut active[0];
                    let res = self.ordinary_with_checkpoints(
                        dec,
                        toks,
                        self.sequences[&plan.handles[first]].computed,
                        emits[0],
                        capture_layers,
                        &single_cps,
                        &mut mid_snaps,
                    );
                    vec![res.map(|(ids, cap)| (ids, 0, 0, cap))]
                } else {
                    self.ordinary(&mut active, emits, capture_layers)
                        .into_iter().map(|r| r.map(|(ids, cap)| (ids, 0, 0, cap))).collect()
                }
            }.into_iter();
            let (misses_delta, evictions_delta) = if time_target {
                self.checkpoint
                    .expert_stats()
                    .map_or((0, 0), |s| (
                        s.misses.saturating_sub(misses_before),
                        s.evictions.saturating_sub(evictions_before),
                    ))
            } else {
                (0, 0)
            };
            let target_ms = target_start.and_then(|t| {
                (misses_delta == 0).then(|| t.elapsed().as_secs_f32() * 1000.0)
            });
            for (i, chunk) in (first..last).zip(chunks) {
                let handle = plan.handles[i];
                let result = match chunk {
                    Ok((decoder, chunk_tokens)) => outputs.next().ok_or("missing decoder row")?.map(|row| (decoder, chunk_tokens, row)),
                    Err(e) => Err(e),
                };
                let mut matches = -1;
                match result {
                    Ok((mut decoder, chunk_tokens, (ids, count, replayed, captured))) => {
                        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
                        let advanced = if verify { ids.len() } else { plan.scheduled[i] as usize };
                        if let Some(session) = &mut sequence.dflash {
                            session.observe_tokens(&ids);
                            if captured.len() < advanced {
                                session.skip_context(advanced - captured.len());
                            }
                            if !captured.is_empty() {
                                session.push_context(&captured)?;
                            }
                        }
                        if verify {
                            let hits = ids.len().checked_sub(1).filter(|&n| n <= count).ok_or("invalid accepted count")?;
                            matches = hits as i32;
                            self.draft_stats.verified += count;
                            self.draft_stats.accepted += hits;
                            self.draft_stats.replayed += replayed;
                            if let Some(session) = &mut sequence.dflash {
                                session.observe_verification(count, hits);
                                if replayed == 0 {
                                    if let Some(ms) = target_ms {
                                        session.observe_verify_timing(count, hits, ms);
                                    }
                                }
                            }
                            if self.builtin_mtp && count > 0 {
                                sequence.mtp_acc_ewma = 0.7 * sequence.mtp_acc_ewma + 0.3 * (hits as f32);
                            }
                            if count == 0 {
                                // This request couldn't reserve a second Delta state.
                                sequence.resume_drafting = usize::MAX;
                            } else if hits < count && self.dflash.is_none() && !self.builtin_mtp {
                                sequence.resume_drafting = sequence.computed + ids.len() + count;
                            } else if self.builtin_mtp && evictions_delta >= 8 {
                                // Only back off MTP when the bounded expert cache is actively
                                // evicting (thrashing SSD), never during initial cold warm-up.
                                sequence.resume_drafting = sequence.computed + ids.len() + 4;
                            }
                        } else if let (Some(session), Some(ms)) = (&mut sequence.dflash, target_ms) {
                            if plan.scheduled[i] == 1 {
                                session.observe_verify_timing(0, 0, ms);
                            }
                        }
                        sequence.computed += advanced;
                        if self.prefix_cache_cap > 0 {
                            sequence.fed_tokens.extend_from_slice(&chunk_tokens[..advanced]);
                            if !verify {
                                if !mid_snaps.is_empty() && i == first {
                                    for s in mid_snaps.drain(..) {
                                        push_snapshot(&mut sequence.snapshots, s);
                                    }
                                }
                                sequence.pending_checkpoints.retain(|&cp| cp > sequence.computed);
                                // Capture snapshot at every multi-chunk prefill boundary and at prompt_len!
                                if sequence.computed > sequence.prefix_offset
                                    && sequence.computed <= sequence.prompt_len
                                    && !sequence.snapshots.iter().any(|s| s.pos() == sequence.computed)
                                {
                                    if let Some(s) = decoder.snapshot_prompt() {
                                        push_snapshot(&mut sequence.snapshots, s);
                                    }
                                }
                                trim_entry_snapshots(&mut sequence.snapshots, 6);
                            }
                        }
                        let start = sampled.len();
                        sampled.extend(ids.iter().map(|&id| id as i32));
                        if !ids.is_empty() && plan.num_draft_tokens_next > 0 && sequence.computed >= sequence.resume_drafting {
                            let req = self.core.request(handle).ok_or("scheduled request disappeared")?;
                            let remaining = (req.max_tokens - req.num_output()).max(0) as usize;
                            let cap = (plan.num_draft_tokens_next as usize)
                                .min(remaining.saturating_sub(ids.len() + 1))
                                .min(decoder.context_limit().saturating_sub(sequence.computed + 1));
                            if cap > 0 && !sampled[start..].iter().any(|id| self.stop_ids.contains(id)) {
                                let proposed: Vec<i32> = if let (Some(df), Some(session)) = (self.dflash, &mut sequence.dflash) {
                                    let anchor = *ids.last().expect("nonempty ids");
                                    df.propose(session, self.checkpoint, &self.head, anchor, cap)?
                                        .into_iter().map(|id| id as i32).collect()
                                } else if self.builtin_mtp {
                                    let anchor = *ids.last().expect("nonempty ids");
                                    // Dynamically match MTP draft depth to the acceptance regime so
                                    // moderate-acceptance realistic text saves lm_head + verify bandwidth
                                    // (depth 2) while high-acceptance code uses full depth 3+.
                                    let eff_cap = if sequence.mtp_acc_ewma < 0.40 {
                                        cap.min(1)
                                    } else if sequence.mtp_acc_ewma < 1.55 {
                                        cap.min(2)
                                    } else {
                                        cap
                                    };
                                    decoder.propose_mtp(anchor, eff_cap)?
                                        .into_iter().map(|id| id as i32).collect()
                                } else if sequence.prefix_offset > 0 && !sequence.fed_tokens.is_empty() {
                                    let full: Vec<i32> = sequence.fed_tokens.iter().map(|&t| t as i32).collect();
                                    lookahead::propose(&full, &sampled[start..], cap, self.vocab, self.digits.as_ref())
                                } else {
                                    lookahead::propose(&req.tokens, &sampled[start..], cap, self.vocab, self.digits.as_ref())
                                };
                                drafts.extend(proposed.into_iter().take_while(|id| !self.stop_ids.contains(id)));
                            }
                        }
                        sequence.decoder = Some(decoder);
                    }
                    Err(error) => {
                        // Finish before commit, which skips removed plan handles.
                        self.core.finish(&[handle], FinishReason::Abort).map_err(|e| e.to_string())?;
                        let sequence = self.sequences.remove(&handle).ok_or("failed sequence disappeared")?;
                        self.ids.remove(&sequence.id);
                        events.push(Event { id: sequence.id, token: None, finished: true, error: Some(error) });
                    }
                }
                offsets.push(i32::try_from(sampled.len()).map_err(|_| "sample offsets exceed i32::MAX")?);
                accepted.push(matches);
                draft_offsets.push(i32::try_from(drafts.len()).map_err(|_| "draft offsets exceed i32::MAX")?);
            }
            first = last;
        }
        // Empty ranges explicitly clear proposals left from a prior tick.
        let mut output = Output::sampled(&sampled, &offsets);
        if plan.num_draft_tokens_next != 0 || !plan.draft_tokens.is_empty() {
            output.accepted = Some(&accepted);
            output.drafts = Some((&drafts, &draft_offsets));
        }
        let committed = self.core.commit(&plan, &output)
            .map_err(|e| e.to_string())?;
        for (i, &handle) in committed.handles.iter().enumerate() {
            let (seq_id, finished) = {
                let sequence = self.sequences.get(&handle).ok_or("core committed an unknown sequence")?;
                let tokens = committed.tokens_of(i);
                let finished = committed.finish[i] != 0;
                for (j, &token) in tokens.iter().enumerate() {
                    let token = u32::try_from(token).map_err(|_| "core committed a negative token")?;
                    events.push(Event { id: sequence.id.clone(), token: Some(token),
                        finished: finished && j + 1 == tokens.len(), error: None });
                }
                (sequence.id.clone(), finished)
            };
            if finished {
                self.ids.remove(&seq_id);
                if let Some(seq) = self.sequences.remove(&handle) {
                    self.maybe_cache_sequence(seq);
                }
            }
        }
        if plan.is_empty() && !self.sequences.is_empty() {
            return Err("core made no progress with live requests".into());
        }
        Ok(events)
    }

    fn ordinary(&self, active: &mut [(&mut Decoder<'a>, &[u32])], emits: Vec<bool>,
                capture_layers: Option<&[usize]>)
        -> Vec<Result<(Vec<u32>, Vec<Vec<f32>>), String>>
    {
        let prepared = Decoder::forward_chunks_capturing(active, capture_layers, &emits);
        let inputs: Vec<_> = prepared.iter().zip(&emits).filter_map(|(row, &emit)| {
            let (_, hidden, _, pre_tok) = row.as_ref().ok()?;
            (emit && pre_tok.is_none()).then_some(hidden.as_slice())
        }).collect();
        let project = |xs: &[&[f32]]| self.checkpoint.greedy_head(&self.head, self.vocab as usize, xs);
        let rows: Vec<_> = if inputs.is_empty() {
            Vec::new()
        } else {
            match project(&inputs) {
                Ok(tokens) => tokens.into_iter().map(Ok).collect(),
                Err(error) if inputs.len() == 1 => vec![Err(error)],
                // Retry only the stateless head to isolate bad rows.
                Err(_) => inputs.iter().map(|x| project(&[*x])
                    .and_then(|mut ids| ids.pop().ok_or("missing greedy head output".into()))).collect(),
            }
        };
        let mut rows = rows.into_iter();
        prepared.into_iter().zip(active).zip(emits).map(|((row, (decoder, _)), emit)| {
            let (end, _, captured, pre_tok) = row?;
            let tokens = if !emit {
                Vec::new()
            } else if let Some(tok) = pre_tok {
                vec![tok]
            } else {
                vec![rows.next().ok_or("missing projected row")??]
            };
            decoder.finish_advance(end);
            Ok((tokens, captured))
        }).collect()
    }

    fn ordinary_with_checkpoints(
        &self,
        decoder: &mut Decoder<'a>,
        tokens: &[u32],
        start_pos: usize,
        emit: bool,
        capture_layers: Option<&[usize]>,
        checkpoints: &[usize],
        snaps_out: &mut Vec<crate::decoder::PromptSnapshot>,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), String> {
        let mut captured_all = Vec::new();
        let mut rel = 0usize;
        for &cp in checkpoints {
            let next_rel = cp - start_pos;
            let sub = &tokens[rel..next_rel];
            let mut res = self.ordinary(&mut [(decoder, sub)], vec![false], capture_layers);
            let (_, cap) = res.pop().ok_or("missing checkpoint sub-chunk output")??;
            captured_all.extend(cap);
            if let Some(snap) = decoder.snapshot_prompt() {
                snaps_out.push(snap);
            }
            rel = next_rel;
        }
        let tail = &tokens[rel..];
        let mut res = self.ordinary(&mut [(decoder, tail)], vec![emit], capture_layers);
        let (ids, cap) = res.pop().ok_or("missing checkpoint tail output")??;
        captured_all.extend(cap);
        Ok((ids, captured_all))
    }

    fn take_chunk(&mut self, plan: &Plan, i: usize) -> Result<(Decoder<'a>, Vec<u32>), String> {
        let handle = plan.handles[i];
        let start = usize::try_from(plan.computed[i]).map_err(|_| "negative computed position")?;
        let count = usize::try_from(plan.scheduled[i]).map_err(|_| "negative scheduled count")?;
        let drafts = plan.drafts(i);
        let known = count.checked_sub(drafts.len()).ok_or("drafts exceed scheduled tokens")?;
        let end = start.checked_add(known).ok_or("scheduled position overflow")?;
        let request = self.core.request(handle).ok_or("scheduled request disappeared")?;
        let tokens = request.tokens.get(start..end).ok_or("scheduled tokens outside request history")?
            .iter().chain(drafts).map(|&token| u32::try_from(token).map_err(|_| "negative input token"))
            .collect::<Result<Vec<_>, _>>()?;
        let sequence = self.sequences.get_mut(&handle).ok_or("scheduled decoder disappeared")?;
        let mut decoder = match sequence.decoder.take() {
            Some(decoder) => decoder,
            None => {
                let mut d = self.checkpoint.decoder_with_max_model_len(self.max_model_len_override)?;
                if self.builtin_mtp {
                    d.enable_mtp();
                }
                d
            }
        };
        if sequence.computed < sequence.prompt_len {
            if let Some(mm) = &sequence.multimodal {
                decoder.set_multimodal(Some(Arc::clone(mm)));
            }
        }
        if let Some(df) = self.dflash {
            if sequence.dflash.is_none() {
                let mut session = df.session()?;
                session.observe_i32(&request.tokens);
                sequence.dflash = Some(session);
            }
        }
        Ok((decoder, tokens))
    }
}

fn push_snapshot(snaps: &mut Vec<crate::decoder::PromptSnapshot>, snap: crate::decoder::PromptSnapshot) {
    let pos = snap.pos();
    if let Some(existing) = snaps.iter_mut().find(|s| s.pos() == pos) {
        *existing = snap;
        return;
    }
    snaps.push(snap);
    snaps.sort_by_key(|s| s.pos());
}

fn trim_entry_snapshots(snaps: &mut Vec<crate::decoder::PromptSnapshot>, max_keep: usize) {
    if max_keep == 0 {
        snaps.clear();
        return;
    }
    if snaps.len() <= max_keep {
        return;
    }
    if max_keep == 1 {
        let last = snaps.pop().unwrap();
        snaps.clear();
        snaps.push(last);
        return;
    }
    // Always preserve the earliest snapshot (system + tools boundary) and the most recent
    // (max_keep - 1) snapshots closest to the live conversation tail.
    let first = snaps.remove(0);
    let keep_tail = max_keep - 1;
    let drop_n = snaps.len().saturating_sub(keep_tail);
    snaps.drain(..drop_n);
    snaps.insert(0, first);
}

fn select_prefill_checkpoints(raw: &[usize], cached_len: usize, prompt_len: usize) -> Vec<usize> {
    if prompt_len <= cached_len + 2 {
        return Vec::new();
    }
    let min_gap = if prompt_len - cached_len >= 1024 { 256 } else { 1 };
    let semantic: Vec<usize> = {
        let mut v: Vec<usize> = raw
            .iter()
            .copied()
            .filter(|&cp| cp > cached_len && cp < prompt_len)
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    };
    let first_semantic = semantic.first().copied();
    // Always preserve the semantic boundary right before the final message (e.g. before a
    // final user turn containing an image or dynamic reminder) if it has >= 4 tail tokens.
    let last_semantic = semantic
        .last()
        .copied()
        .filter(|&cp| prompt_len.saturating_sub(cp) >= 4);

    let mut cands = semantic;
    // Add periodic 4096-token checkpoints for huge unsegmented spans (starting AFTER
    // `first_semantic` when present so the system+tools boundary stays `snapshots[0]` and
    // is never evicted across turns; if there are no semantic boundaries, cover the whole prompt).
    let periodic_start = first_semantic.unwrap_or(cached_len);
    if prompt_len.saturating_sub(periodic_start) >= 8192 {
        let mut p = ((periodic_start / 4096) + 1) * 4096;
        while p + 1024 < prompt_len {
            if !cands.iter().any(|&c| c.abs_diff(p) < 1024) {
                cands.push(p);
            }
            p += 4096;
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() {
        return cands;
    }
    // Enforce minimum sub-chunk spacing while always keeping first_semantic and last_semantic.
    let mut spaced = Vec::with_capacity(cands.len());
    for cp in cands {
        let is_anchor = Some(cp) == first_semantic || Some(cp) == last_semantic;
        if !is_anchor && prompt_len - cached_len >= 1024 {
            if cp.saturating_sub(cached_len) < min_gap || prompt_len.saturating_sub(cp) < min_gap {
                continue;
            }
        }
        if spaced.last().is_none_or(|&prev: &usize| is_anchor || cp.saturating_sub(prev) >= min_gap) {
            spaced.push(cp);
        }
    }
    // Keep at most 5 intermediate checkpoints (plus prompt_len = 6 total):
    // always preserve `first_semantic` (system+tools), a middle point, and the last 3 boundaries.
    if spaced.len() > 5 {
        let first = first_semantic.unwrap_or(spaced[0]);
        let mid = spaced[spaced.len() / 2];
        let tail = &spaced[spaced.len() - 3..];
        let mut out = vec![first];
        if mid > first && mid < tail[0] {
            out.push(mid);
        }
        for &t in tail {
            if t > *out.last().unwrap() {
                out.push(t);
            }
        }
        out
    } else {
        spaced
    }
}
