//! OpenAI- and Anthropic-compatible local HTTP/1.1 + SSE inference server.
//!
//! Pure standard-library TCP networking paired with `serde_json`, `tokenizers`,
//! eSurge continuous batching (`Scheduler`), and optional `DFlash2` speculation.
//! Zero external web framework dependencies.
//!
//! Supported endpoints:
//! - `GET  /health`
//! - `GET  /v1/models`, `GET /v1/models/:id`
//! - `POST /v1/chat/completions` (OpenAI Chat Completions, sync & SSE streaming, thinking & tool calls)
//! - `POST /v1/completions` (OpenAI Legacy Completions, sync & SSE streaming)
//! - `POST /v1/messages` (Anthropic Messages API, sync & SSE streaming, thinking & tool_use)
//! - `POST /v1/messages/count_tokens` (Anthropic token counter)

use crate::{
    ActQuantMode, Checkpoint, DFlash2, QuantFormat,
    scheduler::{CacheLookup, DraftStats, PrefixCacheStats, Scheduler, SchedulerOptions},
    ui::{self, CompletedReqView, DashboardSample, LiveReqView, RequestLog, log_server_request},
    vision::{
        EncodedImage, ImageInput, ImageSpan, PromptMultimodal, VisionConfig, VisionEncoder,
        decode_and_resize_rgb, smart_resize,
    },
};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Configuration for [`Server`].
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_dir: PathBuf,
    pub model_name: String,
    pub host: String,
    pub port: u16,
    pub shared_cache_bytes: usize,
    pub expert_cache_bytes: usize,
    /// Maximum concurrently active sequences (concurrency / `--cc`).
    pub max_sequences: usize,
    /// Maximum context length per request (`--max-model-len`).
    /// `None` uses `min(32768, max_position_embeddings)` for Qwen4 and the model's context limit otherwise.
    pub max_model_len: Option<usize>,
    pub token_budget: usize,
    pub lookahead: usize,
    pub draft_dir: Option<PathBuf>,
    pub draft_format: QuantFormat,
    /// `None` enables adaptive Dinkelbach throughput sizing; `Some(v)` uses fixed cumulative clip.
    pub draft_clip: Option<f32>,
    /// Default reasoning effort for thinking-capable models (`"off"`, `"low"`, `"high"`, `"xhigh"`).
    pub default_thinking: String,
    /// Number of finished GPU decoder states kept warm for multi-turn prefix cache hits (`0` disables).
    pub prefix_cache_entries: usize,
    /// Store GQA KV caches in FP16 where supported. Muse always uses FP32.
    pub kv_fp16: bool,
    /// Optional target-model weight quantization format (`--quant` / `--model-format`).
    pub target_quant: Option<QuantFormat>,
    /// Dynamic activation quantization mode (`--act-quant`).
    pub act_quant: ActQuantMode,
    /// Emit concise per-request live telemetry lines to `stderr`.
    pub log_requests: bool,
}

/// Query total physical unified memory (`hw.memsize`) on macOS (`0` if unavailable).
pub fn total_memory_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *const std::ffi::c_void,
                newlen: usize,
            ) -> std::ffi::c_int;
        }
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: `hw.memsize\0` is NUL-terminated and `mem` is valid for `len` bytes.
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&mut mem as *mut u64).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        if rc == 0 && mem > 0 {
            return mem;
        }
    }
    0
}

/// Query physical unified memory (`hw.memsize`) to choose a sensible bounded
/// default MoE expert cache size when the caller does not pass `--expert-cache-mib`.
/// Experts remain 100% lazily loaded on demand within this hard bound.
pub fn default_expert_cache_bytes() -> usize {
    let mem = total_memory_bytes();
    if mem > 0 {
        let gib = mem >> 30;
        if gib >= 60 {
            return 24576 << 20;
        } else if gib >= 44 {
            return 16384 << 20;
        } else if gib >= 30 {
            // Stay safely below macOS's ~21 GiB wired GPU cap on 32-36 GiB Macs.
            return 8192 << 20;
        } else {
            let capped = ((mem as usize) / 4) & !((256 << 20) - 1);
            return capped.clamp(2048 << 20, 6144 << 20);
        }
    }
    8192 << 20
}

impl ServerConfig {
    pub fn new(model_dir: PathBuf) -> Self {
        let model_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("inferrax-model")
            .to_owned();
        Self {
            model_dir,
            model_name,
            host: "127.0.0.1".to_owned(),
            port: 8080,
            shared_cache_bytes: 2048 << 20,
            expert_cache_bytes: default_expert_cache_bytes(),
            max_sequences: 8,
            max_model_len: None,
            token_budget: 24576,
            lookahead: 0,
            draft_dir: None,
            draft_format: QuantFormat::MxFp4,
            draft_clip: None,
            default_thinking: "high".to_owned(),
            prefix_cache_entries: 4,
            kv_fp16: true,
            target_quant: None,
            act_quant: ActQuantMode::Auto,
            log_requests: false,
        }
    }
}

/// Snapshot of live server metrics for shutdown summaries and dashboards.
#[derive(Clone, Default)]
pub struct ServerStats {
    pub prefix: PrefixCacheStats,
    pub draft: DraftStats,
    pub expert_resident_bytes: usize,
    pub expert_hits: usize,
    pub expert_misses: usize,
    pub shared_cache_bytes: usize,
    pub memory: crate::MemoryStats,
    pub active_requests: usize,
    pub total_requests: u64,
}

/// Minimal conversation turn for the interactive `inferrax chat` CLI.
#[derive(Clone, Debug)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    pub reasoning: String,
}

/// Decoded delta emitted by [`ChatStream`].
#[derive(Debug, PartialEq, Eq)]
pub enum ChatDelta {
    Thinking(String),
    Text(String),
    ToolCall { name: String, arguments_json: String },
}

/// Reusable model-aware chat template & tokenizer for interactive CLI chat.
pub struct ChatFormatter(ChatTokenizer);

/// Incremental reasoning/text/tool stream parser for interactive CLI chat.
pub struct ChatStream(StreamParser);

impl ChatFormatter {
    pub fn load(model_dir: &Path, model_type: &str, eos_ids: Vec<u32>) -> Result<Self, String> {
        ChatTokenizer::load(model_dir, model_type, eos_ids).map(Self)
    }

    pub fn template_name(&self) -> &'static str {
        self.0.kind.name()
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.0.tokenizer
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.0.is_eos(id)
    }

    pub fn render(&self, turns: &[ChatTurn], effort: &str) -> Result<(Vec<u32>, ChatStream), String> {
        let msgs: Vec<ChatMessage> = turns
            .iter()
            .map(|t| ChatMessage {
                role: t.role.clone(),
                content: t.content.clone(),
                reasoning: t.reasoning.clone(),
                tool_calls: Vec::new(),
            })
            .collect();
        let (ids, think_close, _) = self.0.render_chat(&msgs, &[], effort, &RenderOptions::default())?;
        Ok((ids, ChatStream(StreamParser::new("cli".into(), Vec::new(), think_close, Some(self.0.kind)))))
    }
}

impl ChatStream {
    pub fn push_token(&mut self, fmt: &ChatFormatter, id: u32) -> Result<Vec<ChatDelta>, String> {
        let mut raw = Vec::new();
        let _ = self.0.push_token(&fmt.0, id, &mut raw)?;
        Ok(raw
            .into_iter()
            .map(|c| match c {
                OutputChunk::Thinking(s) => ChatDelta::Thinking(s),
                OutputChunk::Text(s) => ChatDelta::Text(s),
                OutputChunk::ToolCall(tc) => ChatDelta::ToolCall {
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                },
            })
            .collect())
    }

    pub fn finish(&mut self, fmt: &ChatFormatter) -> Result<Vec<ChatDelta>, String> {
        let mut raw = Vec::new();
        self.0.finish(&fmt.0, &mut raw)?;
        Ok(raw
            .into_iter()
            .map(|c| match c {
                OutputChunk::Thinking(s) => ChatDelta::Thinking(s),
                OutputChunk::Text(s) => ChatDelta::Text(s),
                OutputChunk::ToolCall(tc) => ChatDelta::ToolCall {
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                },
            })
            .collect())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TemplateKind {
    Qwen4,
    ChatMl,
    MuseGlimmer,
    Mistral,
    Raw,
}

impl TemplateKind {
    fn name(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::ChatMl => "chatml",
            Self::MuseGlimmer => "muse_glimmer",
            Self::Mistral => "mistral",
            Self::Raw => "raw",
        }
    }
}

struct ChatTokenizer {
    tokenizer: Tokenizer,
    kind: TemplateKind,
    eos_ids: Vec<u32>,
    im_start: Option<u32>,
    im_end: Option<u32>,
    think_open: Option<u32>,
    think_close: Option<u32>,
    bos: Option<u32>,
    eos: Option<u32>,
    inst_open: Option<u32>,
    inst_close: Option<u32>,
    mistral_think_open: Option<u32>,
    mistral_think_close: Option<u32>,
    mistral_sys_open: Option<u32>,
    mistral_sys_close: Option<u32>,
    mistral_settings_open: Option<u32>,
    mistral_settings_close: Option<u32>,
    mistral_args: Option<u32>,
    mistral_tools_open: Option<u32>,
    mistral_tools_close: Option<u32>,
    mistral_tool_calls: Option<u32>,
    mistral_tool_results_open: Option<u32>,
    mistral_tool_results_close: Option<u32>,
}

impl ChatTokenizer {
    fn load(model_dir: &Path, model_type: &str, eos_ids: Vec<u32>) -> Result<Self, String> {
        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|e| format!("tokenizer.json: {e}"))?;
        Self::from_tokenizer(tokenizer, model_type, eos_ids)
    }

    fn from_tokenizer(mut tokenizer: Tokenizer, model_type: &str, eos_ids: Vec<u32>) -> Result<Self, String> {
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| format!("disabling truncation: {e}"))?;

        let im_start = tokenizer.token_to_id("<|im_start|>");
        let im_end = tokenizer.token_to_id("<|im_end|>");
        let think_open = tokenizer.token_to_id("<think>");
        let think_close = tokenizer.token_to_id("</think>");
        let bos = tokenizer.token_to_id("<s>");
        let eos = tokenizer.token_to_id("</s>");
        let inst_open = tokenizer.token_to_id("[INST]");
        let inst_close = tokenizer.token_to_id("[/INST]");
        let mistral_think_open = tokenizer.token_to_id("[THINK]");
        let mistral_think_close = tokenizer.token_to_id("[/THINK]");
        let mistral_sys_open = tokenizer.token_to_id("[SYSTEM_PROMPT]");
        let mistral_sys_close = tokenizer.token_to_id("[/SYSTEM_PROMPT]");
        let mistral_settings_open = tokenizer.token_to_id("[MODEL_SETTINGS]");
        let mistral_settings_close = tokenizer.token_to_id("[/MODEL_SETTINGS]");
        let mistral_args = tokenizer.token_to_id("[ARGS]");
        let mistral_tools_open = tokenizer.token_to_id("[AVAILABLE_TOOLS]");
        let mistral_tools_close = tokenizer.token_to_id("[/AVAILABLE_TOOLS]");
        let mistral_tool_calls = tokenizer.token_to_id("[TOOL_CALLS]");
        let mistral_tool_results_open = tokenizer.token_to_id("[TOOL_RESULTS]");
        let mistral_tool_results_close = tokenizer.token_to_id("[/TOOL_RESULTS]");

        let kind = if model_type == "muse_glimmer_text" {
            for marker in ["<|begin_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"] {
                if tokenizer.token_to_id(marker).is_none() {
                    return Err(format!("missing Muse Glimmer token {marker}"));
                }
            }
            TemplateKind::MuseGlimmer
        } else if (model_type.starts_with("qwen4") || model_type.starts_with("qwen3_5"))
            && im_start.is_some()
            && im_end.is_some()
            && think_open.is_some()
            && think_close.is_some()
        {
            TemplateKind::Qwen4
        } else if im_start.is_some() && im_end.is_some() {
            TemplateKind::ChatMl
        } else if inst_open.is_some() && inst_close.is_some() {
            TemplateKind::Mistral
        } else {
            TemplateKind::Raw
        };

        Ok(Self {
            tokenizer,
            kind,
            eos_ids,
            im_start,
            im_end,
            think_open,
            think_close,
            bos,
            eos,
            inst_open,
            inst_close,
            mistral_think_open,
            mistral_think_close,
            mistral_sys_open,
            mistral_sys_close,
            mistral_settings_open,
            mistral_settings_close,
            mistral_args,
            mistral_tools_open,
            mistral_tools_close,
            mistral_tool_calls,
            mistral_tool_results_open,
            mistral_tool_results_close,
        })
    }

    fn encode_plain(&self, text: &str) -> Result<Vec<u32>, String> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        self.tokenizer
            .encode(text, false)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| format!("encoding text: {e}"))
    }

    fn decode_ids(&self, ids: &[u32]) -> Result<String, String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| format!("decoding tokens: {e}"))
    }

    fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
            || self.im_end == Some(id)
            || self.eos == Some(id)
    }

    fn render_chat(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: &str,
        opts: &RenderOptions,
    ) -> Result<(Vec<u32>, Option<&'static str>, Vec<usize>), String> {
        let (ids, think, bounds, _) =
            self.render_chat_multimodal(messages, tools, effort, opts, None, &[])?;
        Ok((ids, think, bounds))
    }

    fn encode_content_with_images(
        &self,
        text: &str,
        vcfg: Option<&VisionConfig>,
        images: &[EncodedImage],
        ids: &mut Vec<u32>,
        spans: &mut Vec<ImageSpan>,
    ) -> Result<(), String> {
        const MARKER_START: &str = "\u{E000}IMG_";
        const MARKER_END: char = '\u{E001}';
        if vcfg.is_none() || images.is_empty() || !text.contains(MARKER_START) {
            ids.extend(self.encode_plain(text)?);
            return Ok(());
        }
        let vcfg = vcfg.unwrap();
        let mut rest = text;
        while let Some(pos) = rest.find(MARKER_START) {
            let head = &rest[..pos];
            if !head.is_empty() {
                ids.extend(self.encode_plain(head)?);
            }
            let after = &rest[pos + MARKER_START.len()..];
            let Some(end_pos) = after.find(MARKER_END) else {
                ids.extend(self.encode_plain(&rest[pos..])?);
                return Ok(());
            };
            let idx_str = &after[..end_pos];
            if let Ok(idx) = idx_str.parse::<usize>() {
                if let Some(img) = images.get(idx) {
                    ids.push(vcfg.vision_start_token_id);
                    let start = ids.len();
                    ids.resize(start + img.n_tokens, vcfg.image_token_id);
                    spans.push(ImageSpan {
                        start,
                        grid_thw: img.grid_thw,
                        n_tokens: img.n_tokens,
                        out_hidden: img.out_hidden,
                        hash: img.hash,
                        embeds: Arc::clone(&img.embeds),
                    });
                    ids.push(vcfg.vision_end_token_id);
                }
            }
            rest = &after[end_pos + MARKER_END.len_utf8()..];
        }
        if !rest.is_empty() {
            ids.extend(self.encode_plain(rest)?);
        }
        Ok(())
    }

    fn render_chat_multimodal(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolSpec],
        effort: &str,
        opts: &RenderOptions,
        vcfg: Option<&VisionConfig>,
        images: &[EncodedImage],
    ) -> Result<(Vec<u32>, Option<&'static str>, Vec<usize>, Option<Arc<PromptMultimodal>>), String> {
        let effective_tools: &[ToolSpec] = match opts.tool_choice {
            ToolChoice::None => &[],
            _ => tools,
        };
        let mut extra_sys = String::new();
        if !effective_tools.is_empty() {
            match &opts.tool_choice {
                ToolChoice::Required => {
                    extra_sys.push_str("\nYou MUST call at least one of the provided tools.");
                }
                ToolChoice::Named(name) => {
                    extra_sys.push_str(&format!("\nYou MUST call the function `{name}`."));
                }
                ToolChoice::Auto | ToolChoice::None => {}
            }
            if opts.parallel_tool_calls == Some(false) {
                extra_sys.push_str("\nCall at most one tool in this turn.");
            }
        }
        match &opts.response_format {
            ResponseFormat::Text => {}
            ResponseFormat::JsonObject => {
                extra_sys.push_str("\nRespond with a single valid JSON object and no surrounding markdown or commentary.");
            }
            ResponseFormat::JsonSchema { name, schema } => {
                extra_sys.push_str(&format!(
                    "\nRespond with a single valid JSON object conforming to schema `{name}`: {schema}"
                ));
            }
        }

        let mut ids = Vec::new();
        let mut boundaries = Vec::new();
        let mut spans = Vec::new();
        let initial_think_close: Option<&'static str>;
        // Preserve the existing medium-to-high mapping for other templates.
        let effort = if effort == "medium" && self.kind != TemplateKind::MuseGlimmer {
            "high"
        } else {
            effort
        };
        match self.kind {
            TemplateKind::MuseGlimmer => {
                if !effective_tools.is_empty() || !images.is_empty() {
                    return Err("Muse Glimmer supports text chat only".into());
                }
                ids = self.encode_plain(&muse_prompt(messages, effort, &extra_sys)?)?;
                initial_think_close = None;
            }
            TemplateKind::Qwen4 => {
                let im_s = self.im_start.unwrap();
                let im_e = self.im_end.unwrap();
                let th_s = self.think_open.unwrap();
                let th_e = self.think_close.unwrap();
                let nl = self.encode_plain("\n")?;

                // Qwen4 control system block (matches tokenizer_config.json chat_template).
                ids.push(im_s);
                let mut sys_head = format!("system\nReasoning effort is set to {effort}.");
                if !effective_tools.is_empty() {
                    sys_head.push_str("\n\n");
                    sys_head.push_str(&render_qwen_tools(effective_tools));
                }
                if !extra_sys.is_empty() {
                    sys_head.push_str(&extra_sys);
                }
                ids.extend(self.encode_plain(&sys_head)?);
                ids.push(im_e);
                ids.extend(&nl);
                boundaries.push(ids.len());

                for msg in messages {
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("system\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "user" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("user\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "assistant" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("assistant\n")?);
                            ids.push(th_s);
                            if !msg.reasoning.is_empty() {
                                ids.extend(self.encode_plain(&msg.reasoning)?);
                            }
                            ids.push(th_e);
                            if !msg.content.is_empty() {
                                ids.extend(self.encode_plain(&msg.content)?);
                            }
                            if !msg.tool_calls.is_empty() {
                                ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                            }
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        "tool" => {
                            ids.push(im_s);
                            ids.extend(self.encode_plain("tool\n")?);
                            self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                            ids.extend(&nl);
                            ids.push(im_e);
                            ids.extend(&nl);
                        }
                        other => {
                            return Err(format!("unsupported message role: {other}"));
                        }
                    }
                    boundaries.push(ids.len());
                }
                ids.push(im_s);
                ids.extend(self.encode_plain("assistant\n")?);
                ids.push(th_s);
                if effort == "off" {
                    ids.push(th_e);
                    initial_think_close = None;
                } else {
                    initial_think_close = Some("</think>");
                }
            }
            TemplateKind::ChatMl => {
                let im_s = self.im_start.unwrap();
                let im_e = self.im_end.unwrap();
                let nl = self.encode_plain("\n")?;
                if !effective_tools.is_empty() || !extra_sys.is_empty() {
                    ids.push(im_s);
                    let mut sys = String::from("system\n");
                    if !effective_tools.is_empty() {
                        sys.push_str(&render_qwen_tools(effective_tools));
                    }
                    sys.push_str(extra_sys.trim_start_matches('\n'));
                    ids.extend(self.encode_plain(&sys)?);
                    ids.push(im_e);
                    ids.extend(&nl);
                    boundaries.push(ids.len());
                }
                for msg in messages {
                    let role = if msg.role == "developer" { "system" } else { msg.role.as_str() };
                    ids.push(im_s);
                    ids.extend(self.encode_plain(&format!("{role}\n"))?);
                    if role == "assistant" && !msg.reasoning.is_empty() {
                        ids.extend(self.encode_plain(&format!("<think>{}</think>", msg.reasoning))?);
                    }
                    self.encode_content_with_images(&msg.content, vcfg, images, &mut ids, &mut spans)?;
                    if !msg.tool_calls.is_empty() {
                        ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                    }
                    ids.push(im_e);
                    ids.extend(&nl);
                    boundaries.push(ids.len());
                }
                ids.push(im_s);
                ids.extend(self.encode_plain("assistant\n")?);
                initial_think_close = None;
            }
            TemplateKind::Mistral => {
                if let Some(bos) = self.bos {
                    ids.push(bos);
                }
                let io = self.inst_open.unwrap();
                let ic = self.inst_close.unwrap();
                let is_m5 = self.mistral_settings_open.is_some() && self.mistral_settings_close.is_some();
                let m5_effort = match effort {
                    "off" | "none" | "minimal" => "low",
                    other => other,
                };
                let mut first_user = true;
                let mut system_buf = String::new();
                if !is_m5 && !effective_tools.is_empty() {
                    if let (Some(to), Some(tc)) = (self.mistral_tools_open, self.mistral_tools_close) {
                        ids.push(to);
                        ids.extend(self.encode_plain(&render_mistral_tools_json(effective_tools))?);
                        ids.push(tc);
                        boundaries.push(ids.len());
                    } else {
                        system_buf.push_str(&render_qwen_tools(effective_tools));
                    }
                }
                if !extra_sys.is_empty() {
                    if !system_buf.is_empty() {
                        system_buf.push('\n');
                    }
                    system_buf.push_str(extra_sys.trim_start_matches('\n'));
                }
                for msg in messages {
                    match msg.role.as_str() {
                        "system" | "developer" => {
                            if let (Some(so), Some(sc)) = (self.mistral_sys_open, self.mistral_sys_close) {
                                ids.push(so);
                                ids.extend(self.encode_plain(&msg.content)?);
                                if !system_buf.is_empty() {
                                    ids.extend(self.encode_plain("\n")?);
                                    ids.extend(self.encode_plain(&system_buf)?);
                                    system_buf.clear();
                                }
                                ids.push(sc);
                                boundaries.push(ids.len());
                            } else {
                                if !system_buf.is_empty() {
                                    system_buf.push('\n');
                                }
                                system_buf.push_str(&msg.content);
                            }
                        }
                        "user" => {
                            if !system_buf.is_empty() {
                                if let (Some(so), Some(sc)) = (self.mistral_sys_open, self.mistral_sys_close) {
                                    ids.push(so);
                                    ids.extend(self.encode_plain(&system_buf)?);
                                    ids.push(sc);
                                    system_buf.clear();
                                    boundaries.push(ids.len());
                                }
                            }
                            if first_user && is_m5 {
                                if !effective_tools.is_empty() {
                                    if let (Some(to), Some(tc)) = (self.mistral_tools_open, self.mistral_tools_close) {
                                        ids.push(to);
                                        ids.extend(self.encode_plain(&render_mistral_tools_json(effective_tools))?);
                                        ids.push(tc);
                                    }
                                }
                                ids.push(self.mistral_settings_open.unwrap());
                                ids.extend(self.encode_plain(&format!("{{\"reasoning_effort\": \"{m5_effort}\"}}"))?);
                                ids.push(self.mistral_settings_close.unwrap());
                                // Checkpoint right after [SYSTEM_PROMPT]+[AVAILABLE_TOOLS]+[MODEL_SETTINGS]!
                                boundaries.push(ids.len());
                                first_user = false;
                            }
                            ids.push(io);
                            if !system_buf.is_empty() {
                                ids.extend(self.encode_plain(&system_buf)?);
                                ids.extend(self.encode_plain("\n\n")?);
                                system_buf.clear();
                            }
                            ids.extend(self.encode_plain(&msg.content)?);
                            ids.push(ic);
                            boundaries.push(ids.len());
                        }
                        "tool" => {
                            if let (Some(tro), Some(trc)) =
                                (self.mistral_tool_results_open, self.mistral_tool_results_close)
                            {
                                ids.push(tro);
                                ids.extend(self.encode_plain(&msg.content)?);
                                ids.push(trc);
                            } else {
                                ids.push(io);
                                ids.extend(self.encode_plain(&msg.content)?);
                                ids.push(ic);
                            }
                            boundaries.push(ids.len());
                        }
                        "assistant" => {
                            if !msg.reasoning.is_empty() {
                                if let (Some(to), Some(tc)) =
                                    (self.mistral_think_open, self.mistral_think_close)
                                {
                                    ids.push(to);
                                    ids.extend(self.encode_plain(&msg.reasoning)?);
                                    ids.push(tc);
                                }
                            }
                            if !msg.content.is_empty() {
                                ids.extend(self.encode_plain(&msg.content)?);
                            }
                            if !msg.tool_calls.is_empty() {
                                if let (Some(tc_id), Some(args_id)) = (self.mistral_tool_calls, self.mistral_args) {
                                    for call in &msg.tool_calls {
                                        ids.push(tc_id);
                                        ids.extend(self.encode_plain(&call.name)?);
                                        ids.push(args_id);
                                        ids.extend(self.encode_plain(&call.arguments_json)?);
                                    }
                                } else if let Some(tc_id) = self.mistral_tool_calls {
                                    ids.push(tc_id);
                                    ids.extend(self.encode_plain(&render_mistral_tool_calls_json(&msg.tool_calls))?);
                                } else {
                                    ids.extend(self.encode_plain(&render_qwen_tool_calls(&msg.tool_calls))?);
                                }
                            }
                            if let Some(eos) = self.eos {
                                ids.push(eos);
                            }
                            boundaries.push(ids.len());
                        }
                        other => return Err(format!("unsupported message role: {other}")),
                    }
                }
                if !system_buf.is_empty() {
                    ids.push(io);
                    ids.extend(self.encode_plain(&system_buf)?);
                    ids.push(ic);
                    boundaries.push(ids.len());
                }
                if is_m5 {
                    // Mistral 5 emits [THINK]...[/THINK] natively per [MODEL_SETTINGS].
                    initial_think_close = None;
                } else if effort != "off" {
                    if let Some(to) = self.mistral_think_open {
                        ids.push(to);
                        initial_think_close = Some("[/THINK]");
                    } else {
                        initial_think_close = None;
                    }
                } else {
                    initial_think_close = None;
                }
            }
            TemplateKind::Raw => {
                let mut text = String::new();
                if !extra_sys.is_empty() {
                    text.push_str("system: ");
                    text.push_str(extra_sys.trim_start_matches('\n'));
                    text.push('\n');
                }
                for msg in messages {
                    text.push_str(&msg.role);
                    text.push_str(": ");
                    text.push_str(&msg.content);
                    text.push('\n');
                }
                text.push_str("assistant: ");
                ids.extend(self.encode_plain(&text)?);
                initial_think_close = None;
            }
        }
        if ids.is_empty() {
            ids.extend(self.encode_plain(" ")?);
        }
        let multimodal = if let (Some(vc), false) = (vcfg, spans.is_empty()) {
            Some(Arc::new(PromptMultimodal::build(
                ids.len(),
                spans,
                vc.spatial_merge_size,
                vc.mrope_section,
                vc.mrope_interleaved,
                vc.rotary_pairs,
            )))
        } else {
            None
        };
        Ok((ids, initial_think_close, boundaries, multimodal))
    }
}

#[derive(Clone, Debug)]
struct ChatMessage {
    role: String,
    content: String,
    reasoning: String,
    tool_calls: Vec<ToolCall>,
}

// Text-only Muse Glimmer 1.5 chat_template.jinja, without the optional current date.
fn muse_prompt(messages: &[ChatMessage], effort: &str, extra_sys: &str) -> Result<String, String> {
    fn escape(text: &str) -> String {
        text.replace("<|", "< |").replace("<image>", "< image>").replace("<video>", "< video>")
    }

    let strength = match effort {
        "off" | "low" => 8, // Muse has no zero-reasoning setting.
        "medium" => 32,
        "high" => 256,
        "xhigh" => 512,
        _ => return Err(format!("unsupported Muse Glimmer reasoning effort {effort}")),
    };
    let mut prompt = String::from(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28."
    );
    let (instructions, messages) = match messages {
        [first, rest @ ..] if matches!(first.role.as_str(), "system" | "developer") => (escape(&first.content)
            .replace("Reasoning effort", "Reasoning strength")
            .replace("Reasoning Effort", "Reasoning Strength")
            .replace("reasoning effort", "reasoning strength")
            .replace("REASONING EFFORT", "REASONING STRENGTH"), rest),
        _ => (String::new(), messages),
    };
    if !instructions.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&instructions);
    }
    if !extra_sys.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&escape(extra_sys.trim_start()));
    }
    if !instructions.to_ascii_lowercase().contains("reasoning strength:") {
        prompt.push_str(&format!("\n\nReasoning strength: {strength}."));
    }
    prompt.push_str(concat!(
        "\n\nUse the appropriate recipient for each message:\n\n",
        "- \"self\": private reasoning and tool planning.\n",
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
        "\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"
    ));
    for msg in messages {
        if !msg.tool_calls.is_empty() || msg.role == "tool" {
            return Err("Muse Glimmer does not support tool calls".into());
        }
        let role = match msg.role.as_str() {
            "user" | "system" | "developer" => msg.role.as_str(),
            "assistant" => {
                if !msg.reasoning.is_empty() {
                    prompt.push_str("<|start|>assistant to=self<|message|>");
                    prompt.push_str(&escape(&msg.reasoning));
                    prompt.push_str("<|eom|>");
                    if msg.content.is_empty() {
                        continue;
                    }
                }
                "assistant to=user"
            }
            role => return Err(format!("unsupported Muse Glimmer role {role}")),
        };
        prompt.push_str(&format!("<|start|>{role}<|message|>{}<|eot|>", escape(&msg.content)));
    }
    prompt.push_str("<|start|>assistant");
    Ok(prompt)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ToolSpec {
    name: String,
    description: String,
    parameters: Value,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ToolCall {
    id: String,
    name: String,
    arguments_json: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema { name: String, schema: String },
}

#[derive(Clone, Debug, Default)]
struct RenderOptions {
    tool_choice: ToolChoice,
    response_format: ResponseFormat,
    parallel_tool_calls: Option<bool>,
}

fn render_mistral_tools_json(tools: &[ToolSpec]) -> String {
    let arr: Vec<Value> = tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            })
        })
        .collect();
    Value::Array(arr).to_string()
}

fn render_mistral_tool_calls_json(calls: &[ToolCall]) -> String {
    let arr: Vec<Value> = calls
        .iter()
        .map(|c| {
            let args = serde_json::from_str::<Value>(&c.arguments_json)
                .unwrap_or_else(|_| Value::String(c.arguments_json.clone()));
            json!({
                "name": c.name,
                "arguments": args,
                "id": c.id,
            })
        })
        .collect();
    Value::Array(arr).to_string()
}

fn render_qwen_tools(tools: &[ToolSpec]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for t in tools {
        let obj = json!({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
        });
        out.push_str(&obj.to_string());
        out.push('\n');
    }
    out.push_str(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n\
         <tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n\
         {parameter-value}\n</parameter>\n</function>\n</tool_call>",
    );
    out
}

fn render_qwen_tool_calls(calls: &[ToolCall]) -> String {
    let mut out = String::new();
    for call in calls {
        out.push_str("<tool_call>\n<function=");
        out.push_str(&call.name);
        out.push_str(">\n");
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&call.arguments_json) {
            for (k, v) in map {
                out.push_str("<parameter=");
                out.push_str(&k);
                out.push_str(">\n");
                match v {
                    Value::String(s) => out.push_str(&s),
                    other => out.push_str(&other.to_string()),
                }
                out.push_str("\n</parameter>\n");
            }
        }
        out.push_str("</function>\n</tool_call>");
    }
    out
}

fn parse_tool_call_body(body: &str, mut next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    let trimmed = body.trim();
    // 1. Qwen4 XML format: one or more <function=NAME><parameter=K>V</parameter></function> blocks.
    if trimmed.contains("<function=") {
        let mut out = Vec::new();
        let mut rest = trimmed;
        while let Some(fstart) = rest.find("<function=") {
            rest = &rest[fstart + "<function=".len()..];
            let Some(gt) = rest.find('>') else { break };
            let name = rest[..gt].trim().to_owned();
            rest = &rest[gt + 1..];
            let (inner, after) = match rest.find("</function>") {
                Some(end) => (&rest[..end], &rest[end + "</function>".len()..]),
                None => (rest, ""),
            };
            rest = after;
            if name.is_empty() {
                continue;
            }
            let mut args = Map::new();
            let mut pre = inner;
            while let Some(pstart) = pre.find("<parameter=") {
                pre = &pre[pstart + "<parameter=".len()..];
                let Some(pgt) = pre.find('>') else { break };
                let key = pre[..pgt].trim().to_owned();
                pre = &pre[pgt + 1..];
                let pend = pre.find("</parameter>").unwrap_or(pre.len());
                let raw_val = pre[..pend].trim();
                let val = serde_json::from_str::<Value>(raw_val)
                    .unwrap_or_else(|_| Value::String(raw_val.to_owned()));
                args.insert(key, val);
                pre = if pend + "</parameter>".len() <= pre.len() {
                    &pre[pend + "</parameter>".len()..]
                } else {
                    ""
                };
            }
            out.push(ToolCall {
                id: next_id(),
                name,
                arguments_json: Value::Object(args).to_string(),
            });
        }
        if !out.is_empty() {
            return out;
        }
    }
    // 2. JSON object or array fallback: {"name": "...", "arguments": {...}} or [{...}, ...]
    if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
        return tool_calls_from_json_value(&val, next_id);
    }
    Vec::new()
}

fn tool_calls_from_json_value(val: &Value, mut next_id: impl FnMut() -> String) -> Vec<ToolCall> {
    let parse_obj = |map: &Map<String, Value>, id_fn: &mut dyn FnMut() -> String| -> Option<ToolCall> {
        let name = map
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| map.get("function").and_then(|f| f.get("name")).and_then(Value::as_str))?
            .to_owned();
        let raw_args = map
            .get("arguments")
            .or_else(|| map.get("input"))
            .or_else(|| map.get("function").and_then(|f| f.get("arguments")));
        let arguments_json = match raw_args {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => "{}".to_owned(),
        };
        let id = map
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(id_fn);
        Some(ToolCall {
            id,
            name,
            arguments_json,
        })
    };
    match val {
        Value::Object(map) => parse_obj(map, &mut next_id).into_iter().collect(),
        Value::Array(arr) => arr
            .iter()
            .filter_map(|v| v.as_object().and_then(|m| parse_obj(m, &mut next_id)))
            .collect(),
        _ => Vec::new(),
    }
}

/// Find the byte end (exclusive) of a balanced JSON container (`[...]` or `{...}`)
/// starting at byte 0 of `s`, respecting string literals and backslash escapes.
fn find_balanced_json_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let open = *bytes.first()?;
    if open != b'[' && open != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else {
            match b {
                b'"' => in_str = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i + 1);
                    }
                    if depth < 0 {
                        return None;
                    }
                }
                _ => {}
            }
        }
    }
    None
}

// ============================================================================
// Incremental BPE Detokenizer + Stop Sequence + Reasoning/Tool Stream Parser
// ============================================================================

const REASONING_TAGS: [(&str, &str); 3] = [
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("[THINK]", "[/THINK]"),
];

#[derive(Debug, PartialEq, Eq)]
enum OutputChunk {
    Thinking(String),
    Text(String),
    ToolCall(ToolCall),
}

struct StreamParser {
    all_ids: Vec<u32>,
    emitted_bytes: usize,
    pending_text: String,
    stop_sequences: Vec<String>,
    matched_stop: Option<String>,
    mode: ParseMode,
    think_close: &'static str,
    tool_buf: String,
    format: StreamFormat,
    call_seq: u64,
    req_tag: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamFormat {
    Plain,
    Tagged,
    MuseHeader,
    MuseHidden,
    MuseAnswer,
    MuseDone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseMode {
    Thinking,
    Text,
    XmlToolCall,
    MistralToolCall,
}

impl StreamParser {
    fn new(
        req_tag: String,
        stop_sequences: Vec<String>,
        initial_think_close: Option<&'static str>,
        template: Option<TemplateKind>,
    ) -> Self {
        Self {
            all_ids: Vec::new(),
            emitted_bytes: 0,
            pending_text: String::new(),
            stop_sequences: stop_sequences
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect(),
            matched_stop: None,
            mode: if initial_think_close.is_some() {
                ParseMode::Thinking
            } else {
                ParseMode::Text
            },
            think_close: initial_think_close.unwrap_or("</think>"),
            tool_buf: String::new(),
            format: match template {
                None => StreamFormat::Plain,
                Some(TemplateKind::MuseGlimmer) => StreamFormat::MuseHeader,
                Some(_) => StreamFormat::Tagged,
            },
            call_seq: 0,
            req_tag,
        }
    }

    fn next_call_id(&mut self) -> String {
        self.call_seq += 1;
        format!("toolu_{}_{}", self.req_tag, self.call_seq)
    }

    fn push_token(
        &mut self,
        tok: &ChatTokenizer,
        id: u32,
        out: &mut Vec<OutputChunk>,
    ) -> Result<bool, String> {
        // Only control IDs delimit Muse messages. Ordinary tokens can spell
        // the same markers in quoted text, including inside private messages.
        match self.format {
            StreamFormat::MuseHeader => {
                if tok.tokenizer.token_to_id("<|message|>") == Some(id) {
                    // The initial assistant role is already in the prompt.
                    let user = match self.all_ids.split_first() {
                        Some((&first, rest)) if tok.tokenizer.token_to_id("<|start|>") == Some(first) => {
                            tok.decode_ids(rest)? == "assistant to=user"
                        }
                        _ => tok.decode_ids(&self.all_ids)? == " to=user",
                    };
                    self.all_ids.clear();
                    self.format = if user { StreamFormat::MuseAnswer } else { StreamFormat::MuseHidden };
                } else {
                    self.all_ids.push(id);
                }
                return Ok(false);
            }
            StreamFormat::MuseHidden => {
                if tok.tokenizer.token_to_id("<|eom|>") == Some(id) {
                    self.format = StreamFormat::MuseHeader;
                }
                return Ok(false);
            }
            StreamFormat::MuseAnswer if tok.tokenizer.token_to_id("<|eom|>") == Some(id) => {
                self.format = StreamFormat::MuseDone;
                return Ok(false);
            }
            StreamFormat::MuseDone => return Ok(false),
            _ => {}
        }
        self.all_ids.push(id);
        let decoded = tok.decode_ids(&self.all_ids)?;
        if decoded.len() > self.emitted_bytes {
            let delta = &decoded[self.emitted_bytes..];
            // Hold back trailing U+FFFD replacement bytes until the next token finishes UTF-8.
            if delta.ends_with('\u{FFFD}') {
                let safe_end = delta
                    .char_indices()
                    .rev()
                    .find(|&(_, ch)| ch != '\u{FFFD}')
                    .map(|(i, ch)| i + ch.len_utf8())
                    .unwrap_or(0);
                if safe_end > 0 {
                    self.pending_text.push_str(&delta[..safe_end]);
                    self.emitted_bytes += safe_end;
                }
            } else {
                self.pending_text.push_str(delta);
                self.emitted_bytes = decoded.len();
            }
        }
        Ok(self.drain(false, out))
    }

    fn finish(&mut self, tok: &ChatTokenizer, out: &mut Vec<OutputChunk>) -> Result<(), String> {
        if !self.all_ids.is_empty() && self.format != StreamFormat::MuseHeader {
            let decoded = tok.decode_ids(&self.all_ids)?;
            if decoded.len() > self.emitted_bytes {
                self.pending_text.push_str(&decoded[self.emitted_bytes..]);
                self.emitted_bytes = decoded.len();
            }
        }
        let _ = self.drain(true, out);
        Ok(())
    }

    /// Returns `true` if a stop sequence matched and generation should halt.
    fn drain(&mut self, eof: bool, out: &mut Vec<OutputChunk>) -> bool {
        // 1. Check stop sequences first so we never emit past a stop string.
        if !self.stop_sequences.is_empty() {
            let mut earliest: Option<(usize, &str)> = None;
            for stop in &self.stop_sequences {
                if let Some(pos) = self.pending_text.find(stop.as_str()) {
                    if earliest.is_none_or(|(best, _)| pos < best) {
                        earliest = Some((pos, stop.as_str()));
                    }
                }
            }
            if let Some((pos, stop)) = earliest {
                let stop_owned = stop.to_owned();
                let before = self.pending_text[..pos].to_owned();
                self.pending_text.clear();
                self.matched_stop = Some(stop_owned);
                self.process_segment(&before, true, out);
                return true;
            }
        }

        let hold_stop = if eof || self.stop_sequences.is_empty() {
            0
        } else {
            self.stop_sequences
                .iter()
                .map(|s| suffix_prefix_overlap(&self.pending_text, s))
                .max()
                .unwrap_or(0)
        };

        let avail_end = self.pending_text.len().saturating_sub(hold_stop);
        let ready = self.pending_text[..avail_end].to_owned();
        self.pending_text.drain(..avail_end);
        self.process_segment(&ready, eof, out);
        false
    }

    fn process_segment(&mut self, text: &str, eof: bool, out: &mut Vec<OutputChunk>) {
        if self.format != StreamFormat::Tagged {
            if !text.is_empty() {
                out.push(OutputChunk::Text(text.to_owned()));
            }
            return;
        }
        let mut owned = text.to_owned();
        let mut cursor = 0usize;
        while cursor < owned.len() || (eof && !self.tool_buf.is_empty()) {
            let s = &owned[cursor..];
            match self.mode {
                ParseMode::Thinking => {
                    let close = self.think_close;
                    if let Some(pos) = s.find(close) {
                        if pos > 0 {
                            out.push(OutputChunk::Thinking(s[..pos].to_owned()));
                        }
                        cursor += pos + close.len();
                        self.mode = ParseMode::Text;
                    } else {
                        let hold = if eof { 0 } else { suffix_prefix_overlap(s, close) };
                        let emit = s.len() - hold;
                        if emit > 0 {
                            out.push(OutputChunk::Thinking(s[..emit].to_owned()));
                        }
                        if hold > 0 {
                            self.pending_text.insert_str(0, &s[emit..]);
                        }
                        break;
                    }
                }
                ParseMode::Text => {
                    if s.is_empty() {
                        break;
                    }
                    // Find earliest reasoning or tool-call open tag.
                    #[derive(Clone, Copy)]
                    enum OpenTag {
                        Think(&'static str, usize),
                        XmlTool(usize),
                        MistralTool(usize),
                    }
                    let mut earliest: Option<(usize, OpenTag)> = None;
                    for &(open, close) in &REASONING_TAGS {
                        if let Some(p) = s.find(open) {
                            if earliest.is_none_or(|(best, _)| p < best) {
                                earliest = Some((p, OpenTag::Think(close, open.len())));
                            }
                        }
                    }
                    if let Some(p) = s.find("<tool_call>") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::XmlTool("<tool_call>".len())));
                        }
                    }
                    if let Some(p) = s.find("[TOOL_CALLS]") {
                        if earliest.is_none_or(|(best, _)| p < best) {
                            earliest = Some((p, OpenTag::MistralTool("[TOOL_CALLS]".len())));
                        }
                    }

                    match earliest {
                        Some((p, OpenTag::Think(close, len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.think_close = close;
                            self.mode = ParseMode::Thinking;
                        }
                        Some((p, OpenTag::XmlTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::XmlToolCall;
                        }
                        Some((p, OpenTag::MistralTool(len))) => {
                            if p > 0 {
                                out.push(OutputChunk::Text(s[..p].to_owned()));
                            }
                            cursor += p + len;
                            self.tool_buf.clear();
                            self.mode = ParseMode::MistralToolCall;
                        }
                        None => {
                            let hold = if eof {
                                0
                            } else {
                                REASONING_TAGS
                                    .iter()
                                    .map(|&(open, _)| suffix_prefix_overlap(s, open))
                                    .chain([
                                        suffix_prefix_overlap(s, "<tool_call>"),
                                        suffix_prefix_overlap(s, "[TOOL_CALLS]"),
                                    ])
                                    .max()
                                    .unwrap_or(0)
                            };
                            let emit = s.len() - hold;
                            if emit > 0 {
                                out.push(OutputChunk::Text(s[..emit].to_owned()));
                            }
                            if hold > 0 {
                                self.pending_text.insert_str(0, &s[emit..]);
                            }
                            break;
                        }
                    }
                }
                ParseMode::XmlToolCall => {
                    if let Some(pos) = s.find("</tool_call>") {
                        self.tool_buf.push_str(&s[..pos]);
                        cursor += pos + "</tool_call>".len();
                        let buf = std::mem::take(&mut self.tool_buf);
                        let calls = parse_tool_call_body(&buf, || self.next_call_id());
                        if !calls.is_empty() {
                            for tc in calls {
                                out.push(OutputChunk::ToolCall(tc));
                            }
                        } else if !buf.is_empty() {
                            out.push(OutputChunk::Text(format!("<tool_call>{buf}</tool_call>")));
                        }
                        self.mode = ParseMode::Text;
                    } else {
                        self.tool_buf.push_str(s);
                        if eof && !self.tool_buf.is_empty() {
                            let buf = std::mem::take(&mut self.tool_buf);
                            let calls = parse_tool_call_body(&buf, || self.next_call_id());
                            if !calls.is_empty() {
                                for tc in calls {
                                    out.push(OutputChunk::ToolCall(tc));
                                }
                            } else {
                                out.push(OutputChunk::Text(format!("<tool_call>{buf}")));
                            }
                            self.mode = ParseMode::Text;
                        }
                        break;
                    }
                }
                ParseMode::MistralToolCall => {
                    self.tool_buf.push_str(s);
                    let trimmed_start = self.tool_buf.len() - self.tool_buf.trim_start().len();
                    let body = &self.tool_buf[trimmed_start..];
                    if body.is_empty() {
                        if eof {
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                        }
                        break;
                    }
                    // Format A: `[TOOL_CALLS][{...}, ...]` or `[TOOL_CALLS]{...}`
                    if body.starts_with('[') || body.starts_with('{') {
                        if let Some(end) = find_balanced_json_end(body) {
                            let json_slice = body[..end].to_owned();
                            let remainder = body[end..].to_owned();
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                            if let Ok(val) = serde_json::from_str::<Value>(&json_slice) {
                                let calls = tool_calls_from_json_value(&val, || self.next_call_id());
                                if !calls.is_empty() {
                                    for tc in calls {
                                        out.push(OutputChunk::ToolCall(tc));
                                    }
                                } else {
                                    out.push(OutputChunk::Text(format!("[TOOL_CALLS]{json_slice}")));
                                }
                            } else {
                                out.push(OutputChunk::Text(format!("[TOOL_CALLS]{json_slice}")));
                            }
                            if !remainder.is_empty() {
                                owned = remainder;
                                cursor = 0;
                                continue;
                            }
                            break;
                        }
                        if eof {
                            let raw = std::mem::take(&mut self.tool_buf);
                            out.push(OutputChunk::Text(format!("[TOOL_CALLS]{raw}")));
                            self.mode = ParseMode::Text;
                        }
                        break;
                    }
                    // Format B: `[TOOL_CALLS]func_name[ARGS]{...}` (Mistral v11+)
                    if let Some(args_pos) = body.find("[ARGS]") {
                        let name = body[..args_pos].trim().to_owned();
                        let after_args = body[args_pos + "[ARGS]".len()..].trim_start();
                        if let Some(end) = find_balanced_json_end(after_args) {
                            let args_json = after_args[..end].to_owned();
                            let remainder = after_args[end..].to_owned();
                            self.tool_buf.clear();
                            self.mode = ParseMode::Text;
                            if !name.is_empty() {
                                out.push(OutputChunk::ToolCall(ToolCall {
                                    id: self.next_call_id(),
                                    name,
                                    arguments_json: args_json,
                                }));
                            }
                            if !remainder.is_empty() {
                                owned = remainder;
                                cursor = 0;
                                continue;
                            }
                            break;
                        }
                    }
                    if eof {
                        let raw = std::mem::take(&mut self.tool_buf);
                        out.push(OutputChunk::Text(format!("[TOOL_CALLS]{raw}")));
                        self.mode = ParseMode::Text;
                    }
                    break;
                }
            }
        }
    }
}

/// Largest suffix of `haystack` (in bytes, on a UTF-8 char boundary) that is a strict prefix of `needle`.
fn suffix_prefix_overlap(haystack: &str, needle: &str) -> usize {
    let max = haystack.len().min(needle.len().saturating_sub(1));
    let mut best = 0;
    for len in 1..=max {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start)
            && needle.is_char_boundary(len)
            && &haystack[start..] == &needle[..len]
        {
            best = len;
        }
    }
    best
}

// ============================================================================
// Persistent Dedicated GPU Engine Thread (Continuous Batching via Scheduler)
// ============================================================================

enum EngineMsg {
    Submit {
        id: String,
        prompt: Vec<u32>,
        checkpoints: Vec<usize>,
        multimodal: Option<Arc<PromptMultimodal>>,
        max_tokens: usize,
        ack: mpsc::SyncSender<Result<CacheLookup, String>>,
        tx: mpsc::Sender<TokenEvent>,
    },
    EncodeImages {
        images: Vec<Vec<u8>>,
        ack: mpsc::SyncSender<Result<Vec<EncodedImage>, String>>,
    },
    Cancel {
        id: String,
    },
    Shutdown,
}

#[derive(Clone)]
struct InFlightTrack {
    id: String,
    method: &'static str,
    path: &'static str,
    stream: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    started: Instant,
    first_token_at: Option<Instant>,
}

#[derive(Clone, Default)]
struct LiveStats {
    prefix: PrefixCacheStats,
    draft: DraftStats,
    expert_resident_bytes: usize,
    expert_hits: usize,
    expert_misses: usize,
    shared_cache_bytes: usize,
    memory: crate::MemoryStats,
    active_requests: usize,
    total_requests: u64,
    in_flight: Vec<InFlightTrack>,
    recent: VecDeque<CompletedReqView>,
}

/// Thread-safe handle for polling live cyberpunk dashboard telemetry while `Server::run()` executes.
#[derive(Clone)]
pub struct ServerTelemetry {
    stats: Arc<Mutex<LiveStats>>,
    total_tokens_generated: Arc<AtomicU64>,
}

impl ServerTelemetry {
    pub fn dashboard_sample(&self) -> DashboardSample {
        let now = Instant::now();
        let st = self.stats.lock().map(|g| g.clone()).unwrap_or_default();
        let in_flight = st
            .in_flight
            .iter()
            .map(|r| {
                let elapsed_ms = now.duration_since(r.started).as_secs_f64() * 1000.0;
                let ttft_ms = r
                    .first_token_at
                    .map(|t| t.duration_since(r.started).as_secs_f64() * 1000.0);
                let live_tok_s = ui::compute_tok_s(r.output_tokens, elapsed_ms, ttft_ms);
                LiveReqView {
                    method: r.method.to_owned(),
                    path: r.path.to_owned(),
                    stream: r.stream,
                    prompt_tokens: r.prompt_tokens,
                    cached_tokens: r.cached_tokens,
                    output_tokens: r.output_tokens,
                    elapsed_ms,
                    ttft_ms,
                    live_tok_s,
                }
            })
            .collect();
        DashboardSample {
            active_requests: st.active_requests,
            total_requests: st.total_requests,
            total_tokens_generated: self.total_tokens_generated.load(Ordering::Relaxed),
            prefix_capacity: st.prefix.capacity,
            prefix_entries: st.prefix.entries,
            prefix_hits: st.prefix.hits,
            prefix_misses: st.prefix.misses,
            prefix_cached_tokens: st.prefix.cached_tokens_read,
            draft_verified: st.draft.verified,
            draft_accepted: st.draft.accepted,
            draft_replayed: st.draft.replayed,
            expert_resident_bytes: st.expert_resident_bytes,
            expert_hits: st.expert_hits,
            expert_misses: st.expert_misses,
            shared_cache_bytes: st.shared_cache_bytes,
            phys_footprint_bytes: st.memory.phys_footprint_bytes,
            phys_footprint_peak_bytes: st.memory.phys_footprint_peak_bytes,
            metal_allocated_bytes: st.memory.metal_allocated_bytes,
            in_flight,
            recent: st.recent.into_iter().collect(),
        }
    }
}

#[derive(Debug)]
struct TokenEvent {
    token: Option<u32>,
    finished: bool,
    error: Option<String>,
}

struct EngineQueue {
    lock: Mutex<(Vec<EngineMsg>, bool)>,
    cv: Condvar,
}

impl EngineQueue {
    fn new() -> Self {
        Self {
            lock: Mutex::new((Vec::new(), false)),
            cv: Condvar::new(),
        }
    }

    fn close(&self) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = true;
        for msg in guard.0.drain(..) {
            match msg {
                EngineMsg::Submit { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::EncodeImages { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::Cancel { .. } | EngineMsg::Shutdown => {}
            }
        }
        self.cv.notify_all();
    }

    fn push(&self, msg: EngineMsg) {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.1 {
            match msg {
                EngineMsg::Submit { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::EncodeImages { ack, .. } => {
                    let _ = ack.send(Err("inference engine stopped".to_owned()));
                }
                EngineMsg::Cancel { .. } | EngineMsg::Shutdown => {}
            }
            return;
        }
        guard.0.push(msg);
        self.cv.notify_one();
    }

    fn drain_nonblocking(&self) -> Vec<EngineMsg> {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut guard.0)
    }

    fn wait_and_drain(&self) -> Vec<EngineMsg> {
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        while guard.0.is_empty() && !guard.1 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        std::mem::take(&mut guard.0)
    }
}

struct QueueCloseGuard(Arc<EngineQueue>);
impl Drop for QueueCloseGuard {
    fn drop(&mut self) {
        self.0.close();
    }
}

struct SharedState {
    config: ServerConfig,
    tokenizer: ChatTokenizer,
    queue: Arc<EngineQueue>,
    stats: Arc<Mutex<LiveStats>>,
    total_tokens_generated: Arc<AtomicU64>,
    next_req_id: AtomicU64,
    created_unix: u64,
    draft_active: bool,
    spec_format: Option<String>,
    max_model_len: usize,
    vision_config: Option<VisionConfig>,
}

impl SharedState {
    fn next_id(&self) -> u64 {
        self.next_req_id.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn encode_images(&self, images: Vec<Vec<u8>>) -> Result<Vec<EncodedImage>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.queue.push(EngineMsg::EncodeImages {
            images,
            ack: ack_tx,
        });
        ack_rx
            .recv()
            .map_err(|_| "inference engine stopped".to_owned())?
    }

    fn submit(
        &self,
        id: String,
        method: &'static str,
        path: &'static str,
        stream: bool,
        prompt: Vec<u32>,
        checkpoints: Vec<usize>,
        multimodal: Option<Arc<PromptMultimodal>>,
        max_tokens: usize,
    ) -> Result<(CacheLookup, mpsc::Receiver<TokenEvent>), String> {
        let prompt_tokens = prompt.len();
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let (tx, rx) = mpsc::channel();
        self.queue.push(EngineMsg::Submit {
            id: id.clone(),
            prompt,
            checkpoints,
            multimodal,
            max_tokens,
            ack: ack_tx,
            tx,
        });
        let lookup = ack_rx
            .recv()
            .map_err(|_| "inference engine stopped".to_owned())??;
        if let Ok(mut st) = self.stats.lock() {
            st.in_flight.push(InFlightTrack {
                id,
                method,
                path,
                stream,
                prompt_tokens,
                cached_tokens: lookup.cached_tokens,
                output_tokens: 0,
                started: Instant::now(),
                first_token_at: None,
            });
        }
        Ok((lookup, rx))
    }

    fn cancel(&self, id: String) {
        if let Ok(mut st) = self.stats.lock() {
            st.in_flight.retain(|r| r.id != id);
        }
        self.queue.push(EngineMsg::Cancel { id });
    }

    fn finish_request(&self, id: &str, r: RequestLog<'_>) {
        let tok_s = ui::compute_tok_s(r.output_tokens, r.elapsed_ms, r.ttft_ms);
        if let Ok(mut st) = self.stats.lock() {
            st.in_flight.retain(|f| f.id != id);
            if st.recent.len() >= 32 {
                st.recent.pop_front();
            }
            st.recent.push_back(CompletedReqView {
                clock: ui::clock_hms(),
                method: r.method.to_owned(),
                path: r.path.to_owned(),
                status: r.status,
                stream: r.stream,
                prompt_tokens: r.prompt_tokens,
                cached_tokens: r.cached_tokens,
                miss_lcp: r.miss_lcp,
                miss_cached_len: r.miss_cached_len,
                output_tokens: r.output_tokens,
                elapsed_ms: r.elapsed_ms,
                ttft_ms: r.ttft_ms,
                tok_s,
                used_thinking: r.used_thinking,
                used_tools: r.used_tools,
            });
        }
        if self.config.log_requests {
            log_server_request(&r);
        }
    }
}

/// Running local HTTP/1.1 OpenAI + Anthropic inference server.
pub struct Server {
    listener: TcpListener,
    addr: SocketAddr,
    shared: Arc<SharedState>,
    shutdown: Arc<AtomicBool>,
    engine_thread: Option<JoinHandle<()>>,
}

impl Server {
    /// Load checkpoint, optional DFlash2 draft model, and tokenizer, start the dedicated
    /// GPU scheduler thread, and bind the TCP listener.
    ///
    /// # Safety
    /// Checkpoint and draft checkpoint files must remain immutable for the lifetime of the server.
    pub unsafe fn start(config: ServerConfig) -> Result<Self, String> {
        let bind_addr = format!("{}:{}", config.host, config.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to inspect local address: {e}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure listener: {e}"))?;

        let (init_tx, init_rx) =
            mpsc::sync_channel::<Result<(ChatTokenizer, bool, Option<String>, usize, Option<VisionConfig>), String>>(1);
        let shared_queue = Arc::new(EngineQueue::new());
        let shared_stats = Arc::new(Mutex::new(LiveStats::default()));
        let shared_tokens = Arc::new(AtomicU64::new(0));
        let q_thread = Arc::clone(&shared_queue);
        let stats_thread = Arc::clone(&shared_stats);
        let tokens_thread = Arc::clone(&shared_tokens);
        let cfg_for_thread = config.clone();

        let engine_thread = thread::Builder::new()
            .name("inferrax-engine".into())
            .spawn(move || {
                let _close_guard = QueueCloseGuard(Arc::clone(&q_thread));
                // SAFETY: caller upholds checkpoint immutability contract.
                let init = (|| -> Result<(Checkpoint, Option<DFlash2>, ChatTokenizer), String> {
                    let mut model = unsafe { Checkpoint::open(&cfg_for_thread.model_dir) }?;
                    let model_type = model
                        .text()
                        .get("model_type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    let q4_prefix = if model.has("language_model.model.embed_tokens.weight") {
                        "language_model.model"
                    } else {
                        "model"
                    };
                    let qwen4_wide_shared = model_type == "qwen4_moe_text"
                        && cfg_for_thread.shared_cache_bytes == (2048 << 20)
                        && [
                            format!("{q4_prefix}.layers.0.mlp.shared_expert.gate_proj"),
                            format!("{q4_prefix}.layers.0.self_attn.q_proj"),
                        ]
                        .iter()
                        .any(|name| {
                            model
                                .projection_matrix(name, None)
                                .ok()
                                .and_then(|m| m.affine)
                                .is_some_and(|q| q.bits > 4)
                        });
                    let host_gib = total_memory_bytes() >> 30;
                    let low_ram = host_gib > 0 && host_gib < 40;
                    let shared_budget = if model_type == "mistral_large5"
                        && cfg_for_thread.shared_cache_bytes == (2048 << 20)
                    {
                        if low_ram { 4096 << 20 } else { 6144 << 20 }
                    } else if matches!(model_type.as_str(), "qwen3_5_text" | "qwen3_5")
                        && cfg_for_thread.shared_cache_bytes == (2048 << 20)
                    {
                        if low_ram { 6144 << 20 } else { 10240 << 20 }
                    } else if qwen4_wide_shared {
                        if low_ram { 3072 << 20 } else { 5120 << 20 }
                    } else {
                        cfg_for_thread.shared_cache_bytes
                    };
                    model.set_target_quant(cfg_for_thread.target_quant);
                    model.set_act_quant(cfg_for_thread.act_quant);
                    model.set_shared_cache_bytes(shared_budget);
                    model.set_expert_cache_bytes(cfg_for_thread.expert_cache_bytes)?;
                    if model_type == "mistral_large5" {
                        model.preflight_expert_slab()?;
                    }
                    model.set_kv_fp16(cfg_for_thread.kv_fp16);
                    let eos_ids = model.eos_ids().to_vec();
                    let chat_tok =
                        ChatTokenizer::load(&cfg_for_thread.model_dir, &model_type, eos_ids)?;
                    let draft = if let Some(dpath) = &cfg_for_thread.draft_dir {
                        let mut d = unsafe {
                            DFlash2::open_with_format(dpath, &model, cfg_for_thread.draft_format)
                        }?;
                        d.set_use_selector(true);
                        match cfg_for_thread.draft_clip {
                            None => d.set_throughput_sizing(true, 0),
                            Some(c) => d.set_adaptive_clip(c, 0),
                        }
                        Some(d)
                    } else {
                        None
                    };
                    Ok((model, draft, chat_tok))
                })();

                let (model, draft, chat_tok) = match init {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let effective_max_model_len = match cfg_for_thread.max_model_len {
                    Some(n) => Some(n),
                    None => {
                        let mtype = model.text().get("model_type").and_then(Value::as_str).unwrap_or("");
                        if mtype == "qwen4_moe_text" || mtype == "mistral_large5" {
                            let model_max = model
                                .text()
                                .get("max_position_embeddings")
                                .and_then(Value::as_u64)
                                .unwrap_or(32768) as usize;
                            Some(32768.min(model_max))
                        } else {
                            None
                        }
                    }
                };

                let mut builtin_mtp_depth = 0usize;
                let sched_res = match &draft {
                    Some(df) => {
                        let max_d = if cfg_for_thread.lookahead > 0 {
                            cfg_for_thread.lookahead.min(df.max_drafts())
                        } else {
                            df.max_drafts()
                        };
                        Scheduler::with_options(
                            &model,
                            Some(df),
                            SchedulerOptions {
                                max_sequences: cfg_for_thread.max_sequences,
                                token_budget: cfg_for_thread.token_budget,
                                lookahead: max_d,
                                max_model_len: effective_max_model_len,
                                prefix_cache_entries: cfg_for_thread.prefix_cache_entries,
                            },
                        )
                    }
                    None => {
                        let effective_lookahead = if cfg_for_thread.lookahead > 0 {
                            cfg_for_thread.lookahead
                        } else if model.has_mistral5_mtp() {
                            3
                        } else {
                            0
                        };
                        if effective_lookahead > 0 && model.has_mistral5_mtp() {
                            builtin_mtp_depth = effective_lookahead;
                        }
                        let mut s = Scheduler::with_options(
                            &model,
                            None,
                            SchedulerOptions {
                                max_sequences: cfg_for_thread.max_sequences,
                                token_budget: cfg_for_thread.token_budget,
                                lookahead: effective_lookahead,
                                max_model_len: effective_max_model_len,
                                prefix_cache_entries: cfg_for_thread.prefix_cache_entries,
                            },
                        );
                        if let Ok(ref mut sched) = s {
                            if effective_lookahead > 0 && builtin_mtp_depth == 0 {
                                sched.set_draft_tokenizer(&chat_tok.tokenizer);
                            }
                        }
                        s
                    }
                };

                let mut vision_encoder = VisionConfig::from_checkpoint(&model).map(VisionEncoder::new);
                let vision_cfg_public = vision_encoder.as_ref().map(|v| v.config().clone());
                let mut sched = match sched_res {
                    Ok(s) => {
                        let has_draft = draft.is_some() || builtin_mtp_depth > 0;
                        let spec_format = if draft.is_some() {
                            Some(cfg_for_thread.draft_format.name().to_owned())
                        } else if builtin_mtp_depth > 0 {
                            Some(format!("mtp (depth={builtin_mtp_depth})"))
                        } else {
                            None
                        };
                        let resolved_max_len = s.max_model_len();
                        if let Ok(mut st) = stats_thread.lock() {
                            st.prefix = s.prefix_cache_stats();
                            st.shared_cache_bytes = model.shared_cache_bytes();
                            st.memory = model.memory_stats();
                        }
                        let _ = init_tx.send(Ok((chat_tok, has_draft, spec_format, resolved_max_len, vision_cfg_public)));
                        s
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                        return;
                    }
                };

                let mut clients: HashMap<String, mpsc::Sender<TokenEvent>> = HashMap::new();
                let mut total_requests: u64 = 0;
                let sync_stats = |sched: &Scheduler<'_>, model: &Checkpoint, active: usize, total: u64| {
                    if let Ok(mut st) = stats_thread.lock() {
                        st.prefix = sched.prefix_cache_stats();
                        st.draft = sched.draft_stats();
                        if let Some(es) = model.expert_stats() {
                            st.expert_resident_bytes = es.resident_bytes;
                            st.expert_hits = es.hits;
                            st.expert_misses = es.misses;
                        }
                        st.shared_cache_bytes = model.shared_cache_bytes();
                        st.memory = model.memory_stats();
                        st.active_requests = active;
                        st.total_requests = total;
                    }
                };
                loop {
                    let cmds = if sched.is_empty() {
                        q_thread.wait_and_drain()
                    } else {
                        q_thread.drain_nonblocking()
                    };
                    let mut stop = false;
                    let mut stats_dirty = false;
                    for cmd in cmds {
                        match cmd {
                            EngineMsg::Shutdown => {
                                stop = true;
                            }
                            EngineMsg::Submit {
                                id,
                                prompt,
                                checkpoints,
                                multimodal,
                                max_tokens,
                                ack,
                                tx,
                            } => match sched.submit_multimodal(&id, prompt, max_tokens, &checkpoints, multimodal) {
                                Ok(lookup) => {
                                    total_requests += 1;
                                    clients.insert(id, tx);
                                    let _ = ack.send(Ok(lookup));
                                    stats_dirty = true;
                                }
                                Err(e) => {
                                    let _ = ack.send(Err(e));
                                }
                            },
                            EngineMsg::EncodeImages { images, ack } => {
                                let res = match vision_encoder.as_mut() {
                                    Some(ve) => images
                                        .iter()
                                        .map(|raw| ve.encode_bytes(&model, raw))
                                        .collect::<Result<Vec<_>, _>>(),
                                    None => Err("loaded checkpoint does not have a vision encoder".into()),
                                };
                                let _ = ack.send(res);
                            }
                            EngineMsg::Cancel { id } => {
                                clients.remove(&id);
                                let _ = sched.cancel(&id);
                                stats_dirty = true;
                            }
                        }
                    }
                    if stop {
                        break;
                    }
                    if stats_dirty {
                        sync_stats(&sched, &model, clients.len(), total_requests);
                    }
                    if sched.is_empty() {
                        continue;
                    }
                    match sched.tick() {
                        Ok(events) => {
                            let mut disconnected = Vec::new();
                            let mut tok_bumps: Vec<(String, usize)> = Vec::new();
                            let mut finished_ids: Vec<String> = Vec::new();
                            let mut batch_tokens: u64 = 0;
                            for ev in events {
                                let remove = ev.finished;
                                if ev.token.is_some() {
                                    batch_tokens += 1;
                                    if let Some(last) = tok_bumps.last_mut().filter(|(id, _)| *id == ev.id) {
                                        last.1 += 1;
                                    } else {
                                        tok_bumps.push((ev.id.clone(), 1));
                                    }
                                }
                                if let Some(tx) = clients.get(&ev.id) {
                                    if tx
                                        .send(TokenEvent {
                                            token: ev.token,
                                            finished: ev.finished,
                                            error: ev.error,
                                        })
                                        .is_err()
                                        && !remove
                                    {
                                        disconnected.push(ev.id.clone());
                                    }
                                }
                                if remove {
                                    clients.remove(&ev.id);
                                    finished_ids.push(ev.id);
                                }
                            }
                            if batch_tokens > 0 {
                                tokens_thread.fetch_add(batch_tokens, Ordering::Relaxed);
                            }
                            for id in disconnected {
                                clients.remove(&id);
                                finished_ids.push(id.clone());
                                let _ = sched.cancel(&id);
                            }
                            if !tok_bumps.is_empty() || !finished_ids.is_empty() {
                                if let Ok(mut st) = stats_thread.lock() {
                                    let now = Instant::now();
                                    for (id, n) in &tok_bumps {
                                        if let Some(f) = st.in_flight.iter_mut().find(|r| &r.id == id) {
                                            if f.first_token_at.is_none() {
                                                f.first_token_at = Some(now);
                                            }
                                            f.output_tokens += *n;
                                        }
                                    }
                                    if !finished_ids.is_empty() {
                                        st.in_flight.retain(|r| !finished_ids.iter().any(|fid| fid == &r.id));
                                    }
                                }
                            }
                            sync_stats(&sched, &model, clients.len(), total_requests);
                        }
                        Err(fatal) => {
                            for (_, tx) in clients.drain() {
                                let _ = tx.send(TokenEvent {
                                    token: None,
                                    finished: true,
                                    error: Some(fatal.clone()),
                                });
                            }
                            if !crate::interrupted() {
                                eprintln!("inferrax-engine: fatal scheduler error: {fatal}");
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn engine thread: {e}"))?;

        let (tokenizer, draft_active, spec_format, max_model_len, vision_config) = init_rx
            .recv()
            .map_err(|_| "engine thread exited during startup".to_owned())??;

        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let shared = Arc::new(SharedState {
            config,
            tokenizer,
            queue: shared_queue,
            stats: shared_stats,
            total_tokens_generated: shared_tokens,
            next_req_id: AtomicU64::new(0),
            created_unix,
            draft_active,
            spec_format,
            max_model_len,
            vision_config,
        });

        Ok(Self {
            listener,
            addr,
            shared,
            shutdown: Arc::new(AtomicBool::new(false)),
            engine_thread: Some(engine_thread),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn shutdown_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn draft_active(&self) -> bool {
        self.shared.draft_active
    }

    pub fn spec_format(&self) -> Option<&str> {
        self.shared.spec_format.as_deref()
    }

    pub fn max_model_len(&self) -> usize {
        self.shared.max_model_len
    }

    pub fn concurrency(&self) -> usize {
        self.shared.config.max_sequences
    }

    /// Cloneable live telemetry handle for polling charts/HUD while `run()` blocks.
    pub fn telemetry(&self) -> ServerTelemetry {
        ServerTelemetry {
            stats: Arc::clone(&self.shared.stats),
            total_tokens_generated: Arc::clone(&self.shared.total_tokens_generated),
        }
    }

    pub fn stats(&self) -> ServerStats {
        let st = self.shared.stats.lock().map(|g| g.clone()).unwrap_or_default();
        ServerStats {
            prefix: st.prefix,
            draft: st.draft,
            expert_resident_bytes: st.expert_resident_bytes,
            expert_hits: st.expert_hits,
            expert_misses: st.expert_misses,
            shared_cache_bytes: st.shared_cache_bytes,
            memory: st.memory,
            active_requests: st.active_requests,
            total_requests: st.total_requests,
        }
    }

    pub fn template_name(&self) -> &'static str {
        self.shared.tokenizer.kind.name()
    }

    pub fn kv_cache_format(&self) -> &'static str {
        if self.shared.config.kv_fp16 && self.shared.tokenizer.kind != TemplateKind::MuseGlimmer {
            "fp16"
        } else {
            "fp32"
        }
    }

    /// Run the HTTP accept loop until [`shutdown_handle`](Self::shutdown_handle) is set.
    pub fn run(&self) -> Result<(), String> {
        while !self.shutdown.load(Ordering::Relaxed) {
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    let state = Arc::clone(&self.shared);
                    let _ = thread::Builder::new()
                        .name("inferrax-http".into())
                        .spawn(move || handle_connection(stream, state));
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    if self.shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    eprintln!("inferrax-http: accept error: {e}");
                    thread::sleep(Duration::from_millis(20));
                }
            }
        }
        Ok(())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.shared.queue.push(EngineMsg::Shutdown);
        if let Some(handle) = self.engine_thread.take() {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// HTTP/1.1 Transport Layer
// ============================================================================

struct HttpRequest {
    method: String,
    path: String,
    body: Vec<u8>,
}

enum HttpReadErr {
    Closed,
    BadRequest(String),
    TooLarge(String),
    Io,
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadErr> {
    let mut reader = BufReader::new(stream.try_clone().map_err(|_| HttpReadErr::Io)?);
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line).map_err(|_| HttpReadErr::Io)?;
    if n == 0 {
        return Err(HttpReadErr::Closed);
    }
    let req_line = req_line.trim_end_matches(['\r', '\n']);
    let mut parts = req_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| HttpReadErr::BadRequest("missing HTTP method".into()))?
        .to_ascii_uppercase();
    let raw_target = parts
        .next()
        .ok_or_else(|| HttpReadErr::BadRequest("missing request path".into()))?;
    let path = raw_target.split('?').next().unwrap_or(raw_target).to_owned();

    let mut header_bytes = req_line.len();
    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut expect_continue = false;

    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|_| HttpReadErr::Io)?;
        if read == 0 {
            return Err(HttpReadErr::BadRequest("unexpected EOF in HTTP headers".into()));
        }
        header_bytes += read;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpReadErr::TooLarge("HTTP headers exceed 64 KiB".into()));
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "content-length" => {
                    let len = val
                        .parse::<usize>()
                        .map_err(|_| HttpReadErr::BadRequest("invalid Content-Length".into()))?;
                    content_length = Some(len);
                }
                "transfer-encoding" => {
                    if val.to_ascii_lowercase().contains("chunked") {
                        chunked = true;
                    }
                }
                "expect" => {
                    if val.eq_ignore_ascii_case("100-continue") {
                        expect_continue = true;
                    }
                }
                _ => {}
            }
        }
    }

    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }

    let mut body = Vec::new();
    if chunked {
        loop {
            let mut size_line = String::new();
            let r = reader.read_line(&mut size_line).map_err(|_| HttpReadErr::Io)?;
            if r == 0 {
                return Err(HttpReadErr::BadRequest("unexpected EOF in chunked body".into()));
            }
            let size_hex = size_line
                .trim_end_matches(['\r', '\n'])
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let chunk_len = usize::from_str_radix(size_hex, 16)
                .map_err(|_| HttpReadErr::BadRequest("invalid chunk length".into()))?;
            if chunk_len == 0 {
                // Consume trailing CRLF/trailers.
                let mut trailer = String::new();
                let _ = reader.read_line(&mut trailer);
                break;
            }
            if body.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
                return Err(HttpReadErr::TooLarge("request body exceeds 32 MiB".into()));
            }
            let start = body.len();
            body.resize(start + chunk_len, 0);
            reader.read_exact(&mut body[start..]).map_err(|_| HttpReadErr::Io)?;
            let mut crlf = [0u8; 2];
            reader.read_exact(&mut crlf).map_err(|_| HttpReadErr::Io)?;
        }
    } else if let Some(len) = content_length {
        if len > MAX_BODY_BYTES {
            return Err(HttpReadErr::TooLarge("request body exceeds 32 MiB".into()));
        }
        body.resize(len, 0);
        reader.read_exact(&mut body).map_err(|_| HttpReadErr::Io)?;
    }

    Ok(HttpRequest { method, path, body })
}

fn write_json_response(stream: &mut TcpStream, status: u16, reason: &str, body: &Value) {
    let payload = body.to_string();
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n",
        payload.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(payload.as_bytes());
    let _ = stream.flush();
}

fn write_cors_preflight(stream: &mut TcpStream) {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Headers: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Max-Age: 86400\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Headers: *\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_data(stream: &mut TcpStream, data: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_anthropic_sse(stream: &mut TcpStream, event: &str, data: &Value) -> std::io::Result<()> {
    stream.write_all(b"event: ")?;
    stream.write_all(event.as_bytes())?;
    stream.write_all(b"\ndata: ")?;
    stream.write_all(data.to_string().as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn openai_error(stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, msg: &str) {
    write_json_response(
        stream,
        status,
        reason,
        &json!({
            "error": {
                "message": msg,
                "type": err_type,
                "param": null,
                "code": null
            }
        }),
    );
}

fn anthropic_error(stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, msg: &str) {
    write_json_response(
        stream,
        status,
        reason,
        &json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": msg
            }
        }),
    );
}

// ============================================================================
// Route Dispatch & OpenAI / Anthropic Handlers
// ============================================================================

fn model_card_json(state: &SharedState, id: &str) -> Value {
    let supports_thinking = matches!(
        state.tokenizer.kind,
        TemplateKind::Qwen4 | TemplateKind::Mistral | TemplateKind::MuseGlimmer
    );
    let mut card = build_model_card_with_vision(
        id,
        state.created_unix,
        state.max_model_len,
        supports_thinking,
        &state.config.default_thinking,
        state.vision_config.is_some(),
    );
    if state.tokenizer.kind == TemplateKind::MuseGlimmer {
        card["capabilities"]["tool_use"] = json!(false);
        card["capabilities"]["function_calling"] = json!(false);
        card["capabilities"]["trained_for_tool_use"] = json!(false);
        if let Some(params) = card["supported_parameters"].as_array_mut() {
            params.retain(|p| p != "tools" && p != "tool_choice" && p != "include_reasoning");
        }
    }
    card
}

#[cfg_attr(not(test), allow(dead_code))]
fn build_model_card(
    id: &str,
    created_unix: u64,
    max_model_len: usize,
    supports_thinking: bool,
    default_thinking: &str,
) -> Value {
    build_model_card_with_vision(
        id,
        created_unix,
        max_model_len,
        supports_thinking,
        default_thinking,
        false,
    )
}

fn build_model_card_with_vision(
    id: &str,
    created_unix: u64,
    max_model_len: usize,
    supports_thinking: bool,
    default_thinking: &str,
    supports_vision: bool,
) -> Value {
    let efforts = ["off", "low", "medium", "high", "xhigh"];
    let valid_efforts = ["low", "medium", "high", "xhigh"];
    let mut supported_params = vec![
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "tools",
        "tool_choice",
        "response_format",
    ];
    if supports_thinking {
        // Advertise multi-level `reasoning_effort` (not binary `enable_thinking`) so
        // OpenAI-compatible clients expose effort levels rather than an Off/On toggle.
        // `POST /v1/chat/completions` still accepts `enable_thinking` for compatibility.
        supported_params.extend_from_slice(&[
            "reasoning_effort",
            "reasoning",
            "include_reasoning",
        ]);
    }
    let mut card = json!({
        "id": id,
        "object": "model",
        "created": created_unix,
        "owned_by": "inferrax",
        "state": "loaded",
        "max_model_len": max_model_len,
        "context_length": max_model_len,
        "max_context_length": max_model_len,
        "loaded_context_length": max_model_len,
        "supports_reasoning": supports_thinking,
        "supports_thinking_type": if supports_thinking { "both" } else { "no" },
        "vision": supports_vision,
        "multimodal": supports_vision,
        "input_modalities": if supports_vision { json!(["text", "image"]) } else { json!(["text"]) },
        "output_modalities": ["text"],
        "capabilities": {
            "reasoning": supports_thinking,
            "reasoning_effort": supports_thinking,
            "thinking": supports_thinking,
            "vision": supports_vision,
            "image": supports_vision,
            "multimodal": supports_vision,
            "tool_use": true,
            "function_calling": true,
            "trained_for_tool_use": true,
            "structured_outputs": true
        },
        "supported_parameters": supported_params
    });
    if supports_thinking {
        if let Some(obj) = card.as_object_mut() {
            if let Some(caps) = obj.get_mut("capabilities").and_then(Value::as_object_mut) {
                caps.insert("reasoning_efforts".into(), json!(efforts));
                caps.insert("thinking_levels".into(), json!(efforts));
            }
            let mut think_efforts = serde_json::Map::new();
            think_efforts.insert("support".into(), json!(true));
            think_efforts.insert("valid_efforts".into(), json!(valid_efforts));
            if valid_efforts.contains(&default_thinking) {
                think_efforts.insert("default_effort".into(), json!(default_thinking));
            }
            obj.insert("think_efforts".into(), Value::Object(think_efforts));
            obj.insert("reasoning_efforts".into(), json!(efforts));
            obj.insert("supported_reasoning_efforts".into(), json!(efforts));
            obj.insert("default_reasoning_effort".into(), json!(default_thinking));
            obj.insert(
                "default_parameters".into(),
                json!({ "reasoning_effort": default_thinking }),
            );
            obj.insert(
                "reasoning".into(),
                json!({
                    "supported": true,
                    "efforts": efforts,
                    "levels": efforts,
                    "options": efforts,
                    "supported_efforts": efforts,
                    "allowed_options": efforts,
                    "default_effort": default_thinking,
                    "default": default_thinking,
                    "mandatory": false
                }),
            );
            obj.insert(
                "thinking".into(),
                json!({
                    "supported": true,
                    "levels": efforts,
                    "efforts": efforts,
                    "default": default_thinking
                }),
            );
        }
    }
    card
}

fn handle_connection(mut stream: TcpStream, state: Arc<SharedState>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(300)));

    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(HttpReadErr::Closed) => return,
        Err(HttpReadErr::BadRequest(msg)) => {
            openai_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg);
            return;
        }
        Err(HttpReadErr::TooLarge(msg)) => {
            openai_error(&mut stream, 413, "Payload Too Large", "invalid_request_error", &msg);
            return;
        }
        Err(HttpReadErr::Io) => return,
    };

    if req.method == "OPTIONS" {
        write_cors_preflight(&mut stream);
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/") => {
            let st = state.stats.lock().map(|g| g.clone()).unwrap_or_default();
            let template = state.tokenizer.kind.name();
            write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "status": "ok",
                    "engine": "inferrax",
                    "model": state.config.model_name,
                    "template": template,
                    "thinking": state.config.default_thinking,
                    "vision": state.vision_config.is_some(),
                    "max_model_len": state.max_model_len,
                    "concurrency": state.config.max_sequences,
                    "token_budget": state.config.token_budget,
                    "active_requests": st.active_requests,
                    "total_requests": st.total_requests,
                    "speculative": {
                        "enabled": state.draft_active,
                        "format": match &state.spec_format {
                            Some(f) if f.starts_with("mtp") => Value::String("mtp".to_owned()),
                            Some(f) => Value::String(f.clone()),
                            None => Value::Null,
                        },
                        "verified": st.draft.verified,
                        "accepted": st.draft.accepted,
                        "replayed": st.draft.replayed,
                    },
                    "prefix_cache": {
                        "capacity": st.prefix.capacity,
                        "entries": st.prefix.entries,
                        "hits": st.prefix.hits,
                        "misses": st.prefix.misses,
                        "cached_tokens_read": st.prefix.cached_tokens_read,
                    },
                    "expert_cache": {
                        "resident_bytes": st.expert_resident_bytes,
                        "hits": st.expert_hits,
                        "misses": st.expert_misses,
                    },
                    "memory": {
                        "phys_footprint_bytes": st.memory.phys_footprint_bytes,
                        "phys_footprint_peak_bytes": st.memory.phys_footprint_peak_bytes,
                        "rss_peak_bytes": st.memory.rss_peak_bytes,
                        "metal_allocated_bytes": st.memory.metal_allocated_bytes,
                        "shared_cache_bytes": st.shared_cache_bytes,
                    }
                }),
            );
        }
        ("GET", "/v1/models") | ("GET", "/models") | ("GET", "/api/v0/models") | ("GET", "/api/v1/models") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "object": "list",
                    "data": [model_card_json(&state, &state.config.model_name)]
                }),
            );
        }
        ("GET", p) if p.starts_with("/v1/models/") || p.starts_with("/api/v0/models/") || p.starts_with("/api/v1/models/") => {
            let requested = p.rsplit('/').next().unwrap_or("");
            let id = if requested.is_empty() { &state.config.model_name } else { requested };
            write_json_response(&mut stream, 200, "OK", &model_card_json(&state, id));
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_openai_chat(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/completions") | ("POST", "/completions") => {
            handle_openai_completions(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/messages") | ("POST", "/messages") => {
            handle_anthropic_messages(&mut stream, &req.body, &state);
        }
        ("POST", "/v1/messages/count_tokens") | ("POST", "/messages/count_tokens") => {
            handle_anthropic_count_tokens(&mut stream, &req.body, &state);
        }
        _ => {
            openai_error(
                &mut stream,
                404,
                "Not Found",
                "not_found_error",
                &format!("unknown endpoint: {} {}", req.method, req.path),
            );
        }
    }
}

fn push_text_part(out: &mut String, after_placeholder: &mut bool, text: &str) {
    if text.is_empty() {
        return;
    }
    if *after_placeholder && !text.starts_with('\n') {
        out.push('\n');
    }
    *after_placeholder = false;
    out.push_str(text);
}

fn push_multimodal_placeholder(out: &mut String, after_placeholder: &mut bool, placeholder: &str) {
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(placeholder);
    *after_placeholder = true;
}

fn extract_image_input_from_block(obj: &Map<String, Value>) -> Result<ImageInput, String> {
    // Anthropic format: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
    if let Some(src) = obj.get("source").and_then(Value::as_object) {
        let src_ty = src.get("type").and_then(Value::as_str).unwrap_or("");
        if src_ty == "base64" {
            let data = src
                .get("data")
                .and_then(Value::as_str)
                .ok_or("Anthropic image source missing 'data'")?;
            return Ok(ImageInput::Base64(data.to_owned()));
        }
        if let Some(url) = src.get("url").and_then(Value::as_str) {
            return parse_image_url(url);
        }
    }
    // OpenAI Chat Completions format: {"type":"image_url","image_url":{"url":"..."}} or string
    if let Some(iu) = obj.get("image_url") {
        let url = iu
            .as_str()
            .or_else(|| iu.get("url").and_then(Value::as_str))
            .ok_or("image_url block missing 'url'")?;
        return parse_image_url(url);
    }
    // Direct url or base64 field
    if let Some(url) = obj.get("url").and_then(Value::as_str) {
        return parse_image_url(url);
    }
    if let Some(b64) = obj
        .get("data")
        .or_else(|| obj.get("image_base64"))
        .or_else(|| obj.get("image"))
        .and_then(Value::as_str)
    {
        if b64.starts_with("data:") || b64.starts_with("file://") || b64.starts_with("http://") || b64.starts_with("https://") {
            return parse_image_url(b64);
        }
        return Ok(ImageInput::Base64(b64.to_owned()));
    }
    Err("image block missing recognizable base64 data or data:/file:// URL".into())
}

fn parse_image_url(url: &str) -> Result<ImageInput, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("data:") {
        Ok(ImageInput::DataUrl(trimmed.to_owned()))
    } else if trimmed.starts_with("file://") || trimmed.starts_with('/') {
        Ok(ImageInput::FilePath(trimmed.to_owned()))
    } else if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        Err("remote http(s) image URLs are not fetched by inferrax; send a base64 data:image/... URL or local file:// path".into())
    } else {
        Ok(ImageInput::Base64(trimmed.to_owned()))
    }
}

fn extract_text_content(val: Option<&Value>) -> String {
    let mut unused = Vec::new();
    extract_content_parts(val, false, &mut unused).unwrap_or_default()
}

fn extract_content_parts(
    val: Option<&Value>,
    allow_images: bool,
    raw_images: &mut Vec<Vec<u8>>,
) -> Result<String, String> {
    match val {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(arr)) => {
            let mut out = String::new();
            let mut after_placeholder = false;
            for item in arr {
                if let Some(s) = item.as_str() {
                    push_text_part(&mut out, &mut after_placeholder, s);
                } else if let Some(obj) = item.as_object() {
                    let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
                    match ty {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = obj
                                .get("text")
                                .or_else(|| obj.get("value"))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut out, &mut after_placeholder, t);
                            }
                        }
                        "image_url" | "image" | "input_image" | "image_base64" => {
                            if allow_images {
                                let input = extract_image_input_from_block(obj)?;
                                let bytes = input.load_bytes()?;
                                let idx = raw_images.len();
                                raw_images.push(bytes);
                                out.push_str(&format!("\u{E000}IMG_{idx}\u{E001}"));
                                after_placeholder = false;
                            } else {
                                push_multimodal_placeholder(
                                    &mut out,
                                    &mut after_placeholder,
                                    "[image omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        "input_audio" | "audio" => {
                            push_multimodal_placeholder(
                                &mut out,
                                &mut after_placeholder,
                                "[audio omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "video_url" | "video" | "input_video" => {
                            push_multimodal_placeholder(
                                &mut out,
                                &mut after_placeholder,
                                "[video omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "file" | "input_file" | "document" | "document_url" => {
                            if let Some(t) = obj
                                .get("text")
                                .or_else(|| obj.get("content"))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut out, &mut after_placeholder, t);
                            } else {
                                push_multimodal_placeholder(
                                    &mut out,
                                    &mut after_placeholder,
                                    "[document omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Ok(other.to_string()),
    }
}

fn extract_thinking_parts(val: Option<&Value>) -> String {
    let Some(Value::Array(arr)) = val else {
        return String::new();
    };
    let mut out = String::new();
    for item in arr {
        if let Some(obj) = item.as_object() {
            let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
            if ty == "thinking" || ty == "reasoning" {
                if let Some(t) = obj
                    .get("thinking")
                    .or_else(|| obj.get("reasoning"))
                    .or_else(|| obj.get("text"))
                    .and_then(Value::as_str)
                {
                    out.push_str(t);
                }
            }
        }
    }
    out
}

fn parse_stop_strings(val: Option<&Value>) -> Vec<String> {
    match val {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(ToOwned::to_owned))
            .collect(),
        _ => Vec::new(),
    }
}

fn parse_openai_tools(val: Option<&Value>) -> Vec<ToolSpec> {
    let Some(Value::Array(arr)) = val else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for item in arr {
        let f = item.get("function").unwrap_or(item);
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = f
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = f
            .get("parameters")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(ToolSpec {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    tools
}

fn parse_anthropic_tools(val: Option<&Value>) -> Vec<ToolSpec> {
    let Some(Value::Array(arr)) = val else {
        return Vec::new();
    };
    let mut tools = Vec::new();
    for item in arr {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let parameters = item
            .get("input_schema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(ToolSpec {
            name: name.to_owned(),
            description,
            parameters,
        });
    }
    tools
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_openai_messages(body: &Value) -> Result<Vec<ChatMessage>, String> {
    parse_openai_messages_with_images(body, false).map(|(m, _)| m)
}

fn parse_openai_messages_with_images(
    body: &Value,
    allow_images: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("missing or invalid 'messages' array")?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    let mut out = Vec::with_capacity(arr.len());
    let mut raw_images = Vec::new();
    for item in arr {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or("message missing 'role'")?
            .to_owned();
        let content = extract_content_parts(item.get("content"), allow_images, &mut raw_images)?;
        let mut reasoning = extract_text_content(
            item.get("reasoning_content")
                .or_else(|| item.get("reasoning")),
        );
        if reasoning.is_empty() {
            reasoning = extract_thinking_parts(item.get("content"));
        }
        let mut tool_calls = Vec::new();
        if let Some(Value::Array(tcs)) = item.get("tool_calls") {
            for tc in tcs {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or("call_0")
                    .to_owned();
                let f = tc.get("function").unwrap_or(tc);
                if let Some(name) = f.get("name").and_then(Value::as_str) {
                    let arguments_json = match f.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) => other.to_string(),
                        None => "{}".to_owned(),
                    };
                    tool_calls.push(ToolCall {
                        id,
                        name: name.to_owned(),
                        arguments_json,
                    });
                }
            }
        }
        out.push(ChatMessage {
            role,
            content,
            reasoning,
            tool_calls,
        });
    }
    Ok((out, raw_images))
}

#[cfg_attr(not(test), allow(dead_code))]
fn parse_anthropic_messages(body: &Value) -> Result<Vec<ChatMessage>, String> {
    parse_anthropic_messages_with_images(body, false).map(|(m, _)| m)
}

fn parse_anthropic_messages_with_images(
    body: &Value,
    allow_images: bool,
) -> Result<(Vec<ChatMessage>, Vec<Vec<u8>>), String> {
    let mut out = Vec::new();
    let mut raw_images = Vec::new();
    if let Some(sys) = body.get("system") {
        let text = extract_content_parts(Some(sys), allow_images, &mut raw_images)?;
        if !text.is_empty() {
            out.push(ChatMessage {
                role: "system".to_owned(),
                content: text,
                reasoning: String::new(),
                tool_calls: Vec::new(),
            });
        }
    }
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("missing or invalid 'messages' array")?;
    if arr.is_empty() {
        return Err("'messages' must not be empty".into());
    }
    for item in arr {
        let role = item
            .get("role")
            .and_then(Value::as_str)
            .ok_or("message missing 'role'")?;
        match item.get("content") {
            Some(Value::String(s)) => {
                out.push(ChatMessage {
                    role: role.to_owned(),
                    content: s.clone(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                });
            }
            Some(Value::Array(blocks)) => {
                let mut text_buf = String::new();
                let mut after_placeholder = false;
                let mut think_buf = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                for blk in blocks {
                    let ty = blk.get("type").and_then(Value::as_str).unwrap_or("");
                    match ty {
                        "text" => {
                            if let Some(t) = blk.get("text").and_then(Value::as_str) {
                                push_text_part(&mut text_buf, &mut after_placeholder, t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = blk.get("thinking").and_then(Value::as_str) {
                                think_buf.push_str(t);
                            }
                        }
                        "tool_use" => {
                            if let Some(name) = blk.get("name").and_then(Value::as_str) {
                                let id = blk
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .unwrap_or("toolu_0")
                                    .to_owned();
                                let arguments_json = blk
                                    .get("input")
                                    .map(Value::to_string)
                                    .unwrap_or_else(|| "{}".to_owned());
                                tool_calls.push(ToolCall {
                                    id,
                                    name: name.to_owned(),
                                    arguments_json,
                                });
                            }
                        }
                        "tool_result" => {
                            let content = extract_content_parts(
                                blk.get("content"),
                                allow_images,
                                &mut raw_images,
                            )?;
                            tool_results.push(content);
                        }
                        "image" | "image_url" | "input_image" | "image_base64" => {
                            if allow_images {
                                let obj = blk.as_object().ok_or("invalid image content block")?;
                                let input = extract_image_input_from_block(obj)?;
                                let bytes = input.load_bytes()?;
                                let idx = raw_images.len();
                                raw_images.push(bytes);
                                text_buf.push_str(&format!("\u{E000}IMG_{idx}\u{E001}"));
                                after_placeholder = false;
                            } else {
                                push_multimodal_placeholder(
                                    &mut text_buf,
                                    &mut after_placeholder,
                                    "[image omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        "audio" | "input_audio" => {
                            push_multimodal_placeholder(
                                &mut text_buf,
                                &mut after_placeholder,
                                "[audio omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "video" | "video_url" | "input_video" => {
                            push_multimodal_placeholder(
                                &mut text_buf,
                                &mut after_placeholder,
                                "[video omitted: inferrax is running in text-only mode]",
                            );
                        }
                        "document" | "file" | "input_file" | "document_url" => {
                            if let Some(t) = blk
                                .get("text")
                                .or_else(|| blk.get("source").and_then(|s| s.get("data")).filter(|_| {
                                    blk.get("source")
                                        .and_then(|s| s.get("type"))
                                        .and_then(Value::as_str)
                                        == Some("text")
                                }))
                                .and_then(Value::as_str)
                            {
                                push_text_part(&mut text_buf, &mut after_placeholder, t);
                            } else {
                                push_multimodal_placeholder(
                                    &mut text_buf,
                                    &mut after_placeholder,
                                    "[document omitted: inferrax is running in text-only mode]",
                                );
                            }
                        }
                        _ => {}
                    }
                }
                for tr in tool_results {
                    out.push(ChatMessage {
                        role: "tool".to_owned(),
                        content: tr,
                        reasoning: String::new(),
                        tool_calls: Vec::new(),
                    });
                }
                if !text_buf.is_empty()
                    || !think_buf.is_empty()
                    || !tool_calls.is_empty()
                    || role == "assistant"
                {
                    out.push(ChatMessage {
                        role: role.to_owned(),
                        content: text_buf,
                        reasoning: think_buf,
                        tool_calls,
                    });
                }
            }
            _ => {
                out.push(ChatMessage {
                    role: role.to_owned(),
                    content: String::new(),
                    reasoning: String::new(),
                    tool_calls: Vec::new(),
                });
            }
        }
    }
    Ok((out, raw_images))
}

fn normalize_effort(eff: &str) -> Option<&'static str> {
    match eff.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" | "false" => Some("off"),
        "low" | "minimal" => Some("low"),
        "medium" => Some("medium"),
        "high" | "enabled" | "auto" | "adaptive" | "true" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

fn resolve_openai_effort<'a>(body: &'a Value, default: &'a str) -> &'a str {
    if let Some(eff) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(eff) = body
        .get("reasoning")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(en) = body.get("enable_thinking").and_then(Value::as_bool) {
        return if en { "high" } else { "off" };
    }
    if let Some(kwargs) = body.get("chat_template_kwargs") {
        if let Some(eff) = kwargs
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .and_then(normalize_effort)
        {
            return eff;
        }
        if let Some(en) = kwargs.get("enable_thinking").and_then(Value::as_bool) {
            return if en { "high" } else { "off" };
        }
    }
    default
}

fn resolve_anthropic_effort<'a>(body: &'a Value, default: &'a str) -> &'a str {
    if let Some(th) = body.get("thinking") {
        match th.get("type").and_then(Value::as_str) {
            Some("disabled") => return "off",
            Some("enabled") | Some("adaptive") => {
                if let Some(eff) = body
                    .get("output_config")
                    .and_then(|v| v.get("effort"))
                    .and_then(Value::as_str)
                    .and_then(normalize_effort)
                {
                    return eff;
                }
                return "high";
            }
            _ => {}
        }
    }
    if let Some(eff) = body
        .get("output_config")
        .and_then(|v| v.get("effort"))
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(eff) = body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(normalize_effort)
    {
        return eff;
    }
    if let Some(en) = body.get("enable_thinking").and_then(Value::as_bool) {
        return if en { "high" } else { "off" };
    }
    default
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn parse_openai_tool_choice(val: Option<&Value>) -> ToolChoice {
    match val {
        Some(Value::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
        Some(Value::Object(map)) => {
            if let Some(name) = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| map.get("name").and_then(Value::as_str))
            {
                ToolChoice::Named(name.to_owned())
            } else {
                ToolChoice::Auto
            }
        }
        _ => ToolChoice::Auto,
    }
}

fn parse_anthropic_tool_choice(val: Option<&Value>) -> ToolChoice {
    let Some(Value::Object(map)) = val else {
        return ToolChoice::Auto;
    };
    match map.get("type").and_then(Value::as_str).unwrap_or("auto") {
        "none" => ToolChoice::None,
        "any" => ToolChoice::Required,
        "tool" => map
            .get("name")
            .and_then(Value::as_str)
            .map(|n| ToolChoice::Named(n.to_owned()))
            .unwrap_or(ToolChoice::Required),
        _ => ToolChoice::Auto,
    }
}

fn parse_response_format(val: Option<&Value>) -> ResponseFormat {
    let Some(Value::Object(map)) = val else {
        return ResponseFormat::Text;
    };
    match map.get("type").and_then(Value::as_str).unwrap_or("text") {
        "json_object" => ResponseFormat::JsonObject,
        "json_schema" => {
            let js = map.get("json_schema").unwrap_or(&Value::Null);
            let name = js
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("response")
                .to_owned();
            let schema = js
                .get("schema")
                .map(Value::to_string)
                .unwrap_or_else(|| "{}".to_owned());
            ResponseFormat::JsonSchema { name, schema }
        }
        _ => ResponseFormat::Text,
    }
}

fn anthropic_has_cache_control(body: &Value) -> bool {
    let has_cc = |v: &Value| v.get("cache_control").is_some_and(|c| !c.is_null());
    if let Some(Value::Array(arr)) = body.get("system") {
        if arr.iter().any(has_cc) {
            return true;
        }
    }
    if let Some(Value::Array(arr)) = body.get("tools") {
        if arr.iter().any(has_cc) {
            return true;
        }
    }
    if let Some(Value::Array(msgs)) = body.get("messages") {
        for m in msgs {
            if let Some(Value::Array(blocks)) = m.get("content") {
                if blocks.iter().any(has_cc) {
                    return true;
                }
            }
        }
    }
    false
}

fn anthropic_usage_json(
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    has_cache_control: bool,
    cache_enabled: bool,
) -> Value {
    let (input_tokens, cache_creation, cache_read) = if cached_tokens > 0 {
        (prompt_tokens.saturating_sub(cached_tokens), 0, cached_tokens)
    } else if has_cache_control && cache_enabled && prompt_tokens > 1 {
        (1, prompt_tokens - 1, 0)
    } else {
        (prompt_tokens, 0, 0)
    };
    json!({
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_creation,
        "cache_read_input_tokens": cache_read,
        "output_tokens": output_tokens
    })
}

fn openai_usage_json(prompt_tokens: usize, cached_tokens: usize, completion_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {
            "cached_tokens": cached_tokens
        }
    })
}

// ---- OpenAI: POST /v1/chat/completions ----

fn handle_openai_chat(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let (messages, raw_images) = match parse_openai_messages_with_images(&val, allow_images) {
        Ok(m) => m,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let encoded_images = match state.encode_images(raw_images) {
        Ok(imgs) => imgs,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let tools = parse_openai_tools(val.get("tools"));
    let effort = resolve_openai_effort(&val, &state.config.default_thinking);
    let opts = RenderOptions {
        tool_choice: parse_openai_tool_choice(val.get("tool_choice")),
        response_format: parse_response_format(val.get("response_format")),
        parallel_tool_calls: val.get("parallel_tool_calls").and_then(Value::as_bool),
    };
    let (prompt_ids, initial_think_close, checkpoints, multimodal) = match state
        .tokenizer
        .render_chat_multimodal(
            &messages,
            &tools,
            effort,
            &opts,
            state.vision_config.as_ref(),
            &encoded_images,
        ) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = val
        .get("max_completion_tokens")
        .or_else(|| val.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 65536))
        .unwrap_or(2048);
    let stop_seqs = parse_stop_strings(val.get("stop"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = val
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let seq_num = state.next_id();
    let req_id = format!("chatcmpl-{seq_num}");
    let prompt_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        req_id.clone(),
        "POST",
        "/v1/chat/completions",
        do_stream,
        prompt_ids,
        checkpoints,
        multimodal,
        max_tokens,
    ) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, initial_think_close, Some(state.tokenizer.kind));
    let created = unix_now();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            state.cancel(req_id);
            return;
        }
        // Emit opening assistant role delta per OpenAI SSE convention.
        let first = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null}]
        });
        if write_sse_data(stream, &first.to_string()).is_err() {
            state.cancel(req_id);
            return;
        }

        let mut completion_tokens = 0usize;
        let mut tool_idx = 0usize;
        let mut saw_thinking = false;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut cancelled = false;

        while let Ok(ev) = rx.recv() {
            if let Some(err) = ev.error {
                let err_chunk = json!({"error": {"message": err, "type": "server_error"}});
                let _ = write_sse_data(stream, &err_chunk.to_string());
                let _ = write_sse_data(stream, "[DONE]");
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                completion_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(_) => break,
                    };
                    if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                        saw_thinking = true;
                    }
                    if !emit_openai_sse_chunks(
                        stream, &req_id, created, &model, &chunks, &mut tool_idx,
                    ) {
                        state.cancel(req_id);
                        return;
                    }
                    if stop_hit {
                        cancelled = true;
                        state.cancel(req_id.clone());
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !cancelled {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                saw_thinking = true;
            }
            if !emit_openai_sse_chunks(stream, &req_id, created, &model, &chunks, &mut tool_idx) {
                return;
            }
        }
        let finish_reason = if tool_idx > 0 {
            "tool_calls"
        } else if saw_eos || parser.matched_stop.is_some() {
            "stop"
        } else if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let end_chunk = json!({
            "id": req_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
        });
        let _ = write_sse_data(stream, &end_chunk.to_string());
        if include_usage {
            let usage_chunk = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
            });
            let _ = write_sse_data(stream, &usage_chunk.to_string());
        }
        let _ = write_sse_data(stream, "[DONE]");
        state.finish_request(
            &req_id,
            RequestLog {
                method: "POST",
                path: "/v1/chat/completions",
                status: 200,
                stream: true,
                prompt_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens: completion_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking: saw_thinking,
                used_tools: tool_idx > 0,
            },
        );
        return;
    }

    // Non-streaming OpenAI chat completion
    let mut completion_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut text_out = String::new();
    let mut think_out = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut chunks = Vec::new();
    let mut cancelled = false;

    while let Ok(ev) = rx.recv() {
        if let Some(err) = ev.error {
            openai_error(stream, 500, "Internal Server Error", "server_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            completion_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        state.cancel(req_id);
                        openai_error(stream, 500, "Internal Server Error", "server_error", &e);
                        return;
                    }
                };
                collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
                if stop_hit {
                    cancelled = true;
                    state.cancel(req_id.clone());
                    break;
                }
            }
        }
        if ev.finished {
            break;
        }
    }
    if !cancelled {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
    }

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if saw_eos || parser.matched_stop.is_some() {
        "stop"
    } else if completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    };

    let mut msg = Map::new();
    msg.insert("role".into(), json!("assistant"));
    if tool_calls.is_empty() || !text_out.is_empty() {
        msg.insert("content".into(), json!(text_out));
    } else {
        msg.insert("content".into(), Value::Null);
    }
    let used_thinking = !think_out.is_empty();
    let used_tools = !tool_calls.is_empty();
    if !think_out.is_empty() {
        msg.insert("reasoning_content".into(), json!(think_out));
    }
    if !tool_calls.is_empty() {
        let tcs: Vec<Value> = tool_calls
            .into_iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_json
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tcs));
    }

    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg),
                "finish_reason": finish_reason
            }],
            "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
        }),
    );
    state.finish_request(
        &req_id,
        RequestLog {
            method: "POST",
            path: "/v1/chat/completions",
            status: 200,
            stream: false,
            prompt_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens: completion_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking,
            used_tools,
        },
    );
}

fn emit_openai_sse_chunks(
    stream: &mut TcpStream,
    req_id: &str,
    created: u64,
    model: &str,
    chunks: &[OutputChunk],
    tool_idx: &mut usize,
) -> bool {
    for ch in chunks {
        match ch {
            OutputChunk::Thinking(t) => {
                let payload = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"reasoning_content": t}, "finish_reason": null}]
                });
                if write_sse_data(stream, &payload.to_string()).is_err() {
                    return false;
                }
            }
            OutputChunk::Text(t) => {
                let payload = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": null}]
                });
                if write_sse_data(stream, &payload.to_string()).is_err() {
                    return false;
                }
            }
            OutputChunk::ToolCall(tc) => {
                let idx = *tool_idx;
                *tool_idx += 1;
                // Standard OpenAI SSE two-step tool call delta: header then arguments.
                let head = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": ""}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                if write_sse_data(stream, &head.to_string()).is_err() {
                    return false;
                }
                let args = json!({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "function": {"arguments": tc.arguments_json}
                            }]
                        },
                        "finish_reason": null
                    }]
                });
                if write_sse_data(stream, &args.to_string()).is_err() {
                    return false;
                }
            }
        }
    }
    true
}

fn collect_chunks(
    chunks: &[OutputChunk],
    think_out: &mut String,
    text_out: &mut String,
    tool_calls: &mut Vec<ToolCall>,
) {
    for ch in chunks {
        match ch {
            OutputChunk::Thinking(t) => think_out.push_str(t),
            OutputChunk::Text(t) => text_out.push_str(t),
            OutputChunk::ToolCall(tc) => tool_calls.push(tc.clone()),
        }
    }
}

// ---- OpenAI: POST /v1/completions ----

fn handle_openai_completions(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let prompt_str = match val.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            a[0].as_str().unwrap().to_owned()
        }
        _ => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", "missing or invalid 'prompt' string");
            return;
        }
    };
    let prompt_ids = match state.tokenizer.encode_plain(&prompt_str) {
        Ok(ids) if !ids.is_empty() => ids,
        Ok(_) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", "'prompt' produced zero tokens");
            return;
        }
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = val
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 65536))
        .unwrap_or(256);
    let stop_seqs = parse_stop_strings(val.get("stop"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let seq_num = state.next_id();
    let req_id = format!("cmpl-{seq_num}");
    let prompt_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        req_id.clone(),
        "POST",
        "/v1/completions",
        do_stream,
        prompt_ids,
        Vec::new(),
        None,
        max_tokens,
    ) {
        Ok(v) => v,
        Err(e) => {
            openai_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, None, None);
    let created = unix_now();

    if do_stream {
        if write_sse_headers(stream).is_err() {
            state.cancel(req_id);
            return;
        }
        let mut completion_tokens = 0usize;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut cancelled = false;

        while let Ok(ev) = rx.recv() {
            if let Some(err) = ev.error {
                let _ = write_sse_data(stream, &json!({"error": {"message": err}}).to_string());
                let _ = write_sse_data(stream, "[DONE]");
                return;
            }
            if let Some(tok) = ev.token {
                completion_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(_) => break,
                    };
                    for ch in &chunks {
                        if let OutputChunk::Text(t) = ch {
                            let p = json!({
                                "id": req_id, "object": "text_completion", "created": created, "model": model,
                                "choices": [{"index": 0, "text": t, "finish_reason": null}]
                            });
                            if write_sse_data(stream, &p.to_string()).is_err() {
                                state.cancel(req_id);
                                return;
                            }
                        }
                    }
                    if stop_hit {
                        cancelled = true;
                        state.cancel(req_id.clone());
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !cancelled {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            for ch in &chunks {
                if let OutputChunk::Text(t) = ch {
                    let p = json!({
                        "id": req_id, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"index": 0, "text": t, "finish_reason": null}]
                    });
                    if write_sse_data(stream, &p.to_string()).is_err() {
                        return;
                    }
                }
            }
        }
        let finish_reason = if saw_eos || parser.matched_stop.is_some() {
            "stop"
        } else if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let end = json!({
            "id": req_id, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}]
        });
        let _ = write_sse_data(stream, &end.to_string());
        let _ = write_sse_data(stream, "[DONE]");
        state.finish_request(
            &req_id,
            RequestLog {
                method: "POST",
                path: "/v1/completions",
                status: 200,
                stream: true,
                prompt_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens: completion_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms: None,
                used_thinking: false,
                used_tools: false,
            },
        );
        return;
    }

    let mut completion_tokens = 0usize;
    let mut saw_eos = false;
    let mut text_out = String::new();
    let mut chunks = Vec::new();
    let mut cancelled = false;
    while let Ok(ev) = rx.recv() {
        if let Some(err) = ev.error {
            openai_error(stream, 500, "Internal Server Error", "server_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            completion_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        state.cancel(req_id);
                        openai_error(stream, 500, "Internal Server Error", "server_error", &e);
                        return;
                    }
                };
                for ch in &chunks {
                    if let OutputChunk::Text(t) = ch {
                        text_out.push_str(t);
                    }
                }
                if stop_hit {
                    cancelled = true;
                    state.cancel(req_id.clone());
                    break;
                }
            }
        }
        if ev.finished {
            break;
        }
    }
    if !cancelled {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        for ch in &chunks {
            if let OutputChunk::Text(t) = ch {
                text_out.push_str(t);
            }
        }
    }
    let finish_reason = if saw_eos || parser.matched_stop.is_some() {
        "stop"
    } else if completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    };
    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "text": text_out,
                "finish_reason": finish_reason
            }],
            "usage": openai_usage_json(prompt_tokens, cached_tokens, completion_tokens)
        }),
    );
    state.finish_request(
        &req_id,
        RequestLog {
            method: "POST",
            path: "/v1/completions",
            status: 200,
            stream: false,
            prompt_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens: completion_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms: None,
            used_thinking: false,
            used_tools: false,
        },
    );
}

// ---- Anthropic: POST /v1/messages/count_tokens ----

fn handle_anthropic_count_tokens(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let (messages, raw_images) = match parse_anthropic_messages_with_images(&val, allow_images) {
        Ok(m) => m,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let stub_images: Vec<EncodedImage> = if let Some(vc) = state.vision_config.as_ref() {
        let mut stubs = Vec::with_capacity(raw_images.len());
        for raw in &raw_images {
            let (_, sw, sh) = match decode_and_resize_rgb(raw, 0, 0) {
                Ok(v) => v,
                Err(e) => {
                    anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let (th, tw) = match smart_resize(sh, sw, vc.factor(), vc.min_pixels, vc.max_pixels) {
                Ok(v) => v,
                Err(e) => {
                    anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
                    return;
                }
            };
            let gh = (th as usize) / vc.patch_size;
            let gw = (tw as usize) / vc.patch_size;
            let n_tokens = (gh / vc.spatial_merge_size) * (gw / vc.spatial_merge_size);
            stubs.push(EncodedImage {
                hash: 0,
                grid_thw: [1, gh as u32, gw as u32],
                n_tokens,
                out_hidden: vc.out_hidden_size,
                embeds: Arc::new(Vec::new()),
            });
        }
        stubs
    } else {
        Vec::new()
    };
    let tools = parse_anthropic_tools(val.get("tools"));
    let effort = resolve_anthropic_effort(&val, &state.config.default_thinking);
    let opts = RenderOptions {
        tool_choice: parse_anthropic_tool_choice(val.get("tool_choice")),
        response_format: ResponseFormat::Text,
        parallel_tool_calls: None,
    };
    match state.tokenizer.render_chat_multimodal(
        &messages,
        &tools,
        effort,
        &opts,
        state.vision_config.as_ref(),
        &stub_images,
    ) {
        Ok((ids, _, _, _)) => write_json_response(stream, 200, "OK", &json!({"input_tokens": ids.len()})),
        Err(e) => anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e),
    }
}

// ---- Anthropic: POST /v1/messages ----

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicBlock {
    None,
    Thinking(usize),
    Text(usize),
}

struct AnthropicSseState {
    open: AnthropicBlock,
    next_idx: usize,
    saw_tool_use: bool,
}

impl AnthropicSseState {
    fn new() -> Self {
        Self {
            open: AnthropicBlock::None,
            next_idx: 0,
            saw_tool_use: false,
        }
    }

    fn close_current(&mut self, stream: &mut TcpStream) -> bool {
        let idx = match self.open {
            AnthropicBlock::None => return true,
            AnthropicBlock::Thinking(i) | AnthropicBlock::Text(i) => i,
        };
        self.open = AnthropicBlock::None;
        write_anthropic_sse(
            stream,
            "content_block_stop",
            &json!({"type": "content_block_stop", "index": idx}),
        )
        .is_ok()
    }

    fn emit(&mut self, stream: &mut TcpStream, chunks: &[OutputChunk]) -> bool {
        for ch in chunks {
            match ch {
                OutputChunk::Thinking(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    let idx = match self.open {
                        AnthropicBlock::Thinking(i) => i,
                        _ => {
                            if !self.close_current(stream) {
                                return false;
                            }
                            let i = self.next_idx;
                            self.next_idx += 1;
                            self.open = AnthropicBlock::Thinking(i);
                            if write_anthropic_sse(
                                stream,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "thinking", "thinking": ""}
                                }),
                            )
                            .is_err()
                            {
                                return false;
                            }
                            i
                        }
                    };
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": t}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                OutputChunk::Text(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    let idx = match self.open {
                        AnthropicBlock::Text(i) => i,
                        _ => {
                            if !self.close_current(stream) {
                                return false;
                            }
                            let i = self.next_idx;
                            self.next_idx += 1;
                            self.open = AnthropicBlock::Text(i);
                            if write_anthropic_sse(
                                stream,
                                "content_block_start",
                                &json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {"type": "text", "text": ""}
                                }),
                            )
                            .is_err()
                            {
                                return false;
                            }
                            i
                        }
                    };
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {"type": "text_delta", "text": t}
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
                OutputChunk::ToolCall(tc) => {
                    if !self.close_current(stream) {
                        return false;
                    }
                    let i = self.next_idx;
                    self.next_idx += 1;
                    self.saw_tool_use = true;
                    if write_anthropic_sse(
                        stream,
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.id,
                                "name": tc.name,
                                "input": {}
                            }
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                    if write_anthropic_sse(
                        stream,
                        "content_block_delta",
                        &json!({
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": tc.arguments_json
                            }
                        }),
                    )
                    .is_err()
                    {
                        return false;
                    }
                    if write_anthropic_sse(
                        stream,
                        "content_block_stop",
                        &json!({"type": "content_block_stop", "index": i}),
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn handle_anthropic_messages(stream: &mut TcpStream, body: &[u8], state: &SharedState) {
    let val: Value = match serde_json::from_slice(body) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &format!("invalid JSON: {e}"));
            return;
        }
    };
    let allow_images = state.vision_config.is_some();
    let (messages, raw_images) = match parse_anthropic_messages_with_images(&val, allow_images) {
        Ok(m) => m,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let encoded_images = match state.encode_images(raw_images) {
        Ok(imgs) => imgs,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let tools = parse_anthropic_tools(val.get("tools"));
    let effort = resolve_anthropic_effort(&val, &state.config.default_thinking);
    let opts = RenderOptions {
        tool_choice: parse_anthropic_tool_choice(val.get("tool_choice")),
        response_format: ResponseFormat::Text,
        parallel_tool_calls: val
            .get("tool_choice")
            .and_then(|tc| tc.get("disable_parallel_tool_use"))
            .and_then(Value::as_bool)
            .map(|disable| !disable),
    };
    let has_cache_control = anthropic_has_cache_control(&val);
    let cache_enabled = state.config.prefix_cache_entries > 0;
    let (prompt_ids, initial_think_close, checkpoints, multimodal) = match state
        .tokenizer
        .render_chat_multimodal(
            &messages,
            &tools,
            effort,
            &opts,
            state.vision_config.as_ref(),
            &encoded_images,
        ) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let model = val
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&state.config.model_name)
        .to_owned();
    let max_tokens = val
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 65536))
        .unwrap_or(4096);
    let stop_seqs = parse_stop_strings(val.get("stop_sequences"));
    let do_stream = val.get("stream").and_then(Value::as_bool).unwrap_or(false);

    let seq_num = state.next_id();
    let req_id = format!("msg_{seq_num:012}");
    let input_tokens = prompt_ids.len();
    let started = Instant::now();
    let (cache_lookup, rx) = match state.submit(
        req_id.clone(),
        "POST",
        "/v1/messages",
        do_stream,
        prompt_ids,
        checkpoints,
        multimodal,
        max_tokens,
    ) {
        Ok(v) => v,
        Err(e) => {
            anthropic_error(stream, 400, "Bad Request", "invalid_request_error", &e);
            return;
        }
    };
    let cached_tokens = cache_lookup.cached_tokens;
    let mut parser = StreamParser::new(format!("{seq_num}"), stop_seqs, initial_think_close, Some(state.tokenizer.kind));

    if do_stream {
        if write_sse_headers(stream).is_err() {
            state.cancel(req_id);
            return;
        }
        let msg_start = json!({
            "type": "message_start",
            "message": {
                "id": req_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": null,
                "stop_sequence": null,
                "usage": anthropic_usage_json(input_tokens, cached_tokens, 0, has_cache_control, cache_enabled)
            }
        });
        if write_anthropic_sse(stream, "message_start", &msg_start).is_err()
            || write_anthropic_sse(stream, "ping", &json!({"type": "ping"})).is_err()
        {
            state.cancel(req_id);
            return;
        }

        let mut sse = AnthropicSseState::new();
        let mut output_tokens = 0usize;
        let mut ttft_ms: Option<f64> = None;
        let mut saw_thinking = false;
        let mut saw_eos = false;
        let mut chunks = Vec::new();
        let mut cancelled = false;

        while let Ok(ev) = rx.recv() {
            if let Some(err) = ev.error {
                let _ = write_anthropic_sse(
                    stream,
                    "error",
                    &json!({"type": "error", "error": {"type": "api_error", "message": err}}),
                );
                return;
            }
            if let Some(tok) = ev.token {
                if ttft_ms.is_none() {
                    ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
                }
                output_tokens += 1;
                if state.tokenizer.is_eos(tok) {
                    saw_eos = true;
                } else {
                    chunks.clear();
                    let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                        Ok(hit) => hit,
                        Err(_) => break,
                    };
                    if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                        saw_thinking = true;
                    }
                    if !sse.emit(stream, &chunks) {
                        state.cancel(req_id);
                        return;
                    }
                    if stop_hit {
                        cancelled = true;
                        state.cancel(req_id.clone());
                        break;
                    }
                }
            }
            if ev.finished {
                break;
            }
        }
        if !cancelled {
            chunks.clear();
            let _ = parser.finish(&state.tokenizer, &mut chunks);
            if chunks.iter().any(|c| matches!(c, OutputChunk::Thinking(_))) {
                saw_thinking = true;
            }
            if !sse.emit(stream, &chunks) {
                return;
            }
        }
        if !sse.close_current(stream) {
            return;
        }
        let (stop_reason, stop_seq) = if sse.saw_tool_use {
            ("tool_use", Value::Null)
        } else if let Some(seq) = parser.matched_stop.take() {
            ("stop_sequence", Value::String(seq))
        } else if saw_eos {
            ("end_turn", Value::Null)
        } else if output_tokens >= max_tokens {
            ("max_tokens", Value::Null)
        } else {
            ("end_turn", Value::Null)
        };
        let _ = write_anthropic_sse(
            stream,
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": {
                    "stop_reason": stop_reason,
                    "stop_sequence": stop_seq
                },
                "usage": {
                    "output_tokens": output_tokens
                }
            }),
        );
        let _ = write_anthropic_sse(stream, "message_stop", &json!({"type": "message_stop"}));
        state.finish_request(
            &req_id,
            RequestLog {
                method: "POST",
                path: "/v1/messages",
                status: 200,
                stream: true,
                prompt_tokens: input_tokens,
                cached_tokens,
                miss_lcp: cache_lookup.miss_lcp,
                miss_cached_len: cache_lookup.miss_cached_len,
                output_tokens,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                ttft_ms,
                used_thinking: saw_thinking,
                used_tools: sse.saw_tool_use,
            },
        );
        return;
    }

    // Non-streaming Anthropic Messages response
    let mut output_tokens = 0usize;
    let mut ttft_ms: Option<f64> = None;
    let mut saw_eos = false;
    let mut think_out = String::new();
    let mut text_out = String::new();
    let mut tool_calls: Vec<ToolCall> = Vec::new();
    let mut chunks = Vec::new();
    let mut cancelled = false;

    while let Ok(ev) = rx.recv() {
        if let Some(err) = ev.error {
            anthropic_error(stream, 500, "Internal Server Error", "api_error", &err);
            return;
        }
        if let Some(tok) = ev.token {
            if ttft_ms.is_none() {
                ttft_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            output_tokens += 1;
            if state.tokenizer.is_eos(tok) {
                saw_eos = true;
            } else {
                chunks.clear();
                let stop_hit = match parser.push_token(&state.tokenizer, tok, &mut chunks) {
                    Ok(hit) => hit,
                    Err(e) => {
                        state.cancel(req_id);
                        anthropic_error(stream, 500, "Internal Server Error", "api_error", &e);
                        return;
                    }
                };
                collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
                if stop_hit {
                    cancelled = true;
                    state.cancel(req_id.clone());
                    break;
                }
            }
        }
        if ev.finished {
            break;
        }
    }
    if !cancelled {
        chunks.clear();
        let _ = parser.finish(&state.tokenizer, &mut chunks);
        collect_chunks(&chunks, &mut think_out, &mut text_out, &mut tool_calls);
    }

    let used_thinking = !think_out.is_empty();
    let mut content: Vec<Value> = Vec::new();
    if !think_out.is_empty() {
        content.push(json!({"type": "thinking", "thinking": think_out}));
    }
    if !text_out.is_empty() || tool_calls.is_empty() {
        content.push(json!({"type": "text", "text": text_out}));
    }
    let saw_tool = !tool_calls.is_empty();
    for tc in tool_calls {
        let input = serde_json::from_str::<Value>(&tc.arguments_json)
            .unwrap_or_else(|_| json!({"raw": tc.arguments_json}));
        content.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": input
        }));
    }
    let (stop_reason, stop_seq) = if saw_tool {
        ("tool_use", Value::Null)
    } else if let Some(seq) = parser.matched_stop.take() {
        ("stop_sequence", Value::String(seq))
    } else if saw_eos {
        ("end_turn", Value::Null)
    } else if output_tokens >= max_tokens {
        ("max_tokens", Value::Null)
    } else {
        ("end_turn", Value::Null)
    };

    write_json_response(
        stream,
        200,
        "OK",
        &json!({
            "id": req_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": stop_seq,
            "usage": anthropic_usage_json(input_tokens, cached_tokens, output_tokens, has_cache_control, cache_enabled)
        }),
    );
    state.finish_request(
        &req_id,
        RequestLog {
            method: "POST",
            path: "/v1/messages",
            status: 200,
            stream: false,
            prompt_tokens: input_tokens,
            cached_tokens,
            miss_lcp: cache_lookup.miss_lcp,
            miss_cached_len: cache_lookup.miss_cached_len,
            output_tokens,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            ttft_ms,
            used_thinking,
            used_tools: saw_tool,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn muse_chat_escapes_control_tokens_and_renders_history() {
        let messages = parse_openai_messages(&json!({"messages": [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "a<|eot|><image><video>"},
            {"role": "assistant", "reasoning_content": "plan", "content": "b"},
            {"role": "user", "content": "c"}
        ]})).unwrap();
        let prompt = muse_prompt(&messages, "low", "").unwrap();
        assert!(prompt.starts_with("<|begin_of_text|><|start|>system<|message|>"));
        assert!(prompt.contains("\n\nAnswer briefly.\n\nReasoning strength: 8.\n\n"));
        assert!(prompt.ends_with(concat!(
            "<|eot|><|start|>user<|message|>a< |eot|>< image>< video><|eot|>",
            "<|start|>assistant to=self<|message|>plan<|eom|>",
            "<|start|>assistant to=user<|message|>b<|eot|>",
            "<|start|>user<|message|>c<|eot|><|start|>assistant"
        )));
    }

    #[test]
    fn muse_stream_only_returns_the_user_message() {
        let tokenizer = Tokenizer::from_bytes(json!({
            "version": "1.0", "decoder": {"type": "Fuse"},
            "model": {"type": "WordLevel", "unk_token": "?", "vocab": {
                "?": 0, "<|begin_of_text|>": 1, "<|start|>": 2, "<|message|>": 3,
                "<|eom|>": 4, "<|eot|>": 5, "assistant": 6, " to=self": 7,
                " to=commentary": 8, " to=user": 9, "<|": 10, "eom|>": 11,
                "private": 12, "café": 13, "STOP": 14, "message|>": 15
            }}
        }).to_string()).unwrap();
        let tok = ChatTokenizer::from_tokenizer(tokenizer, "muse_glimmer_text", vec![5]).unwrap();
        let parse = |pieces: &[&str]| {
            let mut parser = StreamParser::new("1".into(), vec!["STOP".into()], None, Some(tok.kind));
            let mut out = Vec::new();
            for piece in pieces {
                let id = tok.tokenizer.token_to_id(piece).unwrap();
                if parser.push_token(&tok, id, &mut out).unwrap() { break; }
            }
            parser.finish(&tok, &mut out).unwrap();
            out.into_iter().map(|chunk| match chunk {
                OutputChunk::Text(s) => s,
                _ => panic!("unexpected Muse delta"),
            }).collect::<String>()
        };
        let prefix = [
            " to=self", "<|message|>", "STOP", "<|eom|>",
            "<|start|>", "assistant", " to=commentary", "<|message|>", "STOP", "<|eom|>",
            "<|start|>", "assistant", " to=user", "<|message|>",
        ];
        for i in 0..=prefix.len() {
            assert_eq!(parse(&prefix[..i]), "");
        }
        assert_eq!(parse(&[&prefix[..], &["café", "STOP", "private"]].concat()), "café");
        assert_eq!(parse(&[" to=user", "<|message|>", "café", "<|eom|>", "private"]), "café");
        // A quoted end marker and user header inside a private message.
        assert_eq!(parse(&[
            " to=self", "<|message|>", "<|", "eom|>", "<|start|>", "assistant", " to=user", "<|message|>", "private",
        ]), "");
        assert_eq!(parse(&[" to=user", "<|", "message|>", "private"]), "");
        assert_eq!(parse(&[" to=user", "<|message|>", "café", "<|", "eom|>", "café"]), "café<|eom|>café");
    }

    #[test]
    fn parses_qwen_xml_and_json_tool_calls() {
        let mut seq = 0u64;
        let mut next_id = || {
            seq += 1;
            format!("toolu_{seq}")
        };
        let xml = "\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n";
        let calls = parse_tool_call_body(xml, &mut next_id);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        let args: Value = serde_json::from_str(&calls[0].arguments_json).unwrap();
        assert_eq!(args["city"], "Paris");
        assert_eq!(args["days"], 3);

        let js = r#"{"name": "run_cmd", "arguments": {"cmd": "ls -la"}}"#;
        let calls2 = parse_tool_call_body(js, &mut next_id);
        assert_eq!(calls2.len(), 1);
        assert_eq!(calls2[0].name, "run_cmd");
        let args2: Value = serde_json::from_str(&calls2[0].arguments_json).unwrap();
        assert_eq!(args2["cmd"], "ls -la");
    }

    #[test]
    fn stream_parser_splits_thinking_text_tool_calls_and_stops() {
        let mut p = StreamParser::new("7".into(), vec!["STOP!".into()], Some("</think>"), Some(TemplateKind::Qwen4));
        let mut out = Vec::new();
        // Feed piece by piece across tag boundaries to test partial tag holdback.
        p.pending_text.push_str("step 1</thi");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("nk>Hello <tool_ca");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("ll><function=add><parameter=a>2</parameter><parameter=b>3</parameter></function></tool_call>done ST");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("OP!ignored tail");
        assert!(p.drain(false, &mut out));
        assert_eq!(p.matched_stop.as_deref(), Some("STOP!"));

        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert_eq!(think, "step 1");
        assert_eq!(text, "Hello done ");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "add");
        let args: Value = serde_json::from_str(&tools[0].arguments_json).unwrap();
        assert_eq!(args["a"], 2);
        assert_eq!(args["b"], 3);
    }

    #[test]
    fn stream_parser_handles_mistral_think_thought_and_tool_calls() {
        // 1. Mistral [THINK]...[/THINK] + [TOOL_CALLS][{...}, {...}] across chunk boundaries
        let mut p = StreamParser::new("9".into(), Vec::new(), None, Some(TemplateKind::Mistral));
        let mut out = Vec::new();
        p.pending_text.push_str("[THI");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("NK]plan A[/TH");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str("INK]Calling [TOOL_CA");
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str(r#"LLS][{"name":"search","arguments":{"q":"rust [brackets]"}},{"name":"read","arguments":{"p":"a.rs"}}]"#);
        assert!(!p.drain(false, &mut out));
        p.pending_text.push_str(" <thought>re-check</thought>ok");
        assert!(!p.drain(true, &mut out));

        let mut think = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();
        collect_chunks(&out, &mut think, &mut text, &mut tools);
        assert_eq!(think, "plan Are-check");
        assert_eq!(text, "Calling  ok");
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0].name, "search");
        assert_eq!(serde_json::from_str::<Value>(&tools[0].arguments_json).unwrap()["q"], "rust [brackets]");
        assert_eq!(tools[1].name, "read");

        // 2. Mistral v11 [TOOL_CALLS]name[ARGS]{...}
        let mut p2 = StreamParser::new("10".into(), Vec::new(), None, Some(TemplateKind::Mistral));
        let mut out2 = Vec::new();
        p2.pending_text.push_str(r#"[TOOL_CALLS]calc[ARGS]{"expr":"6*7"}done"#);
        assert!(!p2.drain(true, &mut out2));
        let mut think2 = String::new();
        let mut text2 = String::new();
        let mut tools2 = Vec::new();
        collect_chunks(&out2, &mut think2, &mut text2, &mut tools2);
        assert_eq!(text2, "done");
        assert_eq!(tools2.len(), 1);
        assert_eq!(tools2[0].name, "calc");
        assert_eq!(serde_json::from_str::<Value>(&tools2[0].arguments_json).unwrap()["expr"], "6*7");
    }

    #[test]
    fn parses_tool_choice_response_format_and_cache_usage() {
        assert_eq!(parse_openai_tool_choice(Some(&json!("none"))), ToolChoice::None);
        assert_eq!(parse_openai_tool_choice(Some(&json!("required"))), ToolChoice::Required);
        assert_eq!(
            parse_openai_tool_choice(Some(&json!({"type": "function", "function": {"name": "foo"}}))),
            ToolChoice::Named("foo".into())
        );
        assert_eq!(parse_anthropic_tool_choice(Some(&json!({"type": "any"}))), ToolChoice::Required);
        assert_eq!(
            parse_anthropic_tool_choice(Some(&json!({"type": "tool", "name": "bar"}))),
            ToolChoice::Named("bar".into())
        );
        assert_eq!(
            parse_response_format(Some(&json!({"type": "json_object"}))),
            ResponseFormat::JsonObject
        );

        let u_miss_cc = anthropic_usage_json(100, 0, 12, true, true);
        assert_eq!(u_miss_cc["input_tokens"], 1);
        assert_eq!(u_miss_cc["cache_creation_input_tokens"], 99);
        assert_eq!(u_miss_cc["cache_read_input_tokens"], 0);

        let u_hit = anthropic_usage_json(120, 80, 10, true, true);
        assert_eq!(u_hit["input_tokens"], 40);
        assert_eq!(u_hit["cache_creation_input_tokens"], 0);
        assert_eq!(u_hit["cache_read_input_tokens"], 80);

        let oai = openai_usage_json(120, 80, 10);
        assert_eq!(oai["prompt_tokens"], 120);
        assert_eq!(oai["prompt_tokens_details"]["cached_tokens"], 80);
    }

    #[test]
    fn parses_anthropic_multi_block_history_with_tool_results() {
        let body = json!({
            "system": [{"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "What is 2+2?"}]},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "call calc"},
                    {"type": "tool_use", "id": "toolu_1", "name": "calc", "input": {"expr": "2+2"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "4"},
                    {"type": "text", "text": "Now answer."}
                ]}
            ]
        });
        assert!(anthropic_has_cache_control(&body));
        let msgs = parse_anthropic_messages(&body).unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "Be concise.");
        assert_eq!(msgs[2].role, "assistant");
        assert_eq!(msgs[2].reasoning, "call calc");
        assert_eq!(msgs[2].tool_calls.len(), 1);
        assert_eq!(msgs[3].role, "tool");
        assert_eq!(msgs[3].content, "4");
        assert_eq!(msgs[4].role, "user");
        assert_eq!(msgs[4].content, "Now answer.");
    }

    #[test]
    fn resolves_openai_and_anthropic_reasoning_efforts() {
        assert_eq!(resolve_openai_effort(&json!({}), "high"), "high");
        assert_eq!(resolve_openai_effort(&json!({"reasoning_effort": "low"}), "high"), "low");
        assert_eq!(resolve_openai_effort(&json!({"reasoning_effort": "none"}), "high"), "off");
        assert_eq!(resolve_openai_effort(&json!({"reasoning": {"effort": "xhigh"}}), "high"), "xhigh");
        assert_eq!(resolve_openai_effort(&json!({"enable_thinking": false}), "high"), "off");
        assert_eq!(
            resolve_openai_effort(&json!({"chat_template_kwargs": {"enable_thinking": false}}), "high"),
            "off"
        );
        assert_eq!(
            resolve_anthropic_effort(&json!({"thinking": {"type": "disabled"}}), "high"),
            "off"
        );
        assert_eq!(
            resolve_anthropic_effort(&json!({"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}}), "high"),
            "low"
        );
    }

    #[test]
    fn model_card_advertises_graded_think_efforts() {
        let on = build_model_card("m", 0, 32768, true, "high");
        assert_eq!(on["supports_reasoning"], json!(true));
        assert_eq!(on["supports_thinking_type"], json!("both"));
        assert_eq!(
            on["think_efforts"],
            json!({
                "support": true,
                "valid_efforts": ["low", "medium", "high", "xhigh"],
                "default_effort": "high"
            })
        );

        let off_default = build_model_card("m", 0, 32768, true, "off");
        assert_eq!(off_default["think_efforts"]["support"], json!(true));
        assert!(off_default["think_efforts"].get("default_effort").is_none());

        let no = build_model_card("m", 0, 32768, false, "high");
        assert_eq!(no["supports_reasoning"], json!(false));
        assert_eq!(no["supports_thinking_type"], json!("no"));
        assert_eq!(no["vision"], json!(false));
        assert_eq!(no["input_modalities"], json!(["text"]));
        assert!(no.get("think_efforts").is_none());
    }

    #[test]
    fn openai_and_anthropic_preserve_thinking_parts_and_deterministic_image_placeholders() {
        let body = json!({
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this screenshot?"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                    ]
                },
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "image is omitted"},
                        {"type": "text", "text": "I cannot see images."}
                    ]
                }
            ]
        });
        let msgs = parse_openai_messages(&body).unwrap();
        assert_eq!(msgs.len(), 2);
        assert!(msgs[0].content.contains("What is in this screenshot?"));
        assert!(msgs[0].content.contains("[image omitted: inferrax is running in text-only mode]"));
        assert_eq!(msgs[1].reasoning, "image is omitted");
        assert_eq!(msgs[1].content, "I cannot see images.");

        // Same placeholder deterministically across Anthropic messages too:
        let anth = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}},
                    {"type": "text", "text": "Describe."}
                ]
            }]
        });
        let amsgs = parse_anthropic_messages(&anth).unwrap();
        assert_eq!(
            amsgs[0].content,
            "[image omitted: inferrax is running in text-only mode]\nDescribe."
        );

        // Plain-text array parts preserve trailing newlines verbatim, while audio/video/document
        // parts normalize deterministically across OpenAI and Anthropic formats.
        assert_eq!(
            extract_text_content(Some(&json!([{"type": "text", "text": "line1\n"}]))),
            "line1\n"
        );
        let oai_mm = extract_text_content(Some(&json!([
            {"type": "text", "text": "Check these:"},
            {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
            {"type": "video_url", "video_url": {"url": "https://example.com/a.mp4"}},
            {"type": "file", "file": {"file_data": "PDF..."}},
            {"type": "text", "text": "Thanks."}
        ])));
        assert_eq!(
            oai_mm,
            "Check these:\n\
             [audio omitted: inferrax is running in text-only mode]\n\
             [video omitted: inferrax is running in text-only mode]\n\
             [document omitted: inferrax is running in text-only mode]\n\
             Thanks."
        );
        let anth_mm = parse_anthropic_messages(&json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Check these:"},
                    {"type": "audio", "source": {"type": "base64", "data": "AA=="}},
                    {"type": "video", "source": {"type": "base64", "data": "BB=="}},
                    {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "CC=="}},
                    {"type": "text", "text": "Thanks."}
                ]
            }]
        }))
        .unwrap();
        assert_eq!(anth_mm[0].content, oai_mm);
    }

    #[test]
    fn multimodal_image_extraction_and_vision_card() {
        let card = build_model_card_with_vision("qwen4", 0, 32768, true, "high", true);
        assert_eq!(card["vision"], json!(true));
        assert_eq!(card["multimodal"], json!(true));
        assert_eq!(card["input_modalities"], json!(["text", "image"]));
        assert_eq!(card["capabilities"]["vision"], json!(true));
        assert_eq!(card["capabilities"]["image"], json!(true));

        let oai = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,SGVsbG8="}},
                    {"type": "text", "text": "What is this?"}
                ]
            }]
        });
        let (msgs, imgs) = parse_openai_messages_with_images(&oai, true).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0], b"Hello");
        assert!(msgs[0].content.contains("\u{E000}IMG_0\u{E001}"));
        assert!(msgs[0].content.contains("What is this?"));

        let anth = json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "V29ybGQ="}},
                    {"type": "text", "text": "Describe."}
                ]
            }]
        });
        let (amsgs, aimgs) = parse_anthropic_messages_with_images(&anth, true).unwrap();
        assert_eq!(aimgs.len(), 1);
        assert_eq!(aimgs[0], b"World");
        assert!(amsgs[0].content.contains("\u{E000}IMG_0\u{E001}"));

        // Remote http(s) URLs return a clear validation error.
        let remote = json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            }]
        });
        assert!(parse_openai_messages_with_images(&remote, true).unwrap_err().contains("remote http(s)"));
    }
}
