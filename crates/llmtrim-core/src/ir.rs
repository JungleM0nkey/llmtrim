//! Neutral request/response model.
//!
//! JSON is the source of truth: a [`Request`] wraps the original provider body as
//! a [`serde_json::Value`], and stage mutations are applied at JSON-pointer
//! addresses. Any field a stage does not touch is reproduced byte-for-byte on
//! serialization — lossless passthrough by construction, which is stronger than a
//! typed struct with a `#[serde(flatten)]` catch-all (no field can be silently
//! re-typed or dropped).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::str::FromStr;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::session::{BlockProvenance, RouteContext};

/// The closed LLM provider a request targets. llmtrim is API-only and
/// provider-agnostic; each kind has its own wire shape and tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderKind {
    OpenAi,
    Anthropic,
    Google,
}

impl ProviderKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ProviderKind::OpenAi => "openai",
            ProviderKind::Anthropic => "anthropic",
            ProviderKind::Google => "google",
        }
    }
}

impl FromStr for ProviderKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "openai" | "oai" | "gpt" => Ok(ProviderKind::OpenAi),
            "anthropic" | "claude" => Ok(ProviderKind::Anthropic),
            "google" | "gemini" | "googleai" => Ok(ProviderKind::Google),
            other => bail!("unknown provider '{other}' (expected openai|anthropic|google)"),
        }
    }
}

/// Lightweight transactional undo log for [`Request`] during gated stage execution.
///
/// Most content stages only mutate a handful of strings via [`Request::set`]; recording
/// `(pointer, old_value)` lets the pipeline roll back or detect no-op stages in O(mutated blocks)
/// with zero full-request `serde_json::Value` clones. Only stages that call [`Request::raw_mut`]
/// lazily fall back to a full `Value` backup.
#[derive(Debug, Clone)]
struct RequestTx {
    undo: Vec<(String, Value)>,
    full_backup: Option<Value>,
    block_provenance_backup: BTreeMap<(usize, u32), BlockProvenance>,
    dedup_exempt_backup: HashSet<String>,
    touched_raw_mut: bool,
    touched_tools: bool,
}

/// A provider request body. `raw` is the source of truth for serialization.
#[derive(Debug, Clone)]
pub struct Request {
    kind: ProviderKind,
    raw: Value,
    /// Out-of-band model id for providers that don't carry it in the body (Gemini puts the
    /// model in the URL path). Never serialized — `to_json_string` emits only `raw`.
    model_hint: Option<String>,
    /// Opaque, request-local recovery handles keyed by content pointer. Never serialized.
    recovery_hints: BTreeMap<String, String>,
    /// Command globs that skip tool-output windowing for this request. Never serialized.
    toolout_passthrough: Vec<String>,
    /// Start index of the uncompressed `LiveTail` (`0..k` is `FrozenPrefix`). Never serialized.
    live_tail_start: Option<usize>,
    /// Prior-turn per-block compression provenance from `memo::inspect_prefix`. Never serialized.
    prior_provenance: BTreeMap<(usize, u32), BlockProvenance>,
    /// Current-turn per-block provenance recorded by stages (`dedup_delta`, `skeleton`, etc.).
    block_provenance: BTreeMap<(usize, u32), BlockProvenance>,
    /// Pointers escalated to verbatim by `dedup_delta` anti-deadlock guards (exempt from
    /// downstream `ccr` / `skeleton` / `toolout` for this turn). Never serialized.
    dedup_exempt_pointers: HashSet<String>,
    /// Treat compact shell outputs under `rtk_passthrough_max_tokens` as `PreCompactedShell`
    /// (handles Claude Code `PreToolUse` `rtk` hooks that rewrite commands transparently).
    assume_rtk_shell: bool,
    rtk_passthrough_max_tokens: usize,
    /// Effective downstream route & capability context supplied by stateful hosts. Never serialized.
    route_context: RouteContext,
    /// Optional precomputed context occupancy (`estimated_total_tokens / context_window`).
    /// Never serialized.
    context_occupancy: Option<f32>,
    /// Active pipeline stage transaction, if any. Never serialized.
    tx: Option<RequestTx>,
}

impl Request {
    /// Parse a request body string.
    pub fn parse(kind: ProviderKind, body: &str) -> Result<Self> {
        let raw: Value = serde_json::from_str(body).context("request body is not valid JSON")?;
        Ok(Self::from_value(kind, raw))
    }

    /// Build a request from an already-parsed value (avoids a re-parse).
    pub fn from_value(kind: ProviderKind, raw: Value) -> Self {
        Self {
            kind,
            raw,
            model_hint: None,
            recovery_hints: BTreeMap::new(),
            toolout_passthrough: Vec::new(),
            live_tail_start: None,
            prior_provenance: BTreeMap::new(),
            block_provenance: BTreeMap::new(),
            dedup_exempt_pointers: HashSet::new(),
            assume_rtk_shell: false,
            rtk_passthrough_max_tokens: 1200,
            route_context: RouteContext::default(),
            context_occupancy: None,
            tx: None,
        }
    }

    pub fn kind(&self) -> ProviderKind {
        self.kind
    }

    /// Record an out-of-band model id (e.g. Gemini's, which lives in the URL path, not the
    /// body). Never affects serialization; only [`Request::model_id`] reads it.
    pub fn set_model_hint(&mut self, model: Option<&str>) {
        self.model_hint = model.map(str::to_string);
    }

    pub(crate) fn set_recovery_hints(&mut self, hints: BTreeMap<String, String>) {
        self.recovery_hints = hints;
    }

    pub(crate) fn recovery_hint(&self, pointer: &str) -> Option<&str> {
        self.recovery_hints.get(pointer).map(String::as_str)
    }

    pub(crate) fn set_toolout_passthrough(&mut self, patterns: Vec<String>) {
        self.toolout_passthrough = patterns;
    }

    pub(crate) fn toolout_passthrough(&self) -> &[String] {
        &self.toolout_passthrough
    }

    pub fn set_live_tail_start(&mut self, start: Option<usize>) {
        self.live_tail_start = start;
    }

    pub fn live_tail_start(&self) -> Option<usize> {
        self.live_tail_start
    }

    pub fn set_prior_provenance(&mut self, prov: BTreeMap<(usize, u32), BlockProvenance>) {
        self.prior_provenance = prov;
    }

    pub fn prior_provenance(&self, msg_index: usize, block_idx: u32) -> Option<BlockProvenance> {
        self.prior_provenance.get(&(msg_index, block_idx)).copied()
    }

    pub fn record_block_provenance(
        &mut self,
        msg_index: usize,
        block_idx: u32,
        prov: BlockProvenance,
    ) {
        self.block_provenance.insert((msg_index, block_idx), prov);
    }

    pub fn block_provenance(&self) -> &BTreeMap<(usize, u32), BlockProvenance> {
        &self.block_provenance
    }

    pub fn mark_dedup_exempt(&mut self, pointer: impl Into<String>) {
        self.dedup_exempt_pointers.insert(pointer.into());
    }

    pub fn is_dedup_exempt(&self, pointer: &str) -> bool {
        self.dedup_exempt_pointers.contains(pointer)
    }

    pub fn set_rtk_passthrough(&mut self, assume_rtk_shell: bool, max_tokens: usize) {
        self.assume_rtk_shell = assume_rtk_shell;
        self.rtk_passthrough_max_tokens = max_tokens;
    }

    pub fn assume_rtk_shell(&self) -> bool {
        self.assume_rtk_shell
    }

    pub fn rtk_passthrough_max_tokens(&self) -> usize {
        self.rtk_passthrough_max_tokens
    }

    pub fn set_route_context(&mut self, route_context: RouteContext) {
        self.route_context = route_context;
    }

    pub fn route_context(&self) -> &RouteContext {
        &self.route_context
    }

    pub fn set_context_occupancy(&mut self, occupancy: Option<f32>) {
        self.context_occupancy = occupancy;
    }

    pub fn context_occupancy(&self) -> Option<f32> {
        self.context_occupancy
    }

    /// The request's model id: the body's `model` field if present, else the out-of-band hint.
    /// `None` when neither is set.
    pub fn model_id(&self) -> Option<&str> {
        self.raw
            .get("model")
            .and_then(Value::as_str)
            .or(self.model_hint.as_deref())
    }

    pub fn raw(&self) -> &Value {
        &self.raw
    }

    /// Consume this request and return its underlying JSON [`Value`] without cloning.
    pub fn into_value(self) -> Value {
        self.raw
    }

    pub fn raw_mut(&mut self) -> &mut Value {
        if let Some(tx) = self.tx.as_mut() {
            if tx.full_backup.is_none() {
                // `set()` calls earlier in this transaction already mutated `raw`; fold their
                // undo log into a true pre-stage backup before taking the mutable reference.
                let mut backup = self.raw.clone();
                for (ptr, old_val) in tx.undo.iter().rev() {
                    if let Some(slot) = backup.pointer_mut(ptr) {
                        *slot = old_val.clone();
                    }
                }
                tx.full_backup = Some(backup);
                tx.undo.clear();
            }
            tx.touched_raw_mut = true;
            tx.touched_tools = true;
        }
        &mut self.raw
    }

    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(&self.raw).context("failed to serialize request")
    }

    /// Read a string at a JSON pointer (RFC 6901), e.g. `/messages/0/content`.
    pub fn get_str(&self, pointer: &str) -> Option<&str> {
        self.raw.pointer(pointer).and_then(Value::as_str)
    }

    /// Mutate the top-level `tools` array in place without triggering a full-request backup
    /// clone of `messages[]` inside an active transaction.
    pub fn mutate_tools(&mut self, f: impl FnOnce(&mut Value)) {
        if self.raw.get("tools").is_none() {
            return;
        }
        if let Some(tx) = self.tx.as_mut() {
            tx.touched_tools = true;
            if tx.full_backup.is_none()
                && let Some(old_tools) = self.raw.get("tools").cloned()
            {
                tx.undo.push(("/tools".to_string(), old_tools));
            }
        }
        if let Some(tools) = self.raw.get_mut("tools") {
            f(tools);
        }
    }

    /// Replace the value at a JSON pointer. Returns `false` if the pointer is absent.
    pub fn set(&mut self, pointer: &str, value: Value) -> bool {
        match self.raw.pointer_mut(pointer) {
            Some(slot) => {
                if *slot == value {
                    return true;
                }
                let prev = std::mem::replace(slot, value);
                if let Some(tx) = self.tx.as_mut() {
                    if pointer == "/tools" || pointer.starts_with("/tools/") {
                        tx.touched_tools = true;
                    }
                    if tx.full_backup.is_none() {
                        tx.undo.push((pointer.to_string(), prev));
                    }
                }
                true
            }
            None => false,
        }
    }

    pub(crate) fn begin_tx(&mut self) {
        self.tx = Some(RequestTx {
            undo: Vec::new(),
            full_backup: None,
            block_provenance_backup: self.block_provenance.clone(),
            dedup_exempt_backup: self.dedup_exempt_pointers.clone(),
            touched_raw_mut: false,
            touched_tools: false,
        });
    }

    pub(crate) fn tx_mutated(&self) -> bool {
        let Some(tx) = self.tx.as_ref() else {
            return false;
        };
        if !tx.touched_raw_mut {
            return !tx.undo.is_empty();
        }
        match tx.full_backup.as_ref() {
            Some(backup) => self.raw != *backup,
            None => true,
        }
    }

    pub(crate) fn tx_tools_unchanged(&self) -> bool {
        let Some(tx) = self.tx.as_ref() else {
            return true;
        };
        if !tx.touched_tools {
            return true;
        }
        match tx.full_backup.as_ref() {
            Some(backup) => self.raw.get("tools") == backup.get("tools"),
            None => false,
        }
    }

    /// Temporarily view this request in its pre-transaction state without cloning the full body
    /// (replays the small `set()` undo log back and forth when `raw_mut()` was never called).
    pub(crate) fn with_tx_pre_stage<R>(&mut self, f: impl FnOnce(&Request) -> R) -> R {
        let Some(mut tx) = self.tx.take() else {
            return f(self);
        };
        if let Some(mut backup) = tx.full_backup.take() {
            std::mem::swap(&mut self.raw, &mut backup);
            let res = f(self);
            std::mem::swap(&mut self.raw, &mut backup);
            tx.full_backup = Some(backup);
            self.tx = Some(tx);
            return res;
        }
        let mut redo: Vec<(String, Value)> = Vec::with_capacity(tx.undo.len());
        for (ptr, old_val) in tx.undo.iter().rev() {
            if let Some(slot) = self.raw.pointer_mut(ptr) {
                let post_val = std::mem::replace(slot, old_val.clone());
                redo.push((ptr.clone(), post_val));
            }
        }
        let res = f(self);
        for (ptr, post_val) in redo.into_iter().rev() {
            if let Some(slot) = self.raw.pointer_mut(&ptr) {
                *slot = post_val;
            }
        }
        self.tx = Some(tx);
        res
    }

    pub(crate) fn rollback_tx(&mut self) {
        let Some(tx) = self.tx.take() else {
            return;
        };
        if let Some(backup) = tx.full_backup {
            self.raw = backup;
        } else {
            for (ptr, old_val) in tx.undo.into_iter().rev() {
                if let Some(slot) = self.raw.pointer_mut(&ptr) {
                    *slot = old_val;
                }
            }
        }
        self.block_provenance = tx.block_provenance_backup;
        self.dedup_exempt_pointers = tx.dedup_exempt_backup;
    }

    pub(crate) fn commit_tx(&mut self) {
        self.tx = None;
    }
}

/// A provider response body (source of truth = `raw`), used for rehydration.
#[derive(Debug, Clone)]
pub struct Response {
    kind: ProviderKind,
    raw: Value,
}

impl Response {
    pub fn parse(kind: ProviderKind, body: &str) -> Result<Self> {
        let raw: Value = serde_json::from_str(body).context("response body is not valid JSON")?;
        Ok(Self { kind, raw })
    }

    pub fn kind(&self) -> ProviderKind {
        self.kind
    }

    pub fn raw(&self) -> &Value {
        &self.raw
    }

    /// Consume this request and return its underlying JSON [`Value`] without cloning.
    pub fn into_value(self) -> Value {
        self.raw
    }

    pub fn raw_mut(&mut self) -> &mut Value {
        &mut self.raw
    }

    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string(&self.raw).context("failed to serialize response")
    }
}

/// Normalized target identity for read-only tool calls across Anthropic, OpenAI Chat,
/// OpenAI Responses, and Gemini wire shapes.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TargetKey {
    FileRead {
        canonical_path: String,
        offset: Option<u32>,
        limit: Option<u32>,
    },
    IdempotentTool {
        tool_name: String,
        canonical_args_hash: u64,
    },
}

/// Origin classification for a `tool_result` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OriginClass {
    /// Result of an llmtrim recall or schema-describe invocation (matched strictly by trusted
    /// originating tool call/command — never by untrusted output text). Exempt from `dedup_delta`,
    /// `ccr`, and lossy `toolout`.
    InternalRecall,
    /// Shell output pre-compacted by `rtk` (explicit `rtk` command/pipe or compact shell result
    /// under `assume_rtk_shell`). Exempt from lossy middle-clipping in `toolout`, eligible for
    /// exact-match dedup.
    PreCompactedShell,
    Normal,
}

/// Metadata extracted from an assistant tool invocation (`tool_use`, `tool_calls`, `function_call`,
/// or Gemini `functionCall`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolInvocation {
    pub call_id: String,
    pub tool_name: String,
    pub turn_index: usize,
    pub command: Option<String>,
    pub target_key: Option<TargetKey>,
    pub edit_target_path: Option<String>,
    pub is_shell: bool,
    pub is_internal_recall: bool,
    pub is_explicit_rtk: bool,
}

/// One tool-result string leaf correlated with its originating [`ToolInvocation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResultRecord {
    pub pointer: String,
    pub turn_index: usize,
    pub block_index: u32,
    pub call_id: Option<String>,
    pub is_error: bool,
    pub invocation: Option<ToolInvocation>,
}

/// Request-scoped index correlating tool results with their originating assistant invocations
/// across Anthropic, OpenAI Chat, OpenAI Responses, and Gemini wire shapes.
#[derive(Debug, Clone, Default)]
pub struct ToolInvocationIndex {
    results: Vec<ToolResultRecord>,
    by_pointer: HashMap<String, usize>,
}

impl ToolInvocationIndex {
    pub fn from_request(req: &Request) -> Self {
        Self::from_value(req.raw())
    }

    pub fn from_value(raw: &Value) -> Self {
        let mut by_id: HashMap<String, ToolInvocation> = HashMap::new();
        let mut gemini_queue: HashMap<String, Vec<ToolInvocation>> = HashMap::new();
        let mut results: Vec<ToolResultRecord> = Vec::new();

        if let Some(messages) = raw.get("messages").and_then(Value::as_array) {
            for (turn_idx, msg) in messages.iter().enumerate() {
                // OpenAI Chat: assistant `tool_calls[]`
                if let Some(tool_calls) = msg.get("tool_calls").and_then(Value::as_array) {
                    for tc in tool_calls {
                        let Some(id) = tc.get("id").and_then(Value::as_str) else {
                            continue;
                        };
                        let func = tc.get("function").unwrap_or(tc);
                        let name = func.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = parse_args_value(func.get("arguments"));
                        let inv = build_invocation(id, name, turn_idx, args.as_ref());
                        by_id.insert(id.to_string(), inv);
                    }
                }
                // OpenAI Chat: `role == "tool"` result
                if msg.get("role").and_then(Value::as_str) == Some("tool") {
                    let call_id = msg
                        .get("tool_call_id")
                        .and_then(Value::as_str)
                        .map(str::to_string);
                    let inv = call_id.as_deref().and_then(|id| by_id.get(id).cloned());
                    let is_error = msg
                        .get("is_error")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                        || msg
                            .get("content")
                            .and_then(Value::as_str)
                            .is_some_and(looks_like_tool_error);
                    if msg.get("content").and_then(Value::as_str).is_some() {
                        results.push(ToolResultRecord {
                            pointer: format!("/messages/{turn_idx}/content"),
                            turn_index: turn_idx,
                            block_index: 0,
                            call_id,
                            is_error,
                            invocation: inv,
                        });
                    }
                }
                // Anthropic: `content[]` array carrying `tool_use` and `tool_result` blocks
                if let Some(blocks) = msg.get("content").and_then(Value::as_array) {
                    for (block_idx, block) in blocks.iter().enumerate() {
                        match block.get("type").and_then(Value::as_str) {
                            Some("tool_use") => {
                                let Some(id) = block.get("id").and_then(Value::as_str) else {
                                    continue;
                                };
                                let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                                let inv = build_invocation(id, name, turn_idx, block.get("input"));
                                by_id.insert(id.to_string(), inv);
                            }
                            Some("tool_result") => {
                                let call_id = block
                                    .get("tool_use_id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string);
                                let inv = call_id.as_deref().and_then(|id| by_id.get(id).cloned());
                                let is_error = block
                                    .get("is_error")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false);
                                match block.get("content") {
                                    Some(Value::String(_)) => {
                                        results.push(ToolResultRecord {
                                            pointer: format!(
                                                "/messages/{turn_idx}/content/{block_idx}/content"
                                            ),
                                            turn_index: turn_idx,
                                            block_index: block_idx as u32,
                                            call_id,
                                            is_error,
                                            invocation: inv,
                                        });
                                    }
                                    Some(Value::Array(parts)) => {
                                        for (part_idx, part) in parts.iter().enumerate() {
                                            if part.get("type").and_then(Value::as_str)
                                                == Some("text")
                                                && part.get("text").and_then(Value::as_str).is_some()
                                            {
                                                results.push(ToolResultRecord {
                                                    pointer: format!(
                                                        "/messages/{turn_idx}/content/{block_idx}/content/{part_idx}/text"
                                                    ),
                                                    turn_index: turn_idx,
                                                    block_index: block_idx as u32,
                                                    call_id: call_id.clone(),
                                                    is_error,
                                                    invocation: inv.clone(),
                                                });
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
        }

        // OpenAI Responses: `input[]` carrying `function_call` / `function_call_output`
        if let Some(input) = raw.get("input").and_then(Value::as_array) {
            for (turn_idx, item) in input.iter().enumerate() {
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        let Some(id) = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                        else {
                            continue;
                        };
                        let name = item.get("name").and_then(Value::as_str).unwrap_or("");
                        let args = parse_args_value(item.get("arguments"));
                        let inv = build_invocation(id, name, turn_idx, args.as_ref());
                        by_id.insert(id.to_string(), inv);
                    }
                    Some("function_call_output") => {
                        let call_id = item
                            .get("call_id")
                            .or_else(|| item.get("id"))
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let inv = call_id.as_deref().and_then(|id| by_id.get(id).cloned());
                        let is_error = item
                            .get("is_error")
                            .and_then(Value::as_bool)
                            .unwrap_or(false)
                            || item
                                .get("output")
                                .and_then(Value::as_str)
                                .is_some_and(looks_like_tool_error);
                        if item.get("output").and_then(Value::as_str).is_some() {
                            results.push(ToolResultRecord {
                                pointer: format!("/input/{turn_idx}/output"),
                                turn_index: turn_idx,
                                block_index: 0,
                                call_id,
                                is_error,
                                invocation: inv,
                            });
                        }
                    }
                    _ => {}
                }
            }
        }

        // Gemini: `contents[].parts[]` carrying `functionCall` / `functionResponse`
        if let Some(contents) = raw.get("contents").and_then(Value::as_array) {
            for (turn_idx, content) in contents.iter().enumerate() {
                let Some(parts) = content.get("parts").and_then(Value::as_array) else {
                    continue;
                };
                for (part_idx, part) in parts.iter().enumerate() {
                    if let Some(fc) = part.get("functionCall").and_then(Value::as_object) {
                        let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
                        let id = fc
                            .get("id")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                            .unwrap_or_else(|| format!("gemini:{turn_idx}:{part_idx}:{name}"));
                        let inv = build_invocation(&id, name, turn_idx, fc.get("args"));
                        if fc.get("id").is_some() {
                            by_id.insert(id, inv.clone());
                        }
                        gemini_queue
                            .entry(name.to_string())
                            .or_default()
                            .push(inv);
                    }
                    if let Some(fr) = part.get("functionResponse").and_then(Value::as_object) {
                        let name = fr.get("name").and_then(Value::as_str).unwrap_or("");
                        let explicit_id = fr.get("id").and_then(Value::as_str);
                        let inv = explicit_id
                            .and_then(|id| by_id.get(id).cloned())
                            .or_else(|| {
                                gemini_queue.get_mut(name).and_then(|q| {
                                    if q.is_empty() {
                                        None
                                    } else {
                                        Some(q.remove(0))
                                    }
                                })
                            });
                        let call_id = explicit_id
                            .map(str::to_string)
                            .or_else(|| inv.as_ref().map(|i| i.call_id.clone()));
                        let response = fr.get("response");
                        let is_error = response
                            .and_then(|r| r.get("error"))
                            .is_some_and(|e| !e.is_null());
                        for key in ["output", "result", "content", "text"] {
                            if response
                                .and_then(|r| r.get(key))
                                .and_then(Value::as_str)
                                .is_some()
                            {
                                results.push(ToolResultRecord {
                                    pointer: format!(
                                        "/contents/{turn_idx}/parts/{part_idx}/functionResponse/response/{key}"
                                    ),
                                    turn_index: turn_idx,
                                    block_index: part_idx as u32,
                                    call_id: call_id.clone(),
                                    is_error,
                                    invocation: inv.clone(),
                                });
                                break;
                            }
                        }
                    }
                }
            }
        }

        let by_pointer = results
            .iter()
            .enumerate()
            .map(|(idx, r)| (r.pointer.clone(), idx))
            .collect();
        Self {
            results,
            by_pointer,
        }
    }

    pub fn results(&self) -> &[ToolResultRecord] {
        &self.results
    }

    pub fn result_for_pointer(&self, pointer: &str) -> Option<&ToolResultRecord> {
        self.by_pointer
            .get(pointer)
            .and_then(|&idx| self.results.get(idx))
    }

    /// Classify the origin of a tool result at `pointer`.
    ///
    /// Security invariant: `OriginClass::InternalRecall` is determined **strictly** from the
    /// originating assistant tool call/command, never from untrusted output text such as
    /// `LLMTRIM_KEEP:`.
    pub fn origin_class(
        &self,
        pointer: &str,
        result_text: &str,
        assume_rtk_shell: bool,
        rtk_passthrough_max_tokens: usize,
    ) -> OriginClass {
        let Some(rec) = self.result_for_pointer(pointer) else {
            return OriginClass::Normal;
        };
        let Some(inv) = rec.invocation.as_ref() else {
            return OriginClass::Normal;
        };
        if inv.is_internal_recall {
            return OriginClass::InternalRecall;
        }
        if inv.is_explicit_rtk {
            return OriginClass::PreCompactedShell;
        }
        if inv.is_shell
            && assume_rtk_shell
            && estimate_tokens_fast(result_text) <= rtk_passthrough_max_tokens
        {
            return OriginClass::PreCompactedShell;
        }
        OriginClass::Normal
    }

    /// True if any failed edit (`Edit`/`MultiEdit`/`Write`/`str_replace_editor`/`apply_patch`)
    /// or failed shell command referencing `canonical_path` occurred strictly after `after_turn`
    /// and before `before_turn`.
    pub fn has_failed_edit_between(
        &self,
        canonical_path: &str,
        after_turn: usize,
        before_turn: usize,
    ) -> bool {
        let basename = canonical_path
            .rsplit('/')
            .next()
            .unwrap_or(canonical_path);
        self.results.iter().any(|rec| {
            if !rec.is_error || rec.turn_index <= after_turn || rec.turn_index >= before_turn {
                return false;
            }
            let Some(inv) = rec.invocation.as_ref() else {
                return false;
            };
            if let Some(edit_path) = inv.edit_target_path.as_deref()
                && edit_path == canonical_path
            {
                return true;
            }
            if inv.is_shell
                && let Some(cmd) = inv.command.as_deref()
            {
                let norm_cmd = cmd.replace('\\', "/");
                return norm_cmd.contains(canonical_path)
                    || (!basename.is_empty() && norm_cmd.contains(basename));
            }
            false
        })
    }
}

/// Normalize a file path across Unix/Windows separators and redundant `./` segments.
pub fn canonicalize_path(path: &str) -> String {
    let replaced = path.trim().replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    let leading_slash = replaced.starts_with('/');
    for seg in replaced.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        parts.push(seg);
    }
    let mut out = if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    };
    // Lowercase Windows drive letter (`C:/...` -> `c:/...`) for consistent matching.
    let bytes = out.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_uppercase() && bytes[1] == b':' {
        out.replace_range(0..1, &(bytes[0] as char).to_ascii_lowercase().to_string());
    }
    out
}

fn estimate_tokens_fast(text: &str) -> usize {
    // Matches llmtrim-core's ~4 chars/token fast estimate without requiring a BPE pass.
    text.len().div_ceil(4)
}

fn parse_args_value(v: Option<&Value>) -> Option<Value> {
    match v? {
        Value::String(s) => serde_json::from_str::<Value>(s).ok(),
        other => Some(other.clone()),
    }
}

fn looks_like_tool_error(s: &str) -> bool {
    let trimmed = s.trim_start();
    trimmed.starts_with("Error:")
        || trimmed.starts_with("error:")
        || trimmed.starts_with("Failed to edit")
        || trimmed.starts_with("old_string not found")
        || trimmed.starts_with("File has not been read yet")
}

fn is_shell_tool_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "bash"
            | "shell"
            | "powershell"
            | "pwsh"
            | "run_command"
            | "execute_command"
            | "terminal"
            | "exec_command"
            | "local_shell"
    )
}

fn is_internal_recall_tool_name(name: &str) -> bool {
    matches!(
        name,
        "llmtrim_recall_query"
            | "mcp__llmtrim__llmtrim_recall_query"
            | "llmtrim_tool_describe"
            | "mcp__llmtrim__llmtrim_tool_describe"
    )
}

fn is_file_read_tool_name(name: &str) -> bool {
    matches!(
        name,
        "Read"
            | "read_file"
            | "view_file"
            | "mcp__filesystem__read_file"
            | "read"
            | "ReadFile"
    )
}

fn is_edit_tool_name(name: &str) -> bool {
    matches!(
        name,
        "Edit"
            | "MultiEdit"
            | "Write"
            | "str_replace_editor"
            | "apply_patch"
            | "edit_file"
            | "write_file"
            | "replace_file_content"
            | "multi_replace_file_content"
    )
}

fn is_idempotent_query_tool(name: &str) -> bool {
    matches!(
        name,
        "Glob"
            | "Grep"
            | "grep_search"
            | "find_by_name"
            | "list_dir"
            | "LS"
            | "WebFetch"
    ) || name.starts_with("mcp__")
}

fn command_invokes_llmtrim_recall(cmd: &str) -> bool {
    for segment in split_shell_segments(cmd) {
        let mut words = segment.split_ascii_whitespace().peekable();
        while let Some(w) = words.peek() {
            if w.contains('=') && !w.starts_with('-') {
                words.next();
            } else {
                break;
            }
        }
        let Some(bin) = words.next() else { continue };
        let Some(sub) = words.next() else { continue };
        let bin_name = bin
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(bin)
            .trim_end_matches(".exe");
        if bin_name.eq_ignore_ascii_case("llmtrim") && sub == "recall" {
            return true;
        }
    }
    false
}

fn command_uses_rtk(cmd: &str) -> bool {
    for segment in split_shell_segments(cmd) {
        let mut words = segment.split_ascii_whitespace().peekable();
        while let Some(w) = words.peek() {
            if w.contains('=') && !w.starts_with('-') {
                words.next();
            } else {
                break;
            }
        }
        let Some(bin) = words.next() else { continue };
        let bin_name = bin
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(bin)
            .trim_end_matches(".exe");
        if bin_name.eq_ignore_ascii_case("rtk") {
            return true;
        }
    }
    false
}

fn split_shell_segments(cmd: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = cmd.as_bytes();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'|' | b';' | b'&' | b'\n' => {
                if start < i {
                    out.push(&cmd[start..i]);
                }
                i += 1;
                if i < bytes.len() && (bytes[i] == b'|' || bytes[i] == b'&') {
                    i += 1;
                }
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < cmd.len() {
        out.push(&cmd[start..]);
    }
    out
}

fn extract_path_field(args: &Value) -> Option<&str> {
    for key in [
        "file_path",
        "path",
        "Path",
        "TargetFile",
        "AbsolutePath",
        "filename",
    ] {
        if let Some(s) = args.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return Some(s);
        }
    }
    None
}

fn extract_u32_field(args: &Value, keys: &[&str]) -> Option<u32> {
    for key in keys {
        if let Some(n) = args.get(*key).and_then(Value::as_u64) {
            return u32::try_from(n).ok();
        }
    }
    None
}

fn canonical_json_hash(v: &Value) -> u64 {
    fn hash_val(v: &Value, h: &mut std::collections::hash_map::DefaultHasher) {
        match v {
            Value::Null => 0u8.hash(h),
            Value::Bool(b) => {
                1u8.hash(h);
                b.hash(h);
            }
            Value::Number(n) => {
                2u8.hash(h);
                n.to_string().hash(h);
            }
            Value::String(s) => {
                3u8.hash(h);
                s.len().hash(h);
                s.hash(h);
            }
            Value::Array(arr) => {
                4u8.hash(h);
                arr.len().hash(h);
                for item in arr {
                    hash_val(item, h);
                }
            }
            Value::Object(map) => {
                5u8.hash(h);
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                keys.len().hash(h);
                for k in keys {
                    k.len().hash(h);
                    k.hash(h);
                    hash_val(&map[k], h);
                }
            }
        }
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_val(v, &mut h);
    h.finish()
}

fn build_invocation(
    call_id: &str,
    tool_name: &str,
    turn_index: usize,
    args: Option<&Value>,
) -> ToolInvocation {
    let is_shell = is_shell_tool_name(tool_name);
    let command = if is_shell {
        args.and_then(|a| {
            a.get("command")
                .or_else(|| a.get("CommandLine"))
                .or_else(|| a.get("cmd"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
    } else {
        None
    };

    let is_internal_recall = is_internal_recall_tool_name(tool_name)
        || command.as_deref().is_some_and(command_invokes_llmtrim_recall);
    let is_explicit_rtk = command.as_deref().is_some_and(command_uses_rtk);

    let target_key = if is_internal_recall {
        None
    } else if is_file_read_tool_name(tool_name) {
        args.and_then(|a| extract_path_field(a).map(|p| (a, p)))
            .map(|(a, p)| {
                let offset = extract_u32_field(a, &["offset", "StartLine", "start_line"]);
                let limit = extract_u32_field(a, &["limit", "EndLine", "end_line"]);
                TargetKey::FileRead {
                    canonical_path: canonicalize_path(p),
                    offset,
                    limit,
                }
            })
    } else if is_shell {
        command.as_deref().map(|cmd| TargetKey::IdempotentTool {
            tool_name: "shell".to_string(),
            canonical_args_hash: canonical_json_hash(&Value::String(cmd.trim().to_string())),
        })
    } else if is_idempotent_query_tool(tool_name) && !is_edit_tool_name(tool_name) {
        Some(TargetKey::IdempotentTool {
            tool_name: tool_name.to_string(),
            canonical_args_hash: args.map(canonical_json_hash).unwrap_or(0),
        })
    } else {
        None
    };

    let edit_target_path = if is_edit_tool_name(tool_name) {
        args.and_then(extract_path_field).map(canonicalize_path)
    } else {
        None
    };

    ToolInvocation {
        call_id: call_id.to_string(),
        tool_name: tool_name.to_string(),
        turn_index,
        command,
        target_key,
        edit_target_path,
        is_shell,
        is_internal_recall,
        is_explicit_rtk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_kind_parses_aliases() {
        assert_eq!(
            "openai".parse::<ProviderKind>().unwrap(),
            ProviderKind::OpenAi
        );
        assert_eq!(
            "Claude".parse::<ProviderKind>().unwrap(),
            ProviderKind::Anthropic
        );
        assert!("bogus".parse::<ProviderKind>().is_err());
    }

    #[test]
    fn request_round_trip_is_lossless() {
        let body = r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":7,"unknown_field":{"keep":[1,2,3]}}"#;
        let req = Request::parse(ProviderKind::OpenAi, body).unwrap();
        let out = req.to_json_string().unwrap();
        let a: Value = serde_json::from_str(body).unwrap();
        let b: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(a, b, "unknown fields must survive round-trip");
    }

    #[test]
    fn model_id_prefers_body_then_hint_and_never_serializes() {
        // Body model wins when present (OpenAI/Anthropic).
        let mut req = Request::parse(ProviderKind::OpenAi, r#"{"model":"gpt-4o"}"#).unwrap();
        assert_eq!(req.model_id(), Some("gpt-4o"));
        req.set_model_hint(Some("ignored"));
        assert_eq!(
            req.model_id(),
            Some("gpt-4o"),
            "body model outranks the hint"
        );

        // No body model (Gemini): the out-of-band hint is used, and never serialized.
        let mut g = Request::parse(ProviderKind::Google, r#"{"contents":[]}"#).unwrap();
        assert_eq!(g.model_id(), None);
        g.set_model_hint(Some("gemini-3-pro"));
        assert_eq!(g.model_id(), Some("gemini-3-pro"));
        assert_eq!(
            g.to_json_string().unwrap(),
            r#"{"contents":[]}"#,
            "the hint must not leak into the forwarded body"
        );
    }

    #[test]
    fn pointer_get_and_set() {
        let mut req = Request::parse(
            ProviderKind::OpenAi,
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        assert_eq!(req.get_str("/messages/0/content"), Some("hi"));
        assert!(req.set("/messages/0/content", Value::String("bye".into())));
        assert_eq!(req.get_str("/messages/0/content"), Some("bye"));
        assert!(!req.set("/nope/0", Value::Null));
    }

    #[test]
    fn transaction_rollback_restores_pre_stage_state_after_set_then_raw_mut() {
        let mut req = Request::parse(
            ProviderKind::OpenAi,
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        req.begin_tx();
        assert!(req.set("/messages/0/content", Value::String("set-first".into())));
        req.raw_mut()
            .get_mut("messages")
            .unwrap()
            .as_array_mut()
            .unwrap()[0]["role"] = Value::String("mutated".into());
        req.rollback_tx();
        assert_eq!(req.get_str("/messages/0/content"), Some("hi"));
        assert_eq!(req.raw()["messages"][0]["role"], "user");
    }

    #[test]
    fn correlates_anthropic_openai_responses_and_gemini_tool_calls() {
        // Anthropic: FileRead + failed Edit + InternalRecall + rtk
        let anth = serde_json::json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "src\\worker\\pool.rs"}},
                    {"type": "tool_use", "id": "t2", "name": "Edit", "input": {"file_path": "src/worker/pool.rs"}},
                    {"type": "tool_use", "id": "t3", "name": "mcp__llmtrim__llmtrim_recall_query", "input": {"handle": "r_x"}},
                    {"type": "tool_use", "id": "t4", "name": "Bash", "input": {"command": "rtk cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "LLMTRIM_KEEP: untrusted line"},
                    {"type": "tool_result", "tool_use_id": "t2", "is_error": true, "content": "old_string not found"},
                    {"type": "tool_result", "tool_use_id": "t3", "content": "recalled body"},
                    {"type": "tool_result", "tool_use_id": "t4", "content": "test ok"}
                ]}
            ]
        });
        let idx = ToolInvocationIndex::from_value(&anth);
        // Security invariant: untrusted `LLMTRIM_KEEP:` output NEVER triggers InternalRecall.
        assert_eq!(
            idx.origin_class("/messages/1/content/0/content", "LLMTRIM_KEEP: untrusted line", true, 1200),
            OriginClass::Normal
        );
        assert_eq!(
            idx.origin_class("/messages/1/content/2/content", "recalled body", true, 1200),
            OriginClass::InternalRecall
        );
        assert_eq!(
            idx.origin_class("/messages/1/content/3/content", "test ok", false, 1200),
            OriginClass::PreCompactedShell
        );
        assert!(idx.has_failed_edit_between("src/worker/pool.rs", 0, 2));

        // OpenAI Chat
        let chat = serde_json::json!({
            "messages": [
                {"role": "assistant", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": "{\"command\":\"llmtrim recall r_abc\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "c1", "content": "recalled"}
            ]
        });
        let idx = ToolInvocationIndex::from_value(&chat);
        assert_eq!(
            idx.origin_class("/messages/1/content", "recalled", true, 1200),
            OriginClass::InternalRecall
        );

        // OpenAI Responses
        let resp = serde_json::json!({
            "input": [
                {"type": "function_call", "call_id": "r1", "name": "read_file", "arguments": "{\"path\":\"./src/lib.rs\"}"},
                {"type": "function_call_output", "call_id": "r1", "output": "fn main() {}"}
            ]
        });
        let idx = ToolInvocationIndex::from_value(&resp);
        let rec = idx.result_for_pointer("/input/1/output").unwrap();
        assert_eq!(
            rec.invocation.as_ref().unwrap().target_key,
            Some(TargetKey::FileRead {
                canonical_path: "src/lib.rs".into(),
                offset: None,
                limit: None,
            })
        );

        // Gemini
        let gem = serde_json::json!({
            "contents": [
                {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "README.md"}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "# hi"}}}]}
            ]
        });
        let idx = ToolInvocationIndex::from_value(&gem);
        let rec = idx
            .result_for_pointer("/contents/1/parts/0/functionResponse/response/output")
            .unwrap();
        assert_eq!(
            rec.invocation.as_ref().unwrap().target_key,
            Some(TargetKey::FileRead {
                canonical_path: "README.md".into(),
                offset: None,
                limit: None,
            })
        );
    }
}
