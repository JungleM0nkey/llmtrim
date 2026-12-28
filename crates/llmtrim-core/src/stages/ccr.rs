//! Cost-gated LiveTail Contextual Compression & Recall (`stages::ccr`).
//!
//! Evicts large, recoverable `LiveTail` tool results into compact structured stubs backed by
//! opaque CSPRNG recall handles (`r_...`), strictly preserving `FrozenPrefix` (`0..live_tail_start`)
//! so provider prompt caches stay warm across both explicit-marker (Anthropic) and implicit-cache
//! (OpenAI/Codex, Gemini) backends.
//!
//! Safety invariants:
//! - Never mutates `FrozenPrefix` (`0..live_tail_start` when memo-scoped, or `cache_control`
//!   frozen prefix when stateless).
//! - Requires an admitted recovery handle (`req.recovery_hint(ptr).is_some()`), guaranteeing zero
//!   unreachable handles when `RecallCapability::None` or RAM caps reject admission.
//! - Respects `dedup_delta` anti-deadlock exemptions (`req.is_dedup_exempt`), tool errors,
//!   `OriginClass::InternalRecall`, `OriginClass::PreCompactedShell`, and already-stubbed blocks.
//! - Opts out of `quality_gate::coverage` (`quality_gated() == false`) because CCR intentionally
//!   replaces large payloads with recallable stubs.

use std::collections::HashSet;

use anyhow::Result;
use serde_json::Value;

use crate::gate::{CostWeights, GateKind, PlanEntry, Scope, Transform};
use crate::ir::{
    OriginClass, ProviderKind, Request, TargetKey, ToolInvocationIndex, ToolResultRecord,
};
use crate::provider::Provider;
use crate::session::{BlockProvenance, RecallCapability};

/// Default round-trip token overhead for one recall query + response.
pub const DEFAULT_RECALL_OVERHEAD_TOKENS: usize = 1500;

const PREVIEW_HEAD_LINES: usize = 3;
const PREVIEW_MAX_LINE_CHARS: usize = 200;
const TARGET_MAX_CHARS: usize = 80;

/// Cost-gated LiveTail CCR stage.
#[derive(Debug, Clone)]
pub struct CcrStage {
    /// Baseline raw-token threshold before a `LiveTail` tool result is considered for CCR.
    pub trigger_tokens: usize,
    /// Context occupancy ratio (`estimated_total_tokens / context_window`) above which
    /// `trigger_tokens` is halved ONLY for `LiveTail` candidates.
    pub high_occupancy_ratio: f32,
    /// Expected probability that the agent recalls an evicted payload.
    pub expected_recall_prob: f32,
    /// Expected remaining turns over which kept tokens would be re-read from cache.
    pub horizon_turns: u16,
    /// Expected cache rebuilds over the horizon (used for explicit-write backends).
    pub expected_rebuilds: f32,
    /// Estimated round-trip token overhead of one recall query.
    pub recall_overhead_tokens: usize,
    /// Whether CLI bash recall (`llmtrim recall <handle> ...`) is permitted.
    pub allow_cli_recall: bool,
    /// Minimum raw tokens before compacting a first-arrival `assistant` text block (`0` disables).
    pub assistant_text_tokens: usize,
    /// Minimum raw tokens before compacting a succeeded first-arrival `Write` `tool_use.input.content`
    /// (`2×` for `Bash`/`PowerShell` `command`; `0` disables).
    pub tool_use_tokens: usize,
}

impl Default for CcrStage {
    fn default() -> Self {
        Self {
            trigger_tokens: 2500,
            high_occupancy_ratio: 0.60,
            expected_recall_prob: 0.10,
            horizon_turns: 10,
            expected_rebuilds: 0.25,
            recall_overhead_tokens: DEFAULT_RECALL_OVERHEAD_TOKENS,
            allow_cli_recall: true,
            assistant_text_tokens: 1500,
            tool_use_tokens: 800,
        }
    }
}

/// First-arrival non-`tool_result` CCR candidate identified from the live tail (shared between
/// `lib.rs` RecallStore pre-admission and `CcrStage::apply` so both agree 100%).
#[derive(Debug, Clone)]
pub(crate) enum ExtraCcrKind {
    WriteToolUse { path: String },
    ShellToolUse { tool_name: String },
    AssistantText,
    UserText,
}

#[derive(Debug, Clone)]
pub(crate) struct ExtraCcrCandidate {
    pub pointer: String,
    pub turn_index: usize,
    pub block_index: u32,
    pub call_id: String,
    pub kind: ExtraCcrKind,
}

/// Collect cache-safe first-arrival non-`tool_result` CCR candidates:
/// - In `messages[last - 1]` (ONLY when `first_arrival_assistant_index` proves warm-memo first
///   arrival with zero `cache_control` risk): succeeded `Write` `tool_use.input.content`,
///   succeeded huge `Bash`/`PowerShell` `tool_use.input.command`, and huge `assistant` text.
/// - In `messages[last]` (`user` text): huge pasted text blocks (never `<system-reminder>`).
pub(crate) fn first_arrival_extra_ccr_candidates(
    req: &Request,
    tool_use_min_tokens: usize,
    assistant_text_min_tokens: usize,
    user_text_min_tokens: usize,
) -> Vec<ExtraCcrCandidate> {
    let mut out = Vec::new();
    let Some(messages) = req.raw().get("messages").and_then(Value::as_array) else {
        return out;
    };

    if let Some(asst_idx) = crate::cache_zone::first_arrival_assistant_index(req) {
        let last_idx = messages.len() - 1;
        // Collect tool_use_ids that SUCCEEDED (`is_error != true`) in `messages[last]`.
        let mut succeeded_ids: HashSet<&str> = HashSet::new();
        if let Some(user_blocks) = messages[last_idx].get("content").and_then(Value::as_array) {
            for b in user_blocks {
                if b.get("type").and_then(Value::as_str) == Some("tool_result")
                    && !b.get("is_error").and_then(Value::as_bool).unwrap_or(false)
                    && let Some(id) = b.get("tool_use_id").and_then(Value::as_str)
                {
                    succeeded_ids.insert(id);
                }
            }
        }

        match messages[asst_idx].get("content") {
            Some(Value::String(s)) if assistant_text_min_tokens > 0 => {
                if !is_already_llmtrim_marker(s) && estimate_tokens(s) >= assistant_text_min_tokens
                {
                    out.push(ExtraCcrCandidate {
                        pointer: format!("/messages/{asst_idx}/content"),
                        turn_index: asst_idx,
                        block_index: 0,
                        call_id: format!("asst_{asst_idx}_0"),
                        kind: ExtraCcrKind::AssistantText,
                    });
                }
            }
            Some(Value::Array(blocks)) => {
                for (bidx, block) in blocks.iter().enumerate() {
                    match block.get("type").and_then(Value::as_str) {
                        Some("text") if assistant_text_min_tokens > 0 => {
                            if let Some(s) = block.get("text").and_then(Value::as_str)
                                && !is_already_llmtrim_marker(s)
                                && estimate_tokens(s) >= assistant_text_min_tokens
                            {
                                out.push(ExtraCcrCandidate {
                                    pointer: format!("/messages/{asst_idx}/content/{bidx}/text"),
                                    turn_index: asst_idx,
                                    block_index: bidx as u32,
                                    call_id: format!("asst_{asst_idx}_{bidx}"),
                                    kind: ExtraCcrKind::AssistantText,
                                });
                            }
                        }
                        Some("tool_use") if tool_use_min_tokens > 0 => {
                            let Some(id) = block.get("id").and_then(Value::as_str) else {
                                continue;
                            };
                            if !succeeded_ids.contains(id) {
                                continue;
                            }
                            let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                            let Some(input) = block.get("input") else {
                                continue;
                            };
                            if matches!(name, "Write" | "write_file" | "create_file") {
                                if let Some(content) = input.get("content").and_then(Value::as_str)
                                    && !is_already_llmtrim_marker(content)
                                    && estimate_tokens(content) >= tool_use_min_tokens
                                {
                                    let path = input
                                        .get("file_path")
                                        .or_else(|| input.get("path"))
                                        .or_else(|| input.get("Path"))
                                        .and_then(Value::as_str)
                                        .unwrap_or("file")
                                        .to_string();
                                    out.push(ExtraCcrCandidate {
                                        pointer: format!(
                                            "/messages/{asst_idx}/content/{bidx}/input/content"
                                        ),
                                        turn_index: asst_idx,
                                        block_index: bidx as u32,
                                        call_id: id.to_string(),
                                        kind: ExtraCcrKind::WriteToolUse { path },
                                    });
                                }
                            } else if matches!(
                                name.to_ascii_lowercase().as_str(),
                                "bash" | "shell" | "powershell" | "pwsh" | "run_command"
                            ) {
                                let shell_min = tool_use_min_tokens.saturating_mul(2);
                                for key in ["command", "CommandLine", "cmd"] {
                                    if let Some(cmd) = input.get(key).and_then(Value::as_str)
                                        && !is_already_llmtrim_marker(cmd)
                                        && estimate_tokens(cmd) >= shell_min
                                    {
                                        out.push(ExtraCcrCandidate {
                                            pointer: format!(
                                                "/messages/{asst_idx}/content/{bidx}/input/{key}"
                                            ),
                                            turn_index: asst_idx,
                                            block_index: bidx as u32,
                                            call_id: id.to_string(),
                                            kind: ExtraCcrKind::ShellToolUse {
                                                tool_name: name.to_string(),
                                            },
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    if user_text_min_tokens > 0 {
        for (ptr, turn_idx, block_idx) in crate::cache_zone::first_arrival_user_text_pointers(req) {
            if let Some(s) = req.get_str(&ptr)
                && !is_already_llmtrim_marker(s)
                && !s.contains("<system-reminder>")
                && !s.contains("<user-prompt-submit-hook>")
                && estimate_tokens(s) >= user_text_min_tokens
            {
                out.push(ExtraCcrCandidate {
                    pointer: ptr,
                    turn_index: turn_idx,
                    block_index: block_idx,
                    call_id: format!("user_{turn_idx}_{block_idx}"),
                    kind: ExtraCcrKind::UserText,
                });
            }
        }
    }

    out
}

fn is_already_llmtrim_marker(s: &str) -> bool {
    let trimmed = s.trim_start();
    trimmed.starts_with("[llmtrim:dedup]")
        || trimmed.starts_with("[llmtrim:delta")
        || trimmed.starts_with("[llmtrim:ccr")
}

impl Transform for CcrStage {
    fn name(&self) -> &str {
        "ccr"
    }

    fn gate_kind(&self) -> GateKind {
        GateKind::InputTokens
    }

    fn scope(&self) -> Scope {
        Scope::Content
    }

    fn quality_gated(&self) -> bool {
        false
    }

    fn apply(
        &self,
        req: &mut Request,
        provider: &dyn Provider,
        _plan: &mut Vec<PlanEntry>,
    ) -> Result<()> {
        let route_ctx = req.route_context().clone();
        if route_ctx.recall_cap == RecallCapability::CliBash && !self.allow_cli_recall {
            return Ok(());
        }

        let index = ToolInvocationIndex::from_request(req);

        // Scope strictly to `LiveTail` tool-result blocks AND NEVER mutate inside an explicit
        // provider `cache_control` frozen prefix (even when `live_tail_start` stops earlier due
        // to a memo hole/eviction). `live_tail_start` may only NARROW the cache-safe set, never
        // widen it into already-cached historical turns.
        let mut cache_safe: HashSet<String> = crate::cache_zone::compressible_pointers(req, provider)
            .into_iter()
            .collect();
        cache_safe.extend(crate::cache_zone::first_arrival_tool_result_pointers(
            req, provider,
        ));
        let candidate_ptrs: HashSet<String> = match req.live_tail_start() {
            Some(live_start) => index
                .results()
                .iter()
                .filter(|r| r.turn_index >= live_start && cache_safe.contains(&r.pointer))
                .map(|r| r.pointer.clone())
                .collect(),
            None => cache_safe,
        };

        // Halve `trigger_tokens` ONLY for `LiveTail` candidates when context occupancy exceeds
        // `high_occupancy_ratio`.
        let occupancy = context_occupancy(req, provider);
        let effective_trigger = if occupancy > self.high_occupancy_ratio {
            (self.trigger_tokens / 2).max(1)
        } else {
            self.trigger_tokens
        };
        let user_text_min = effective_trigger.saturating_mul(2).max(2500);
        let extra_candidates = first_arrival_extra_ccr_candidates(
            req,
            self.tool_use_tokens,
            self.assistant_text_tokens,
            user_text_min,
        );

        if candidate_ptrs.is_empty() && extra_candidates.is_empty() {
            return Ok(());
        }

        let weights = CostWeights::for_backend(
            route_ctx.backend,
            route_ctx.cache_rates,
            self.horizon_turns,
            self.expected_rebuilds,
        );
        let assume_rtk = req.assume_rtk_shell();
        let rtk_max = req.rtk_passthrough_max_tokens();

        let mut mutations: Vec<(String, usize, u32, String)> = Vec::new();
        for rec in index.results() {
            if !candidate_ptrs.contains(&rec.pointer) {
                continue;
            }
            if req.is_dedup_exempt(&rec.pointer) || rec.is_error {
                continue;
            }
            let Some(handle) = req.recovery_hint(&rec.pointer) else {
                continue;
            };
            let Some(raw) = req.get_str(&rec.pointer) else {
                continue;
            };
            if is_already_llmtrim_marker(raw) {
                continue;
            }
            let origin = index.origin_class(&rec.pointer, raw, assume_rtk, rtk_max);
            if matches!(
                origin,
                OriginClass::InternalRecall | OriginClass::PreCompactedShell
            ) {
                continue;
            }

            let raw_tokens = estimate_tokens(raw);
            if raw_tokens < effective_trigger {
                continue;
            }

            let stub = build_ccr_stub(handle, rec, raw, raw_tokens, route_ctx.recall_cap);
            let stub_tokens = estimate_tokens(&stub);
            if !weights.should_evict_ccr(
                raw_tokens,
                stub_tokens,
                self.expected_recall_prob,
                self.recall_overhead_tokens,
            ) {
                continue;
            }
            mutations.push((rec.pointer.clone(), rec.turn_index, rec.block_index, stub));
        }

        // First-arrival compaction for succeeded large `tool_use` inputs (`Write`/`Bash`) and
        // huge `assistant`/`user` text blocks, strictly backed by admitted RecallStore handles.
        for cand in extra_candidates {
            let Some(handle) = req.recovery_hint(&cand.pointer) else {
                continue;
            };
            let Some(raw) = req.get_str(&cand.pointer) else {
                continue;
            };
            let raw_tokens = estimate_tokens(raw);
            let stub = build_extra_ccr_stub(handle, &cand.kind, raw, raw_tokens, route_ctx.recall_cap);
            let stub_tokens = estimate_tokens(&stub);
            if !weights.should_evict_ccr(
                raw_tokens,
                stub_tokens,
                self.expected_recall_prob,
                self.recall_overhead_tokens,
            ) {
                continue;
            }
            mutations.push((cand.pointer, cand.turn_index, cand.block_index, stub));
        }

        for (ptr, turn_idx, block_idx, stub) in mutations {
            if req.set(&ptr, Value::String(stub)) {
                req.record_block_provenance(turn_idx, block_idx, BlockProvenance::Ccr);
            }
        }
        Ok(())
    }
}

fn context_occupancy(req: &Request, provider: &dyn Provider) -> f32 {
    if let Some(occ) = req.context_occupancy() {
        return occ;
    }
    let content_tokens: usize = provider
        .content_text_pointers(req)
        .iter()
        .filter_map(|p| req.get_str(p))
        .map(estimate_tokens)
        .sum();
    let tools_tokens = req
        .raw()
        .get("tools")
        .map_or(0, |t| estimate_tokens(&t.to_string()));
    let estimated_total_tokens = content_tokens + tools_tokens;
    let window = req
        .model_id()
        .and_then(crate::context_window)
        .unwrap_or_else(|| default_context_window(req.kind()))
        .max(1);
    estimated_total_tokens as f32 / window as f32
}

fn default_context_window(kind: ProviderKind) -> u32 {
    match kind {
        ProviderKind::OpenAi => 128_000,
        ProviderKind::Anthropic => 200_000,
        ProviderKind::Google => 1_000_000,
    }
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

fn build_ccr_stub(
    handle: &str,
    rec: &ToolResultRecord,
    raw: &str,
    raw_tokens: usize,
    recall_cap: RecallCapability,
) -> String {
    let tool_name = rec
        .invocation
        .as_ref()
        .map(|i| i.tool_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("tool");
    let target = format_target(rec);
    let line_count = raw.lines().count();
    let recall_instruction = match recall_cap {
        RecallCapability::McpTool | RecallCapability::None => {
            format!("use llmtrim_recall_query(handle=\"{handle}\")")
        }
        RecallCapability::CliBash => {
            format!("use `llmtrim recall {handle} --lines 1-80|--grep <re>|--query <terms>`")
        }
    };
    let header = format!(
        "[llmtrim:ccr handle={handle} | {tool_name} `{target}` | {line_count} lines (~{raw_tokens} tok) | {recall_instruction}]"
    );
    let preview = preview_head(raw, PREVIEW_HEAD_LINES, PREVIEW_MAX_LINE_CHARS);
    if preview.is_empty() {
        header
    } else {
        format!("{header}\n{preview}")
    }
}

fn format_target(rec: &ToolResultRecord) -> String {
    let raw_target = rec
        .invocation
        .as_ref()
        .and_then(|inv| {
            inv.target_key
                .as_ref()
                .map(|k| match k {
                    TargetKey::FileRead { canonical_path, .. } => canonical_path.as_str(),
                    TargetKey::IdempotentTool { tool_name, .. } => {
                        inv.command.as_deref().unwrap_or(tool_name.as_str())
                    }
                })
                .or(inv.command.as_deref())
                .or(inv.edit_target_path.as_deref())
        })
        .or(rec.call_id.as_deref())
        .unwrap_or("output");
    let collapsed = raw_target
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('`', "'");
    truncate_chars(&collapsed, TARGET_MAX_CHARS)
}

fn preview_head(raw: &str, max_lines: usize, max_line_chars: usize) -> String {
    raw.lines()
        .take(max_lines)
        .map(|line| truncate_chars(line, max_line_chars))
        .collect::<Vec<_>>()
        .join("\n")
}

fn build_extra_ccr_stub(
    handle: &str,
    kind: &ExtraCcrKind,
    raw: &str,
    raw_tokens: usize,
    recall_cap: RecallCapability,
) -> String {
    let line_count = raw.lines().count();
    let recall_instruction = match recall_cap {
        RecallCapability::McpTool | RecallCapability::None => {
            format!("use llmtrim_recall_query(handle=\"{handle}\")")
        }
        RecallCapability::CliBash => {
            format!("use `llmtrim recall {handle} --lines 1-80|--grep <re>|--query <terms>`")
        }
    };
    match kind {
        ExtraCcrKind::WriteToolUse { path } => {
            let safe_path = truncate_chars(&path.replace('`', "'"), TARGET_MAX_CHARS);
            format!(
                "[llmtrim:ccr handle={handle} | Write `{safe_path}` succeeded | {line_count} lines (~{raw_tokens} tok written to disk) | Read file or {recall_instruction}]"
            )
        }
        ExtraCcrKind::ShellToolUse { tool_name } => {
            let head = preview_head(raw, 2, PREVIEW_MAX_LINE_CHARS);
            if head.is_empty() {
                format!(
                    "[llmtrim:ccr handle={handle} | {tool_name} command succeeded | {line_count} lines (~{raw_tokens} tok) | {recall_instruction}]"
                )
            } else {
                format!(
                    "[llmtrim:ccr handle={handle} | {tool_name} command succeeded | {line_count} lines (~{raw_tokens} tok) | {recall_instruction}]\n{head}"
                )
            }
        }
        ExtraCcrKind::AssistantText => {
            let head = take_head_chars(raw, 600);
            let tail = take_tail_chars(raw, 400);
            format!(
                "[llmtrim:ccr handle={handle} | assistant text | {line_count} lines (~{raw_tokens} tok) | {recall_instruction}]\n{head}\n[… middle omitted …]\n{tail}"
            )
        }
        ExtraCcrKind::UserText => {
            let head = take_head_chars(raw, 800);
            let tail = take_tail_chars(raw, 600);
            format!(
                "[llmtrim:ccr handle={handle} | user text | {line_count} lines (~{raw_tokens} tok) | {recall_instruction}]\n{head}\n[… middle omitted …]\n{tail}"
            )
        }
    }
}

fn take_head_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => s[..idx].trim_end(),
        None => s.trim(),
    }
}

fn take_tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s.trim();
    }
    match s.char_indices().nth(total - max_chars) {
        Some((idx, _)) => s[idx..].trim_start(),
        None => s.trim(),
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let mut out = String::new();
    for _ in 0..max_chars {
        match iter.next() {
            Some(c) => out.push(c),
            None => return out,
        }
    }
    if iter.next().is_some() {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;
    use crate::pipeline;
    use crate::provider::for_kind;
    use crate::session::{EffectiveBackend, RouteContext};
    use crate::tokenizer::counter_for;

    fn make_lines(prefix: &str, count: usize) -> String {
        (1..=count)
            .map(|i| format!("{prefix} line {i:04}: alpha beta gamma delta epsilon zeta eta theta"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn openai_implicit_cache_crossing_60pct_occupancy_halves_threshold_only_on_live_tail() {
        // `gpt-4o` has a 128_000-token context window (from embedded models.dev snapshot).
        // 60% of 128_000 is 76_800 tokens (~307_200 bytes).
        // Build a 10-message OpenAI trace (turns 0..8 = FrozenPrefix, turn 9 = LiveTail) with
        // ZERO `cache_control` markers. Turns 0..8 push total occupancy above 60%, including:
        // - turn 2 (FrozenPrefix): a ~3_000-token tool result (must stay untouched!)
        // - turn 4 (FrozenPrefix): a ~1_600-token tool result (must stay untouched!)
        // - turn 9 (LiveTail): a ~1_600-token tool result (between 1250 and 2500 tokens — only
        //   evicts when occupancy > 60% halves the 2500-token trigger to 1250!).
        let filler_20k_tok = "x".repeat(80_000); // ~20_000 tok per turn
        let frozen_huge = make_lines("frozen_huge", 220); // ~3_400 tok
        let frozen_mid = make_lines("frozen_mid", 105); // ~1_600 tok
        let live_mid = make_lines("live_mid", 105); // ~1_600 tok
        assert!(estimate_tokens(&live_mid) > 1250 && estimate_tokens(&live_mid) < 2500);

        let body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": filler_20k_tok},
                {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/frozen_huge.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c0", "content": frozen_huge},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/frozen_mid.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": frozen_mid},
                {"role": "user", "content": filler_20k_tok},
                {"role": "user", "content": filler_20k_tok},
                {"role": "user", "content": filler_20k_tok},
                {"role": "assistant", "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/live_tail.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c9", "content": live_mid}
            ]
        });

        let mut req = Request::from_value(ProviderKind::OpenAi, body);
        req.set_live_tail_start(Some(9));
        req.set_route_context(RouteContext {
            session_id: "sess_codex".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            recall_cap: RecallCapability::CliBash,
            ..RouteContext::default()
        });
        req.set_recovery_hints(BTreeMap::from([
            ("/messages/2/content".into(), "r_frozen_huge".into()),
            ("/messages/4/content".into(), "r_frozen_mid".into()),
            ("/messages/9/content".into(), "r_live_turn9".into()),
        ]));

        let p = for_kind(ProviderKind::OpenAi);
        CcrStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        // FrozenPrefix turns 0..8 are strictly untouched even though they have handles and exceed
        // both 1250 and 2500 tokens.
        assert_eq!(
            req.get_str("/messages/2/content"),
            Some(frozen_huge.as_str()),
            "FrozenPrefix turn 2 must remain byte-identical"
        );
        assert_eq!(
            req.get_str("/messages/4/content"),
            Some(frozen_mid.as_str()),
            "FrozenPrefix turn 4 must remain byte-identical"
        );

        // Turn 9 LiveTail was evicted under halved threshold (1250) and recorded Ccr provenance.
        let turn9 = req.get_str("/messages/9/content").unwrap();
        assert!(
            turn9.starts_with(
                "[llmtrim:ccr handle=r_live_turn9 | read_file `src/live_tail.rs` | 105 lines"
            ),
            "unexpected turn 9 stub: {turn9}"
        );
        assert!(!turn9.contains("llmtrim_recall_query"));
        assert!(turn9.contains(
            "use `llmtrim recall r_live_turn9 --lines 1-80|--grep <re>|--query <terms>`"
        ));
        assert!(turn9.contains("live_mid line 0001:"));
        assert!(turn9.contains("live_mid line 0003:"));
        assert!(!turn9.contains("live_mid line 0004:"));
        assert_eq!(req.block_provenance().get(&(9, 0)), Some(&BlockProvenance::Ccr));
        assert!(!req.block_provenance().contains_key(&(2, 0)));
        assert!(!req.block_provenance().contains_key(&(4, 0)));

        // Control: same Turn 9 payload at low occupancy (< 60%) stays verbatim (1600 < 2500).
        let low_occ_body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "user", "content": "inspect src/live_tail.rs"},
                {"role": "assistant", "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"src/live_tail.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c9", "content": live_mid}
            ]
        });
        let mut low_req = Request::from_value(ProviderKind::OpenAi, low_occ_body);
        low_req.set_live_tail_start(Some(2));
        low_req.set_route_context(RouteContext {
            session_id: "sess_low".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            recall_cap: RecallCapability::CliBash,
            ..RouteContext::default()
        });
        low_req.set_recovery_hints(BTreeMap::from([(
            "/messages/2/content".into(),
            "r_live_low".into(),
        )]));
        CcrStage::default()
            .apply(&mut low_req, p.as_ref(), &mut Vec::new())
            .unwrap();
        assert_eq!(
            low_req.get_str("/messages/2/content"),
            Some(live_mid.as_str()),
            "below 60% occupancy, 1600-tok payload stays below 2500 trigger"
        );
    }

    #[test]
    fn recall_capability_none_or_missing_hint_emits_zero_stubs() {
        let huge = make_lines("payload", 250); // ~3_750 tok > 2500
        let body = json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "src/big.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": huge}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(1));
        req.set_route_context(RouteContext {
            session_id: "subagent".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::None,
            ..RouteContext::default()
        });
        // No recovery hints admitted because RecallCapability::None.
        let p = for_kind(ProviderKind::Anthropic);
        CcrStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        assert_eq!(
            req.get_str("/messages/1/content/0/content"),
            Some(huge.as_str()),
            "without a recovery handle, CCR must never emit an unreachable stub"
        );
        assert!(req.block_provenance().is_empty());
    }

    #[test]
    fn dedup_exempt_and_internal_recall_and_precompacted_shell_and_errors_are_skipped() {
        let huge = make_lines("body", 250); // ~3_750 tok
        let body = json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_exempt", "name": "Read", "input": {"file_path": "src/a.rs"}},
                    {"type": "tool_use", "id": "t_recall", "name": "llmtrim_recall_query", "input": {"handle": "r_old"}},
                    {"type": "tool_use", "id": "t_rtk", "name": "Bash", "input": {"command": "rtk cargo test"}},
                    {"type": "tool_use", "id": "t_err", "name": "Bash", "input": {"command": "cargo build"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_exempt", "content": huge},
                    {"type": "tool_result", "tool_use_id": "t_recall", "content": huge},
                    {"type": "tool_result", "tool_use_id": "t_rtk", "content": huge},
                    {"type": "tool_result", "tool_use_id": "t_err", "is_error": true, "content": huge}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(1));
        req.set_route_context(RouteContext {
            session_id: "s1".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        req.mark_dedup_exempt("/messages/1/content/0/content");
        req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/0/content".into(), "r_exempt".into()),
            ("/messages/1/content/1/content".into(), "r_recall".into()),
            ("/messages/1/content/2/content".into(), "r_rtk".into()),
            ("/messages/1/content/3/content".into(), "r_err".into()),
        ]));

        let p = for_kind(ProviderKind::Anthropic);
        CcrStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        for i in 0..4 {
            let ptr = format!("/messages/1/content/{i}/content");
            assert_eq!(
                req.get_str(&ptr),
                Some(huge.as_str()),
                "block {i} must be skipped by CCR"
            );
        }
        assert!(req.block_provenance().is_empty());
    }

    #[test]
    fn quality_gate_on_does_not_revert_ccr() {
        // Place query-bearing keywords exclusively inside the large tool result so
        // `quality_gate::coverage` would drop to ~0 after CCR stubbing. Because `CcrStage`
        // opts out (`quality_gated() == false`), `pipeline::run` (quality_gate = true) keeps it.
        let mut payload = make_lines("routine", 240);
        payload.push_str("\nThe quarterly logistics revenue figure is 4.2 million dollars.\n");

        let body = json!({
            "model": "gpt-4o",
            "messages": [
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"reports/q4.txt\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": payload},
                {"role": "user", "content": "What was the quarterly logistics revenue figure?"}
            ]
        });
        let mut req = Request::from_value(ProviderKind::OpenAi, body);
        req.set_live_tail_start(Some(1));
        req.set_route_context(RouteContext {
            session_id: "s_qg".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        req.set_recovery_hints(BTreeMap::from([(
            "/messages/1/content".into(),
            "r_q4_report".into(),
        )]));

        let p = for_kind(ProviderKind::OpenAi);
        let counter = counter_for(ProviderKind::OpenAi, Some("gpt-4o")).unwrap();
        let stages: Vec<Box<dyn Transform>> = vec![Box::new(CcrStage::default())];
        let out = pipeline::run_gated(&mut req, p.as_ref(), counter.as_ref(), &stages, true);

        assert!(
            out.stages[0].applied,
            "quality_gate ON must not revert CCR: {:?}",
            out.stages[0].note
        );
        assert!(out.input_tokens_after < out.input_tokens_before);
        assert!(
            req.get_str("/messages/1/content")
                .unwrap()
                .starts_with("[llmtrim:ccr handle=r_q4_report")
        );
    }

    #[test]
    fn already_marked_dedup_delta_ccr_blocks_are_skipped() {
        let pad = make_lines("filler", 250);
        let dedup_body = format!("[llmtrim:dedup] Unchanged\n{pad}");
        let delta_body = format!("[llmtrim:delta vs tool_use_id=t0 `src/a.rs`]\n{pad}");
        let ccr_body = format!("[llmtrim:ccr handle=r_prev | Read `src/b.rs`]\n{pad}");

        let body = json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "src/a.rs"}},
                    {"type": "tool_use", "id": "t2", "name": "Read", "input": {"file_path": "src/a.rs"}},
                    {"type": "tool_use", "id": "t3", "name": "Read", "input": {"file_path": "src/b.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": dedup_body},
                    {"type": "tool_result", "tool_use_id": "t2", "content": delta_body},
                    {"type": "tool_result", "tool_use_id": "t3", "content": ccr_body}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(1));
        req.set_route_context(RouteContext {
            session_id: "s_marked".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/0/content".into(), "r_1".into()),
            ("/messages/1/content/1/content".into(), "r_2".into()),
            ("/messages/1/content/2/content".into(), "r_3".into()),
        ]));

        let p = for_kind(ProviderKind::Anthropic);
        CcrStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        assert_eq!(
            req.get_str("/messages/1/content/0/content"),
            Some(dedup_body.as_str())
        );
        assert_eq!(
            req.get_str("/messages/1/content/1/content"),
            Some(delta_body.as_str())
        );
        assert_eq!(
            req.get_str("/messages/1/content/2/content"),
            Some(ccr_body.as_str())
        );
        assert!(req.block_provenance().is_empty());
    }

    #[test]
    fn build_ccr_stub_formats_recall_instruction_strictly_from_recall_cap() {
        let huge = make_lines("payload", 250);
        let mk_req = |recall_cap: RecallCapability, handle: &str| {
            let body = json!({
                "model": "claude-sonnet-4-6",
                "messages": [
                    {"role": "assistant", "content": [
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "src/a.rs"}}
                    ]},
                    {"role": "user", "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": huge}
                    ]}
                ]
            });
            let mut req = Request::from_value(ProviderKind::Anthropic, body);
            req.set_live_tail_start(Some(1));
            req.set_route_context(RouteContext {
                session_id: "s_cap".into(),
                backend: EffectiveBackend::AnthropicDirect,
                recall_cap,
                ..RouteContext::default()
            });
            req.set_recovery_hints(BTreeMap::from([(
                "/messages/1/content/0/content".into(),
                handle.into(),
            )]));
            req
        };

        let p = for_kind(ProviderKind::Anthropic);

        let mut mcp_req = mk_req(RecallCapability::McpTool, "r_mcp_only");
        CcrStage::default()
            .apply(&mut mcp_req, p.as_ref(), &mut Vec::new())
            .unwrap();
        let mcp_stub = mcp_req.get_str("/messages/1/content/0/content").unwrap();
        assert!(
            mcp_stub.contains("use llmtrim_recall_query(handle=\"r_mcp_only\")"),
            "McpTool stub must instruct llmtrim_recall_query: {mcp_stub}"
        );
        assert!(
            !mcp_stub.contains("llmtrim recall "),
            "McpTool stub must not instruct CLI bash recall: {mcp_stub}"
        );

        let mut cli_req = mk_req(RecallCapability::CliBash, "r_cli_only");
        CcrStage::default()
            .apply(&mut cli_req, p.as_ref(), &mut Vec::new())
            .unwrap();
        let cli_stub = cli_req.get_str("/messages/1/content/0/content").unwrap();
        assert!(
            cli_stub.contains("use `llmtrim recall r_cli_only --lines 1-80|--grep <re>|--query <terms>`"),
            "CliBash stub must instruct CLI recall: {cli_stub}"
        );
        assert!(
            !cli_stub.contains("llmtrim_recall_query"),
            "CliBash stub must not instruct MCP recall tool: {cli_stub}"
        );
    }

    #[test]
    fn ccr_never_mutates_cache_control_frozen_prefix_even_with_early_live_tail_start() {
        let huge_old = (0..320)
            .map(|i| format!("old_cached_line_{i}: alpha beta gamma delta epsilon zeta"))
            .collect::<Vec<_>>()
            .join("\n");
        let huge_new = (0..320)
            .map(|i| format!("new_first_arrival_line_{i}: alpha beta gamma delta epsilon zeta"))
            .collect::<Vec<_>>()
            .join("\n");
        let body = json!({
            "model": "claude-opus-5-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_old", "name": "Read", "input": {"file_path": "src/old.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_old", "content": huge_old}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_new", "name": "Read", "input": {"file_path": "src/new.rs"}}
                ]},
                {"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t_new",
                        "content": huge_new,
                        "cache_control": {"type": "ephemeral"}
                    }
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        // Simulate a stale/partial memo hit stopping at turn 1 while Anthropic's cache_control
        // breakpoint is already at turn 3.
        req.set_live_tail_start(Some(1));
        req.set_route_context(RouteContext {
            session_id: "s_cache_safe".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/0/content".into(), "r_old_should_not_fire".into()),
            ("/messages/3/content/0/content".into(), "r_new_first_arrival".into()),
        ]));

        let p = for_kind(ProviderKind::Anthropic);
        CcrStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        assert_eq!(
            req.get_str("/messages/1/content/0/content").unwrap(),
            huge_old,
            "CcrStage must NEVER mutate an already-cached historical turn inside cache_control"
        );
        let new_out = req.get_str("/messages/3/content/0/content").unwrap();
        assert!(
            new_out.starts_with("[llmtrim:ccr handle=r_new_first_arrival"),
            "first-arrival tool_result at final cache_control boundary must still compact: {new_out}"
        );
    }

    #[test]
    fn ccr_compacts_first_arrival_write_tool_use_and_assistant_text_only_when_memo_warm() {
        let big_write = (0..180)
            .map(|i| format!("pub fn generated_{i:03}(x: usize) -> usize {{ x + {i} }}"))
            .collect::<Vec<_>>()
            .join("\n");
        let big_asst = (0..220)
            .map(|i| format!("Detailed architectural analysis paragraph {i:03}: alpha beta gamma delta epsilon."))
            .collect::<Vec<_>>()
            .join("\n");

        let make_body = |is_error: bool| {
            json!({
                "model": "claude-opus-5-6",
                "messages": [
                    {"role": "user", "content": "implement module"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": big_asst},
                            {"type": "tool_use", "id": "tw_1", "name": "Write", "input": {"file_path": "src/gen.rs", "content": big_write}}
                        ]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "tw_1", "is_error": is_error, "content": "File written", "cache_control": {"type": "ephemeral"}}
                        ]
                    }
                ]
            })
        };

        let p = for_kind(ProviderKind::Anthropic);

        // 1. Warm memo (`live_tail_start = Some(1)`) + succeeded Write: both assistant text & Write input compact.
        let mut warm_req = Request::from_value(ProviderKind::Anthropic, make_body(false));
        warm_req.set_live_tail_start(Some(1));
        warm_req.set_route_context(RouteContext {
            session_id: "s_warm".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        warm_req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/0/text".into(), "r_asst_1".into()),
            ("/messages/1/content/1/input/content".into(), "r_write_1".into()),
        ]));
        CcrStage::default()
            .apply(&mut warm_req, p.as_ref(), &mut Vec::new())
            .unwrap();

        let asst_out = warm_req.get_str("/messages/1/content/0/text").unwrap();
        assert!(asst_out.starts_with("[llmtrim:ccr handle=r_asst_1 | assistant text"));
        assert!(asst_out.contains("[… middle omitted …]"));
        let write_out = warm_req.get_str("/messages/1/content/1/input/content").unwrap();
        assert!(write_out.starts_with("[llmtrim:ccr handle=r_write_1 | Write `src/gen.rs` succeeded"));

        // 2. Failed Write (`is_error: true`): Write payload must stay verbatim for debugging.
        let mut err_req = Request::from_value(ProviderKind::Anthropic, make_body(true));
        err_req.set_live_tail_start(Some(1));
        err_req.set_route_context(RouteContext {
            session_id: "s_err".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        err_req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/1/input/content".into(), "r_write_err".into()),
        ]));
        CcrStage::default()
            .apply(&mut err_req, p.as_ref(), &mut Vec::new())
            .unwrap();
        assert_eq!(
            err_req.get_str("/messages/1/content/1/input/content").unwrap(),
            big_write,
            "failed Write tool_use input must never be evicted"
        );

        // 3. Cold memo (`live_tail_start = None`): messages[last-1] stays untouched (zero cold-restart bust risk).
        let mut cold_req = Request::from_value(ProviderKind::Anthropic, make_body(false));
        cold_req.set_route_context(RouteContext {
            session_id: "s_cold".into(),
            backend: EffectiveBackend::AnthropicDirect,
            recall_cap: RecallCapability::McpTool,
            ..RouteContext::default()
        });
        cold_req.set_recovery_hints(BTreeMap::from([
            ("/messages/1/content/0/text".into(), "r_cold_asst".into()),
            ("/messages/1/content/1/input/content".into(), "r_cold_write".into()),
        ]));
        CcrStage::default()
            .apply(&mut cold_req, p.as_ref(), &mut Vec::new())
            .unwrap();
        assert_eq!(cold_req.get_str("/messages/1/content/0/text").unwrap(), big_asst);
        assert_eq!(cold_req.get_str("/messages/1/content/1/input/content").unwrap(), big_write);
    }
}
