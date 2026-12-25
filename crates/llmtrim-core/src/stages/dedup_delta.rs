//! Cross-turn in-context deduplication and single-hop Myers unified diffs (`stages::dedup_delta`).
//!
//! Operates strictly on `LiveTail` tool results (`live_tail_start..len` when memo-scoped, or
//! live-zone / first-arrival tool results when stateless) using verbatim ancestors read directly
//! from the incoming request (`0..ancestor_limit`).
//!
//! Safety invariants:
//! - Strict in-context ancestry: never diffs against parent-session or rewound RAM baselines not
//!   present in the current request.
//! - Anti-deadlock escalation evaluated FIRST: failed `Edit`/`Write`/`Bash` on the same file, or
//!   consecutive re-reads of a previously compressed (`Dedup`/`Delta`/`Ccr`/`Skeleton`/`Toolout`)
//!   read, bypass compression and mark the pointer exempt from downstream `ccr`/`skeleton`/`toolout`.
//! - Claude Code line-number normalization: detects and strips `<spaces><line_num>→` /
//!   `<spaces><line_num>\t` prefixes before `similar::TextDiff::from_lines` so a 1-line insertion
//!   near the top of a file does not perturb every line below it.
//! - Opts out of `quality_gate::coverage` (`quality_gated() == false`) because back-references
//!   intentionally replace already-in-context file text.

use std::collections::HashSet;
use std::hash::{Hash, Hasher};

use anyhow::Result;
use serde_json::Value;
use similar::TextDiff;

use crate::gate::{GateKind, PlanEntry, Scope, Transform};
use crate::ir::{OriginClass, Request, TargetKey, ToolInvocationIndex, ToolResultRecord};
use crate::provider::Provider;
use crate::session::BlockProvenance;

/// Cross-turn exact dedup and single-hop verbatim-ancestor Myers unified diff stage.
#[derive(Debug, Clone)]
pub struct DedupDeltaStage {
    /// Minimum raw tokens before Rule B emits a unified diff (default `300`).
    pub min_tokens: usize,
    /// Maximum `delta_tokens / raw_tokens` ratio allowed for Rule B (default `0.45`).
    pub max_diff_token_ratio: f32,
    /// Unified diff context lines around each change hunk (default `3`).
    pub context_lines: usize,
    /// Narrow-slice bypass ceiling: explicit `offset`/`limit` reads smaller than this stay verbatim.
    pub ccr_trigger_tokens: usize,
}

impl Default for DedupDeltaStage {
    fn default() -> Self {
        Self {
            min_tokens: 300,
            max_diff_token_ratio: 0.45,
            context_lines: 3,
            ccr_trigger_tokens: 2500,
        }
    }
}

impl Transform for DedupDeltaStage {
    fn name(&self) -> &str {
        "dedup_delta"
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
        // Deduplicate exact-repeat base64 image blocks inside LiveTail Anthropic `tool_result`
        // arrays (e.g. repeated `Read` of identical PNG/JPEG screenshots). Strictly cache-safe:
        // never mutates `FrozenPrefix` (`0..live_tail_start` or `cache_control`-frozen turns).
        dedup_live_tool_result_images(req);

        let index = ToolInvocationIndex::from_request(req);
        if index.results().is_empty() {
            return Ok(());
        }

        // Candidate pointers: strictly `LiveTail` intersected with `cache_safe` so explicit
        // provider `cache_control` frozen prefixes are NEVER mutated even when `live_tail_start`
        // stops earlier due to a memo hole/eviction.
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
        if candidate_ptrs.is_empty() {
            return Ok(());
        }

        // Snapshot raw incoming text before any mutation so ancestors are always read verbatim
        // from the incoming request (no RAM lookup dependency).
        let raw_texts: Vec<Option<String>> = index
            .results()
            .iter()
            .map(|r| req.get_str(&r.pointer).map(str::to_string))
            .collect();

        let assume_rtk = req.assume_rtk_shell();
        let rtk_max = req.rtk_passthrough_max_tokens();

        let mut mutations: Vec<(String, usize, u32, String, BlockProvenance)> = Vec::new();
        let mut mutated_indices: HashSet<usize> = HashSet::new();
        let mut exempt_ptrs: Vec<String> = Vec::new();

        for (idx, rec) in index.results().iter().enumerate() {
            if !candidate_ptrs.contains(&rec.pointer) || rec.is_error {
                continue;
            }
            let Some(curr_raw) = raw_texts[idx].as_deref() else {
                continue;
            };
            let origin = index.origin_class(&rec.pointer, curr_raw, assume_rtk, rtk_max);
            if origin == OriginClass::InternalRecall {
                continue;
            }
            let Some(inv) = rec.invocation.as_ref() else {
                continue;
            };
            let Some(target_key) = inv.target_key.as_ref() else {
                continue;
            };

            // Search all strictly earlier turns in the current request (`0..rec.turn_index`),
            // never clamped to a stale `live_tail_start`. Ancestors mutated earlier in this
            // pass are skipped via `mutated_indices`.
            let ancestor_limit = rec.turn_index;
            if ancestor_limit == 0 {
                continue;
            }

            // Anti-deadlock & escalation guards for FileRead (evaluated FIRST).
            if let TargetKey::FileRead {
                canonical_path,
                ..
            } = target_key
            {
                let last_read = find_most_recent_file_read(
                    index.results(),
                    canonical_path,
                    ancestor_limit,
                    rec.turn_index,
                );
                if let Some((prev_idx, prev_rec)) = last_read {
                    // Guard 1: Failed-Edit Recovery (Edit/Write/apply_patch or failed shell ref).
                    if index.has_failed_edit_between(
                        canonical_path,
                        prev_rec.turn_index,
                        rec.turn_index,
                    ) {
                        exempt_ptrs.push(rec.pointer.clone());
                        continue;
                    }
                    // Guard 2: Re-Read Escalation if prior read was emitted non-verbatim.
                    if mutated_indices.contains(&prev_idx)
                        || ancestor_was_compressed(req, prev_rec, raw_texts[prev_idx].as_deref())
                    {
                        exempt_ptrs.push(rec.pointer.clone());
                        continue;
                    }
                }
            }

            // Peel trailing volatile `<system-reminder>...</system-reminder>` blocks ONLY for
            // hashing/diffing so Claude Code reminders that vary across turns never defeat exact
            // dedup or clean diffs, while preserving the current turn's reminder verbatim.
            let (curr_body, curr_reminder) = split_system_reminder(curr_raw);

            // Normalize optional line-number prefixes (`  42→code` / `  42\tcode`) for FileRead.
            let is_file_read = matches!(target_key, TargetKey::FileRead { .. });
            let curr_norm = if is_file_read {
                strip_line_numbers(curr_body)
            } else {
                NormalizedText::unchanged(curr_body)
            };
            let curr_hash = stable_hash64(curr_norm.text.as_bytes());
            let curr_len = curr_norm.text.len();

            // Rule A — Exact Duplicate against any in-context verbatim ancestor with matching
            // TargetKey. Applies to both full-file reads and identical narrow slices (once
            // Guards 1 & 2 above have passed).
            if let Some((anc_rec, _)) = find_exact_ancestor(
                index.results(),
                &raw_texts,
                &mutated_indices,
                target_key,
                ancestor_limit,
                rec.turn_index,
                is_file_read,
                curr_hash,
                curr_len,
            ) {
                let anc_id = anc_rec.call_id.as_deref().unwrap_or("earlier");
                let target_label = match target_key {
                    TargetKey::FileRead { canonical_path, .. } => canonical_path.as_str(),
                    TargetKey::IdempotentTool { tool_name, .. } => tool_name.as_str(),
                };
                let mut replacement = format!(
                    "[llmtrim:dedup] Unchanged since earlier {} of `{}` in current context (tool_use_id={}, {} lines, hash={:016x}).",
                    inv.tool_name, target_label, anc_id, curr_norm.line_count, curr_hash
                );
                if let Some(rem) = curr_reminder {
                    replacement.push('\n');
                    replacement.push_str(rem);
                }
                if estimate_tokens(&replacement) < estimate_tokens(curr_raw) {
                    mutated_indices.insert(idx);
                    mutations.push((
                        rec.pointer.clone(),
                        rec.turn_index,
                        rec.block_index,
                        replacement,
                        BlockProvenance::Dedup,
                    ));
                }
                continue;
            }

            // Guard 3: Explicit narrow slice under ccr_trigger_tokens stays verbatim for Rule B.
            if let TargetKey::FileRead { offset, limit, .. } = target_key
                && (offset.is_some() || limit.is_some())
                && estimate_tokens(curr_raw) < self.ccr_trigger_tokens
            {
                continue;
            }

            // Rule B — Single-Hop Unified Delta (full-file FileRead only; never PreCompactedShell).
            if origin == OriginClass::PreCompactedShell {
                continue;
            }
            let TargetKey::FileRead {
                canonical_path,
                offset: None,
                limit: None,
            } = target_key
            else {
                continue;
            };

            let raw_tokens = estimate_tokens(curr_raw);
            if raw_tokens < self.min_tokens {
                continue;
            }

            let Some((base_idx, base_rec)) = find_latest_verbatim_full_file_ancestor(
                req,
                index.results(),
                &raw_texts,
                &mutated_indices,
                canonical_path,
                ancestor_limit,
                rec.turn_index,
            ) else {
                continue;
            };
            let Some(base_raw) = raw_texts[base_idx].as_deref() else {
                continue;
            };

            let (base_body, _) = split_system_reminder(base_raw);
            let base_norm = strip_line_numbers(base_body);
            let diff_body = TextDiff::from_lines(&base_norm.text, &curr_norm.text)
                .unified_diff()
                .context_radius(self.context_lines)
                .to_string();
            if diff_body.trim().is_empty() {
                continue;
            }

            let anc_id = base_rec.call_id.as_deref().unwrap_or("earlier");
            let recall_suffix = req
                .recovery_hint(&rec.pointer)
                .map(|h| format!(" | recall={h}"))
                .unwrap_or_default();
            let mut candidate_out = format!(
                "[llmtrim:delta vs tool_use_id={anc_id} `{canonical_path}` | {}->{} lines{recall_suffix}]\nUnchanged lines omitted; unified diff (post-edit +line numbers authoritative; re-Read file if full verbatim text is needed for Edit):\n{diff_body}",
                base_norm.line_count, curr_norm.line_count
            );
            if let Some(rem) = curr_reminder {
                if !candidate_out.ends_with('\n') {
                    candidate_out.push('\n');
                }
                candidate_out.push_str(rem);
            }

            let delta_tokens = estimate_tokens(&candidate_out);
            if (delta_tokens as f32) < (raw_tokens as f32 * self.max_diff_token_ratio) {
                mutated_indices.insert(idx);
                mutations.push((
                    rec.pointer.clone(),
                    rec.turn_index,
                    rec.block_index,
                    candidate_out,
                    BlockProvenance::Delta,
                ));
            }
        }

        for ptr in exempt_ptrs {
            req.mark_dedup_exempt(ptr);
        }
        for (ptr, turn_idx, block_idx, text, prov) in mutations {
            if req.set(&ptr, Value::String(text)) {
                req.record_block_provenance(turn_idx, block_idx, prov);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct NormalizedText {
    pub text: String,
    pub line_count: usize,
    #[allow(dead_code)]
    pub stripped_line_numbers: bool,
}

impl NormalizedText {
    fn unchanged(raw: &str) -> Self {
        Self {
            text: raw.to_string(),
            line_count: raw.lines().count(),
            stripped_line_numbers: false,
        }
    }
}

/// Detect and strip Claude Code / editor line-number prefixes (`   42→content` or `   42\tcontent`)
/// when at least 80% of non-empty lines match (with at least 3 non-empty lines).
///
/// Stripping line numbers before `similar::TextDiff::from_lines` prevents a 1-line insertion
/// near the top of a file from causing 99% of lines below it to appear modified.
pub fn strip_line_numbers(raw: &str) -> NormalizedText {
    let lines: Vec<&str> = raw.split_inclusive('\n').collect();
    if lines.is_empty() {
        return NormalizedText {
            text: String::new(),
            line_count: 0,
            stripped_line_numbers: false,
        };
    }

    let mut non_empty = 0usize;
    let mut matched = 0usize;
    let mut stripped: Vec<&str> = Vec::with_capacity(lines.len());
    for line in &lines {
        if line.trim().is_empty() {
            stripped.push(line);
            continue;
        }
        non_empty += 1;
        if let Some(rest) = strip_single_line_number(line) {
            matched += 1;
            stripped.push(rest);
        } else {
            stripped.push(line);
        }
    }

    if non_empty >= 3 && matched * 5 >= non_empty * 4 {
        let text = stripped.concat();
        let line_count = text.lines().count();
        NormalizedText {
            text,
            line_count,
            stripped_line_numbers: true,
        }
    } else {
        NormalizedText::unchanged(raw)
    }
}

fn strip_single_line_number(line: &str) -> Option<&str> {
    let trimmed = line.trim_start_matches(' ');
    let digit_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_len == 0 {
        return None;
    }
    let after_digits = &trimmed[digit_len..];
    if let Some(rest) = after_digits.strip_prefix('→') {
        Some(rest)
    } else if let Some(rest) = after_digits.strip_prefix('\t') {
        Some(rest)
    } else {
        None
    }
}

/// Peel trailing `<system-reminder>...</system-reminder>` block(s) from a tool result so
/// volatile reminder text appended by Claude Code never breaks exact-match dedup or clean diffs,
/// while returning the reminder slice intact for verbatim re-attachment.
fn split_system_reminder(raw: &str) -> (&str, Option<&str>) {
    let trimmed = raw.trim_end();
    if !trimmed.ends_with("</system-reminder>") {
        return (raw, None);
    }
    let Some(start) = raw.find("<system-reminder>") else {
        return (raw, None);
    };
    let body = raw[..start].trim_end_matches(['\r', '\n']);
    let reminder = &raw[start..];
    if body.is_empty() {
        (raw, None)
    } else {
        (body, Some(reminder))
    }
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

fn stable_hash64(bytes: &[u8]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    bytes.len().hash(&mut h);
    bytes.hash(&mut h);
    h.finish()
}

/// Deduplicate exact-repeat base64 image blocks inside LiveTail Anthropic `tool_result` arrays
/// against identical earlier verbatim `tool_result` images in the current request (`0..turn_idx`).
/// Replaces only exact byte-identical base64 repeats with a concise `[llmtrim:dedup]` text block
/// referencing the earlier `tool_use_id`, preserving any `cache_control` marker on the block.
fn dedup_live_tool_result_images(req: &mut Request) {
    let mutations: Vec<(String, usize, u32, Value)> = {
        let Some(messages) = req.raw().get("messages").and_then(Value::as_array) else {
            return;
        };
        let live_start = crate::provider::live_image_start(req, messages);
        if live_start >= messages.len() {
            return;
        }
        // Quick read-only check: only scan earlier turns if the live tail actually has an image
        // inside a non-error `tool_result`.
        let has_live_tr_image = messages[live_start..].iter().any(|m| {
            m.get("content")
                .and_then(Value::as_array)
                .is_some_and(|blocks| {
                    blocks.iter().any(|b| {
                        b.get("type").and_then(Value::as_str) == Some("tool_result")
                            && !b.get("is_error").and_then(Value::as_bool).unwrap_or(false)
                            && b.get("content")
                                .and_then(Value::as_array)
                                .is_some_and(|inner| {
                                    inner.iter().any(|p| {
                                        p.get("type").and_then(Value::as_str) == Some("image")
                                            && p.pointer("/source/type").and_then(Value::as_str)
                                                == Some("base64")
                                            && p.pointer("/source/data")
                                                .and_then(Value::as_str)
                                                .is_some()
                                    })
                                })
                    })
                })
        });
        if !has_live_tr_image {
            return;
        }

        // Index earlier verbatim base64 images `(media_type, data_len, hash) -> (turn_idx, call_id, data)`.
        let mut seen: std::collections::HashMap<(&str, usize, u64), (usize, String, &str)> =
            std::collections::HashMap::new();
        let mut out = Vec::new();
        for (turn_idx, msg) in messages.iter().enumerate() {
            let Some(blocks) = msg.get("content").and_then(Value::as_array) else {
                continue;
            };
            for (block_idx, block) in blocks.iter().enumerate() {
                if block.get("type").and_then(Value::as_str) != Some("tool_result")
                    || block
                        .get("is_error")
                        .and_then(Value::as_bool)
                        .unwrap_or(false)
                {
                    continue;
                }
                let call_id = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .unwrap_or("earlier");
                let Some(parts) = block.get("content").and_then(Value::as_array) else {
                    continue;
                };
                for (part_idx, part) in parts.iter().enumerate() {
                    if part.get("type").and_then(Value::as_str) != Some("image")
                        || part.pointer("/source/type").and_then(Value::as_str) != Some("base64")
                    {
                        continue;
                    }
                    let Some(data) = part.pointer("/source/data").and_then(Value::as_str) else {
                        continue;
                    };
                    if data.len() < 256 {
                        continue;
                    }
                    let media_type = part
                        .pointer("/source/media_type")
                        .and_then(Value::as_str)
                        .unwrap_or("image");
                    let h = stable_hash64(data.as_bytes());
                    let key = (media_type, data.len(), h);
                    if turn_idx >= live_start
                        && let Some((anc_turn, anc_id, anc_data)) = seen.get(&key)
                        && *anc_turn < turn_idx
                        && *anc_data == data
                    {
                        let approx_bytes = (data.len() * 3) / 4;
                        let mut repl = serde_json::json!({
                            "type": "text",
                            "text": format!(
                                "[llmtrim:dedup] Identical image already in current context (tool_use_id={anc_id}, {media_type}, ~{approx_bytes} bytes, hash={h:016x})."
                            )
                        });
                        if let Some(cc) = part.get("cache_control")
                            && let Some(obj) = repl.as_object_mut()
                        {
                            obj.insert("cache_control".to_string(), cc.clone());
                        }
                        out.push((
                            format!("/messages/{turn_idx}/content/{block_idx}/content/{part_idx}"),
                            turn_idx,
                            block_idx as u32,
                            repl,
                        ));
                    } else {
                        seen.entry(key)
                            .or_insert_with(|| (turn_idx, call_id.to_string(), data));
                    }
                }
            }
        }
        out
    };

    for (ptr, turn_idx, block_idx, repl) in mutations {
        if req.set(&ptr, repl) {
            req.record_block_provenance(turn_idx, block_idx, BlockProvenance::Dedup);
        }
    }
}

fn ancestor_was_compressed(
    req: &Request,
    rec: &ToolResultRecord,
    raw_text: Option<&str>,
) -> bool {
    if req
        .prior_provenance(rec.turn_index, rec.block_index)
        .is_some_and(BlockProvenance::is_compressed)
    {
        return true;
    }
    if let Some(text) = raw_text {
        let t = text.trim_start();
        if t.starts_with("[llmtrim:dedup]")
            || t.starts_with("[llmtrim:delta")
            || t.starts_with("[llmtrim:ccr")
            || t.starts_with("[llmtrim: showing ")
            || text.contains("[llmtrim: full output: llmtrim recall ")
        {
            return true;
        }
    }
    false
}

fn find_most_recent_file_read<'a>(
    results: &'a [ToolResultRecord],
    canonical_path: &str,
    ancestor_limit: usize,
    candidate_turn: usize,
) -> Option<(usize, &'a ToolResultRecord)> {
    let upper = ancestor_limit.min(candidate_turn);
    results
        .iter()
        .enumerate()
        .rev()
        .find(|(_, r)| {
            r.turn_index < upper
                && !r.is_error
                && matches!(
                    r.invocation.as_ref().and_then(|i| i.target_key.as_ref()),
                    Some(TargetKey::FileRead { canonical_path: p, .. }) if p == canonical_path
                )
        })
}

#[allow(clippy::too_many_arguments)]
fn find_exact_ancestor<'a>(
    results: &'a [ToolResultRecord],
    raw_texts: &[Option<String>],
    mutated_indices: &HashSet<usize>,
    target_key: &TargetKey,
    ancestor_limit: usize,
    candidate_turn: usize,
    is_file_read: bool,
    curr_hash: u64,
    curr_len: usize,
) -> Option<(&'a ToolResultRecord, usize)> {
    let upper = ancestor_limit.min(candidate_turn);
    for (idx, r) in results.iter().enumerate().rev() {
        if r.turn_index >= upper || r.is_error || mutated_indices.contains(&idx) {
            continue;
        }
        let Some(anc_key) = r.invocation.as_ref().and_then(|i| i.target_key.as_ref()) else {
            continue;
        };
        if anc_key != target_key {
            continue;
        }
        let Some(raw) = raw_texts[idx].as_deref() else {
            continue;
        };
        let (body, _) = split_system_reminder(raw);
        let norm = if is_file_read {
            strip_line_numbers(body)
        } else {
            NormalizedText::unchanged(body)
        };
        if norm.text.len() == curr_len && stable_hash64(norm.text.as_bytes()) == curr_hash {
            return Some((r, idx));
        }
    }
    None
}

fn find_latest_verbatim_full_file_ancestor<'a>(
    req: &Request,
    results: &'a [ToolResultRecord],
    raw_texts: &[Option<String>],
    mutated_indices: &HashSet<usize>,
    canonical_path: &str,
    ancestor_limit: usize,
    candidate_turn: usize,
) -> Option<(usize, &'a ToolResultRecord)> {
    let upper = ancestor_limit.min(candidate_turn);
    for (idx, r) in results.iter().enumerate().rev() {
        if r.turn_index >= upper || r.is_error || mutated_indices.contains(&idx) {
            continue;
        }
        let Some(TargetKey::FileRead {
            canonical_path: p,
            offset: None,
            limit: None,
        }) = r.invocation.as_ref().and_then(|i| i.target_key.as_ref())
        else {
            continue;
        };
        if p != canonical_path {
            continue;
        }
        if ancestor_was_compressed(req, r, raw_texts[idx].as_deref()) {
            continue;
        }
        return Some((idx, r));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ProviderKind;
    use crate::provider::for_kind;
    use serde_json::json;

    fn numbered_file(lines: &[String]) -> String {
        lines
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{:>6}→{l}\n", i + 1))
            .collect()
    }

    #[test]
    fn strip_line_numbers_normalizes_claude_read_output() {
        let src: Vec<String> = (1..=50).map(|i| format!("let x_{i} = {i};")).collect();
        let numbered = numbered_file(&src);
        let norm = strip_line_numbers(&numbered);
        assert!(norm.stripped_line_numbers);
        assert_eq!(norm.line_count, 50);
        assert!(norm.text.starts_with("let x_1 = 1;\n"));
        assert!(!norm.text.contains('→'));
    }

    #[test]
    fn top_of_file_edit_on_line_numbered_read_emits_compact_delta() {
        let mut base_lines: Vec<String> = (1..=400)
            .map(|i| format!("fn worker_step_{i}(input: usize) -> usize {{ input + {i} }}"))
            .collect();
        let base_numbered = numbered_file(&base_lines);
        base_lines.insert(10, "fn inserted_helper() -> bool { true }".to_string());
        let curr_numbered = numbered_file(&base_lines);

        let body = json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_read1", "name": "Read", "input": {"file_path": "src/worker.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_read1", "content": base_numbered}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_read2", "name": "Read", "input": {"file_path": "src/worker.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_read2", "content": curr_numbered}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(2));
        let p = for_kind(ProviderKind::Anthropic);
        let stage = DedupDeltaStage::default();
        let mut plan = Vec::new();
        stage.apply(&mut req, p.as_ref(), &mut plan).unwrap();

        let out = req.get_str("/messages/3/content/0/content").unwrap();
        assert!(out.starts_with("[llmtrim:delta vs tool_use_id=t_read1 `src/worker.rs` | 400->401 lines]"), "got: {out}");
        assert!(out.contains("+fn inserted_helper() -> bool { true }"));
        assert!(!out.contains("recall="), "no recall handle when RecallCapability::None");
        assert_eq!(
            req.block_provenance().get(&(3, 0)),
            Some(&BlockProvenance::Delta)
        );
    }

    #[test]
    fn failed_edit_escalates_recovery_read_to_verbatim_and_marks_exempt() {
        let base_lines: Vec<String> = (1..=400)
            .map(|i| format!("let line_{i} = {i};"))
            .collect();
        let base_numbered = numbered_file(&base_lines);
        let body = json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r1", "name": "Read", "input": {"file_path": "src/a.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r1", "content": base_numbered}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_e1", "name": "Edit", "input": {"file_path": "src/a.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_e1", "is_error": true, "content": "old_string not found"}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r2", "name": "Read", "input": {"file_path": "src/a.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r2", "content": base_numbered}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(4));
        let p = for_kind(ProviderKind::Anthropic);
        let stage = DedupDeltaStage::default();
        stage.apply(&mut req, p.as_ref(), &mut Vec::new()).unwrap();

        let out = req.get_str("/messages/5/content/0/content").unwrap();
        assert!(!out.starts_with("[llmtrim:"), "recovery Read must stay verbatim");
        assert!(req.is_dedup_exempt("/messages/5/content/0/content"));
    }

    #[test]
    fn reread_after_skeleton_provenance_escalates_to_verbatim() {
        let content = "fn keep() { println!(\"hello\"); }\n".repeat(120);
        let body = json!({
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r1", "name": "Read", "input": {"file_path": "src/b.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r1", "content": content}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r2", "name": "Read", "input": {"file_path": "src/b.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r2", "content": content}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(2));
        req.set_prior_provenance([((1, 0), BlockProvenance::Skeleton)].into_iter().collect());
        let p = for_kind(ProviderKind::Anthropic);
        DedupDeltaStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        let out = req.get_str("/messages/3/content/0/content").unwrap();
        assert!(!out.starts_with("[llmtrim:"), "re-read after skeletonized read must be verbatim");
        assert!(req.is_dedup_exempt("/messages/3/content/0/content"));
    }

    #[test]
    fn dedup_delta_finds_ancestors_past_stale_live_tail_start_and_respects_cache_control() {
        let content = "pub fn stable_symbol() -> usize { 42 }\n".repeat(90);
        let body = json!({
            "model": "claude-opus-5-6",
            "messages": [
                {"role": "user", "content": "start"},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r1", "name": "Read", "input": {"file_path": "src/lib.rs", "offset": 1, "limit": 90}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r1", "content": content}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r2", "name": "Read", "input": {"file_path": "src/lib.rs", "offset": 1, "limit": 90}}
                ]},
                {"role": "user", "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t_r2",
                        "content": content,
                        "cache_control": {"type": "ephemeral"}
                    }
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        // Stale live_tail_start=1 (before t_r1 at turn 2): t_r1 must remain untouched (frozen
        // by cache_control on turn 4) AND still serve as a verbatim ancestor for t_r2 at turn 4.
        req.set_live_tail_start(Some(1));
        let p = for_kind(ProviderKind::Anthropic);
        DedupDeltaStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        assert_eq!(
            req.get_str("/messages/2/content/0/content").unwrap(),
            content,
            "turn 2 inside cache_control prefix must remain untouched"
        );
        let out = req.get_str("/messages/4/content/0/content").unwrap();
        assert!(
            out.starts_with("[llmtrim:dedup]"),
            "identical repeat slice at turn 4 must dedup against verbatim turn 2 even with stale live_tail_start: {out}"
        );
    }

    #[test]
    fn dedup_delta_ignores_volatile_system_reminder_while_preserving_live_reminder() {
        let file_body = numbered_file(
            &(1..=120)
                .map(|i| format!("pub fn sym_{i:03}() -> usize {{ {i} }}"))
                .collect::<Vec<_>>(),
        );
        let read1 = format!(
            "{file_body}\n<system-reminder>\nOld reminder turn 1.\n</system-reminder>"
        );
        let read2 = format!(
            "{file_body}\n<system-reminder>\nFresh reminder turn 4: important note.\n</system-reminder>"
        );
        let body = json!({
            "model": "claude-opus-5-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r1", "name": "Read", "input": {"file_path": "src/m.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r1", "content": read1}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_r2", "name": "Read", "input": {"file_path": "src/m.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_r2", "content": read2, "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(2));
        let p = for_kind(ProviderKind::Anthropic);
        DedupDeltaStage::default()
            .apply(&mut req, p.as_ref(), &mut Vec::new())
            .unwrap();

        let out = req.get_str("/messages/3/content/0/content").unwrap();
        assert!(out.starts_with("[llmtrim:dedup]"), "must dedup despite differing reminder: {out}");
        assert!(
            out.contains("<system-reminder>\nFresh reminder turn 4: important note.\n</system-reminder>"),
            "must preserve live system-reminder verbatim: {out}"
        );
    }

    #[test]
    fn dedup_delta_deduplicates_exact_repeat_tool_result_base64_image_in_live_tail() {
        let img_b64 = "A".repeat(4096);
        let body = json!({
            "model": "claude-opus-5-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_img1", "name": "Read", "input": {"file_path": "shots/zoom.png"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_img1", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}}
                    ]}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_img2", "name": "Read", "input": {"file_path": "shots/zoom.png"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_img2", "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}}
                    ], "cache_control": {"type": "ephemeral"}}
                ]}
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(2));
        let p = for_kind(ProviderKind::Anthropic);
        let counter = crate::tokenizer::counter_for(ProviderKind::Anthropic, Some("claude-opus-5-6")).unwrap();
        let stages: Vec<Box<dyn Transform>> = vec![Box::new(DedupDeltaStage::default())];
        let outcome = crate::pipeline::run(&mut req, p.as_ref(), counter.as_ref(), &stages);

        assert!(outcome.stages[0].applied, "image dedup must pass InputTokens gate");
        assert!(
            outcome.input_tokens_after.0 + 1000 < outcome.input_tokens_before.0,
            "expected ~1200 image tokens saved: {} -> {}",
            outcome.input_tokens_before.0,
            outcome.input_tokens_after.0
        );
        // Frozen turn 1 image remains untouched verbatim.
        assert_eq!(
            req.raw().pointer("/messages/1/content/0/content/0/type").and_then(Value::as_str),
            Some("image")
        );
        // Live turn 3 duplicate image replaced with `[llmtrim:dedup]` text back-reference.
        assert_eq!(
            req.raw().pointer("/messages/3/content/0/content/0/type").and_then(Value::as_str),
            Some("text")
        );
        let dedup_text = req
            .raw()
            .pointer("/messages/3/content/0/content/0/text")
            .and_then(Value::as_str)
            .unwrap();
        assert!(dedup_text.starts_with("[llmtrim:dedup] Identical image"), "got: {dedup_text}");
        assert!(dedup_text.contains("tool_use_id=t_img1"), "got: {dedup_text}");
    }
}
