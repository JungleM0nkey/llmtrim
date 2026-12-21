//! v1.1.1 end-to-end verification & benchmark suite for `llmtrim`.
//!
//! Covers:
//! 1. 12-turn Claude Code + `rtk` realistic coding session:
//!    - Turn 1: 500-line `<line_num>→` Rust `Read` (`src/worker/pool.rs`)
//!    - Turn 2: `Bash` `rtk cargo test` 40-line summary (preserved verbatim by `PreCompactedShell`)
//!    - Turn 3: Unchanged repeat `Read` -> Rule A `[llmtrim:dedup]`
//!    - Turn 4: Bulky 4,000-token MCP JSON (`mcp__github__list_pulls`) -> `CcrStage` `[llmtrim:ccr handle=r_...]`
//!      backed by `RecallStore` + Guard-2 escalation re-read of `src/worker/pool.rs`
//!    - Turn 5: `Edit` + re-`Read` of `src/worker/pool.rs` (3-line edit near line 12) -> Rule B
//!      `[llmtrim:delta]` with exact line-for-line unified-diff reconstruction
//!    - Turn 6: Failed `Edit` (`is_error: true`) + recovery `Read` -> 100% verbatim escalation
//!    - Turn 7: Dynamic `tool_reference` addition to `tools[]` -> preserved across `memo::replay`
//!    - Turns 8–12: Recall query (`InternalRecall`), additional dedup/delta/CCR, `O(handles)` pin-touching
//!    - 100% `FrozenPrefix` byte-identity across all consecutive turns (excluding shifted `cache_control`)
//!    - 25 warm iterations (300 requests) wall-clock latency `p50`/`p95`/`p99` & session token savings %
//! 2. `RecallStore` + binary length-delimited IPC (`wire::serve_connection` over `tokio::io::duplex`):
//!    - `QUERY` (`lines`, `grep`, `query` BM25), `DESCRIBE` hydration, expired/unknown handle hint,
//!      and per-session 25% active-pin fair-share isolation
//! 3. `tool_stub` break-even economics & strict-mode safety on a 30-tool Anthropic request over a
//!    10-turn 5m-TTL session (`2.15×` cached prefix multiplier)
//! 4. End-to-end SQLite ledger (`Tracker::open_at`) recording of real `StageSavings` (`dedup_delta`,
//!    `ccr`, `tool_stub`), `stage_savings_summary()`, and `dashboard::format_stage_savings_line()`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use llmtrim::recall::{
    Admission, Limits, MAX_PROTOCOL_RESPONSE_BYTES, RecallQuery, RecallStore, SharedStore,
};
use llmtrim_core::config::DenseConfig;
use llmtrim_core::ir::{ProviderKind, Request};
use llmtrim_core::memo::{self, DEFAULT_CAPACITY, Memo};
use llmtrim_core::pipeline::{self, StageReport};
use llmtrim_core::provider::for_kind;
use llmtrim_core::session::{
    BlockProvenance, EffectiveBackend, RecallCapability, RecoverableMeta, RouteContext,
    SessionLookup,
};
use llmtrim_core::stages::tool_stub::extract_raw_tool_schemas;
use llmtrim_core::tokenizer::counter_for;
use llmtrim_ledger::dashboard::{self, Dashboard, DashboardTotals};
use llmtrim_ledger::tracking::{Record, StageSavings, Tracker};
use serde_json::{Map, Value, json};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// `SessionLookup` wired to a real in-memory `llmtrim::recall::RecallStore`.
struct RecallSessionLookup {
    route: RouteContext,
    store: SharedStore,
    prior_provenance: BTreeMap<(usize, u32), BlockProvenance>,
    touched_handles: Vec<String>,
}

impl RecallSessionLookup {
    fn new(
        route: RouteContext,
        store: SharedStore,
        prior_provenance: BTreeMap<(usize, u32), BlockProvenance>,
    ) -> Self {
        Self {
            route,
            store,
            prior_provenance,
            touched_handles: Vec::new(),
        }
    }
}

impl SessionLookup for RecallSessionLookup {
    fn route_context(&self) -> &RouteContext {
        &self.route
    }

    fn prior_block_provenance(&self, msg_index: usize, block_idx: u32) -> Option<BlockProvenance> {
        self.prior_provenance.get(&(msg_index, block_idx)).copied()
    }

    fn store_recoverable(&mut self, meta: RecoverableMeta, raw: Arc<str>) -> Option<String> {
        match self
            .store
            .admit_with_meta(&meta.session_id, raw.as_bytes().to_vec(), meta.target_hint)
        {
            Ok(Admission::Stored(handle)) => Some(handle),
            Ok(Admission::Seen) | Err(_) => None,
        }
    }

    fn touch_pinned_handles(&mut self, handle_ids: &[String]) {
        self.store.touch_pinned(handle_ids);
        self.touched_handles.extend(handle_ids.iter().cloned());
    }
}

/// Recursively strip Anthropic `cache_control` markers for byte-identical prefix comparison.
fn strip_cache_control(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                if k == "cache_control" {
                    continue;
                }
                out.insert(k.clone(), strip_cache_control(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_cache_control).collect()),
        other => other.clone(),
    }
}

/// Count all `cache_control` keys present anywhere in a JSON tree.
fn count_cache_control_markers(v: &Value) -> usize {
    match v {
        Value::Object(map) => {
            let own = usize::from(map.contains_key("cache_control"));
            own + map
                .values()
                .map(count_cache_control_markers)
                .sum::<usize>()
        }
        Value::Array(arr) => arr.iter().map(count_cache_control_markers).sum(),
        _ => 0,
    }
}

/// Attach up to 4 sliding Anthropic `cache_control` breakpoints onto `messages` (mirroring
/// Claude Code's sliding breakpoint placement, always marking the newest tail block).
fn attach_sliding_cache_control(msgs: &mut [Value]) {
    if msgs.is_empty() {
        return;
    }
    let last = msgs.len() - 1;
    let candidates = [0, last / 3, (2 * last) / 3, last];
    let mut seen = HashSet::new();
    let mut applied = 0usize;
    for idx in candidates {
        if applied >= 4 || !seen.insert(idx) {
            continue;
        }
        if let Some(arr) = msgs[idx].get_mut("content").and_then(Value::as_array_mut)
            && let Some(block) = arr.last_mut().and_then(Value::as_object_mut)
        {
            block.insert("cache_control".into(), json!({"type": "ephemeral"}));
            applied += 1;
        }
    }
}

/// Format lines in Claude Code's `<line_num>→` Read gutter.
///
/// Using width 7 ensures lines 1..=999 carry at least 4 leading spaces so `toolout`'s
/// `is_source_dump` recognizes the file read as source code while `dedup_delta`'s
/// `strip_line_numbers` strips the `<spaces><digits>→` prefix cleanly.
fn numbered_lines(lines: &[String]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>7}→{l}\n", i + 1))
        .collect()
}

/// Generate a 500-line Rust file (`src/worker/pool.rs`) under ~2,450 estimated tokens so its
/// initial `Read` stays verbatim in context (below `ccr_trigger_tokens = 2500`) while still
/// comfortably exceeding `dedup_delta_min_tokens = 300`.
fn make_pool_rs_500_lines() -> Vec<String> {
    let mut lines = Vec::with_capacity(500);
    // 100 5-line Rust functions = exactly 500 lines (~9,400 bytes numbered -> ~2,350 est tokens).
    for i in 0..100 {
        lines.push(format!("pub fn w{i:02}(x:u32)->u32{{"));
        lines.push(format!(" let a=x+{i};"));
        lines.push(format!(" a^{i}"));
        lines.push("}".to_string());
        lines.push(String::new());
    }
    assert_eq!(lines.len(), 500);
    lines
}

/// Compact 40-line `rtk cargo test` summary (must never be middle-clipped by `toolout`).
fn make_rtk_cargo_test_40_lines() -> String {
    let mut out = Vec::with_capacity(40);
    out.push("rtk cargo test -p llmtrim-core (filtered)".to_string());
    out.push("running 36 tests".to_string());
    for i in 1..=36 {
        out.push(format!("test worker::pool::case_{i:02} ... ok (0.{i:02}ms)"));
    }
    out.push("test result: ok. 36 passed; 0 failed; 0 ignored; finished in 0.41s".to_string());
    out.push("rtk summary: 36/36 passed (saved 84% vs raw cargo output)".to_string());
    assert_eq!(out.len(), 40);
    out.join("\n")
}

/// Build a bulky ~4,000-token (~16,400-byte) MCP JSON response (`mcp__github__list_pulls`),
/// formatted as one compact JSON record per line (realistic MCP wire format, also line-addressable
/// for `RecallStore` BM25/grep queries).
fn make_bulky_mcp_json_4000_tokens(repo: &str, seed: usize) -> String {
    let mut lines = Vec::with_capacity(28);
    lines.push(format!("{{\"repository\":\"{repo}\",\"total_open\":26,\"pull_requests\":["));
    for i in 1..=26 {
        let pr_num = seed * 100 + i;
        let comma = if i < 26 { "," } else { "" };
        let item = json!({
            "number": pr_num,
            "repo": repo,
            "state": "open",
            "title": format!("feat(worker): optimize shard queue batching stage #{pr_num}"),
            "author": format!("contributor_{}", i % 11),
            "branch": format!("feat/shard-queue-{pr_num}"),
            "base": "main",
            "draft": i % 7 == 0,
            "labels": ["performance", "v1.1", format!("area-{}", i % 5)],
            "summary": format!(
                "Pull request #{pr_num} refactors lock contention around backpressure semaphore \
                 drain metrics and adds regression tests for queue slot #{i} across workers."
            ),
            "changed_files": 3 + (i % 9),
            "additions": 40 + i * 7,
            "deletions": 12 + i * 3,
            "ci_status": if i % 6 == 0 { "pending" } else { "success" },
            "updated_at": format!("2026-12-{:02}T09:{:02}:00Z", 1 + (i % 20), i % 60),
        });
        lines.push(format!("{}{comma}", serde_json::to_string(&item).unwrap()));
    }
    lines.push("]}".to_string());
    lines.join("\n")
}

/// Apply a unified diff (from `similar::TextDiff::unified_diff`) onto `base_lines` to verify
/// exact line-for-line patch reconstruction.
fn apply_unified_diff(base_lines: &[String], diff_text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut base_pos: usize = 0;
    let mut in_hunk = false;

    for line in diff_text.lines() {
        if let Some(rest) = line.strip_prefix("@@ -") {
            let old_part = rest.split_whitespace().next().unwrap();
            let old_start: usize = old_part
                .split(',')
                .next()
                .unwrap()
                .parse()
                .expect("valid hunk start");
            let target_pos = old_start.saturating_sub(1);
            while base_pos < target_pos {
                out.push(base_lines[base_pos].clone());
                base_pos += 1;
            }
            in_hunk = true;
            continue;
        }
        if !in_hunk {
            continue;
        }
        if let Some(ctx) = line.strip_prefix(' ') {
            assert_eq!(base_lines[base_pos], ctx, "context line mismatch");
            out.push(ctx.to_string());
            base_pos += 1;
        } else if let Some(del) = line.strip_prefix('-') {
            assert_eq!(base_lines[base_pos], del, "deleted line mismatch");
            base_pos += 1;
        } else if let Some(add) = line.strip_prefix('+') {
            out.push(add.to_string());
        }
    }

    while base_pos < base_lines.len() {
        out.push(base_lines[base_pos].clone());
        base_pos += 1;
    }
    out
}

/// Extract an opaque 45-char `r_<43-base64url>` handle from a CCR stub header.
fn extract_ccr_handle(stub: &str) -> Option<String> {
    let marker = "handle=";
    let start = stub.find(marker)? + marker.len();
    let rest = &stub[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
        .unwrap_or(rest.len());
    let handle = &rest[..end];
    (handle.starts_with("r_") && handle.len() == 45).then(|| handle.to_string())
}

/// Mirror `serve.rs::compute_stage_savings`: aggregate v1.1 stage token deltas from reports.
fn compute_stage_savings(stages: &[StageReport]) -> StageSavings {
    let mut out = StageSavings::default();
    for s in stages {
        if !s.applied {
            continue;
        }
        let saved = s.tokens_before.0.saturating_sub(s.tokens_after.0) as i64;
        match s.name.as_str() {
            "dedup_delta" => out.dedup_delta = out.dedup_delta.saturating_add(saved),
            "ccr" => out.ccr = out.ccr.saturating_add(saved),
            "tool_stub" => out.tool_stub = out.tool_stub.saturating_add(saved),
            _ => {}
        }
    }
    out
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    assert!(!sorted.is_empty());
    let idx = ((p * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

fn base_claude_code_tools() -> Vec<Value> {
    vec![
        json!({
            "name": "Read",
            "description": "Read a file from the local workspace with line numbers.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["file_path"]
            }
        }),
        json!({
            "name": "Edit",
            "description": "Apply a targeted string replacement edit to a file.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"}
                },
                "required": ["file_path", "old_string", "new_string"]
            }
        }),
        json!({
            "name": "Bash",
            "description": "Run a shell command in the workspace.",
            "input_schema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"]
            }
        }),
        json!({
            "name": "mcp__github__list_pulls",
            "description": "List open pull requests for a repository.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string"},
                    "state": {"type": "string"}
                },
                "required": ["repo"]
            }
        }),
        json!({
            "name": "llmtrim_recall_query",
            "description": "Query a recalled payload handle by line range, regex grep, or BM25 terms.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "handle": {"type": "string"},
                    "lines": {"type": "array", "items": {"type": "integer"}},
                    "grep": {"type": "string"},
                    "query": {"type": "string"},
                    "max_lines": {"type": "integer"}
                },
                "required": ["handle"]
            }
        }),
        json!({
            "name": "llmtrim_tool_describe",
            "description": "Hydrate the full JSON schema of a stubbed tool by name.",
            "input_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"]
            }
        }),
    ]
}

fn dynamic_pull_diff_tool() -> Value {
    json!({
        "name": "mcp__github__get_pull_diff",
        "description": "Fetch the unified diff and review metadata for a pull request.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string"},
                "pull_number": {"type": "integer"}
            },
            "required": ["repo", "pull_number"]
        }
    })
}

/// Pre-built 12-turn Claude Code + `rtk` session fixture.
struct TwelveTurnSession {
    turns: Vec<Value>,
    pool_base_lines: Vec<String>,
    pool_edited_lines: Vec<String>,
    pool_edited_numbered: String,
    rtk_summary: String,
    mcp_pulls_json: String,
}

impl TwelveTurnSession {
    fn build() -> Self {
        let pool_base_lines = make_pool_rs_500_lines();
        let pool_base_numbered = numbered_lines(&pool_base_lines);

        // 3-line edit near line 12 (inserting 2 lines + modifying 1 line, shifting all
        // subsequent line numbers to exercise `<line_num>→` stripping before Myers diff).
        let mut pool_edited_lines = pool_base_lines.clone();
        pool_edited_lines[11] = " let a=x+200; // tuned".to_string();
        pool_edited_lines.insert(12, " let guard=a&0xff;".to_string());
        pool_edited_lines.insert(13, " let _=guard;".to_string());
        let pool_edited_numbered = numbered_lines(&pool_edited_lines);

        let rtk_summary = make_rtk_cargo_test_40_lines();
        let mcp_pulls_json = make_bulky_mcp_json_4000_tokens("apehost/llmtrim", 1);

        let base_tools = base_claude_code_tools();
        let mut expanded_tools = base_tools.clone();
        expanded_tools.push(dynamic_pull_diff_tool());

        let mut msgs: Vec<Value> = Vec::new();
        let mut turns: Vec<Value> = Vec::with_capacity(12);

        let snapshot = |msgs: &[Value], tools: &[Value]| -> Value {
            let mut req_msgs = msgs.to_vec();
            attach_sliding_cache_control(&mut req_msgs);
            json!({
                "model": "claude-sonnet-4-6",
                "system": "You are Claude Code working in a Rust repository with rtk and llmtrim.",
                "tools": tools,
                "messages": req_msgs,
            })
        };

        // Turn 1: Read 500-line `<line_num>→` Rust file (`src/worker/pool.rs`).
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "text", "text": "Inspect src/worker/pool.rs, run rtk cargo test, review PRs, and apply a targeted fix near line 12."}]
        }));
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_read_1", "name": "Read", "input": {"file_path": "src/worker/pool.rs"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_read_1", "content": pool_base_numbered}]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 2: `Bash` `rtk cargo test` (compact 40-line `rtk` summary — must NOT be clipped).
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_rtk_1", "name": "Bash", "input": {"command": "rtk cargo test"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_rtk_1", "content": rtk_summary}]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 3: Unchanged repeat `Read` of `src/worker/pool.rs` -> Rule A `[llmtrim:dedup]`.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_read_2", "name": "Read", "input": {"file_path": "src/worker/pool.rs"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_read_2", "content": pool_base_numbered}]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 4: Bulky 4,000-token MCP JSON response (`mcp__github__list_pulls`) -> CCR stub,
        // paired with a re-Read of `src/worker/pool.rs` after Turn 3's `[llmtrim:dedup]`
        // (exercises Guard 2 re-read escalation to verbatim so Turn 5 has a fresh verbatim
        // most-recent ancestor for Rule B delta).
        msgs.push(json!({
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "tu_mcp_pr", "name": "mcp__github__list_pulls", "input": {"repo": "apehost/llmtrim", "state": "open"}},
                {"type": "tool_use", "id": "tu_read_2b", "name": "Read", "input": {"file_path": "src/worker/pool.rs"}}
            ]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_mcp_pr", "content": mcp_pulls_json},
                {"type": "tool_result", "tool_use_id": "tu_read_2b", "content": pool_base_numbered}
            ]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 5: Successful `Edit` + re-`Read` of `src/worker/pool.rs` (3-line edit near line 12)
        // -> Rule B `[llmtrim:delta]` with minimal hunk, exact reconstruction & 256-bit recall handle.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_edit_ok", "name": "Edit", "input": {"file_path": "src/worker/pool.rs", "old_string": " let a=x+2;", "new_string": " let a=x+200; // tuned"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_edit_ok", "content": "Applied edit to src/worker/pool.rs."}]
        }));
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_read_3", "name": "Read", "input": {"file_path": "src/worker/pool.rs"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_read_3", "content": pool_edited_numbered}]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 6: Failed `Edit` (`is_error: true`) + recovery `Read` of `src/worker/pool.rs`
        // -> recovery `Read` must ship 100% verbatim.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_edit_fail", "name": "Edit", "input": {"file_path": "src/worker/pool.rs", "old_string": "nonexistent_snippet", "new_string": "replacement"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_edit_fail", "is_error": true, "content": "Error: old_string not found in src/worker/pool.rs"}]
        }));
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_read_4", "name": "Read", "input": {"file_path": "src/worker/pool.rs"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_read_4", "content": pool_edited_numbered}]
        }));
        turns.push(snapshot(&msgs, &base_tools));

        // Turn 7: Dynamic `tool_reference` addition (`mcp__github__get_pull_diff`) to `tools[]`
        // + targeted lookup on `src/worker/pool.rs`.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_grep_1", "name": "Bash", "input": {"command": "rtk grep guard src/worker/pool.rs"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_grep_1", "content": "src/worker/pool.rs:13: let guard=a&0xff;\nsrc/worker/pool.rs:14: let _=guard;"}]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        // Turn 8: `llmtrim_recall_query` result (`OriginClass::InternalRecall` -> untouched).
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_recall_q", "name": "llmtrim_recall_query", "input": {"handle": "r_placeholder", "grep": "semaphore"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_recall_q", "content": "12: \"summary\": \"Pull request #101 refactors lock contention around backpressure semaphore drain metrics.\""}]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        // Turn 9: Narrow-slice `Read` (`offset: 10, limit: 25`) around the line-12 edit
        // -> verifies Guard 3 narrow-slice verbatim passthrough (`< ccr_trigger_tokens`).
        let narrow_slice: String = pool_edited_lines[9..34]
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{:>7}→{l}\n", 10 + i))
            .collect();
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_read_slice", "name": "Read", "input": {"file_path": "src/worker/pool.rs", "offset": 10, "limit": 25}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_read_slice", "content": narrow_slice}]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        // Turn 10: Dynamic `mcp__github__get_pull_diff` invocation returning concise diff summary.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_pr_diff_1", "name": "mcp__github__get_pull_diff", "input": {"repo": "apehost/llmtrim", "pull_number": 101}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_pr_diff_1", "content": "PR #101 diff summary: 3 files changed (+47/-15) in src/worker/pool.rs and tests/."}]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        // Turn 11: Compact `rtk git diff --stat` check.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_rtk_diff", "name": "Bash", "input": {"command": "rtk git diff --stat"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_rtk_diff", "content": " src/worker/pool.rs | 4 +++-\n 1 file changed, 3 insertions(+), 1 deletion(-)"}]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        // Turn 12: Final `rtk cargo test` (repeat -> lossless exact dedup) + synthesis question.
        msgs.push(json!({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_rtk_2", "name": "Bash", "input": {"command": "rtk cargo test"}}]
        }));
        msgs.push(json!({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_rtk_2", "content": rtk_summary},
                {"type": "text", "text": "Summarize the pool.rs changes, test results, and open PR #101 impact."}
            ]
        }));
        turns.push(snapshot(&msgs, &expanded_tools));

        assert_eq!(turns.len(), 12);
        Self {
            turns,
            pool_base_lines,
            pool_edited_lines,
            pool_edited_numbered,
            rtk_summary,
            mcp_pulls_json,
        }
    }
}

/// Build a bulky ~500-token MCP tool schema (compatible with Anthropic `tools[]`).
fn make_bulky_mcp_tool(name: &str, strict: bool) -> Value {
    let mut props = Map::new();
    for i in 0..3 {
        props.insert(
            format!("param_{i}"),
            json!({
                "type": if i % 3 == 0 { "string" } else if i % 3 == 1 { "integer" } else { "array" },
                "title": format!("Parameter {i}"),
                "description": format!(
                    "Controls query pagination, shard filtering, retry backoff, and response \
                     projection for param_{i} on upstream endpoint {name}."
                ),
                "items": {"type": "string", "description": "Filter token element."}
            }),
        );
    }
    props.insert(
        "filter_expr".to_string(),
        json!({
            "type": "object",
            "description": "Structured nested predicate tree applied server-side before returning rows.",
            "properties": {
                "field": {"type": "string", "description": "Indexed column identifier"},
                "op": {"type": "string", "enum": ["eq", "neq", "gt", "lt", "in"], "description": "Predicate operator"},
                "value": {"type": "string", "description": "Serialized filter value"}
            },
            "additionalProperties": false
        }),
    );

    let mut tool = json!({
        "name": name,
        "description": format!(
            "Execute structured queries against {name} with cursor pagination. \
             Supports multi-shard filtering, deterministic sorting, and field projections."
        ),
        "input_schema": {
            "$defs": {
                "SortDirection": {
                    "type": "string",
                    "enum": ["asc", "desc"],
                    "description": "Ordering direction for returned records."
                }
            },
            "type": "object",
            "properties": Value::Object(props),
            "required": ["param_0", "filter_expr"],
            "additionalProperties": false
        }
    });
    if strict {
        tool.as_object_mut()
            .unwrap()
            .insert("strict".to_string(), Value::Bool(true));
    }
    tool
}

fn make_30_tool_anthropic_request() -> Value {
    let mut tools = Vec::with_capacity(30);
    // 3 core primitives (`Read` intentionally bulky >400 tok to prove exemption is by name;
    // `Edit`/`Bash` carry realistic standard schemas).
    tools.push(make_bulky_mcp_tool("Read", false));
    tools.push(json!({
        "name": "Edit",
        "description": "Apply a targeted string replacement edit to a workspace file.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Workspace-relative file path"},
                "old_string": {"type": "string", "description": "Exact text to replace"},
                "new_string": {"type": "string", "description": "Replacement text"}
            },
            "required": ["file_path", "old_string", "new_string"]
        }
    }));
    tools.push(json!({
        "name": "Bash",
        "description": "Execute a shell command in the workspace.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command string"},
                "timeout_ms": {"type": "integer", "description": "Optional timeout in milliseconds"}
            },
            "required": ["command"]
        }
    }));
    // 2 strict: true tools (must remain 100% untouched).
    tools.push(make_bulky_mcp_tool("mcp__payments__charge_invoice", true));
    tools.push(make_bulky_mcp_tool("mcp__deploy__promote_release", true));
    // 25 bulky MCP tools (~500 tokens each).
    for i in 1..=25 {
        tools.push(make_bulky_mcp_tool(
            &format!("mcp__workspace__query_service_{i:02}"),
            false,
        ));
    }
    assert_eq!(tools.len(), 30);

    json!({
        "model": "claude-sonnet-4-6",
        "system": "You are an autonomous coding agent with access to workspace MCP tools.",
        "tools": tools,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Inspect open incidents and summarize root causes."}]
            }
        ]
    })
}

// ---------------------------------------------------------------------------
// Test 1: Multi-turn Claude Code + rtk trace — savings, prefix stability, latency
// ---------------------------------------------------------------------------

#[test]
fn multi_turn_claude_code_rtk_trace_savings_prefix_stability_and_latency() {
    let fixture = TwelveTurnSession::build();
    let mut cfg = DenseConfig::preset("agent").expect("agent preset");
    cfg.assume_rtk_shell = true;

    let salt = b"anthropic|cc-rtk-12turn-v1.1";
    let route = RouteContext {
        session_id: "sess-cc-rtk-e2e".into(),
        backend: EffectiveBackend::AnthropicDirect,
        recall_cap: RecallCapability::McpTool,
        tool_describe_available: true,
        tool_stub_circuit_open: false,
        cache_rates: None,
    };

    // --- Pass 0 (functional verification + warmup) ---
    let memo_store = Memo::with_capacity(DEFAULT_CAPACITY);
    let recall_store: SharedStore = Arc::new(RecallStore::new(Limits::default()));
    let adapter = for_kind(ProviderKind::Anthropic);
    let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-6")).unwrap();

    let mut prev_wire_msgs: Vec<Value> = Vec::new();
    let mut total_wire_before: usize = 0;
    let mut total_wire_after: usize = 0;
    let mut turn4_ccr_handle: Option<String> = None;
    let mut max_pinned_handles_seen: usize = 0;

    for (turn_idx, original) in fixture.turns.iter().enumerate() {
        let orig_msgs = original["messages"].as_array().unwrap();
        let insp = memo::inspect_prefix(&memo_store, salt, original);
        assert_eq!(
            insp.live_tail_start,
            prev_wire_msgs.len(),
            "turn {}: live_tail_start must match previous turn message count",
            turn_idx + 1
        );

        let mut session = RecallSessionLookup::new(
            route.clone(),
            Arc::clone(&recall_store),
            insp.provenance.clone(),
        );
        if !insp.emitted_handles.is_empty() {
            session.touch_pinned_handles(&insp.emitted_handles);
            max_pinned_handles_seen = max_pinned_handles_seen.max(insp.emitted_handles.len());
        }

        let out = llmtrim_core::compress_with_session(
            &original.to_string(),
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            Some(insp.live_tail_start),
            insp.provenance,
            Vec::new(),
            &mut session,
        )
        .expect("compress_with_session");

        let mut compressed: Value = serde_json::from_str(&out.result.request_json).unwrap();
        let reused = memo::replay(&memo_store, salt, original, &mut compressed);
        assert_eq!(
            reused,
            prev_wire_msgs.len(),
            "turn {}: memo::replay must freeze all prior turns",
            turn_idx + 1
        );
        memo::record_with_provenance(
            &memo_store,
            salt,
            original,
            &compressed,
            &out.block_provenance,
        );

        let wire_msgs = compressed["messages"].as_array().unwrap().clone();
        assert_eq!(wire_msgs.len(), orig_msgs.len());

        // Strict FrozenPrefix byte-identity (excluding shifted `cache_control`).
        for i in 0..prev_wire_msgs.len() {
            assert_eq!(
                strip_cache_control(&wire_msgs[i]),
                strip_cache_control(&prev_wire_msgs[i]),
                "FrozenPrefix message {i} diverged on turn {}",
                turn_idx + 1
            );
        }
        assert!(
            count_cache_control_markers(&compressed) <= 4,
            "turn {}: Anthropic max 4 cache_control markers exceeded",
            turn_idx + 1
        );

        // Measure true wire tokens before vs after across the session.
        let orig_req = Request::from_value(ProviderKind::Anthropic, original.clone());
        let wire_req = Request::from_value(ProviderKind::Anthropic, compressed.clone());
        total_wire_before += pipeline::content_tokens(&orig_req, adapter.as_ref(), counter.as_ref());
        total_wire_after += pipeline::content_tokens(&wire_req, adapter.as_ref(), counter.as_ref());

        // Per-turn v1.1.1 functional assertions.
        match turn_idx + 1 {
            1 => {
                // Turn 1: initial 500-line Read stays verbatim in context.
                let t1_read = wire_msgs[2]["content"][0]["content"].as_str().unwrap();
                assert!(
                    !t1_read.starts_with("[llmtrim:"),
                    "Turn 1 Read must remain verbatim, got prefix: {}",
                    &t1_read[..t1_read.len().min(80)]
                );
                assert_eq!(t1_read.lines().count(), 500);
            }
            2 => {
                // Turn 2: `rtk cargo test` 40-line summary must NOT be middle-clipped by toolout.
                let t2_rtk = wire_msgs[4]["content"][0]["content"].as_str().unwrap();
                assert_eq!(
                    t2_rtk, fixture.rtk_summary,
                    "Turn 2 rtk cargo test summary must pass through verbatim"
                );
            }
            3 => {
                // Turn 3: unchanged repeat Read of `src/worker/pool.rs` -> Rule A `[llmtrim:dedup]`.
                let t3_dedup = wire_msgs[6]["content"][0]["content"].as_str().unwrap();
                assert!(
                    t3_dedup.starts_with("[llmtrim:dedup]"),
                    "Turn 3 repeat Read must fire Rule A [llmtrim:dedup], got: {t3_dedup}"
                );
                assert!(t3_dedup.contains("src/worker/pool.rs"));
                assert!(t3_dedup.contains("tool_use_id=tu_read_1"));
            }
            4 => {
                // Turn 4: bulky 4,000-token MCP JSON -> CCR stub with 256-bit handle in RecallStore.
                let t4_ccr = wire_msgs[8]["content"][0]["content"].as_str().unwrap();
                assert!(
                    t4_ccr.starts_with("[llmtrim:ccr handle=r_"),
                    "Turn 4 bulky MCP JSON must trigger CcrStage, got prefix: {}",
                    &t4_ccr[..t4_ccr.len().min(120)]
                );
                let handle = extract_ccr_handle(t4_ccr).expect("valid 256-bit r_ handle");
                let stored = recall_store
                    .get(&handle)
                    .expect("CCR handle must resolve in RecallStore");
                assert_eq!(stored, fixture.mcp_pulls_json.as_bytes());
                turn4_ccr_handle = Some(handle);

                // Parallel re-Read after Turn 3's `[llmtrim:dedup]` escalates to verbatim (Guard 2).
                let t4_read = wire_msgs[8]["content"][1]["content"].as_str().unwrap();
                assert!(
                    !t4_read.starts_with("[llmtrim:"),
                    "Guard 2 re-read after [llmtrim:dedup] must escalate to verbatim"
                );
            }
            5 => {
                // Turn 5: Edit + re-Read of `src/worker/pool.rs` (3-line edit near line 12) ->
                // Rule B `[llmtrim:delta]` with exact patch reconstruction.
                let t5_delta = wire_msgs[12]["content"][0]["content"].as_str().unwrap();
                assert!(
                    t5_delta.starts_with("[llmtrim:delta vs tool_use_id=tu_read_2b `src/worker/pool.rs`"),
                    "Turn 5 edited Read must fire Rule B [llmtrim:delta], got prefix: {}",
                    &t5_delta[..t5_delta.len().min(140)]
                );
                let diff_start = t5_delta.find("@@ -").expect("unified diff hunk header");
                let reconstructed =
                    apply_unified_diff(&fixture.pool_base_lines, &t5_delta[diff_start..]);
                assert_eq!(
                    reconstructed, fixture.pool_edited_lines,
                    "Turn 5 Rule B delta must reconstruct edited 502-line pool.rs line-for-line"
                );
            }
            6 => {
                // Turn 6: Failed Edit (`is_error: true`) + recovery Read -> 100% verbatim.
                let t6_recovery = wire_msgs[16]["content"][0]["content"].as_str().unwrap();
                assert_eq!(
                    t6_recovery, fixture.pool_edited_numbered,
                    "Turn 6 recovery Read after failed Edit must ship 100% verbatim"
                );
            }
            7 => {
                // Turn 7: Dynamic `tool_reference` addition to `tools[]` survives `memo::replay`.
                let tools = compressed["tools"].as_array().unwrap();
                assert!(
                    tools
                        .iter()
                        .any(|t| t["name"].as_str() == Some("mcp__github__get_pull_diff")),
                    "Turn 7 dynamic tool_reference addition must survive memo::replay"
                );
            }
            8 => {
                // Turn 8: `llmtrim_recall_query` result (`InternalRecall`) stays untouched.
                let t8_recall = wire_msgs[20]["content"][0]["content"].as_str().unwrap();
                assert!(t8_recall.contains("backpressure semaphore drain metrics"));
                assert!(!t8_recall.starts_with("[llmtrim:"));
            }
            9 => {
                // Turn 9: Narrow-slice Read (`offset=10, limit=25`) stays verbatim (Guard 3).
                let t9_slice = wire_msgs[22]["content"][0]["content"].as_str().unwrap();
                assert!(
                    !t9_slice.starts_with("[llmtrim:") && t9_slice.contains("let guard=a&0xff;"),
                    "Turn 9 narrow-slice Read must pass through verbatim, got: {t9_slice}"
                );
            }
            10 => {
                // Turn 10: dynamic `mcp__github__get_pull_diff` result preserved cleanly.
                let t10_diff = wire_msgs[24]["content"][0]["content"].as_str().unwrap();
                assert!(t10_diff.contains("PR #101 diff summary"));
            }
            11 => {
                // Turn 11: compact `rtk git diff --stat` preserved verbatim.
                let t11_stat = wire_msgs[26]["content"][0]["content"].as_str().unwrap();
                assert!(t11_stat.contains("src/worker/pool.rs | 4 +++-"));
            }
            12 => {
                // Turn 12: O(handles) pin-touching saw handles from earlier turns (Turn 4 CCR + Turn 5 delta).
                assert!(
                    max_pinned_handles_seen >= 2,
                    "expected >=2 frozen recall handles touched in O(handles), saw {max_pinned_handles_seen}"
                );
                let h1 = turn4_ccr_handle.as_ref().unwrap();
                assert!(
                    session.touched_handles.iter().any(|h| h == h1),
                    "Turn 4 CCR handle must be pin-touched via inspect_prefix on Turn 12"
                );
                let t12_rtk = wire_msgs[28]["content"][0]["content"].as_str().unwrap();
                assert!(
                    t12_rtk.starts_with("[llmtrim:dedup]") && t12_rtk.contains("tool_use_id=tu_rtk_1"),
                    "Turn 12 identical repeat rtk output is eligible for lossless exact dedup, got: {t12_rtk}"
                );
            }
            _ => unreachable!(),
        }

        prev_wire_msgs = wire_msgs;
    }

    assert!(total_wire_after < total_wire_before);
    let savings_pct =
        ((total_wire_before - total_wire_after) as f64 / total_wire_before as f64) * 100.0;
    assert!(
        savings_pct > 25.0,
        "expected substantial multi-turn wire savings (>25%), got {savings_pct:.2}%"
    );

    // --- Warmup (2 full sessions) + 25 timed warm iterations over the 12-turn session (300 requests) ---
    let serialized_turns: Vec<String> = fixture.turns.iter().map(Value::to_string).collect();
    let mut latencies_ms: Vec<f64> = Vec::with_capacity(25 * 12);

    for iter in 0..27 {
        let iter_memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let iter_recall: SharedStore = Arc::new(RecallStore::new(Limits::default()));

        for (original, raw_json) in fixture.turns.iter().zip(&serialized_turns) {
            let t0 = Instant::now();
            let insp = memo::inspect_prefix(&iter_memo, salt, original);
            if !insp.emitted_handles.is_empty() {
                iter_recall.touch_pinned(&insp.emitted_handles);
            }
            let mut session = RecallSessionLookup::new(
                route.clone(),
                Arc::clone(&iter_recall),
                insp.provenance.clone(),
            );
            let out = llmtrim_core::compress_with_session(
                raw_json,
                Some(ProviderKind::Anthropic),
                &cfg,
                None,
                Some(insp.live_tail_start),
                insp.provenance,
                Vec::new(),
                &mut session,
            )
            .expect("warm bench compress");
            let mut compressed: Value = serde_json::from_str(&out.result.request_json).unwrap();
            let _reused = memo::replay(&iter_memo, salt, original, &mut compressed);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            // Deferred memo commit mirrors `serve.rs` (commits on response SSE first-content frame).
            memo::record_with_provenance(
                &iter_memo,
                salt,
                original,
                &compressed,
                &out.block_provenance,
            );
            if iter >= 2 {
                latencies_ms.push(elapsed_ms);
            }
        }
    }

    assert_eq!(latencies_ms.len(), 300);
    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let p50_ms = percentile(&latencies_ms, 0.50);
    let p95_ms = percentile(&latencies_ms, 0.95);
    let p99_ms = percentile(&latencies_ms, 0.99);

    println!(
        "LLMTRIM_KEEP: bench_latency p50={p50_ms:.3}ms p95={p95_ms:.3}ms p99={p99_ms:.3}ms savings_pct={savings_pct:.2}%"
    );

    #[cfg(debug_assertions)]
    assert!(
        p99_ms < 50.0,
        "debug p99 latency {p99_ms:.3}ms exceeded 50.0ms ceiling"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        p99_ms < 15.0,
        "release p99 latency {p99_ms:.3}ms exceeded 15.0ms ceiling"
    );
}

// ---------------------------------------------------------------------------
// Test 2: RecallStore IPC (QUERY lines/grep/BM25, DESCRIBE, expiry, fair-share)
// ---------------------------------------------------------------------------

#[cfg(any(feature = "intercept", feature = "mcp"))]
#[tokio::test]
async fn recall_store_ipc_query_describe_and_fair_share_e2e() {
    use llmtrim::recall::{RecallQueryResult, wire};

    async fn ipc_query(store: SharedStore, query: &RecallQuery) -> RecallQueryResult {
        let (server, client) = tokio::io::duplex(64 * 1024);
        let srv = tokio::spawn(wire::serve_connection(
            server,
            store,
            MAX_PROTOCOL_RESPONSE_BYTES,
        ));
        let res = wire::request_query_over(client, query, MAX_PROTOCOL_RESPONSE_BYTES)
            .await
            .expect("IPC QUERY");
        srv.await.expect("serve_connection");
        res
    }

    async fn ipc_describe(store: SharedStore, tool_name: &str) -> String {
        let (server, client) = tokio::io::duplex(64 * 1024);
        let srv = tokio::spawn(wire::serve_connection(
            server,
            store,
            MAX_PROTOCOL_RESPONSE_BYTES,
        ));
        let res = wire::request_describe_over(client, tool_name, MAX_PROTOCOL_RESPONSE_BYTES)
            .await
            .expect("IPC DESCRIBE");
        srv.await.expect("serve_connection");
        res
    }

    let store: SharedStore = Arc::new(RecallStore::new(Limits::default()));

    // 1. Admit a 500-line file with searchable markers + a bulky MCP payload.
    let mut file_lines: Vec<String> = (1..=500)
        .map(|i| format!("pub fn worker_dispatch_{i:03}(slot: usize) -> usize {{ slot + {i} }}"))
        .collect();
    file_lines[249] =
        "/// Handles backpressure semaphore drain timeout recovery for stalled workers.".to_string();
    file_lines[250] =
        "pub fn drain_backpressure_semaphore(limit: usize) -> usize { limit * 2 }".to_string();
    let file_body = file_lines.join("\n");

    let Admission::Stored(file_handle) = store
        .admit_with_meta(
            "sess-ipc",
            file_body.as_bytes().to_vec(),
            Some("src/worker/pool.rs".into()),
        )
        .expect("admit 500-line file")
    else {
        panic!("expected fresh file admission");
    };

    let mcp_payload = make_bulky_mcp_json_4000_tokens("apehost/llmtrim", 7);
    let Admission::Stored(mcp_handle) = store
        .admit_with_meta(
            "sess-ipc",
            mcp_payload.as_bytes().to_vec(),
            Some("mcp__github__list_pulls".into()),
        )
        .expect("admit bulky MCP payload")
    else {
        panic!("expected fresh MCP admission");
    };

    // 2. Register raw tool schemas extracted via `extract_raw_tool_schemas`.
    let raw_req = Request::from_value(ProviderKind::Anthropic, make_30_tool_anthropic_request());
    let extracted = extract_raw_tool_schemas(&raw_req);
    assert_eq!(extracted.len(), 30);
    store.register_tool_schemas(extracted);

    // 3a. IPC QUERY: exact line slice.
    let lines_res = ipc_query(
        Arc::clone(&store),
        &RecallQuery {
            handle: file_handle.clone(),
            lines: Some((10, 15)),
            grep: None,
            query: None,
            max_lines: None,
        },
    )
    .await;
    assert!(!lines_res.expired);
    assert_eq!(lines_res.total_lines, 500);
    assert_eq!(lines_res.returned_lines, 6);
    assert_eq!(lines_res.ranges, vec![(10, 15)]);
    assert_eq!(lines_res.text, file_lines[9..15].join("\n"));

    // 3b. IPC QUERY: linear-time NFA regex grep.
    let grep_res = ipc_query(
        Arc::clone(&store),
        &RecallQuery {
            handle: file_handle.clone(),
            lines: None,
            grep: Some(r"worker_dispatch_0(10|11|12)\b".into()),
            query: None,
            max_lines: None,
        },
    )
    .await;
    assert!(!grep_res.expired);
    assert_eq!(grep_res.returned_lines, 3);
    assert_eq!(grep_res.ranges, vec![(10, 12)]);
    assert!(grep_res.text.contains("10: pub fn worker_dispatch_010"));
    assert!(grep_res.text.contains("12: pub fn worker_dispatch_012"));

    // 3c. IPC QUERY: Okapi BM25 query over 32-line chunks (on both file and bulky MCP JSON).
    let bm25_res = ipc_query(
        Arc::clone(&store),
        &RecallQuery {
            handle: file_handle.clone(),
            lines: None,
            grep: None,
            query: Some("backpressure semaphore drain timeout".into()),
            max_lines: Some(64),
        },
    )
    .await;
    assert!(!bm25_res.expired);
    assert!(!bm25_res.ranges.is_empty());
    assert!(bm25_res.text.contains("drain_backpressure_semaphore"));

    let mcp_bm25 = ipc_query(
        Arc::clone(&store),
        &RecallQuery {
            handle: mcp_handle.clone(),
            lines: None,
            grep: None,
            query: Some("shard-queue-714".into()),
            max_lines: Some(32),
        },
    )
    .await;
    assert!(!mcp_bm25.expired);
    assert!(mcp_bm25.text.contains("shard-queue-714"));

    // 3d. IPC DESCRIBE: full schema hydration for bulky MCP tool.
    let schema_json = ipc_describe(Arc::clone(&store), "mcp__workspace__query_service_01").await;
    let schema: Value = serde_json::from_str(&schema_json).expect("valid schema JSON");
    assert_eq!(schema["name"], "mcp__workspace__query_service_01");
    assert!(schema["input_schema"]["$defs"]["SortDirection"].is_object());
    assert_eq!(
        schema["input_schema"]["required"],
        json!(["param_0", "filter_expr"])
    );
    assert_eq!(schema["input_schema"]["additionalProperties"], json!(false));

    // 4. Unknown / expired handle returns structured `[llmtrim:recall_expired ...]`.
    let unknown_handle = format!("r_{}", "A".repeat(43));
    let expired_res = ipc_query(
        Arc::clone(&store),
        &RecallQuery {
            handle: unknown_handle.clone(),
            lines: Some((1, 10)),
            grep: None,
            query: None,
            max_lines: None,
        },
    )
    .await;
    assert!(expired_res.expired);
    assert_eq!(expired_res.returned_lines, 0);
    assert!(
        expired_res
            .text
            .starts_with(&format!("[llmtrim:recall_expired handle={unknown_handle}")),
        "unexpected expired text: {}",
        expired_res.text
    );
    assert!(
        expired_res
            .hint
            .as_deref()
            .unwrap_or("")
            .contains("re-run the original tool to recover")
    );

    // 5. Fair-share cap isolation: Session A filling its 25% pin cap does NOT starve Session B.
    let tight_store: SharedStore = Arc::new(RecallStore::new(Limits {
        ttl: Duration::from_secs(300),
        max_entries: 64,
        max_bytes: 4_096,
        max_entry_bytes: 2_048,
        pin_window: Duration::from_secs(300),
        active_pin_max_ratio: 0.75,  // 3,072 B global active-pin cap
        session_pin_max_ratio: 0.25, // 1,024 B per-session active-pin cap
        max_slice_lines: 200,
    }));

    // Session A floods 5 × 400 B entries (exceeds its 1,024 B 25% cap -> rotates only its own pins).
    let mut sess_a_handles = Vec::new();
    for i in 0..5u8 {
        let mut payload = vec![b'A' + i; 400];
        payload[0] = i;
        let Admission::Stored(h) = tight_store
            .admit_with_meta("session-A", payload, Some(format!("a_{i}.log")))
            .expect("Session A admits within its own rotation")
        else {
            panic!("expected Stored for Session A #{i}");
        };
        sess_a_handles.push(h);
    }
    // Session A's oldest entry was evicted to stay within its 25% cap, and emits target_hint.
    let evicted_a = ipc_query(
        Arc::clone(&tight_store),
        &RecallQuery {
            handle: sess_a_handles[0].clone(),
            lines: Some((1, 5)),
            grep: None,
            query: None,
            max_lines: None,
        },
    )
    .await;
    assert!(evicted_a.expired);
    assert!(
        evicted_a
            .text
            .contains("target=a_0.log reason=expired_or_evicted"),
        "evicted handle should carry target_hint, got: {}",
        evicted_a.text
    );

    // Session B admits 2 × 400 B = 800 B (within its own 25% cap) cleanly with zero starvation.
    let mut sess_b_handles = Vec::new();
    for i in 0..2u8 {
        let mut payload = vec![b'b' + i; 400];
        payload[0] = 100 + i;
        let Admission::Stored(h) = tight_store
            .admit_with_meta("session-B", payload, Some(format!("b_{i}.log")))
            .expect("Session B must not be starved by Session A")
        else {
            panic!("expected Stored for Session B #{i}");
        };
        sess_b_handles.push(h);
    }

    // Session A floods 4 more entries — Session B's pinned handles MUST remain intact!
    for i in 5..9u8 {
        let mut payload = vec![b'A' + i; 400];
        payload[0] = i;
        let _ = tight_store
            .admit_with_meta("session-A", payload, Some(format!("a_{i}.log")))
            .expect("Session A rotates only its own pins");
    }
    for (idx, h) in sess_b_handles.iter().enumerate() {
        let bytes = tight_store
            .get(h)
            .unwrap_or_else(|e| panic!("Session B handle #{idx} was starved/evicted: {e}"));
        assert_eq!(bytes.len(), 400);
        assert_eq!(bytes[0], 100 + idx as u8);
    }
}

// ---------------------------------------------------------------------------
// Test 3: tool_stub break-even economics & strict-mode safety (30-tool request)
// ---------------------------------------------------------------------------

#[test]
fn tool_stub_break_even_economics_and_strict_mode_safety() {
    let raw_request = make_30_tool_anthropic_request();
    let raw_json = raw_request.to_string();
    let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-6")).unwrap();

    let route = RouteContext {
        session_id: "sess-tool-stub-econ".into(),
        backend: EffectiveBackend::AnthropicDirect,
        recall_cap: RecallCapability::McpTool,
        tool_describe_available: true,
        tool_stub_circuit_open: false,
        cache_rates: None,
    };

    let cfg_off = DenseConfig {
        tool_stub_mode: "off".to_string(),
        ..DenseConfig::lossless()
    };
    let cfg_auto = DenseConfig {
        tool_stub_mode: "auto".to_string(),
        tool_stub_min_tool_count: 24,
        tool_stub_min_schema_tokens: 8000,
        tool_stub_min_per_tool_tokens: 400,
        ..DenseConfig::lossless()
    };

    let mut noop_off = llmtrim_core::session::NoopSessionLookup::with_route(route.clone());
    let res_off = llmtrim_core::compress_with_session(
        &raw_json,
        Some(ProviderKind::Anthropic),
        &cfg_off,
        None,
        Some(0),
        BTreeMap::new(),
        Vec::new(),
        &mut noop_off,
    )
    .expect("compress with tool_stub=off");

    let mut noop_auto = llmtrim_core::session::NoopSessionLookup::with_route(route);
    let res_auto = llmtrim_core::compress_with_session(
        &raw_json,
        Some(ProviderKind::Anthropic),
        &cfg_auto,
        None,
        Some(0),
        BTreeMap::new(),
        Vec::new(),
        &mut noop_auto,
    )
    .expect("compress with tool_stub=auto");

    let val_off: Value = serde_json::from_str(&res_off.result.request_json).unwrap();
    let val_auto: Value = serde_json::from_str(&res_auto.result.request_json).unwrap();

    let orig_tools = raw_request["tools"].as_array().unwrap();
    let off_tools = val_off["tools"].as_array().unwrap();
    let auto_tools = val_auto["tools"].as_array().unwrap();
    assert_eq!(off_tools.len(), 30);
    assert_eq!(auto_tools.len(), 30);

    // Core primitives (indices 0..3) and strict:true tools (indices 3..5) must stay untouched.
    for idx in 0..5 {
        assert_eq!(
            auto_tools[idx], orig_tools[idx],
            "exempt tool at index {idx} ({}) was unexpectedly mutated",
            orig_tools[idx]["name"]
        );
    }

    // All 25 bulky MCP tools (indices 5..30) must shrink cleanly with `additionalProperties: true`.
    for idx in 5..30 {
        let name = orig_tools[idx]["name"].as_str().unwrap();
        let stub = &auto_tools[idx];
        assert_eq!(stub["name"], name);
        let desc = stub["description"].as_str().unwrap();
        assert!(
            desc.contains(&format!("Call llmtrim_tool_describe(\"{name}\") for full schema.")),
            "stubbed tool {name} missing describe hint: {desc}"
        );
        let schema = &stub["input_schema"];
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], json!(true));
        assert!(schema.get("$defs").is_none(), "stub must drop $defs");
        assert_eq!(schema["required"], orig_tools[idx]["input_schema"]["required"]);
        assert!(
            stub.to_string().len() < orig_tools[idx].to_string().len() / 3,
            "bulky tool {name} did not shrink meaningfully"
        );
    }

    let raw_tools_tok = counter.count(&val_off["tools"].to_string());
    let stubbed_tools_tok = counter.count(&val_auto["tools"].to_string());
    assert!(
        raw_tools_tok >= 10_000,
        "expected ~13,000 raw schema tokens across 30 bulky tools, got {raw_tools_tok}"
    );
    assert!(stubbed_tools_tok < raw_tools_tok);
    let saved_tok = raw_tools_tok - stubbed_tools_tok;

    // 10-turn Anthropic 5m-TTL session economics:
    //   Turn 1 cache write = 1.25×
    //   Turns 2..=10 cache reads = 9 × 0.10× = 0.90×
    //   Total cached prefix multiplier = 2.15×
    let cached_prefix_mult = 1.25_f64 + 9.0_f64 * 0.10_f64;
    let lifetime_saved_tok = saved_tok as f64 * cached_prefix_mult;
    let hydration_round_trip_cost_tok = 2_500.0_f64;
    let break_even_hydrations = lifetime_saved_tok / hydration_round_trip_cost_tok;

    println!(
        "LLMTRIM_KEEP: tool_stub_breakeven raw_tools_tok={raw_tools_tok} stubbed_tools_tok={stubbed_tools_tok} saved_tok={saved_tok} break_even_hydrations={break_even_hydrations:.2}"
    );

    assert!(
        saved_tok >= 7_000,
        "expected >=7,000 schema tokens saved on 25 bulky MCP tools, got {saved_tok}"
    );
    assert!(
        break_even_hydrations >= 6.0,
        "expected >=6 break-even hydrations over 10-turn 5m-TTL session, got {break_even_hydrations:.2}"
    );

    // Verify `tool_stub` stage report recorded exact positive savings.
    let stub_report = res_auto
        .result
        .stages
        .iter()
        .find(|s| s.name == "tool_stub")
        .expect("tool_stub stage report present");
    assert!(stub_report.applied);
    assert_eq!(
        stub_report.tokens_before.0 - stub_report.tokens_after.0,
        saved_tok
    );
}

// ---------------------------------------------------------------------------
// Test 4: End-to-end SQLite ledger stage savings (`dedup_delta`, `ccr`, `tool_stub`)
// ---------------------------------------------------------------------------

#[test]
fn ledger_stage_savings_end_to_end() {
    let fixture = TwelveTurnSession::build();
    let mut agent_cfg = DenseConfig::preset("agent").expect("agent preset");
    agent_cfg.assume_rtk_shell = true;

    let route = RouteContext {
        session_id: "sess-ledger-e2e".into(),
        backend: EffectiveBackend::AnthropicDirect,
        recall_cap: RecallCapability::McpTool,
        tool_describe_available: true,
        tool_stub_circuit_open: false,
        cache_rates: None,
    };

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let db_path = std::env::temp_dir().join(format!(
        "llmtrim_v1_1_bench_ledger_{}_{nonce}.db",
        std::process::id()
    ));
    let tracker = Tracker::open_at(&db_path).expect("Tracker::open_at temp ledger");

    let memo_store = Memo::with_capacity(DEFAULT_CAPACITY);
    let recall_store: SharedStore = Arc::new(RecallStore::new(Limits::default()));
    let salt = b"anthropic|ledger-e2e";

    let mut expected = StageSavings::default();

    // 1. Record all 12 turns from the realistic Claude Code + rtk session (produces real
    //    `dedup_delta` and `ccr` stage savings).
    for original in &fixture.turns {
        let insp = memo::inspect_prefix(&memo_store, salt, original);
        let mut session = RecallSessionLookup::new(
            route.clone(),
            Arc::clone(&recall_store),
            insp.provenance.clone(),
        );
        let out = llmtrim_core::compress_with_session(
            &original.to_string(),
            Some(ProviderKind::Anthropic),
            &agent_cfg,
            None,
            Some(insp.live_tail_start),
            insp.provenance,
            Vec::new(),
            &mut session,
        )
        .expect("compress session turn");

        let mut compressed: Value = serde_json::from_str(&out.result.request_json).unwrap();
        let _ = memo::replay(&memo_store, salt, original, &mut compressed);
        memo::record_with_provenance(
            &memo_store,
            salt,
            original,
            &compressed,
            &out.block_provenance,
        );

        let stage_savings = compute_stage_savings(&out.result.stages);
        expected.dedup_delta += stage_savings.dedup_delta;
        expected.ccr += stage_savings.ccr;
        expected.tool_stub += stage_savings.tool_stub;

        let rec = Record {
            provider: "anthropic".into(),
            model: out.result.model.clone(),
            tokenizer: out.result.tokenizer_label.clone(),
            exact: out.result.tokenizer_exact,
            input_before: out.result.input_tokens_before.0 as i64,
            input_after: out.result.input_tokens_after.0 as i64,
            output_before: None,
            output_after: None,
            compress_micros: Some(1500),
            cache_read_tokens: None,
            fresh_input_tokens: None,
            cache_write_tokens: None,
            output_shaped: Some(out.result.output_shaped),
            frozen_input_tokens: Some(out.result.frozen_input_tokens.0 as i64),
            outcome: None,
        };
        tracker
            .record_with_stages(&rec, &stage_savings)
            .expect("record_with_stages");
    }

    // 2. Also record a real `tool_stub_mode = "auto"` compression event so all three v1.1
    //    stage counters (`dedup_delta`, `ccr`, `tool_stub`) are non-zero from real pipeline runs.
    let stub_cfg = DenseConfig {
        tool_stub_mode: "auto".to_string(),
        ..DenseConfig::lossless()
    };
    let mut stub_session = llmtrim_core::session::NoopSessionLookup::with_route(route);
    let stub_out = llmtrim_core::compress_with_session(
        &make_30_tool_anthropic_request().to_string(),
        Some(ProviderKind::Anthropic),
        &stub_cfg,
        None,
        Some(0),
        BTreeMap::new(),
        Vec::new(),
        &mut stub_session,
    )
    .expect("compress tool_stub turn");
    let stub_savings = compute_stage_savings(&stub_out.result.stages);
    expected.dedup_delta += stub_savings.dedup_delta;
    expected.ccr += stub_savings.ccr;
    expected.tool_stub += stub_savings.tool_stub;

    let stub_rec = Record {
        provider: "anthropic".into(),
        model: stub_out.result.model.clone(),
        tokenizer: stub_out.result.tokenizer_label.clone(),
        exact: stub_out.result.tokenizer_exact,
        input_before: stub_out.result.input_tokens_before.0 as i64,
        input_after: stub_out.result.input_tokens_after.0 as i64,
        output_before: None,
        output_after: None,
        compress_micros: Some(900),
        cache_read_tokens: None,
        fresh_input_tokens: None,
        cache_write_tokens: None,
        output_shaped: Some(stub_out.result.output_shaped),
        frozen_input_tokens: Some(stub_out.result.frozen_input_tokens.0 as i64),
        outcome: None,
    };
    tracker
        .record_with_stages(&stub_rec, &stub_savings)
        .expect("record_with_stages tool_stub");

    assert!(expected.dedup_delta > 0, "expected positive dedup_delta savings");
    assert!(expected.ccr > 0, "expected positive ccr savings");
    assert!(expected.tool_stub > 0, "expected positive tool_stub savings");

    let summary = tracker
        .stage_savings_summary()
        .expect("stage_savings_summary");
    assert_eq!(summary, expected);

    let formatted = dashboard::format_stage_savings_line(&summary)
        .expect("non-empty stage savings line");
    assert_eq!(
        formatted,
        format!(
            "v1.1 stages: dedup_delta={} ccr={} tool_stub={}",
            expected.dedup_delta, expected.ccr, expected.tool_stub
        )
    );

    let dash = Dashboard {
        cards: Vec::new(),
        totals: DashboardTotals {
            input_before: 0,
            input_after: 0,
            saved_pct: 0.0,
            bill_micros: 0,
        },
        stage_savings: None,
        generated_at: "2026-12-21T09:45:00Z".into(),
        next_update_secs: 30,
    }
    .with_stage_savings(summary);
    assert_eq!(dash.stage_savings_line().as_deref(), Some(formatted.as_str()));

    drop(tracker);
    let _ = std::fs::remove_file(&db_path);
    let _ = std::fs::remove_file(db_path.with_extension("db-wal"));
    let _ = std::fs::remove_file(db_path.with_extension("db-shm"));
}
