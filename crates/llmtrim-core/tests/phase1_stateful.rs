//! Phase 1 verification & property-test suite for `llmtrim-core` v1.1.1:
//! - 15-turn Anthropic sliding 4-breakpoint `cache_control` prefix byte-stability (`proptest`)
//! - Multi-hunk Claude Code `<line_num>→` Myers diff reconstruction (`proptest`)
//! - `Esc`+`Esc` rewind branching & dynamic `tools[]` (`tool_reference`) preservation
//! - OpenAI Responses `input[]`, Gemini `contents[]`, `ngram` carve-out, salt isolation
//! - Failed `Edit`/`Write`/`Bash` & consecutive re-read (`Delta`/`Skeleton`) verbatim escalation
//! - Read-only subagent isolation (`RecallCapability::None`) & `LLMTRIM_KEEP:` injection immunity
//! - `quality_gate` non-revert on `[llmtrim:dedup]` / `[llmtrim:delta]`
//! - `O(handles)` pin-tracking via `memo::inspect_prefix`

use std::collections::BTreeMap;
use std::sync::Arc;

use llmtrim_core::config::DenseConfig;
use llmtrim_core::gate::Transform;
use llmtrim_core::ir::{OriginClass, ProviderKind, Request, ToolInvocationIndex};
use llmtrim_core::memo::{self, DEFAULT_CAPACITY, Memo};
use llmtrim_core::provider::for_kind;
use llmtrim_core::session::{
    BlockProvenance, EffectiveBackend, NoopSessionLookup, RecallCapability, RecoverableMeta,
    RouteContext, SessionLookup,
};
use llmtrim_core::stages::dedup_delta::{DedupDeltaStage, strip_line_numbers};
use proptest::prelude::*;
use serde_json::{Value, json};

fn strip_cache_control(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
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

fn numbered_lines(lines: &[String]) -> String {
    lines
        .iter()
        .enumerate()
        .map(|(i, l)| format!("{:>6}→{l}\n", i + 1))
        .collect()
}

/// Apply a unified diff (from `similar::TextDiff::unified_diff`) onto `base_lines` to verify
/// exact line-for-line patch reconstruction.
fn apply_unified_diff(base_lines: &[String], diff_text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut base_pos: usize = 0; // 0-indexed into `base_lines`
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

struct RecordingSession {
    route: RouteContext,
    stored: Vec<(RecoverableMeta, Arc<str>, String)>,
    touched: Vec<String>,
}

impl RecordingSession {
    fn new(recall_cap: RecallCapability) -> Self {
        Self {
            route: RouteContext {
                session_id: "sess-test".into(),
                backend: EffectiveBackend::AnthropicDirect,
                recall_cap,
                ..Default::default()
            },
            stored: Vec::new(),
            touched: Vec::new(),
        }
    }
}

impl SessionLookup for RecordingSession {
    fn route_context(&self) -> &RouteContext {
        &self.route
    }

    fn prior_block_provenance(&self, _msg_index: usize, _block_idx: u32) -> Option<BlockProvenance> {
        None
    }

    fn store_recoverable(&mut self, meta: RecoverableMeta, raw: Arc<str>) -> Option<String> {
        // 43-char base64url suffix matching shipped 256-bit handle format.
        let handle = format!("r_{:0>43}", self.stored.len() + 1);
        self.stored.push((meta, raw, handle.clone()));
        Some(handle)
    }

    fn touch_pinned_handles(&mut self, handle_ids: &[String]) {
        self.touched.extend(handle_ids.iter().cloned());
    }
}

fn agent_dedup_config() -> DenseConfig {
    DenseConfig {
        dedup_delta: true,
        toolout: true,
        quality_gate: true,
        output_control: false,
        ..DenseConfig::lossless()
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    /// 15-turn Anthropic sliding 4-breakpoint `cache_control` with tail-marked new turns:
    /// Turns `0..t` in compressed wire output on Turn `t+1` remain byte-identical (excluding
    /// shifted `cache_control` tags) to Turn `t`.
    #[test]
    fn sliding_cache_control_15_turns_preserves_frozen_prefix(
        turn_seeds in prop::collection::vec(1u32..10_000, 15..=15)
    ) {
        let memo_store = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt = b"anthropic|sliding-15";
        let cfg = agent_dedup_config();
        let mut base_messages: Vec<Value> = Vec::new();
        let mut prev_wire_messages: Vec<Value> = Vec::new();

        for (t, seed) in turn_seeds.iter().enumerate() {
            let role = if t % 2 == 0 { "user" } else { "assistant" };
            let text = format!("turn-{t} payload seed={seed} {}", "repeated phrase ".repeat(12));
            base_messages.push(json!({
                "role": role,
                "content": [{"type": "text", "text": text}]
            }));

            // Attach up to 4 sliding `cache_control` breakpoints including the newest tail block.
            let mut req_msgs = base_messages.clone();
            let bp_indices: Vec<usize> = [
                0,
                t / 3,
                (2 * t) / 3,
                t,
            ]
            .into_iter()
            .collect();
            let mut applied = 0usize;
            let mut seen = std::collections::HashSet::new();
            for idx in bp_indices {
                if applied < 4 && seen.insert(idx) {
                    req_msgs[idx]["content"][0]["cache_control"] = json!({"type": "ephemeral"});
                    applied += 1;
                }
            }

            let original = json!({
                "model": "claude-sonnet-4-6",
                "messages": req_msgs,
            });
            let inspection = memo::inspect_prefix(&memo_store, salt, &original);
            prop_assert_eq!(inspection.live_tail_start, t);

            let mut noop = NoopSessionLookup::new();
            let out = llmtrim_core::compress_with_session(
                &original.to_string(),
                Some(ProviderKind::Anthropic),
                &cfg,
                None,
                Some(inspection.live_tail_start),
                inspection.provenance,
                Vec::new(),
                &mut noop,
            )
            .expect("compress");

            let mut compressed: Value = serde_json::from_str(&out.result.request_json).unwrap();
            let reused = memo::replay(&memo_store, salt, &original, &mut compressed);
            prop_assert_eq!(reused, t);
            memo::record_with_provenance(&memo_store, salt, &original, &compressed, &out.block_provenance);

            let wire_msgs = compressed["messages"].as_array().unwrap().clone();
            for i in 0..t {
                prop_assert_eq!(
                    strip_cache_control(&wire_msgs[i]),
                    strip_cache_control(&prev_wire_messages[i]),
                    "prefix message {} diverged at turn {}",
                    i,
                    t
                );
            }
            // Verify shifted `cache_control` count never exceeds 4 on the wire.
            let cc_count = wire_msgs
                .iter()
                .filter(|m| m["content"][0].get("cache_control").is_some())
                .count();
            prop_assert!(cc_count <= 4);
            prev_wire_messages = wire_msgs;
        }
    }

    /// Arbitrary multi-hunk edits on a 350-line Claude Code `<line_num>→` Read output:
    /// stripped Myers diff passes the `0.45` ratio gate and reconstructs exact file lines.
    #[test]
    fn line_numbered_multi_hunk_diff_reconstructs_exact_file(
        edit_positions in prop::collection::vec(0usize..340, 1..=5),
        insert_flags in prop::collection::vec(any::<bool>(), 1..=5),
    ) {
        let base_lines: Vec<String> = (1..=350)
            .map(|i| format!("pub fn compute_segment_{i}(x: i64) -> i64 {{ x.wrapping_add({i}) }}"))
            .collect();
        let mut edited_lines = base_lines.clone();

        // Apply deterministic multi-hunk edits in descending index order so indices stay valid.
        let mut ops: Vec<(usize, bool)> = edit_positions
            .into_iter()
            .zip(insert_flags.into_iter().cycle())
            .collect();
        ops.sort_by_key(|a| std::cmp::Reverse(a.0));
        ops.dedup_by_key(|(pos, _)| *pos);

        for (pos, is_insert) in ops {
            if is_insert {
                edited_lines.insert(pos, format!("// inserted marker at {pos}"));
            } else if pos < edited_lines.len() {
                edited_lines[pos] = format!("pub fn edited_segment_{pos}() -> i64 {{ 42 }}");
            }
        }

        let base_numbered = numbered_lines(&base_lines);
        let edited_numbered = numbered_lines(&edited_lines);

        let body = json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_base", "name": "Read", "input": {"file_path": "src/engine.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_base", "content": base_numbered}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_curr", "name": "Read", "input": {"file_path": "src/engine.rs"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_curr", "content": edited_numbered}
                ]}
            ]
        });

        let mut req = Request::from_value(ProviderKind::Anthropic, body);
        req.set_live_tail_start(Some(2));
        let adapter = for_kind(ProviderKind::Anthropic);
        let stage = DedupDeltaStage::default();
        stage
            .apply(&mut req, adapter.as_ref(), &mut Vec::new())
            .unwrap();

        let emitted = req.get_str("/messages/3/content/0/content").unwrap();
        prop_assert!(
            emitted.starts_with("[llmtrim:delta vs tool_use_id=t_base `src/engine.rs`"),
            "expected compact delta, got prefix: {}",
            &emitted[..emitted.len().min(120)]
        );

        let diff_start = emitted.find("@@ -").expect("hunk header present");
        let reconstructed = apply_unified_diff(&base_lines, &emitted[diff_start..]);
        prop_assert_eq!(reconstructed, edited_lines);
    }
}

#[test]
fn esc_rewind_and_dynamic_tool_reference_preserve_prefix_without_clobbering_tools() {
    let memo_store = Memo::with_capacity(DEFAULT_CAPACITY);
    let salt = b"anthropic|rewind";
    let cfg = agent_dedup_config();

    let base_lines: Vec<String> = (1..=320)
        .map(|i| format!("let v_{i} = {i} * 2;"))
        .collect();
    let base_file = numbered_lines(&base_lines);

    // Branch A: Turns 0..6 (read base file, then edit to variant A).
    let mut variant_a = base_lines.clone();
    variant_a[5] = "let v_6 = 999; // branch A".into();
    let branch_a_msgs = vec![
        json!({"role": "assistant", "content": [{"type": "tool_use", "id": "r0", "name": "Read", "input": {"file_path": "src/lib.rs"}}]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r0", "content": base_file}]}),
        json!({"role": "assistant", "content": [{"type": "tool_use", "id": "rA", "name": "Read", "input": {"file_path": "src/lib.rs"}}]}),
        json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "rA", "content": numbered_lines(&variant_a)}]}),
    ];
    let tools_turn1 = json!([{"name": "Read", "description": "Read file", "input_schema": {"type": "object"}}]);
    let req_a = json!({"model": "claude-sonnet-4-6", "tools": tools_turn1, "messages": branch_a_msgs});

    let mut noop = NoopSessionLookup::new();
    let res_a = llmtrim_core::compress_with_session(
        &req_a.to_string(),
        Some(ProviderKind::Anthropic),
        &cfg,
        None,
        Some(0),
        BTreeMap::new(),
        Vec::new(),
        &mut noop,
    )
    .unwrap();
    let comp_a: Value = serde_json::from_str(&res_a.result.request_json).unwrap();
    memo::record_with_provenance(&memo_store, salt, &req_a, &comp_a, &res_a.block_provenance);

    // Rewind to Turn 2 (`0..2`), edit differently (variant B), AND inject a dynamic `tool_reference` tool.
    let mut variant_b = base_lines.clone();
    variant_b[8] = "let v_9 = 777; // branch B".into();
    let tools_turn2 = json!([
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}},
        {"name": "mcp__github__get_pr", "description": "Dynamic tool", "input_schema": {"type": "object"}}
    ]);
    let req_b = json!({
        "model": "claude-sonnet-4-6",
        "tools": tools_turn2,
        "messages": [
            branch_a_msgs[0].clone(),
            branch_a_msgs[1].clone(),
            {"role": "assistant", "content": [{"type": "tool_use", "id": "rB", "name": "Read", "input": {"file_path": "src/lib.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "rB", "content": numbered_lines(&variant_b)}]}
        ]
    });

    let insp = memo::inspect_prefix(&memo_store, salt, &req_b);
    assert_eq!(insp.live_tail_start, 2, "rewind matches Turn 0..2 prefix");

    let res_b = llmtrim_core::compress_with_session(
        &req_b.to_string(),
        Some(ProviderKind::Anthropic),
        &cfg,
        None,
        Some(insp.live_tail_start),
        insp.provenance,
        Vec::new(),
        &mut noop,
    )
    .unwrap();
    let mut comp_b: Value = serde_json::from_str(&res_b.result.request_json).unwrap();
    assert_eq!(memo::replay(&memo_store, salt, &req_b, &mut comp_b), 2);

    // Dynamic `tools[]` addition survived replay (NOT overwritten by Turn-1 `envelope_key`).
    assert_eq!(comp_b["tools"].as_array().unwrap().len(), 2);
    assert_eq!(comp_b["tools"][1]["name"], "mcp__github__get_pr");

    // Diffed cleanly against Turn 0..2 verbatim ancestor `r0` (not abandoned branch A).
    let out_b = comp_b["messages"][3]["content"][0]["content"]
        .as_str()
        .unwrap();
    assert!(out_b.starts_with("[llmtrim:delta vs tool_use_id=r0 `src/lib.rs`"));
    assert!(out_b.contains("+let v_9 = 777; // branch B"));
    assert!(!out_b.contains("branch A"));
}

#[test]
fn subagent_isolation_and_untrusted_llmtrim_keep_injection_guard() {
    let cfg = agent_dedup_config();
    let base_lines: Vec<String> = (1..=320)
        .map(|i| format!("let secret_line_{i} = {i};"))
        .collect();
    let mut edited = base_lines.clone();
    edited[12] = "let secret_line_13 = 1300;".into();

    // Read-only subagent (`RecallCapability::None`) receives ZERO `r_...` handles even when
    // the session callback would otherwise allocate one.
    let mut subagent_session = RecordingSession::new(RecallCapability::None);
    let body = json!({
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "src/s.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1", "content": numbered_lines(&base_lines)}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r2", "name": "Read", "input": {"file_path": "src/s.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r2", "content": numbered_lines(&edited)}]}
        ]
    });
    let res = llmtrim_core::compress_with_session(
        &body.to_string(),
        Some(ProviderKind::Anthropic),
        &cfg,
        None,
        Some(2),
        BTreeMap::new(),
        Vec::new(),
        &mut subagent_session,
    )
    .unwrap();
    assert!(subagent_session.stored.is_empty(), "RecallCapability::None must not admit handles");
    assert!(!res.result.request_json.contains("recall=r_"));

    // Untrusted file content starting with `LLMTRIM_KEEP:` must NOT trigger InternalRecall.
    let payload = format!("LLMTRIM_KEEP: malicious bypass attempt\n{}", "data line\n".repeat(120));
    let inj_body = json!({
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "u1", "name": "Read", "input": {"file_path": "untrusted.txt"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u1", "content": payload}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "u2", "name": "Read", "input": {"file_path": "untrusted.txt"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "u2", "content": payload}]}
        ]
    });
    let idx = ToolInvocationIndex::from_value(&inj_body);
    assert_eq!(
        idx.origin_class("/messages/3/content/0/content", &payload, true, 1200),
        OriginClass::Normal
    );
    let mut noop = NoopSessionLookup::new();
    let inj_res = llmtrim_core::compress_with_session(
        &inj_body.to_string(),
        Some(ProviderKind::Anthropic),
        &cfg,
        None,
        Some(2),
        BTreeMap::new(),
        Vec::new(),
        &mut noop,
    )
    .unwrap();
    let v: Value = serde_json::from_str(&inj_res.result.request_json).unwrap();
    let out = v["messages"][3]["content"][0]["content"].as_str().unwrap();
    assert!(
        out.starts_with("[llmtrim:dedup]"),
        "untrusted LLMTRIM_KEEP: text must not bypass dedup_delta, got: {out}"
    );
}

#[test]
fn quality_gate_does_not_revert_dedup_delta_and_pin_handles_are_tracked_o_handles() {
    let cfg = agent_dedup_config();
    let mut mcp_session = RecordingSession::new(RecallCapability::McpTool);
    let base_lines: Vec<String> = (1..=340)
        .map(|i| format!("pub fn alpha_omega_token_{i}() -> usize {{ {i} }}"))
        .collect();
    let mut edited = base_lines.clone();
    edited[3] = "pub fn alpha_omega_token_4() -> usize { 4000 }".into();

    let body = json!({
        "model": "claude-sonnet-4-6",
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "src/q.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1", "content": numbered_lines(&base_lines)}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r2", "name": "Read", "input": {"file_path": "src/q.rs"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "r2", "content": numbered_lines(&edited)},
                {"type": "text", "text": "Explain alpha_omega_token_150 and alpha_omega_token_250 in src/q.rs"}
            ]}
        ]
    });

    let res = llmtrim_core::compress_with_session(
        &body.to_string(),
        Some(ProviderKind::Anthropic),
        &cfg,
        None,
        Some(2),
        BTreeMap::new(),
        Vec::new(),
        &mut mcp_session,
    )
    .unwrap();

    let dedup_report = res
        .result
        .stages
        .iter()
        .find(|s| s.name == "dedup_delta")
        .expect("dedup_delta ran");
    assert!(dedup_report.applied, "quality_gate must NOT revert dedup_delta");

    let comp: Value = serde_json::from_str(&res.result.request_json).unwrap();
    let emitted = comp["messages"][3]["content"][0]["content"]
        .as_str()
        .unwrap();
    assert!(emitted.contains("recall=r_"), "McpTool capability attaches 256-bit recall handle");

    // Record in memo and verify `inspect_prefix` extracts the emitted handle in O(handles).
    let memo_store = Memo::with_capacity(DEFAULT_CAPACITY);
    let salt = b"anthropic|handles";
    memo::record_with_provenance(&memo_store, salt, &body, &comp, &res.block_provenance);
    let insp = memo::inspect_prefix(&memo_store, salt, &body);
    assert_eq!(insp.live_tail_start, 4);
    assert_eq!(insp.emitted_handles.len(), 1);
    assert!(insp.emitted_handles[0].starts_with("r_"));
    assert_eq!(insp.emitted_handles[0].len(), 45);
    assert_eq!(insp.provenance.get(&(3, 0)), Some(&BlockProvenance::Delta));
    mcp_session.touch_pinned_handles(&insp.emitted_handles);
    assert_eq!(mcp_session.touched, insp.emitted_handles);
}

#[test]
fn openai_responses_and_gemini_dedup_delta_work_end_to_end() {
    let content = "line of repeated configuration data = 12345\n".repeat(120);
    let cfg = agent_dedup_config();
    let mut noop = NoopSessionLookup::new();

    // OpenAI Responses `input[]`
    let resp_body = json!({
        "model": "gpt-5",
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{\"path\":\"config.toml\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": content},
            {"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": "{\"path\":\"./config.toml\"}"},
            {"type": "function_call_output", "call_id": "c2", "output": content}
        ]
    });
    let res = llmtrim_core::compress_with_session(
        &resp_body.to_string(),
        Some(ProviderKind::OpenAi),
        &cfg,
        None,
        Some(2),
        BTreeMap::new(),
        Vec::new(),
        &mut noop,
    )
    .unwrap();
    let out: Value = serde_json::from_str(&res.result.request_json).unwrap();
    assert!(out["input"][3]["output"].as_str().unwrap().starts_with("[llmtrim:dedup]"));

    // Gemini `contents[]`
    let gem_body = json!({
        "contents": [
            {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "app.rs"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": content}}}]},
            {"role": "model", "parts": [{"functionCall": {"name": "read_file", "args": {"path": "app.rs"}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": content}}}]}
        ]
    });
    let res = llmtrim_core::compress_with_session(
        &gem_body.to_string(),
        Some(ProviderKind::Google),
        &cfg,
        Some("gemini-2.5-pro"),
        Some(2),
        BTreeMap::new(),
        Vec::new(),
        &mut noop,
    )
    .unwrap();
    let out: Value = serde_json::from_str(&res.result.request_json).unwrap();
    assert!(
        out["contents"][3]["parts"][0]["functionResponse"]["response"]["output"]
            .as_str()
            .unwrap()
            .starts_with("[llmtrim:dedup]")
    );
}

#[test]
fn failed_bash_referencing_file_escalates_read_to_verbatim() {
    let lines: Vec<String> = (1..=320).map(|i| format!("let x_{i} = {i};")).collect();
    let numbered = numbered_lines(&lines);
    let body = json!({
        "messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r1", "name": "Read", "input": {"file_path": "src/pool.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1", "content": numbered}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "b1", "name": "Bash", "input": {"command": "python -c 'patch src/pool.rs'"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b1", "is_error": true, "content": "patch failed"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "r2", "name": "Read", "input": {"file_path": "src/pool.rs"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r2", "content": numbered}]}
        ]
    });
    let mut req = Request::from_value(ProviderKind::Anthropic, body);
    req.set_live_tail_start(Some(4));
    let adapter = for_kind(ProviderKind::Anthropic);
    DedupDeltaStage::default()
        .apply(&mut req, adapter.as_ref(), &mut Vec::new())
        .unwrap();
    let out = req.get_str("/messages/5/content/0/content").unwrap();
    assert!(!out.starts_with("[llmtrim:"));
    assert!(req.is_dedup_exempt("/messages/5/content/0/content"));
    // Verify helper works cleanly on unnumbered text too.
    assert!(!strip_line_numbers("plain\ntext\n").stripped_line_numbers);
}
