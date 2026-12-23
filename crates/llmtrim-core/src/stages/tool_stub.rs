//! Strict-safe & `/sub`-safe lazy tool-schema stubbing (`stages::tool_stub`).
//!
//! When an agent request carries a large toolset (e.g. many bulky MCP schemas) and the model has
//! access to `llmtrim_tool_describe`, bulky non-strict, non-core tool schemas can be replaced
//! with valid, permissive wire stubs (`type: "object"`, top-level `properties` mapped to minimal
//! scalar/container types, preserved `required`, `"additionalProperties": true`) plus a compact
//! one-line description instructing the model to call `llmtrim_tool_describe("<name>")` for the
//! full schema.
//!
//! Safety invariants:
//! - Default `"off"` everywhere (including `lossless()` and `agent` preset per v1.1.1).
//! - Requires `tool_describe_available == true` (or `llmtrim_tool_describe` /
//!   `mcp__llmtrim__llmtrim_tool_describe` present in `request.tools`).
//! - Respects the per-`(EffectiveBackend, full_toolset_hash)` circuit breaker
//!   (`route_context().tool_stub_circuit_open`).
//! - Defaults to `EffectiveBackend::AnthropicDirect` only (`allow_translated_backends == false`),
//!   so `/sub`-translated OpenAI/Gemini hops stay un-stubbed unless explicitly opted in.
//! - **NEVER stubs** tools with `strict == true` (at tool root or `function.strict`), core agent
//!   primitives, deferred tools (`defer_loading == true`), or tool-search tools
//!   (`tool_search_tool_regex*` / `tool_search_tool_bm25*`).
//! - Preserves JSON key order so steady-state `full_toolset_hash` emits byte-identical wire
//!   output across turns while mid-session dynamic `tool_reference` additions pass through cleanly.

use std::collections::BTreeMap;

use anyhow::Result;
use serde_json::{Map, Value};

use crate::gate::{GateKind, PlanEntry, Scope, Transform};
use crate::ir::Request;
use crate::provider::Provider;
use crate::session::EffectiveBackend;

/// Parameter schema keys across Anthropic (`input_schema`) and OpenAI/Gemini (`parameters`).
const SCHEMA_KEYS: [&str; 2] = ["input_schema", "parameters"];

/// Maximum char length of the 1-line tool summary placed before the describe hint.
const MAX_SUMMARY_CHARS: usize = 120;

/// Core agent primitives and llmtrim internal tools that MUST NEVER be stubbed.
const CORE_PRIMITIVE_TOOLS: &[&str] = &[
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "Bash",
    "Grep",
    "Glob",
    "LS",
    "Task",
    "TodoWrite",
    "WebFetch",
    "WebSearch",
    "NotebookEdit",
    "read_file",
    "write_file",
    "edit_file",
    "run_command",
    "llmtrim_recall_query",
    "mcp__llmtrim__llmtrim_recall_query",
    "llmtrim_tool_describe",
    "mcp__llmtrim__llmtrim_tool_describe",
];

/// Operating mode for [`ToolStubStage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolStubMode {
    /// Disabled (default everywhere per v1.1.1).
    #[default]
    Off,
    /// Stub bulky non-exempt tools when total tool count or schema tokens exceed thresholds.
    Auto,
    /// Stub bulky MCP-style tools (`>= min_per_tool_tokens`) whenever at least one is present.
    Mcp,
}

impl ToolStubMode {
    /// Parse a config string (`"off"` | `"auto"` | `"mcp"`), defaulting to [`Self::Off`].
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "mcp" => Self::Mcp,
            _ => Self::Off,
        }
    }
}

/// Strict-safe & `/sub`-safe lazy tool-schema stubbing stage.
#[derive(Debug, Clone)]
pub struct ToolStubStage {
    pub mode: ToolStubMode,
    pub min_tool_count: usize,
    pub min_schema_tokens: usize,
    pub min_per_tool_tokens: usize,
    pub allow_translated_backends: bool,
}

impl Default for ToolStubStage {
    fn default() -> Self {
        Self {
            mode: ToolStubMode::Off,
            min_tool_count: 24,
            min_schema_tokens: 8000,
            min_per_tool_tokens: 400,
            allow_translated_backends: false,
        }
    }
}

/// Deterministic 64-bit hash across `(tool.name, canonical_schema_json)` independent of
/// `cache_control` markers and schema object key ordering.
///
/// Suitable for `(EffectiveBackend, full_toolset_hash)` circuit breakers in proxy hosts:
/// moving/adding Anthropic `cache_control` does not change the hash, while adding, removing,
/// renaming, or changing any tool schema produces a distinct hash.
pub fn full_toolset_hash(tools: &[Value]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };

    for tool in tools {
        if let Some(decls) = tool.get("functionDeclarations").and_then(Value::as_array) {
            for decl in decls {
                hash_single_tool(decl, &mut h, &feed);
            }
            continue;
        }
        let scope = tool
            .get("function")
            .filter(|f| f.is_object())
            .unwrap_or(tool);
        hash_single_tool(scope, &mut h, &feed);
    }

    h
}

fn hash_single_tool(scope: &Value, h: &mut u64, feed: &impl Fn(&mut u64, &[u8])) {
    let name = scope.get("name").and_then(Value::as_str).unwrap_or("");
    let schema_val = scope
        .get("input_schema")
        .or_else(|| scope.get("parameters"))
        .unwrap_or(scope);
    let canonical = canonicalize_strip_cache_control(schema_val);
    let canonical_json = serde_json::to_string(&canonical).unwrap_or_default();

    feed(h, &(name.len() as u64).to_le_bytes());
    feed(h, name.as_bytes());
    feed(h, &[0x1f]);
    feed(h, &(canonical_json.len() as u64).to_le_bytes());
    feed(h, canonical_json.as_bytes());
    feed(h, &[0x1e]);
}

/// Extract `(tool_name, compact_schema_json)` pairs from `req`'s raw `tools[]` array for
/// `RecallStore::register_tool_schemas` (preserving tool order, stripping ephemeral
/// `cache_control` markers).
pub fn extract_raw_tool_schemas(req: &Request) -> Vec<(String, String)> {
    extract_raw_tool_schemas_value(req.raw())
}

/// Zero-clone variant operating directly on a parsed request JSON [`Value`].
pub fn extract_raw_tool_schemas_value(raw: &Value) -> Vec<(String, String)> {
    let Some(tools) = raw.get("tools").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for tool in tools {
        if let Some(decls) = tool.get("functionDeclarations").and_then(Value::as_array) {
            for decl in decls {
                push_extracted_schema(decl, &mut out);
            }
            continue;
        }
        let scope = tool
            .get("function")
            .filter(|f| f.is_object())
            .unwrap_or(tool);
        push_extracted_schema(scope, &mut out);
    }
    out
}

fn push_extracted_schema(scope: &Value, out: &mut Vec<(String, String)>) {
    let Some(name) = scope
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return;
    };
    let cleaned = strip_cache_control_preserve_order(scope);
    if let Ok(json) = serde_json::to_string(&cleaned) {
        out.push((name.to_string(), json));
    }
}

impl Transform for ToolStubStage {
    fn name(&self) -> &str {
        "tool_stub"
    }

    fn gate_kind(&self) -> GateKind {
        GateKind::InputTokens
    }

    fn scope(&self) -> Scope {
        Scope::Tools
    }

    fn quality_gated(&self) -> bool {
        false
    }

    fn apply(
        &self,
        req: &mut Request,
        _provider: &dyn Provider,
        _plan: &mut Vec<PlanEntry>,
    ) -> Result<()> {
        if self.mode == ToolStubMode::Off {
            return Ok(());
        }

        let route_ctx = req.route_context();
        if route_ctx.tool_stub_circuit_open {
            return Ok(());
        }
        if route_ctx.backend != EffectiveBackend::AnthropicDirect
            && !self.allow_translated_backends
        {
            return Ok(());
        }
        let route_describe_available = route_ctx.tool_describe_available;

        let Some(tools) = req.raw().get("tools").and_then(Value::as_array) else {
            return Ok(());
        };
        if tools.is_empty() {
            return Ok(());
        }

        if !route_describe_available && !has_tool_describe_tool(tools) {
            return Ok(());
        }

        // Evaluate activation thresholds without mutating the request yet.
        let tool_count = count_tool_declarations(tools);
        let total_tools_tokens = estimate_tools_tokens(tools);
        match self.mode {
            ToolStubMode::Off => return Ok(()),
            ToolStubMode::Auto => {
                if tool_count < self.min_tool_count
                    && total_tools_tokens < self.min_schema_tokens
                {
                    return Ok(());
                }
            }
            ToolStubMode::Mcp => {
                if !has_eligible_bulky_mcp_tool(tools, self.min_per_tool_tokens) {
                    return Ok(());
                }
            }
        }

        let mode = self.mode;
        let min_per_tool = self.min_per_tool_tokens;
        let Some(Value::Array(tools_mut)) = req.raw_mut().get_mut("tools") else {
            return Ok(());
        };

        for tool in tools_mut.iter_mut() {
            if let Some(decls) = tool
                .get_mut("functionDeclarations")
                .and_then(Value::as_array_mut)
            {
                for decl in decls.iter_mut() {
                    maybe_stub_tool_entry(decl, mode, min_per_tool);
                }
                continue;
            }
            let outer_strict = tool
                .get("strict")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let outer_defer = tool
                .get("defer_loading")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let outer_tool_search = tool
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(is_tool_search_type);
            if outer_strict || outer_defer || outer_tool_search {
                continue;
            }
            if let Some(func) = tool.get_mut("function").filter(|f| f.is_object()) {
                maybe_stub_tool_entry(func, mode, min_per_tool);
            } else {
                maybe_stub_tool_entry(tool, mode, min_per_tool);
            }
        }

        Ok(())
    }
}

fn maybe_stub_tool_entry(
    scope: &mut Value,
    mode: ToolStubMode,
    min_per_tool_tokens: usize,
) {
    if !is_eligible_tool(scope, mode, min_per_tool_tokens) {
        return;
    }

    let Some(obj) = scope.as_object_mut() else {
        return;
    };
    let Some(name) = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return;
    };

    let Some(schema_key) = SCHEMA_KEYS
        .iter()
        .copied()
        .find(|k| obj.get(*k).is_some_and(Value::is_object))
    else {
        return;
    };

    let Some(orig_schema) = obj.get(schema_key) else {
        return;
    };
    let stub_schema = stub_parameter_schema(orig_schema);
    let new_desc = compact_tool_description(
        &name,
        obj.get("description").and_then(Value::as_str),
    );

    // Measure stubbed vs original tokens (ignoring `cache_control`) so we only replace if it
    // genuinely shrinks this tool.
    let before_tokens = estimate_value_tokens_no_cache(&Value::Object(obj.clone()));
    let mut candidate = obj.clone();
    candidate.insert("description".to_string(), Value::String(new_desc.clone()));
    candidate.insert(schema_key.to_string(), stub_schema.clone());
    let after_tokens = estimate_value_tokens_no_cache(&Value::Object(candidate));
    if after_tokens >= before_tokens {
        return;
    }

    obj.insert("description".to_string(), Value::String(new_desc));
    obj.insert(schema_key.to_string(), stub_schema);
}

fn is_eligible_tool(scope: &Value, mode: ToolStubMode, min_per_tool_tokens: usize) -> bool {
    let Some(obj) = scope.as_object() else {
        return false;
    };
    if obj.get("strict").and_then(Value::as_bool) == Some(true) {
        return false;
    }
    if obj.get("defer_loading").and_then(Value::as_bool) == Some(true) {
        return false;
    }
    if obj
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(is_tool_search_type)
    {
        return false;
    }
    let Some(name) = obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    if is_core_primitive(name) {
        return false;
    }
    if mode == ToolStubMode::Mcp && !is_mcp_style_tool(name) {
        return false;
    }
    if !SCHEMA_KEYS
        .iter()
        .any(|k| obj.get(*k).is_some_and(Value::is_object))
    {
        return false;
    }
    estimate_value_tokens_no_cache(scope) >= min_per_tool_tokens
}

fn has_eligible_bulky_mcp_tool(tools: &[Value], min_per_tool_tokens: usize) -> bool {
    for tool in tools {
        if let Some(decls) = tool.get("functionDeclarations").and_then(Value::as_array) {
            if decls
                .iter()
                .any(|d| is_eligible_tool(d, ToolStubMode::Mcp, min_per_tool_tokens))
            {
                return true;
            }
            continue;
        }
        if tool.get("strict").and_then(Value::as_bool) == Some(true)
            || tool.get("defer_loading").and_then(Value::as_bool) == Some(true)
            || tool
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(is_tool_search_type)
        {
            continue;
        }
        let scope = tool
            .get("function")
            .filter(|f| f.is_object())
            .unwrap_or(tool);
        if is_eligible_tool(scope, ToolStubMode::Mcp, min_per_tool_tokens) {
            return true;
        }
    }
    false
}

fn has_tool_describe_tool(tools: &[Value]) -> bool {
    for tool in tools {
        if let Some(decls) = tool.get("functionDeclarations").and_then(Value::as_array) {
            if decls.iter().any(|d| {
                d.get("name")
                    .and_then(Value::as_str)
                    .is_some_and(is_tool_describe_name)
            }) {
                return true;
            }
            continue;
        }
        let scope = tool
            .get("function")
            .filter(|f| f.is_object())
            .unwrap_or(tool);
        if scope
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(is_tool_describe_name)
        {
            return true;
        }
    }
    false
}

fn is_tool_describe_name(name: &str) -> bool {
    matches!(
        name,
        "llmtrim_tool_describe" | "mcp__llmtrim__llmtrim_tool_describe"
    )
}

fn is_core_primitive(name: &str) -> bool {
    CORE_PRIMITIVE_TOOLS.contains(&name)
}

fn is_tool_search_type(ty: &str) -> bool {
    ty.starts_with("tool_search_tool_regex") || ty.starts_with("tool_search_tool_bm25")
}

fn is_mcp_style_tool(name: &str) -> bool {
    name.starts_with("mcp__") || name.starts_with("mcp_") || name.contains("__")
}

fn count_tool_declarations(tools: &[Value]) -> usize {
    tools
        .iter()
        .map(|tool| {
            tool.get("functionDeclarations")
                .and_then(Value::as_array)
                .map_or(1, Vec::len)
        })
        .sum()
}

fn estimate_tools_tokens(tools: &[Value]) -> usize {
    let cleaned: Vec<Value> = tools
        .iter()
        .map(strip_cache_control_preserve_order)
        .collect();
    serde_json::to_string(&cleaned).map_or(0, |s| estimate_tokens(&s))
}

fn estimate_value_tokens_no_cache(v: &Value) -> usize {
    let cleaned = strip_cache_control_preserve_order(v);
    serde_json::to_string(&cleaned).map_or(0, |s| estimate_tokens(&s))
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Build a valid, permissive wire stub from a parameter JSON Schema object:
/// - `"type": "object"`
/// - top-level `"properties"` keys preserved in original order, mapped to minimal
///   `{"type": "<original_type>"}` (or `{}` when no scalar/container type is inferable),
///   dropping nested descriptions, `$defs`, `definitions`, `enum` prose, and nested subschemas
/// - `"required"` array preserved if present
/// - `"additionalProperties": true` so hydrated calls with extra/nested args pass validation.
fn stub_parameter_schema(schema: &Value) -> Value {
    let Some(obj) = schema.as_object() else {
        return schema.clone();
    };

    let mut out = Map::new();
    out.insert("type".to_string(), Value::String("object".to_string()));

    if let Some(Value::Object(props)) = obj.get("properties") {
        let mut stub_props = Map::with_capacity(props.len());
        for (prop_name, prop_schema) in props {
            stub_props.insert(prop_name.clone(), minimal_property_schema(prop_schema));
        }
        out.insert("properties".to_string(), Value::Object(stub_props));
    }

    if let Some(req @ Value::Array(_)) = obj.get("required") {
        out.insert("required".to_string(), req.clone());
    }

    out.insert("additionalProperties".to_string(), Value::Bool(true));
    Value::Object(out)
}

/// Collapse a single property subschema to minimal `{"type": "<original_type>"}` (with
/// `"items": {}` for `"array"` so OpenAI `parameters` and Gemini `functionDeclarations` stay
/// schema-valid, or `{}` when no concrete type is declared or inferable).
fn minimal_property_schema(prop: &Value) -> Value {
    let Some(ty) = extract_minimal_type(prop) else {
        return Value::Object(Map::new());
    };
    let mut m = Map::with_capacity(if ty == "array" { 2 } else { 1 });
    m.insert("type".to_string(), Value::String(ty.to_string()));
    if ty == "array" {
        m.insert("items".to_string(), Value::Object(Map::new()));
    }
    Value::Object(m)
}

fn extract_minimal_type(schema: &Value) -> Option<&'static str> {
    let obj = schema.as_object()?;
    if let Some(t) = obj.get("type") {
        match t {
            Value::String(s) => return normalize_json_schema_type(s),
            Value::Array(arr) => {
                // Prefer the first non-null type in nullable unions like `["string", "null"]`.
                for item in arr {
                    if let Some(s) = item.as_str()
                        && s != "null"
                        && let Some(norm) = normalize_json_schema_type(s)
                    {
                        return Some(norm);
                    }
                }
                if arr.iter().any(|v| v.as_str() == Some("null")) {
                    return Some("null");
                }
            }
            _ => {}
        }
    }
    if obj.get("properties").is_some_and(Value::is_object) {
        return Some("object");
    }
    if obj.get("items").is_some() {
        return Some("array");
    }
    if let Some(Value::Array(vals)) = obj.get("enum")
        && let Some(first) = vals.first()
    {
        return match first {
            Value::String(_) => Some("string"),
            Value::Bool(_) => Some("boolean"),
            Value::Number(n) => {
                if n.is_i64() || n.is_u64() {
                    Some("integer")
                } else {
                    Some("number")
                }
            }
            Value::Array(_) => Some("array"),
            Value::Object(_) => Some("object"),
            Value::Null => Some("null"),
        };
    }
    for comb in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(branches)) = obj.get(comb) {
            for b in branches {
                if let Some(ty) = extract_minimal_type(b)
                    && ty != "null"
                {
                    return Some(ty);
                }
            }
        }
    }
    None
}

fn normalize_json_schema_type(s: &str) -> Option<&'static str> {
    match s.to_ascii_lowercase().as_str() {
        "string" => Some("string"),
        "integer" => Some("integer"),
        "number" => Some("number"),
        "boolean" => Some("boolean"),
        "array" => Some("array"),
        "object" => Some("object"),
        "null" => Some("null"),
        _ => None,
    }
}

/// Build a compact 1-line summary (`<= 120` chars, first sentence) + describe hint.
fn compact_tool_description(name: &str, existing: Option<&str>) -> String {
    let suffix = format!("Call llmtrim_tool_describe(\"{name}\") for full schema.");
    let Some(raw) = existing.map(str::trim).filter(|s| !s.is_empty()) else {
        return suffix;
    };
    if raw.contains("llmtrim_tool_describe(") {
        return raw.to_string();
    }

    // Collapse newlines and runs of whitespace into single spaces for a strict 1-line summary.
    let single_line: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let first = first_sentence(&single_line);
    let summary = truncate_summary(first, MAX_SUMMARY_CHARS);
    if summary.is_empty() {
        suffix
    } else {
        format!("{summary} {suffix}")
    }
}

fn first_sentence(s: &str) -> &str {
    let bytes = s.as_bytes();
    for (i, ch) in s.char_indices() {
        if matches!(ch, '.' | '!' | '?') {
            let end = i + ch.len_utf8();
            if end == bytes.len() || bytes[end].is_ascii_whitespace() {
                return s[..end].trim();
            }
        }
    }
    s.trim()
}

fn truncate_summary(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let budget = max_chars.saturating_sub(1);
    let mut last_space_byte = None;
    let mut hard_cut_byte = 0;
    for (count, (idx, ch)) in s.char_indices().enumerate() {
        if count == budget {
            hard_cut_byte = idx;
            break;
        }
        if ch.is_whitespace() {
            last_space_byte = Some(idx);
        }
        hard_cut_byte = idx + ch.len_utf8();
    }
    let cut = last_space_byte
        .filter(|&pos| pos > 0)
        .unwrap_or(hard_cut_byte);
    let head = s[..cut].trim_end();
    format!("{head}…")
}

/// Recursively strip `cache_control` keys while preserving object key order.
fn strip_cache_control_preserve_order(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, val) in map {
                if k == "cache_control" {
                    continue;
                }
                out.insert(k.clone(), strip_cache_control_preserve_order(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(strip_cache_control_preserve_order).collect())
        }
        other => other.clone(),
    }
}

/// Recursively strip `cache_control` keys and canonicalize object key ordering via `BTreeMap`.
fn canonicalize_strip_cache_control(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let sorted: BTreeMap<&str, Value> = map
                .iter()
                .filter(|(k, _)| k.as_str() != "cache_control")
                .map(|(k, val)| (k.as_str(), canonicalize_strip_cache_control(val)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.to_string(), val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => {
            Value::Array(arr.iter().map(canonicalize_strip_cache_control).collect())
        }
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::DenseConfig;
    use crate::ir::ProviderKind;
    use crate::memo::{self, Memo};
    use crate::pipeline;
    use crate::provider::AnthropicProvider;
    use crate::session::RouteContext;
    use crate::tokenizer::counter_for;
    use serde_json::json;

    fn bulky_mcp_tool(name: &str, strict: bool) -> Value {
        let mut props = Map::new();
        for i in 0..14 {
            props.insert(
                format!("param_{i}"),
                json!({
                    "type": if i % 3 == 0 { "string" } else if i % 3 == 1 { "integer" } else { "array" },
                    "title": format!("Parameter {i}"),
                    "description": format!(
                        "Detailed documentation explaining how param_{i} interacts with upstream \
                         filters, pagination cursors, retry policies, and rate-limit windows for {name}."
                    ),
                    "items": {"type": "string", "description": "Nested item description."}
                }),
            );
        }
        props.insert(
            "filter_tree".to_string(),
            json!({
                "type": "object",
                "description": "Arbitrarily nested boolean filter expression tree.",
                "properties": {
                    "field": {"type": "string", "description": "Target column name"},
                    "op": {"type": "string", "enum": ["eq", "neq", "gt", "lt", "in"], "description": "Comparison operator"},
                    "value": {"type": "string", "description": "Literal filter operand"}
                },
                "additionalProperties": false
            }),
        );
        let mut tool = json!({
            "name": name,
            "description": format!(
                "Query structured records from {name} with advanced filtering. \
                 Supports compound predicates, cursor pagination, field projection, and sorting across shards."
            ),
            "input_schema": {
                "$defs": {
                    "SortOrder": {
                        "type": "string",
                        "enum": ["asc", "desc"],
                        "description": "Sort direction for returned records."
                    }
                },
                "type": "object",
                "properties": Value::Object(props),
                "required": ["param_0", "filter_tree"],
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

    fn core_tool(name: &str) -> Value {
        // Deliberately make core primitives bulky (>400 tok) so tests prove exemption is by name,
        // not merely by size.
        bulky_mcp_tool(name, false)
    }

    fn describe_tool() -> Value {
        json!({
            "name": "llmtrim_tool_describe",
            "description": "Return the full JSON schema for a stubbed tool.",
            "input_schema": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"]
            }
        })
    }

    fn anthropic_route(describe_available: bool, circuit_open: bool) -> RouteContext {
        RouteContext {
            session_id: "sess-1".into(),
            backend: EffectiveBackend::AnthropicDirect,
            tool_describe_available: describe_available,
            tool_stub_circuit_open: circuit_open,
            ..RouteContext::default()
        }
    }

    #[test]
    fn default_mode_off_leaves_tools_completely_untouched() {
        assert_eq!(DenseConfig::lossless().tool_stub_mode, "off");
        assert_eq!(
            DenseConfig::preset("agent").unwrap().tool_stub_mode,
            "off"
        );
        assert_eq!(ToolStubMode::parse("off"), ToolStubMode::Off);
        assert_eq!(ToolStubMode::parse("unknown"), ToolStubMode::Off);

        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "search issues"}],
            "tools": [
                core_tool("Read"),
                bulky_mcp_tool("mcp__github__search_issues", false),
                describe_tool()
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body.clone());
        req.set_route_context(anthropic_route(true, false));

        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let stages: Vec<Box<dyn Transform>> = vec![Box::new(ToolStubStage::default())];
        let out = pipeline::run(&mut req, &AnthropicProvider, counter.as_ref(), &stages);

        assert!(!out.stages[0].applied);
        assert_eq!(req.raw().get("tools"), body.get("tools"));
    }

    #[test]
    fn strict_and_core_primitives_are_never_stubbed() {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "inspect repo"}],
            "tools": [
                core_tool("Read"),
                core_tool("Edit"),
                core_tool("Bash"),
                describe_tool(),
                bulky_mcp_tool("mcp__stripe__create_charge", true),
                bulky_mcp_tool("mcp__github__search_issues", false),
                {
                    "type": "tool_search_tool_regex_20251119",
                    "name": "tool_search_tool_regex",
                    "description": "Regex tool search.",
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "x".repeat(2000)}
                        }
                    }
                },
                {
                    "name": "mcp__deferred__big_tool",
                    "defer_loading": true,
                    "description": "Deferred tool.",
                    "input_schema": bulky_mcp_tool("mcp__deferred__big_tool", false)["input_schema"].clone()
                }
            ]
        });

        let mut req = Request::from_value(ProviderKind::Anthropic, body.clone());
        req.set_route_context(anthropic_route(true, false));

        let stage = ToolStubStage {
            mode: ToolStubMode::Auto,
            min_tool_count: 1,
            min_schema_tokens: 1,
            min_per_tool_tokens: 400,
            allow_translated_backends: false,
        };
        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let out = pipeline::run(&mut req, &AnthropicProvider, counter.as_ref(), &[Box::new(stage)]);
        assert!(out.stages[0].applied);

        let orig_tools = body["tools"].as_array().unwrap();
        let after_tools = req.raw()["tools"].as_array().unwrap();

        // Core primitives (`Read`, `Edit`, `Bash`, `llmtrim_tool_describe`), `strict: true`,
        // `tool_search_tool_regex*`, and `defer_loading: true` must stay byte-identical.
        for idx in [0, 1, 2, 3, 4, 6, 7] {
            assert_eq!(
                after_tools[idx], orig_tools[idx],
                "exempt tool at index {idx} must never be stubbed"
            );
        }
        // The non-strict bulky MCP tool at index 5 MUST be stubbed.
        assert_ne!(after_tools[5], orig_tools[5]);
        assert!(
            after_tools[5]["description"]
                .as_str()
                .unwrap()
                .contains("Call llmtrim_tool_describe(\"mcp__github__search_issues\") for full schema.")
        );
    }

    #[test]
    fn bulky_mcp_tool_emits_valid_permissive_stub_and_shrinks_tokens() {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [
                bulky_mcp_tool("mcp__notion__query_database", false),
                describe_tool()
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body.clone());
        req.set_route_context(anthropic_route(false, false)); // relies on describe_tool in tools[]

        let stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            min_per_tool_tokens: 400,
            ..ToolStubStage::default()
        };
        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let out = pipeline::run(&mut req, &AnthropicProvider, counter.as_ref(), &[Box::new(stage)]);

        assert!(out.stages[0].applied);
        assert!(
            out.input_tokens_after.0 * 2 < out.input_tokens_before.0,
            "stubbing bulky MCP tool should cut tokens by >50% ({} -> {})",
            out.input_tokens_before,
            out.input_tokens_after
        );

        let stubbed = &req.raw()["tools"][0];
        let desc = stubbed["description"].as_str().unwrap();
        assert!(
            desc.starts_with("Query structured records from mcp__notion__query_database with advanced filtering."),
            "unexpected summary: {desc}"
        );
        assert!(
            desc.ends_with("Call llmtrim_tool_describe(\"mcp__notion__query_database\") for full schema."),
            "missing describe instruction: {desc}"
        );
        assert!(!desc.contains('\n'), "summary must be single-line");

        let schema = &stubbed["input_schema"];
        assert_eq!(schema["type"], json!("object"));
        assert_eq!(schema["additionalProperties"], json!(true));
        assert_eq!(schema["required"], json!(["param_0", "filter_tree"]));
        assert!(schema.get("$defs").is_none());
        let props = schema["properties"].as_object().unwrap();
        assert_eq!(props["param_0"], json!({"type": "string"}));
        assert_eq!(props["param_1"], json!({"type": "integer"}));
        assert_eq!(props["param_2"], json!({"type": "array", "items": {}}));
        assert_eq!(props["filter_tree"], json!({"type": "object"}));
        // Key order preserved verbatim.
        let orig_keys: Vec<&String> = body["tools"][0]["input_schema"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        let stub_keys: Vec<&String> = props.keys().collect();
        assert_eq!(stub_keys, orig_keys);
    }

    #[test]
    fn translated_openai_backend_stays_unstubbed_when_disallowed() {
        let body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "mcp__notion__query_database",
                        "description": bulky_mcp_tool("mcp__notion__query_database", false)["description"].clone(),
                        "parameters": bulky_mcp_tool("mcp__notion__query_database", false)["input_schema"].clone()
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "llmtrim_tool_describe",
                        "description": "Describe tool",
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}
                    }
                }
            ]
        });
        let mut req = Request::from_value(ProviderKind::OpenAi, body.clone());
        req.set_route_context(RouteContext {
            session_id: "sub-1".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            tool_describe_available: true,
            tool_stub_circuit_open: false,
            ..RouteContext::default()
        });

        let stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            allow_translated_backends: false,
            ..ToolStubStage::default()
        };
        let counter = counter_for(ProviderKind::OpenAi, Some("gpt-4o")).unwrap();
        let out = pipeline::run(
            &mut req,
            &crate::provider::OpenAiProvider,
            counter.as_ref(),
            &[Box::new(stage)],
        );

        assert!(!out.stages[0].applied);
        assert_eq!(req.raw().get("tools"), body.get("tools"));

        // Strict OpenAI function.strict == true stays exempt even when allow_translated_backends == true.
        let mut strict_body = body.clone();
        strict_body["tools"][0]["function"]
            .as_object_mut()
            .unwrap()
            .insert("strict".to_string(), Value::Bool(true));
        let mut strict_req = Request::from_value(ProviderKind::OpenAi, strict_body.clone());
        strict_req.set_route_context(RouteContext {
            session_id: "sub-2".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            tool_describe_available: true,
            tool_stub_circuit_open: false,
            ..RouteContext::default()
        });
        let allow_stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            allow_translated_backends: true,
            ..ToolStubStage::default()
        };
        let out_strict = pipeline::run(
            &mut strict_req,
            &crate::provider::OpenAiProvider,
            counter.as_ref(),
            &[Box::new(allow_stage)],
        );
        assert!(!out_strict.stages[0].applied);
        assert_eq!(strict_req.raw().get("tools"), strict_body.get("tools"));
    }

    #[test]
    fn circuit_open_stays_unstubbed() {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [
                bulky_mcp_tool("mcp__notion__query_database", false),
                describe_tool()
            ]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body.clone());
        req.set_route_context(anthropic_route(true, true));

        let stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            ..ToolStubStage::default()
        };
        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let out = pipeline::run(&mut req, &AnthropicProvider, counter.as_ref(), &[Box::new(stage)]);

        assert!(!out.stages[0].applied);
        assert_eq!(req.raw().get("tools"), body.get("tools"));
    }

    #[test]
    fn full_toolset_hash_is_cache_control_independent_and_extract_schemas_works() {
        let t1 = bulky_mcp_tool("mcp__gh__issues", false);
        let mut t1_cached = t1.clone();
        t1_cached
            .as_object_mut()
            .unwrap()
            .insert("cache_control".to_string(), json!({"type": "ephemeral"}));
        let d = describe_tool();

        let h_plain = full_toolset_hash(&[t1.clone(), d.clone()]);
        let h_cached = full_toolset_hash(&[t1_cached.clone(), d.clone()]);
        assert_eq!(
            h_plain, h_cached,
            "cache_control must not perturb full_toolset_hash"
        );

        let t2 = bulky_mcp_tool("mcp__linear__create_issue", false);
        let h_added = full_toolset_hash(&[t1.clone(), d.clone(), t2]);
        assert_ne!(
            h_plain, h_added,
            "adding a tool must change full_toolset_hash"
        );

        let req = Request::from_value(
            ProviderKind::Anthropic,
            json!({
                "model": "claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [t1_cached, d]
            }),
        );
        let extracted = extract_raw_tool_schemas(&req);
        assert_eq!(extracted.len(), 2);
        assert_eq!(extracted[0].0, "mcp__gh__issues");
        assert!(extracted[0].1.contains("filter_tree"));
        assert!(!extracted[0].1.contains("cache_control"));
        assert_eq!(extracted[1].0, "llmtrim_tool_describe");
    }

    #[test]
    fn dynamic_mid_session_tool_addition_changes_hash_and_passes_through_memo_replay() {
        let memo_store = Memo::with_capacity(64);
        let salt = b"anthropic|agent|tool_stub=mcp";
        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let make_stage = || -> Vec<Box<dyn Transform>> {
            vec![Box::new(ToolStubStage {
                mode: ToolStubMode::Mcp,
                min_per_tool_tokens: 400,
                ..ToolStubStage::default()
            })]
        };

        let tools_t1 = vec![
            core_tool("Read"),
            bulky_mcp_tool("mcp__gh__search_issues", false),
            describe_tool(),
        ];
        let hash_t1 = full_toolset_hash(&tools_t1);

        // Turn 1: compress and record in memo.
        let orig_t1 = json!({
            "model": "claude-sonnet-4-20250514",
            "system": "You are a coding assistant.",
            "messages": [{"role": "user", "content": "check open issues"}],
            "tools": tools_t1
        });
        let mut req_t1 = Request::from_value(ProviderKind::Anthropic, orig_t1.clone());
        req_t1.set_route_context(anthropic_route(true, false));
        let out_t1 = pipeline::run(&mut req_t1, &AnthropicProvider, counter.as_ref(), &make_stage());
        assert!(out_t1.stages[0].applied);
        let mut comp_t1 = req_t1.raw().clone();
        memo::apply(&memo_store, salt, &orig_t1, &mut comp_t1);

        // Turn 2 (steady-state same toolset): memo::replay yields byte-identical stubbed tools.
        let orig_t2 = json!({
            "model": "claude-sonnet-4-20250514",
            "system": "You are a coding assistant.",
            "messages": [
                {"role": "user", "content": "check open issues"},
                {"role": "assistant", "content": "checking"},
                {"role": "user", "content": "also check PRs"}
            ],
            "tools": orig_t1["tools"].clone()
        });
        let mut req_t2 = Request::from_value(ProviderKind::Anthropic, orig_t2.clone());
        req_t2.set_route_context(anthropic_route(true, false));
        pipeline::run(&mut req_t2, &AnthropicProvider, counter.as_ref(), &make_stage());
        let mut comp_t2 = req_t2.raw().clone();
        let reused_t2 = memo::replay(&memo_store, salt, &orig_t2, &mut comp_t2);
        assert_eq!(reused_t2, 1);
        assert_eq!(
            serde_json::to_string(&comp_t2["tools"]).unwrap(),
            serde_json::to_string(&comp_t1["tools"]).unwrap(),
            "steady-state tools must remain byte-identical across turns"
        );
        memo::record(&memo_store, salt, &orig_t2, &comp_t2);

        // Turn 3 (mid-session dynamic tool addition via tool_reference):
        // full_toolset_hash changes and memo::replay MUST NOT clobber Turn 3's tools with Turn 1's!
        let mut tools_t3 = orig_t1["tools"].as_array().unwrap().clone();
        tools_t3.push(json!({
            "name": "mcp__dynamic__extra_tool",
            "description": "Dynamically loaded mid-session tool.",
            "input_schema": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"]
            }
        }));
        let hash_t3 = full_toolset_hash(&tools_t3);
        assert_ne!(hash_t1, hash_t3, "dynamic addition must change full_toolset_hash");

        let orig_t3 = json!({
            "model": "claude-sonnet-4-20250514",
            "system": "You are a coding assistant.",
            "messages": [
                {"role": "user", "content": "check open issues"},
                {"role": "assistant", "content": "checking"},
                {"role": "user", "content": "also check PRs"},
                {"role": "assistant", "content": "loading dynamic tool"},
                {"role": "user", "content": "run dynamic tool"}
            ],
            "tools": tools_t3
        });
        let mut req_t3 = Request::from_value(ProviderKind::Anthropic, orig_t3.clone());
        req_t3.set_route_context(anthropic_route(true, false));
        pipeline::run(&mut req_t3, &AnthropicProvider, counter.as_ref(), &make_stage());
        let mut comp_t3 = req_t3.raw().clone();
        let reused_t3 = memo::replay(&memo_store, salt, &orig_t3, &mut comp_t3);
        assert_eq!(reused_t3, 3);

        let final_tools = comp_t3["tools"].as_array().unwrap();
        assert_eq!(
            final_tools.len(),
            4,
            "Turn-1 envelope must not clobber mid-session dynamic tool addition"
        );
        assert_eq!(
            final_tools[3]["name"].as_str(),
            Some("mcp__dynamic__extra_tool"),
            "dynamically added tool passes through cleanly"
        );
    }

    #[test]
    fn stages_for_wires_tool_stub_after_tool_stage_and_before_output_and_cache() {
        let mut cfg = DenseConfig::preset("agent").unwrap();
        cfg.tool_stub_mode = "mcp".to_string();

        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [
                bulky_mcp_tool("mcp__notion__query_database", false),
                describe_tool()
            ]
        })
        .to_string();
        let mut lookup = crate::session::NoopSessionLookup::with_route(anthropic_route(true, false));
        let res = crate::compress_with_session(
            &body,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            None,
            BTreeMap::new(),
            Vec::new(),
            &mut lookup,
        )
        .expect("compress_with_session");

        let names: Vec<&str> = res.result.stages.iter().map(|s| s.name.as_str()).collect();
        let tool_idx = names
            .iter()
            .position(|&n| n == "tool_trim" || n == "tools")
            .expect("ToolStage present");
        let stub_idx = names
            .iter()
            .position(|&n| n == "tool_stub")
            .expect("ToolStubStage present");
        let output_idx = names
            .iter()
            .position(|&n| n == "output-control")
            .expect("OutputControlStage present");
        let cache_idx = names
            .iter()
            .position(|&n| n == "cache")
            .expect("CacheStage present");
        assert!(
            tool_idx < stub_idx && stub_idx < output_idx && output_idx < cache_idx,
            "expected ToolStage < ToolStubStage < OutputControlStage < CacheStage, got {names:?}"
        );
        assert!(res.result.stages[stub_idx].applied);
    }

    #[test]
    fn missing_tool_describe_blocks_stubbing_and_canonical_hash_ignores_key_order() {
        let body = json!({
            "model": "claude-sonnet-4-20250514",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [bulky_mcp_tool("mcp__notion__query_database", false)]
        });
        let mut req = Request::from_value(ProviderKind::Anthropic, body.clone());
        req.set_route_context(anthropic_route(false, false));

        let stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            ..ToolStubStage::default()
        };
        let counter = counter_for(ProviderKind::Anthropic, Some("claude-sonnet-4-20250514")).unwrap();
        let out = pipeline::run(&mut req, &AnthropicProvider, counter.as_ref(), &[Box::new(stage)]);
        assert!(!out.stages[0].applied);
        assert_eq!(req.raw().get("tools"), body.get("tools"));

        // Key-order independence for full_toolset_hash:
        let a = json!({
            "name": "mcp__demo__run",
            "input_schema": {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}}
        });
        let b = json!({
            "name": "mcp__demo__run",
            "input_schema": {"properties": {"b": {"type": "integer"}, "a": {"type": "string"}}, "type": "object"}
        });
        assert_eq!(full_toolset_hash(&[a]), full_toolset_hash(&[b]));
    }

    #[test]
    fn array_property_stubs_with_empty_items_object_for_openai_and_gemini_validity() {
        let prop = json!({
            "type": "array",
            "description": "List of labels to filter by",
            "items": {
                "type": "object",
                "properties": {"id": {"type": "string"}}
            }
        });
        assert_eq!(
            minimal_property_schema(&prop),
            json!({"type": "array", "items": {}})
        );

        // Also verify an inferred array property (via `items` without explicit `type`) and
        // a translated OpenAI backend stub with `allow_translated_backends = true`.
        let inferred_array = json!({"items": {"type": "string"}});
        assert_eq!(
            minimal_property_schema(&inferred_array),
            json!({"type": "array", "items": {}})
        );

        let body = json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "query notion"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "mcp__notion__query_database",
                        "description": bulky_mcp_tool("mcp__notion__query_database", false)["description"].clone(),
                        "parameters": bulky_mcp_tool("mcp__notion__query_database", false)["input_schema"].clone()
                    }
                }
            ]
        });
        let mut req = Request::from_value(ProviderKind::OpenAi, body);
        req.set_route_context(RouteContext {
            session_id: "sub-arr".into(),
            backend: EffectiveBackend::OpenAiCompatible,
            tool_describe_available: true,
            tool_stub_circuit_open: false,
            ..RouteContext::default()
        });
        let stage = ToolStubStage {
            mode: ToolStubMode::Mcp,
            allow_translated_backends: true,
            ..ToolStubStage::default()
        };
        let counter = counter_for(ProviderKind::OpenAi, Some("gpt-4o")).unwrap();
        let out = pipeline::run(
            &mut req,
            &crate::provider::OpenAiProvider,
            counter.as_ref(),
            &[Box::new(stage)],
        );
        assert!(out.stages[0].applied);
        let props = &req.raw()["tools"][0]["function"]["parameters"]["properties"];
        assert_eq!(props["param_2"], json!({"type": "array", "items": {}}));
    }
}
