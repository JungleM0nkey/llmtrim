//! Lock-shortening session lookup contract between `llmtrim-core` and daemon/proxy hosts.
//!
//! `llmtrim-core` stays synchronous, deterministic, `#![forbid(unsafe_code)]`, and runtime-free
//! so UniFFI, WASM, and CLI callers compile unchanged via [`NoopSessionLookup`]. Proxy hosts
//! (such as `llmtrim serve`) implement [`SessionLookup`] to supply active route metadata,
//! prior-turn block provenance, recoverable recall admission, and `O(handles)` active-pin touch.

use std::sync::Arc;

/// Effective downstream provider backend resolved for the current request (accounting for
/// `/sub` and `CLIProxyAPI` translation hops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EffectiveBackend {
    AnthropicDirect,
    /// Direct OpenAI or `/sub` -> Codex / Grok / Kimi / CLIProxyAPI OpenAI-compatible target.
    OpenAiCompatible,
    /// Direct Gemini or `/sub` -> CLIProxyAPI Gemini target.
    GeminiCompatible,
    #[default]
    Unknown,
}

/// How the agent on the current request can recover an evicted CCR payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum RecallCapability {
    /// Subagent or client with neither MCP recall tool nor shell access.
    #[default]
    None,
    /// `llmtrim_recall_query` is present in `request.tools`.
    McpTool,
    /// Shell tool is present and `ccr_allow_cli_recall = true`.
    CliBash,
}

/// How a previously forwarded message block was emitted on an earlier turn.
///
/// Stored per `(msg_index, block_idx)` in `memo` so `stages::dedup_delta` can unambiguously
/// distinguish verbatim reads from previously compressed or AST-skeletonized outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BlockProvenance {
    #[default]
    Verbatim,
    Dedup,
    Delta,
    Ccr,
    Skeleton,
    Toolout,
}

impl BlockProvenance {
    /// True when the earlier block was emitted in a compressed/non-verbatim form and a repeat
    /// read must escalate to full verbatim text.
    pub const fn is_compressed(self) -> bool {
        !matches!(self, Self::Verbatim)
    }
}

/// Per-request route & capability context supplied by the host proxy.
#[derive(Debug, Clone, PartialEq)]
pub struct RouteContext {
    pub session_id: String,
    pub backend: EffectiveBackend,
    pub recall_cap: RecallCapability,
    pub tool_describe_available: bool,
    pub tool_stub_circuit_open: bool,
    /// Optional per-model `(first_turn, cache_write, cache_read)` cost multipliers sourced from
    /// pricing tables (`bench/pricing.json`).
    pub cache_rates: Option<(f32, f32, f32)>,
}

impl Default for RouteContext {
    fn default() -> Self {
        Self {
            session_id: String::new(),
            backend: EffectiveBackend::Unknown,
            recall_cap: RecallCapability::None,
            tool_describe_available: false,
            tool_stub_circuit_open: false,
            cache_rates: None,
        }
    }
}

/// Metadata attached when admitting a recoverable raw payload into daemon RAM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoverableMeta {
    pub session_id: String,
    pub tool_use_id: String,
    pub target_hint: Option<String>,
}

/// Narrow, lock-shortening host seam for stateful compression stages.
///
/// Raw ancestor payloads live in the incoming `Request` (`0..live_tail_start`) before memo replay,
/// so no RAM ancestor lookup is needed here. Callbacks take/return owned `Arc<str>` or `String`
/// values so host mutex shards release in nanoseconds under `#![forbid(unsafe_code)]`.
pub trait SessionLookup {
    /// Effective downstream provider and per-request recall/describe capabilities.
    fn route_context(&self) -> &RouteContext;

    /// Check how an ancestor block was emitted on an earlier turn (`None` = unseen/verbatim).
    fn prior_block_provenance(&self, msg_index: usize, block_idx: u32) -> Option<BlockProvenance>;

    /// Transactionally store a recoverable payload under an opaque 256-bit CSPRNG handle
    /// (`r_<43-base64url>`). Returns `None` when recall is unavailable, a rerun fingerprint was
    /// already seen, or the session/global active-pin RAM cap is full.
    fn store_recoverable(&mut self, meta: RecoverableMeta, raw: Arc<str>) -> Option<String>;

    /// Refresh active-session pin timestamps for handles recorded on replayed `FrozenPrefix`
    /// items (`O(handles)` rather than scanning frozen text).
    fn touch_pinned_handles(&mut self, handle_ids: &[String]);
}

/// Stateless default implementation used by CLI, UniFFI, WASM, and unit tests.
#[derive(Debug, Clone, Default)]
pub struct NoopSessionLookup {
    route: RouteContext,
}

impl NoopSessionLookup {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_route(route: RouteContext) -> Self {
        Self { route }
    }
}

impl SessionLookup for NoopSessionLookup {
    fn route_context(&self) -> &RouteContext {
        &self.route
    }

    fn prior_block_provenance(&self, _msg_index: usize, _block_idx: u32) -> Option<BlockProvenance> {
        None
    }

    fn store_recoverable(&mut self, _meta: RecoverableMeta, _raw: Arc<str>) -> Option<String> {
        None
    }

    fn touch_pinned_handles(&mut self, _handle_ids: &[String]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noop_session_lookup_is_stateless_and_object_safe() {
        let mut noop = NoopSessionLookup::new();
        let lookup: &mut dyn SessionLookup = &mut noop;
        assert_eq!(lookup.route_context().backend, EffectiveBackend::Unknown);
        assert_eq!(lookup.route_context().recall_cap, RecallCapability::None);
        assert_eq!(lookup.prior_block_provenance(0, 0), None);
        assert_eq!(
            lookup.store_recoverable(
                RecoverableMeta {
                    session_id: "s1".into(),
                    tool_use_id: "toolu_1".into(),
                    target_hint: Some("src/lib.rs".into()),
                },
                Arc::from("hello"),
            ),
            None
        );
        lookup.touch_pinned_handles(&["r_abc".into()]);
    }

    #[test]
    fn provenance_distinguishes_verbatim_from_compressed() {
        assert!(!BlockProvenance::Verbatim.is_compressed());
        assert!(BlockProvenance::Dedup.is_compressed());
        assert!(BlockProvenance::Delta.is_compressed());
        assert!(BlockProvenance::Ccr.is_compressed());
        assert!(BlockProvenance::Skeleton.is_compressed());
        assert!(BlockProvenance::Toolout.is_compressed());
    }
}
