//! llmtrim — static, deterministic prompt/payload compression for LLM APIs.
//!
//! This crate is a zero-LLM-call middleware: it ingests a provider-shaped request
//! body, compresses it with deterministic algorithms only (no auxiliary model, no
//! embeddings). "Lossless" here means a stage preserves the information the model
//! reads (a folded log run, a TOON-encoded array, an abbreviation legend the model
//! decodes in-prompt), and the token gate reverts any input cut that doesn't pay off.
//! It does not mean the engine transforms the response back: [`rehydrate`] is an inert
//! passthrough today, reserved for a future output-side phase. The
//! functions here are the **pure transform core** — no network calls live in this
//! crate. The `llmtrim` CLI/proxy crate wraps them.
//!
//! # Feature flags
//!
//! All are enabled by default; turn them off for smaller, C-toolchain-free builds.
//!
//! - **`skeleton`** — Stage C code skeletonization via tree-sitter and its grammars.
//!   These compile C, so dropping the feature removes the C-toolchain requirement.
//! - **`tiktoken`** — exact OpenAI tokenization via `tiktoken-rs`, which embeds ~8.3 MB
//!   of BPE vocab. Without it the crate uses its built-in estimate tokenizer everywhere:
//!   token counts become approximate, but reported savings percentages are unchanged.
//! - **`multimodal`** — Stage H image downscaling via the `image` crate (png/jpeg
//!   decoders). Without it, image payloads pass through unchanged.
//!
//! ## WebAssembly
//!
//! With these features off the crate builds for `wasm32-unknown-unknown`. The JS-backed
//! `getrandom` backend also needs a rustc cfg in the environment (it cannot live in a repo
//! `.cargo/config.toml`, which would break `cargo publish`):
//!
//! ```sh
//! RUSTFLAGS='--cfg getrandom_backend="wasm_js"' \
//!   cargo build -p llmtrim-core --no-default-features --target wasm32-unknown-unknown
//! ```
//!

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde_json::Value;

pub mod attribution;
pub mod cache_zone;
pub(crate) mod capability;
pub mod config;
pub mod gate;
pub mod ir;
pub mod media;
pub mod memo;
pub mod pipeline;
pub mod provider;
pub mod quality_gate;
pub mod select;
pub mod session;
pub mod stages;
pub mod tokenizer;

use gate::{PlanEntry, Transform};
use ir::{ProviderKind, Request};
use pipeline::StageReport;
use tokenizer::Tokens;

/// The outcome of compressing one request: the compressed body, the rehydration
/// plan, and the measured token deltas (for the ledger and reporting).
#[derive(Debug, Clone)]
pub struct CompressResult {
    pub request_json: String,
    pub plan: Vec<PlanEntry>,
    pub provider: ProviderKind,
    pub model: Option<String>,
    pub tokenizer_label: String,
    pub tokenizer_exact: bool,
    pub input_tokens_before: Tokens,
    pub input_tokens_after: Tokens,
    /// Tokens in the frozen (cache-controlled) prefix the stages skipped — see
    /// [`pipeline::PipelineOutcome::frozen_input_tokens`].
    pub frozen_input_tokens: Tokens,
    pub stages: Vec<StageReport>,
    /// Whether Stage F (output shaping) ran on this request — i.e. the *effective* config
    /// (after `auto` routing) enabled it. The ledger needs this to project the benchmark
    /// output reduction only onto traffic that actually carried the instruction.
    pub output_shaped: bool,
}

/// The ordered MVP stage list for a provider. Empty until Stage D/F land in later
/// build steps; the gated pipeline already runs over it so wiring stages in is a
/// one-line change here.
fn stages_for(_provider: ProviderKind, config: &config::DenseConfig) -> Vec<Box<dyn Transform>> {
    let mut stages: Vec<Box<dyn Transform>> = Vec::new();
    // Stateful cross-turn dedup & single-hop Myers diffs run before `toolout` so repeat/edited
    // file reads fold cleanly and anti-deadlock escalations mark pointers exempt downstream.
    if config.dedup_delta {
        stages.push(Box::new(stages::DedupDeltaStage {
            min_tokens: config.dedup_delta_min_tokens,
            max_diff_token_ratio: config.dedup_delta_max_diff_ratio,
            context_lines: config.dedup_delta_context_lines,
            ccr_trigger_tokens: config.ccr_trigger_tokens,
        }));
    }
    // Cost-gated LiveTail CCR runs after `dedup_delta` (respecting anti-deadlock exemptions)
    // and before `toolout` so large recoverable tool results evict cleanly to recallable stubs.
    if config.ccr {
        stages.push(Box::new(stages::CcrStage {
            trigger_tokens: config.ccr_trigger_tokens,
            high_occupancy_ratio: config.ccr_high_occupancy_ratio,
            expected_recall_prob: config.ccr_expected_recall_prob,
            horizon_turns: config.cost_gate_horizon_turns,
            expected_rebuilds: config.cost_gate_expected_rebuilds,
            recall_overhead_tokens: config.ccr_recall_overhead_tokens,
            allow_cli_recall: config.ccr_allow_cli_recall,
            assistant_text_tokens: config.ccr_assistant_text_tokens,
            tool_use_tokens: config.ccr_tool_use_tokens,
        }));
    }
    // Stage T (input, lossy): compress tool outputs (logs/diffs/grep) first, so the
    // structure-aware windowing runs before generic prose pruning sees a giant log.
    if config.toolout {
        stages.push(Box::new(stages::ToolOutputStage {
            max_lines: config.toolout_max_lines,
            min_lines: config.toolout_min_lines,
            template: config.toolout_template,
            mode: stages::toolout::ModeSetting::parse(&config.toolout_mode),
        }));
    }
    // Stage B (input-side, lossy): prune large context to the relevant chunks first.
    if config.retrieve {
        stages.push(Box::new(stages::RetrieveStage {
            keep_ratio: config.retrieve_keep_ratio,
            min_segment_chars: config.retrieve_min_segment_chars,
            reorder: config.retrieve_reorder,
            mmr: config.retrieve_mmr,
            mmr_lambda: config.retrieve_mmr_lambda,
            sentence: config.retrieve_sentence,
        }));
    }
    // Stage C (input, lossy): skeletonize non-focus code in fenced blocks.
    #[cfg(feature = "skeleton")]
    if config.skeletonize {
        stages.push(Box::new(stages::SkeletonStage {
            keep_full_top_k: config.skeleton_keep_full_top_k,
            drop_unmatched: config.skeleton_drop_unmatched,
            drop_min_body_lines: config.skeleton_drop_min_body_lines,
        }));
    }
    // Stage C (input, lossless): minify brace-language code (strip whitespace). Shares the
    // tree-sitter-backed `skeleton` module, so it's gated on the same feature.
    #[cfg(feature = "skeleton")]
    if config.minify_code {
        stages.push(Box::new(stages::MinifyCodeStage));
    }
    // Stage H (input, lossy): image detail tier + downscale embedded images.
    #[cfg(feature = "multimodal")]
    if config.multimodal {
        stages.push(Box::new(stages::ImageStage {
            detail: config.image_detail.clone(),
        }));
    }
    // Stage D (input-side, lossless): clean, then columnar-encode uniform arrays.
    if config.hygiene {
        stages.push(Box::new(stages::HygieneStage {
            strip_base64: config.strip_base64,
            sig_figs: config.numeric_sig_figs,
            normalize_unicode: config.normalize_unicode,
        }));
    }
    // Lossy sample of huge record arrays (keeps anomalies) FIRST — drops rows while it's
    // still JSON; then the columnar encoder below packs the survivors. `safe` (json_crush
    // off) keeps every row and relies on serialize's lossless union CSV instead.
    if config.json_crush {
        stages.push(Box::new(stages::JsonCrushStage {
            max_rows: config.json_crush_max_rows,
        }));
    }
    // Columnar-encode record arrays (incl. near-uniform → union CSV). Lossless.
    if config.serialize {
        stages.push(Box::new(stages::SerializeStage {
            min_rows: config.serialize_min_rows,
            nested: config.serialize_nested,
            csv: config.serialize_csv,
            flatten: config.serialize_flatten,
            buckets: config.serialize_buckets,
        }));
    }
    // Stage E (input, lossy-ish): collapse duplicate lines.
    if config.dedup {
        stages.push(Box::new(stages::DedupStage {
            near: config.dedup_near,
            near_max_distance: config.dedup_near_max_distance,
        }));
    }
    // Stage E+ (input, lossless): abbreviate repeated multi-word phrases with a legend.
    if config.ngram {
        stages.push(Box::new(stages::NgramStage {
            max_entries: config.ngram_max_entries,
        }));
    }
    // Stage G (input, lossy): trim/select tool schemas + API-safe schema minification (resent
    // every call).
    if config.tool_select || config.tool_trim_desc || config.tool_minify_schema {
        stages.push(Box::new(stages::ToolStage {
            select: config.tool_select,
            trim_desc: config.tool_trim_desc,
            minify_schema: config.tool_minify_schema,
            max_desc_chars: config.tool_max_desc_chars,
        }));
    }
    // Strict-safe, /sub-safe lazy tool-schema stubbing (after ToolStage minification and before
    // OutputControlStage / CacheStage; default off everywhere per v1.1.1).
    let tool_stub_mode = stages::tool_stub::ToolStubMode::parse(&config.tool_stub_mode);
    if tool_stub_mode != stages::tool_stub::ToolStubMode::Off {
        stages.push(Box::new(stages::ToolStubStage {
            mode: tool_stub_mode,
            min_tool_count: config.tool_stub_min_tool_count,
            min_schema_tokens: config.tool_stub_min_schema_tokens,
            min_per_tool_tokens: config.tool_stub_min_per_tool_tokens,
            allow_translated_backends: config.tool_stub_allow_translated_backends,
        }));
    }
    // Stage F (output-side): request-shaping output controls (terse / Chain-of-Draft / budget).
    if config.output_control
        || config.output_compact_code
        || config.output_frugal_tools
        || config.output_anti_overthink
    {
        stages.push(Box::new(stages::OutputControlStage {
            output_control: config.output_control,
            level: stages::output::OutputLevel::parse(&config.output_level),
            max_tokens: config.output_max_tokens,
            token_budget: config.output_token_budget,
            compact_code: config.output_compact_code,
            frugal_tools: config.output_frugal_tools,
            anti_overthink: config.output_anti_overthink,
        }));
    }
    // Stage A (lossless, latent payoff): mark the final prefix for provider caching.
    // Last, so it fingerprints system+tools after the other stages have shaped them.
    if config.cache {
        stages.push(Box::new(stages::CacheStage {
            max_breakpoints: config.cache_max_breakpoints,
        }));
    }
    stages
}

/// Context window (tokens) for a model id, from the embedded models.dev snapshot (refreshed by
/// `tools/refresh_context.py`). `None` when the model is not in the registry, so callers keep
/// their own default. Used by the CLI's breakdown occupancy view.
pub fn context_window(model_id: &str) -> Option<u32> {
    capability::context_window_for(model_id)
}

/// Newest concrete model id for a Claude family (`haiku`, `sonnet`, …), scanned from the embedded
/// models.dev snapshot (refreshed by `tools/refresh_context.py`) rather than hardcoded. `None` when
/// the family is absent, so callers keep their own default. Used by the CLI's compaction reroute to
/// resolve `haiku`/`sonnet` aliases without pinning a version in code.
pub fn latest_model_for_family(family: &str) -> Option<String> {
    capability::latest_model_for_family(family)
}

/// Whether a model has a reasoning/thinking mode, per the embedded models.dev `reasoning` flag
/// (refreshed by `tools/refresh_reasoning.py`). Opt-in: an unlisted model returns `false`. Used by
/// the CLI's compaction reroute to decide whether a swapped-in model can keep a `thinking` block.
pub fn model_is_reasoning_capable(model_id: &str) -> bool {
    capability::model_is_reasoning_capable(model_id)
}

fn messages_have_tool_blocks(raw: &Value) -> bool {
    raw.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("role").and_then(Value::as_str) == Some("tool")
                    || m.get("tool_calls").and_then(Value::as_array).is_some_and(|a| !a.is_empty())
                    || m.get("content").and_then(Value::as_array).is_some_and(|blocks| {
                        blocks.iter().any(|b| {
                            matches!(
                                b.get("type").and_then(Value::as_str),
                                Some("tool_use" | "tool_result" | "server_tool_use")
                            )
                        })
                    })
            })
        })
}

/// Zero-clone structural routing over an already-parsed request JSON [`Value`].
/// Fast-paths agent requests (`tools[]` non-empty or tool blocks in `messages[]`) in O(1) without
/// cloning the request body.
pub fn route_value(raw: &Value, kind: ProviderKind) -> &'static str {
    if raw
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
        || messages_have_tool_blocks(raw)
    {
        return "agent";
    }
    let req = Request::from_value(kind, raw.clone());
    let adapter = provider::for_kind(kind);
    route(&req, adapter.as_ref())
}

/// Pick the workload preset for a request from its structure alone (no model): tool
/// calls → `agent`; fenced code → `code`; a long context segment alongside a question
/// (≥2 messages) → `rag` (sentence pruning, not blanket-`aggressive`, which misfires on
/// RAG); everything else → `aggressive`. Backs the `auto` default.
pub fn route(req: &Request, provider: &dyn provider::Provider) -> &'static str {
    let raw = req.raw();
    if raw
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty())
        || messages_have_tool_blocks(raw)
    {
        return "agent";
    }
    let texts: Vec<String> = provider
        .content_text_pointers(req)
        .iter()
        .filter_map(|p| req.get_str(p).map(str::to_string))
        .collect();
    if texts.iter().any(|t| t.contains("```")) {
        return "code";
    }
    // Turn count across every wire shape (Chat `messages`, Responses `input`, Gemini
    // `contents`) — not just `messages`, else Gemini/Responses RAG misroutes to aggressive.
    let turns = ["messages", "input", "contents"]
        .iter()
        .filter_map(|k| raw.get(*k).and_then(Value::as_array))
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    if turns >= 2 && texts.iter().any(|t| t.chars().count() >= 1200) {
        return "rag";
    }
    "aggressive"
}

/// Compress a provider request body (JSON), loading per-stage config from the
/// environment/default path. `provider` may be `None` to auto-detect from shape.
pub fn compress(input: &str, provider: Option<ProviderKind>) -> Result<CompressResult> {
    let config = config::DenseConfig::load().unwrap_or_else(|e| {
        eprintln!("llmtrim: {e}; using the auto default");
        config::DenseConfig::default()
    });
    compress_with_config_model_recovery_passthrough(
        input,
        provider,
        &config,
        None,
        BTreeMap::new(),
        config::RuntimeConfig::get().toolout_passthrough.clone(),
    )
}

/// Compress with an explicit [`config::DenseConfig`] (no environment access — the
/// deterministic core used by tests and embedders).
///
/// The request is parsed into the neutral [`Request`], measured with the real
/// target tokenizer, and run through the gated stage pipeline.
pub fn compress_with_config(
    input: &str,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
) -> Result<CompressResult> {
    compress_with_config_model(input, provider, config, None)
}

/// Like [`compress_with_config`], but with an out-of-band model id for providers that don't
/// carry it in the body (Gemini puts the model in the URL path). The override feeds only the
/// model-capability gate; it is not serialized and does not change
/// [`CompressResult::model`], so pricing and tokenizer selection are unaffected.
pub fn compress_with_config_model(
    input: &str,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
) -> Result<CompressResult> {
    compress_with_config_model_and_recovery(
        input,
        provider,
        config,
        model_override,
        BTreeMap::new(),
    )
}

/// Internal integration entrypoint carrying opaque request-local recovery capabilities without
/// changing the public configuration structs.
#[doc(hidden)]
pub fn compress_with_config_model_and_recovery(
    input: &str,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
    recovery_hints: BTreeMap<String, String>,
) -> Result<CompressResult> {
    compress_with_config_model_recovery_passthrough(
        input,
        provider,
        config,
        model_override,
        recovery_hints,
        Vec::new(),
    )
}

/// Like [`compress_with_config_model_and_recovery`], plus command globs that skip
/// tool-output windowing (issue #281). Not a [`config::DenseConfig`] field: adding one
/// would be a breaking public-struct change.
#[doc(hidden)]
pub fn compress_with_config_model_recovery_passthrough(
    input: &str,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
    recovery_hints: BTreeMap<String, String>,
    toolout_passthrough: Vec<String>,
) -> Result<CompressResult> {
    let value: Value = serde_json::from_str(input).context("request body is not valid JSON")?;
    let kind = match provider {
        Some(k) => k,
        None => provider::detect(&value).context(
            "could not auto-detect provider from request shape; pass --provider openai|anthropic",
        )?,
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let counter = tokenizer::counter_for(kind, model.as_deref())?;
    let adapter = provider::for_kind(kind);
    let mut req = Request::from_value(kind, value);
    req.set_model_hint(model_override);
    req.set_recovery_hints(recovery_hints);
    req.set_toolout_passthrough(toolout_passthrough);
    // `auto` resolves the preset from the request shape (structural, zero-model).
    let routed;
    let config = if config.auto {
        routed = resolve_routed_config(config, &req, adapter.as_ref());
        &routed
    } else {
        config
    };
    req.set_rtk_passthrough(config.assume_rtk_shell, config.rtk_passthrough_max_tokens);

    let stages = stages_for(kind, config);
    let outcome = pipeline::run_gated(
        &mut req,
        adapter.as_ref(),
        counter.as_ref(),
        &stages,
        config.quality_gate,
    );

    Ok(CompressResult {
        request_json: req.to_json_string()?,
        plan: outcome.plan,
        provider: kind,
        model,
        tokenizer_label: counter.label().to_string(),
        tokenizer_exact: counter.is_exact(),
        input_tokens_before: outcome.input_tokens_before,
        input_tokens_after: outcome.input_tokens_after,
        frozen_input_tokens: outcome.frozen_input_tokens,
        stages: outcome.stages,
        output_shaped: config.output_control || config.output_compact_code,
    })
}

/// Result of a stateful compression run including per-block compression provenance for `memo`.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct StatefulCompressResult {
    pub result: CompressResult,
    pub block_provenance: BTreeMap<(usize, u32), session::BlockProvenance>,
}

/// Zero-serialize stateful compression result keeping the compressed JSON [`Value`] in memory
/// so `serve.rs` can run `memo::replay_with_hashes` and `attribution::attribute` directly over
/// the `Value` before serializing once.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct StatefulValueCompressResult {
    pub value: Value,
    pub plan: Vec<gate::PlanEntry>,
    pub provider: ProviderKind,
    pub model: Option<String>,
    pub tokenizer_label: String,
    pub tokenizer_exact: bool,
    pub input_tokens_before: tokenizer::Tokens,
    pub input_tokens_after: tokenizer::Tokens,
    pub frozen_input_tokens: tokenizer::Tokens,
    pub stages: Vec<pipeline::StageReport>,
    pub output_shaped: bool,
    pub block_provenance: BTreeMap<(usize, u32), session::BlockProvenance>,
}

/// Internal stateful entrypoint carrying `live_tail_start`, prior-turn block provenance, and a
/// [`session::SessionLookup`] host hook without changing public FFI/WASM signatures.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compress_with_session(
    input: &str,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
    live_tail_start: Option<usize>,
    prior_provenance: BTreeMap<(usize, u32), session::BlockProvenance>,
    toolout_passthrough: Vec<String>,
    session: &mut dyn session::SessionLookup,
) -> Result<StatefulCompressResult> {
    let value: Value = serde_json::from_str(input).context("request body is not valid JSON")?;
    compress_with_session_value(
        value,
        provider,
        config,
        model_override,
        live_tail_start,
        prior_provenance,
        toolout_passthrough,
        session,
    )
}

/// Zero-reparse variant of [`compress_with_session`] accepting an already-parsed JSON [`Value`].
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compress_with_session_value(
    value: Value,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
    live_tail_start: Option<usize>,
    prior_provenance: BTreeMap<(usize, u32), session::BlockProvenance>,
    toolout_passthrough: Vec<String>,
    session: &mut dyn session::SessionLookup,
) -> Result<StatefulCompressResult> {
    let raw = compress_with_session_value_raw(
        value,
        provider,
        config,
        model_override,
        live_tail_start,
        prior_provenance,
        toolout_passthrough,
        session,
    )?;
    let request_json =
        serde_json::to_string(&raw.value).context("failed to serialize compressed request")?;
    Ok(StatefulCompressResult {
        result: CompressResult {
            request_json,
            plan: raw.plan,
            provider: raw.provider,
            model: raw.model,
            tokenizer_label: raw.tokenizer_label,
            tokenizer_exact: raw.tokenizer_exact,
            input_tokens_before: raw.input_tokens_before,
            input_tokens_after: raw.input_tokens_after,
            frozen_input_tokens: raw.frozen_input_tokens,
            stages: raw.stages,
            output_shaped: raw.output_shaped,
        },
        block_provenance: raw.block_provenance,
    })
}

/// Zero-reparse AND zero-serialize variant of [`compress_with_session`]: returns the compressed
/// JSON [`Value`] directly so callers (`serve.rs`) can run memo replay + attribution before a
/// single final `serde_json::to_string`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn compress_with_session_value_raw(
    value: Value,
    provider: Option<ProviderKind>,
    config: &config::DenseConfig,
    model_override: Option<&str>,
    live_tail_start: Option<usize>,
    prior_provenance: BTreeMap<(usize, u32), session::BlockProvenance>,
    toolout_passthrough: Vec<String>,
    session: &mut dyn session::SessionLookup,
) -> Result<StatefulValueCompressResult> {
    let kind = match provider {
        Some(k) => k,
        None => provider::detect(&value).context(
            "could not auto-detect provider from request shape; pass --provider openai|anthropic",
        )?,
    };
    let model = value
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);

    let counter = tokenizer::counter_for(kind, model.as_deref())?;
    let adapter = provider::for_kind(kind);
    let mut req = Request::from_value(kind, value);
    req.set_model_hint(model_override);
    req.set_live_tail_start(live_tail_start);
    req.set_prior_provenance(prior_provenance);
    req.set_route_context(session.route_context().clone());
    req.set_toolout_passthrough(toolout_passthrough);

    let routed;
    let config = if config.auto {
        routed = resolve_routed_config(config, &req, adapter.as_ref());
        &routed
    } else {
        config
    };
    req.set_rtk_passthrough(config.assume_rtk_shell, config.rtk_passthrough_max_tokens);

    // Trust host-declared `RouteContext.recall_cap` for pre-admission: any non-`None`
    // capability admits handles (e.g. `CliBash` may back `ToolOutputStage` first-arrival
    // recall even when `ccr_allow_cli_recall == false`, while `CcrStage` enforces
    // `allow_cli_recall` independently). Read-only subagents (`RecallCapability::None`)
    // receive zero handles. Intersect with `cache_safe` so already-frozen historical turns
    // never waste RecallStore RAM.
    let can_recall = !matches!(
        session.route_context().recall_cap,
        session::RecallCapability::None
    );
    if can_recall {
        let mut cache_safe: std::collections::HashSet<String> =
            cache_zone::compressible_pointers(&req, adapter.as_ref())
                .into_iter()
                .collect();
        cache_safe.extend(cache_zone::first_arrival_tool_result_pointers(
            &req,
            adapter.as_ref(),
        ));
        let idx = ir::ToolInvocationIndex::from_request(&req);
        let session_id = session.route_context().session_id.clone();
        let min_tok = config
            .dedup_delta_min_tokens
            .min(config.ccr_trigger_tokens / 2)
            .max(64);
        let mut hints = BTreeMap::new();
        for rec in idx.results() {
            if !cache_safe.contains(&rec.pointer) {
                continue;
            }
            if let Some(start) = live_tail_start
                && rec.turn_index < start
            {
                continue;
            }
            if rec.is_error {
                continue;
            }
            let Some(raw) = req.get_str(&rec.pointer) else {
                continue;
            };
            let est_tokens = raw.len().div_ceil(4);
            let line_count = raw.lines().count();
            if est_tokens < min_tok && line_count < config.toolout_min_lines {
                continue;
            }
            if idx.origin_class(
                &rec.pointer,
                raw,
                config.assume_rtk_shell,
                config.rtk_passthrough_max_tokens,
            ) == ir::OriginClass::InternalRecall
            {
                continue;
            }
            let target_hint = rec
                .invocation
                .as_ref()
                .and_then(|i| i.target_key.as_ref())
                .map(|k| match k {
                    ir::TargetKey::FileRead { canonical_path, .. } => canonical_path.clone(),
                    ir::TargetKey::IdempotentTool { tool_name, .. } => tool_name.clone(),
                });
            let meta = session::RecoverableMeta {
                session_id: session_id.clone(),
                tool_use_id: rec.call_id.clone().unwrap_or_default(),
                target_hint,
            };
            if let Some(handle) = session.store_recoverable(meta, std::sync::Arc::from(raw)) {
                hints.insert(rec.pointer.clone(), handle);
            }
        }
        // Pre-admit cache-safe first-arrival non-tool_result CCR candidates (succeeded large
        // Write/Bash tool_use inputs, huge assistant text, huge pasted user text).
        let extra_user_min = (config.ccr_trigger_tokens / 2).saturating_mul(2).max(2500);
        for cand in stages::ccr::first_arrival_extra_ccr_candidates(
            &req,
            config.ccr_tool_use_tokens,
            config.ccr_assistant_text_tokens,
            extra_user_min,
        ) {
            if hints.contains_key(&cand.pointer) {
                continue;
            }
            let Some(raw) = req.get_str(&cand.pointer) else {
                continue;
            };
            let target_hint = Some(match &cand.kind {
                stages::ccr::ExtraCcrKind::WriteToolUse { path } => format!("write:{path}"),
                stages::ccr::ExtraCcrKind::ShellToolUse { tool_name } => format!("shell:{tool_name}"),
                stages::ccr::ExtraCcrKind::AssistantText => "assistant:text".to_string(),
                stages::ccr::ExtraCcrKind::UserText => "user:text".to_string(),
            });
            let meta = session::RecoverableMeta {
                session_id: session_id.clone(),
                tool_use_id: cand.call_id,
                target_hint,
            };
            if let Some(handle) = session.store_recoverable(meta, std::sync::Arc::from(raw)) {
                hints.insert(cand.pointer, handle);
            }
        }
        req.set_recovery_hints(hints);
    }

    let stages = stages_for(kind, config);
    let outcome = pipeline::run_gated(
        &mut req,
        adapter.as_ref(),
        counter.as_ref(),
        &stages,
        config.quality_gate,
    );
    let block_provenance = req.block_provenance().clone();

    Ok(StatefulValueCompressResult {
        value: req.into_value(),
        plan: outcome.plan,
        provider: kind,
        model,
        tokenizer_label: counter.label().to_string(),
        tokenizer_exact: counter.is_exact(),
        input_tokens_before: outcome.input_tokens_before,
        input_tokens_after: outcome.input_tokens_after,
        frozen_input_tokens: outcome.frozen_input_tokens,
        stages: outcome.stages,
        output_shaped: config.output_control || config.output_compact_code,
        block_provenance,
    })
}

/// Resolve `auto` shape-routing into a concrete preset while preserving explicit caller-set
/// runtime/v1.1 passthrough overrides (`assume_rtk_shell`, `rtk_passthrough_max_tokens`,
/// `ccr_allow_cli_recall`, `tool_stub_mode`) that would otherwise be wiped by `preset(...)`.
fn resolve_routed_config(
    base: &config::DenseConfig,
    req: &Request,
    adapter: &dyn provider::Provider,
) -> config::DenseConfig {
    let mut routed = config::DenseConfig::preset(route(req, adapter))
        .unwrap_or_else(config::DenseConfig::lossless);
    let defaults = config::DenseConfig::lossless();
    if base.assume_rtk_shell {
        routed.assume_rtk_shell = true;
    }
    if base.rtk_passthrough_max_tokens != defaults.rtk_passthrough_max_tokens {
        routed.rtk_passthrough_max_tokens = base.rtk_passthrough_max_tokens;
    }
    if base.ccr_allow_cli_recall != defaults.ccr_allow_cli_recall {
        routed.ccr_allow_cli_recall = base.ccr_allow_cli_recall;
    }
    if base.tool_stub_mode != defaults.tool_stub_mode {
        routed.tool_stub_mode = base.tool_stub_mode.clone();
    }
    if base.ccr_trigger_tokens != defaults.ccr_trigger_tokens {
        routed.ccr_trigger_tokens = base.ccr_trigger_tokens;
    }
    if base.cost_gate_horizon_turns != defaults.cost_gate_horizon_turns {
        routed.cost_gate_horizon_turns = base.cost_gate_horizon_turns;
    }
    if base.ccr_recall_overhead_tokens != defaults.ccr_recall_overhead_tokens {
        routed.ccr_recall_overhead_tokens = base.ccr_recall_overhead_tokens;
    }
    if base.ccr_assistant_text_tokens != defaults.ccr_assistant_text_tokens {
        routed.ccr_assistant_text_tokens = base.ccr_assistant_text_tokens;
    }
    if base.ccr_tool_use_tokens != defaults.ccr_tool_use_tokens {
        routed.ccr_tool_use_tokens = base.ccr_tool_use_tokens;
    }
    routed
}

/// Stable entrypoint for integration adapters (e.g. Continue.dev, LangChain, OpenCode).
///
/// An adapter hands over the host's provider-shaped request body verbatim and gets back a
/// compressed body to forward. `preset` defaults to `auto` (per-request structural routing:
/// tools → agent, code → code, long-context → rag, else aggressive) so a gateway seeing mixed
/// traffic behaves correctly without a fixed profile. Unlike [`compress`], this never reads
/// the environment or a config file, so the result is reproducible across every binding
/// (native, WASM, UniFFI): the divergence that `preset: None` carries in the raw bindings
/// cannot reach an adapter that goes through here.
///
/// `preset` accepts (case-insensitively) any name [`config::DenseConfig::preset`] knows:
/// `auto`, `aggressive`, `agent`, `code`, `rag`, `safe`/`lossless`. An unrecognized name is
/// an error rather than a silent fallback.
///
/// The signature is the frozen adapter contract: pass the body through untouched (never re-key
/// messages or strip `cache_control`, which would break the cache-zone freeze), call this,
/// forward [`CompressResult::request_json`].
pub fn rewrite_request(
    input: &str,
    provider: Option<ProviderKind>,
    preset: Option<&str>,
) -> Result<CompressResult> {
    let name = preset.unwrap_or("auto");
    let config =
        config::DenseConfig::preset(name).with_context(|| format!("unknown preset: {name}"))?;
    compress_with_config(input, provider, &config)
}

/// Reverse the lossless output transforms recorded in a rehydration plan. Internal: no
/// output-side transform ships today (Stage D is input-only; DSS was removed), so this is an
/// inert passthrough — a JSON response is normalized, plain text returned unchanged. Kept
/// `pub` so the `llmtrim` CLI's interceptor (a separate crate) can call it as its inverse
/// hook; `#[doc(hidden)]` keeps it off the embedding API — it is an inert passthrough today
/// and embedders should not depend on it.
#[doc(hidden)]
pub fn rehydrate(response: &str, _plan: &str) -> Result<String> {
    match serde_json::from_str::<Value>(response) {
        Ok(value) => {
            serde_json::to_string(&value).context("failed to serialize rehydrated response")
        }
        Err(_) => Ok(response.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_lossless_is_behavior_preserving() {
        let input =
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":5}"#;
        let cfg = config::DenseConfig::lossless();
        let result =
            compress_with_config(input, Some(ProviderKind::OpenAi), &cfg).expect("compress");
        // Exact only when the `tiktoken` feature supplies the OpenAI BPE vocab; the rest of
        // this test (content preserved, no injected system) is tokenizer-independent.
        #[cfg(feature = "tiktoken")]
        assert!(result.tokenizer_exact);
        let body: Value = serde_json::from_str(&result.request_json).unwrap();
        let msgs = body.get("messages").and_then(Value::as_array).unwrap();
        // Lossless = input only: content intact, no injected system
        // instruction (the model's output behavior is unchanged).
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].get("content").and_then(Value::as_str), Some("hi"));
        assert!(
            !msgs
                .iter()
                .any(|m| m.get("role").and_then(Value::as_str) == Some("system")),
            "lossless must not change the model's output behavior"
        );
    }

    #[test]
    fn route_picks_preset_by_shape() {
        use serde_json::json;
        let p = provider::for_kind(ProviderKind::OpenAi);
        let mk = |v: Value| Request::from_value(ProviderKind::OpenAi, v);

        let tools = mk(json!({"messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"f"}}]}));
        assert_eq!(route(&tools, p.as_ref()), "agent");

        let code =
            mk(json!({"messages":[{"role":"user","content":"fix:\n```rust\nfn x(){}\n```"}]}));
        assert_eq!(route(&code, p.as_ref()), "code");

        let long = "the report covers revenue and costs. ".repeat(60); // >1200 chars
        let rag = mk(json!({"messages":[{"role":"user","content":long},
            {"role":"user","content":"what was the revenue?"}]}));
        assert_eq!(route(&rag, p.as_ref()), "rag");

        let plain = mk(json!({"messages":[{"role":"user","content":"write a poem about spring"}]}));
        assert_eq!(route(&plain, p.as_ref()), "aggressive");
    }

    #[test]
    fn auto_routes_at_compress_time() {
        use serde_json::json;
        // auto on a tools request → agent preset → its long description gets trimmed. Use a
        // realistic varied description (not a single repeated char, which BPE collapses to a few
        // tokens): the 300-char trim then saves far more than the agent preset's first-turn
        // frugality directive adds, so the net token delta stays negative.
        let desc = "This tool searches the project for the given pattern and returns matching \
                    lines with their file paths and line numbers so the caller can navigate. "
            .repeat(6);
        let input = json!({"model":"gpt-4o",
            "messages":[{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"f","description":desc}}]})
        .to_string();
        let r = compress_with_config(
            &input,
            Some(ProviderKind::OpenAi),
            &config::DenseConfig::auto(),
        )
        .expect("compress");
        assert!(
            r.input_tokens_after < r.input_tokens_before,
            "auto routed to agent and trimmed the tool description"
        );
        assert!(
            config::DenseConfig::default().auto,
            "the shipped default is auto (shape-routing)"
        );
        assert!(
            !config::DenseConfig::lossless().auto,
            "the lossless baseline is not auto"
        );
    }

    #[test]
    fn compress_is_identity_when_all_stages_off() {
        let input =
            r#"{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":5}"#;
        let cfg = config::DenseConfig {
            hygiene: false,
            serialize: false,
            output_control: false,
            ..config::DenseConfig::lossless()
        };
        let result =
            compress_with_config(input, Some(ProviderKind::OpenAi), &cfg).expect("compress");
        let a: Value = serde_json::from_str(input).unwrap();
        let b: Value = serde_json::from_str(&result.request_json).unwrap();
        assert_eq!(a, b, "all stages off => identity");
        assert_eq!(result.input_tokens_before, result.input_tokens_after);
        assert!(result.input_tokens_before.0 > 0);
    }

    #[test]
    fn compress_auto_detects_anthropic() {
        let input = r#"{"system":"s","messages":[{"role":"user","content":"hi"}],"max_tokens":5}"#;
        let result = compress(input, None).expect("auto-detect anthropic");
        assert_eq!(result.provider, ProviderKind::Anthropic);
        assert!(!result.tokenizer_exact, "anthropic counts are approximate");
    }

    #[test]
    fn compress_rejects_invalid_json() {
        assert!(compress("not json", Some(ProviderKind::OpenAi)).is_err());
    }

    #[test]
    fn rehydrate_passes_through_without_transforms() {
        let resp = r#"{"content":"hello"}"#;
        let out = rehydrate(resp, "{}").expect("rehydrate");
        let a: Value = serde_json::from_str(resp).unwrap();
        let b: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn agent_preset_compresses_tool_result_diff() {
        // A 40-file diff returned as a tool_result — over the toolout file cap, so the
        // least-changed files are dropped to positional elision markers.
        let mut diff = String::new();
        for i in 0..40 {
            diff.push_str(&format!(
                "diff --git a/f{i}.rs b/f{i}.rs\n--- a/f{i}.rs\n+++ b/f{i}.rs\n\
                 @@ -1,3 +1,3 @@\n ctx_{i}\n-old line {i}\n+new line {i}\n trailing_{i}\n"
            ));
        }
        let input = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": diff}],
            }],
            "max_tokens": 1024,
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let result =
            compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg).expect("compress");

        assert!(
            result.input_tokens_after < result.input_tokens_before,
            "toolout compressed the diff ({} -> {})",
            result.input_tokens_before,
            result.input_tokens_after
        );
        assert!(
            result.request_json.contains("omitted"),
            "dropped files left a positional elision marker in the body"
        );
    }

    #[test]
    fn agent_preset_keeps_java_source_tool_result() {
        // #289: a Read of real source must not be log-windowed or plaintext-elided.
        let mut src = String::from(
            "package com.example;\nimport java.io.IOException;\npublic class Sample {\n",
        );
        for i in 0..80 {
            src.push_str(&format!(
                "    public int step{i}() throws Exception {{ logger.info(\"i={i}\"); return {i}; }}\n"
            ));
        }
        src.push_str("}\n");
        let input = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [{
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": src}],
            }],
            "max_tokens": 1024,
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let result =
            compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg).expect("compress");
        let body: Value = serde_json::from_str(&result.request_json).unwrap();
        let got = body
            .pointer("/messages/0/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert!(
            !got.contains("omitted") && !got.contains("[llmtrim:"),
            "source must not be windowed: {got}"
        );
        assert!(
            got.contains("public int step40()"),
            "middle of the class must survive"
        );
        assert_eq!(got, src, "source dump ships verbatim");
    }

    #[test]
    fn agent_preset_shapes_tool_result_at_cache_write_boundary() {
        let cached_log = (0..80)
            .map(|i| format!("INFO old step {i} routine nominal pass"))
            .collect::<Vec<_>>()
            .join("\n");
        let arriving_log = (0..80)
            .map(|i| format!("\x1b[90mDEBUG new worker {i} idle waiting for work\x1b[0m"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\nordinary future-critical detail sentinel_delta_47"
            + "\nERROR failure in the arriving result";
        let input = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "old", "content": cached_log,
                     "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "new", "name": "shell", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "new", "content": arriving_log}
                ]},
                {"role": "system", "content": [
                    {"type": "text", "text": "budget reminder",
                     "cache_control": {"type": "ephemeral"}}
                ]},
            ],
            "max_tokens": 1024,
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let result =
            compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg).expect("compress");
        let body: Value = serde_json::from_str(&result.request_json).unwrap();

        assert_eq!(
            body.pointer("/messages/0/content/0/content")
                .and_then(Value::as_str),
            Some(cached_log.as_str()),
            "an older cache entry stays byte-identical"
        );
        let shaped = body
            .pointer("/messages/2/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert!(
            shaped.len() < arriving_log.len(),
            "the arriving result was shaped before its cache write ({} -> {})",
            arriving_log.len(),
            shaped.len()
        );
        assert!(
            shaped.contains("sentinel_delta_47")
                && shaped.contains("DEBUG new worker 47 idle waiting for work"),
            "ordinary details and literal template values must survive boundary shaping: {shaped}"
        );
        assert!(
            !shaped.contains("omitted"),
            "cache-boundary shaping must never emit a lossy omission marker: {shaped}"
        );
        let counter =
            tokenizer::counter_for(ProviderKind::Anthropic, result.model.as_deref()).unwrap();
        let expected_frozen =
            counter.count(&cached_log) + counter.count(shaped) + counter.count("budget reminder");
        assert_eq!(
            result.frozen_input_tokens.0, expected_frozen,
            "the frozen-zone meter must describe the normalized bytes actually forwarded"
        );
    }

    #[test]
    fn recovery_hinted_boundary_uses_aggressive_mode_and_query() {
        // Sparse errors under AUTO_MIN_LINES so ordinary Auto/Adaptive keeps a windowed
        // view, while recovery forces Aggressive → errors-only. Same max_lines both paths.
        let log = (0..40)
            .map(|i| format!("INFO routine line {i} with unrelated payload"))
            .chain(std::iter::once(
                "ERROR relevant_identifier_omega disk full on /dev/sda1".to_string(),
            ))
            .chain(std::iter::once("    at main.rs:12:5".to_string()))
            .collect::<Vec<_>>()
            .join("\n");
        let boundary = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "find relevant_identifier_omega"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": log}]},
                {"role": "system", "content": [{"type": "text", "text": "cached", "cache_control": {"type": "ephemeral"}}]}
            ]
        });
        let ordinary = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": "find relevant_identifier_omega"},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": log}]}
            ]
        });
        let pointer = "/messages/1/content/0/content".to_string();
        let mut cfg = config::DenseConfig::preset("agent").unwrap();
        cfg.toolout_template = false;
        cfg.toolout_max_lines = 40;
        // Pin adaptive so the live-zone comparison is not mode-coupled to recovery.
        cfg.toolout_mode = "adaptive".to_string();
        let recovered = compress_with_config_model_and_recovery(
            &boundary.to_string(),
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_a".to_string())]),
        )
        .unwrap();
        let auto_cfg = config::DenseConfig::auto();
        let auto_recovered = compress_with_config_model_and_recovery(
            &boundary.to_string(),
            Some(ProviderKind::Anthropic),
            &auto_cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_auto".to_string())]),
        )
        .unwrap();
        assert!(
            auto_recovered
                .request_json
                .contains("llmtrim recall r_auto"),
            "auto routing must preserve daemon-issued recovery hints"
        );
        let live = compress_with_config(&ordinary.to_string(), Some(ProviderKind::Anthropic), &cfg)
            .unwrap();
        let recovered_body: Value = serde_json::from_str(&recovered.request_json).unwrap();
        let live_body: Value = serde_json::from_str(&live.request_json).unwrap();
        let shaped = recovered_body
            .pointer(&pointer)
            .and_then(Value::as_str)
            .unwrap();
        let ordinary_shaped = live_body.pointer(&pointer).and_then(Value::as_str).unwrap();
        let recovered_inline = shaped
            .strip_suffix(
                "\n[llmtrim: full output: llmtrim recall r_a; if unavailable, re-run the tool]",
            )
            .unwrap();
        assert!(
            recovered_inline.lines().count() < ordinary_shaped.lines().count(),
            "recoverable boundary uses Aggressive signal-only selection: {} vs {} lines",
            recovered_inline.lines().count(),
            ordinary_shaped.lines().count()
        );
        assert!(
            recovered_inline.starts_with("[log:"),
            "Aggressive log path emits the summary header: {recovered_inline}"
        );
        assert!(shaped.contains("relevant_identifier_omega"));
        assert!(shaped.ends_with("llmtrim recall r_a; if unavailable, re-run the tool]"));
        assert_eq!(
            recovered_body.pointer("/messages/2/content/0/cache_control"),
            boundary.pointer("/messages/2/content/0/cache_control"),
            "cache control remains exact"
        );
    }

    #[test]
    fn frozen_prefix_untouched_while_live_zone_compresses() {
        // message 0 is the cached prefix (`cache_control`) holding a big log; message 1 is
        // the live user turn with another big log. The agent preset must compress the live
        // log but leave the cached one byte-identical — else it busts the prompt cache.
        let cached_log = (0..80)
            .map(|i| format!("INFO  step {i} routine nominal pass"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\nERROR failure inside the cached prefix";
        let live_log = (0..80)
            .map(|i| format!("DEBUG worker {i} idle waiting for work"))
            .collect::<Vec<_>>()
            .join("\n")
            + "\nERROR failure inside the live turn";
        let input = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": cached_log,
                     "cache_control": {"type": "ephemeral"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "b", "content": live_log}
                ]},
            ],
            "max_tokens": 1024,
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let result =
            compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg).expect("compress");
        let body: Value = serde_json::from_str(&result.request_json).unwrap();

        let m0 = body
            .pointer("/messages/0/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert_eq!(
            m0, cached_log,
            "cached prefix must be byte-identical (cache stays warm)"
        );

        let m1 = body
            .pointer("/messages/1/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert!(
            m1.len() < live_log.len(),
            "live turn was compressed ({} -> {})",
            live_log.len(),
            m1.len()
        );
    }

    #[test]
    fn agent_tool_block_is_byte_stable_across_turns() {
        // Issue #9: on an agent loop the `tools[]` block is part of the cached prompt prefix, so
        // it must be byte-identical turn-to-turn or the provider prompt cache is busted. Two
        // consecutive mid-loop turns (a tool was already invoked, so selection is skipped) must
        // compress to the exact same tools block.
        let tools = serde_json::json!([
            {"type":"function","function":{"name":"read_file","description":"Read a file from disk by path.","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},
            {"type":"function","function":{"name":"grep_search","description":"Search files with a regex.","parameters":{"type":"object","properties":{"pattern":{"type":"string"}}}}},
            {"type":"function","function":{"name":"run_bash","description":"Run a shell command.","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}},
            {"type":"function","function":{"name":"web_search","description":"Search the web.","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}
        ]);
        let turn_a = serde_json::json!({
            "model": "gpt-4o-mini", "tools": tools,
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "read main.rs"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "fn main() {}"},
                {"role": "user", "content": "now grep for the word transform"}
            ]
        })
        .to_string();
        // Turn B = turn A + the grep call/result + a new ask (the agent-loop shape).
        let turn_b = serde_json::json!({
            "model": "gpt-4o-mini", "tools": tools,
            "messages": [
                {"role": "system", "content": "You are a coding agent."},
                {"role": "user", "content": "read main.rs"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.rs\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "fn main() {}"},
                {"role": "user", "content": "now grep for the word transform"},
                {"role": "assistant", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "grep_search", "arguments": "{\"pattern\":\"transform\"}"}}]},
                {"role": "tool", "tool_call_id": "c2", "content": "main.rs:1: transform()"},
                {"role": "user", "content": "now run the tests with bash"}
            ]
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let ra = compress_with_config(&turn_a, Some(ProviderKind::OpenAi), &cfg).unwrap();
        let rb = compress_with_config(&turn_b, Some(ProviderKind::OpenAi), &cfg).unwrap();
        let tools_of =
            |json: &str| -> Value { serde_json::from_str::<Value>(json).unwrap()["tools"].clone() };
        assert_eq!(
            tools_of(&ra.request_json),
            tools_of(&rb.request_json),
            "the agent preset must emit a byte-identical tools[] block across turns (cache prefix stays warm)"
        );
    }

    #[test]
    fn repeated_tool_invocation_ships_full_output() {
        // Rail: repeat → passthrough. The agent re-ran a tool because its first result
        // was compressed — the newest occurrence must ship byte-identical (this is the
        // recovery the elision header promises), while the first still compresses.
        let dump = (0..80)
            .map(|i| format!("src/a.rs:{}:    let v = step({i});", i + 1))
            .collect::<Vec<_>>()
            .join("\n");
        let input = serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": dump}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t2", "content": dump}
                ]},
            ],
            "max_tokens": 1024,
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").expect("agent preset");
        let result =
            compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg).expect("compress");
        let body: Value = serde_json::from_str(&result.request_json).unwrap();

        let first = body
            .pointer("/messages/0/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        let second = body
            .pointer("/messages/1/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert_eq!(second, dump, "the repeat ships in full");
        assert_ne!(first, dump, "the first occurrence still compresses");
        assert!(
            first.len() < dump.len(),
            "first occurrence got smaller ({} -> {})",
            dump.len(),
            first.len()
        );
    }

    fn courier_dump() -> String {
        let mut lines: Vec<String> = (0..80)
            .map(|i| format!("INFO  courier step {i} routine nominal pass"))
            .collect();
        lines.push("ERROR courier inner tool failed".into());
        lines.push("INFO  padding after the error".into());
        lines.push("LANE_DELIVERY job=11111111-2222-3333-4444-555555555555 sha256=deadbeef".into());
        lines.join("\n")
    }

    fn courier_turn(command: &str, dump: &str) -> String {
        serde_json::json!({
            "model": "claude-3-5-sonnet-20241022",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "new", "name": "Bash",
                     "input": {"command": command}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "new", "content": dump}
                ]},
                {"role": "system", "content": [
                    {"type": "text", "text": "budget reminder",
                     "cache_control": {"type": "ephemeral"}}
                ]},
            ],
            "max_tokens": 1024,
        })
        .to_string()
    }

    #[test]
    fn command_glob_passthrough_keeps_courier_trailer_verbatim() {
        // #281: a nested wrapper's terminal LANE_DELIVERY line is a machine contract.
        // First-arrival aggressive shaping would drop it; a matching command glob must
        // ship the result byte-identical, with no recall pointer appended.
        let dump = courier_dump();
        let input = courier_turn("bash ~/.claude/bin/gpt.sh --job 1", &dump);
        let pointer = "/messages/1/content/0/content".to_string();
        let cfg = config::DenseConfig::preset("agent").unwrap();
        let recovered = compress_with_config_model_recovery_passthrough(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_a".to_string())]),
            vec!["bash ~/.claude/bin/gpt.sh *".into()],
        )
        .unwrap();
        let body: Value = serde_json::from_str(&recovered.request_json).unwrap();
        let shaped = body.pointer(&pointer).and_then(Value::as_str).unwrap();
        assert_eq!(shaped, dump, "exempt command stdout is uncompressed");
        assert!(
            !shaped.contains("llmtrim recall"),
            "passthrough must not append a recall pointer"
        );
        assert!(
            shaped.ends_with(
                "LANE_DELIVERY job=11111111-2222-3333-4444-555555555555 sha256=deadbeef"
            ),
            "trailer remains the last line: {shaped}"
        );
    }

    #[test]
    fn command_env_sentinel_passthroughs_without_config() {
        let dump = courier_dump();
        let input = courier_turn(
            "LLMTRIM_TOOL_OUTPUT=passthrough bash ~/.claude/bin/gpt.sh --job 1",
            &dump,
        );
        let pointer = "/messages/1/content/0/content".to_string();
        let cfg = config::DenseConfig::preset("agent").unwrap();
        let recovered = compress_with_config_model_and_recovery(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_a".to_string())]),
        )
        .unwrap();
        let body: Value = serde_json::from_str(&recovered.request_json).unwrap();
        let shaped = body.pointer(&pointer).and_then(Value::as_str).unwrap();
        assert_eq!(shaped, dump);
    }

    #[test]
    fn output_sentinel_line_passthroughs() {
        let dump = format!("LLMTRIM_TOOL_OUTPUT=passthrough\n{}", courier_dump());
        let input = courier_turn("bash cargo test", &dump);
        let pointer = "/messages/1/content/0/content".to_string();
        let cfg = config::DenseConfig::preset("agent").unwrap();
        let recovered = compress_with_config_model_and_recovery(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_a".to_string())]),
        )
        .unwrap();
        let body: Value = serde_json::from_str(&recovered.request_json).unwrap();
        let shaped = body.pointer(&pointer).and_then(Value::as_str).unwrap();
        assert_eq!(shaped, dump);
    }

    #[test]
    fn unexempted_first_arrival_drops_terminal_courier_trailer() {
        // Sanity: without an exemption the original bug still holds — aggressive
        // first-arrival shaping neither keeps LANE_DELIVERY last nor leaves it intact.
        let dump = courier_dump();
        let input = courier_turn("bash cargo test", &dump);
        let pointer = "/messages/1/content/0/content".to_string();
        let cfg = config::DenseConfig::preset("agent").unwrap();
        let recovered = compress_with_config_model_and_recovery(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            BTreeMap::from([(pointer.clone(), "r_a".to_string())]),
        )
        .unwrap();
        let body: Value = serde_json::from_str(&recovered.request_json).unwrap();
        let shaped = body.pointer(&pointer).and_then(Value::as_str).unwrap();
        assert_ne!(shaped, dump, "unexempted long log is shaped");
        assert!(
            !shaped.ends_with(
                "LANE_DELIVERY job=11111111-2222-3333-4444-555555555555 sha256=deadbeef"
            ),
            "clipped last line is not the courier trailer: {shaped}"
        );
    }

    struct RecordingSession {
        route: session::RouteContext,
        stored: Vec<(session::RecoverableMeta, std::sync::Arc<str>)>,
    }

    impl session::SessionLookup for RecordingSession {
        fn route_context(&self) -> &session::RouteContext {
            &self.route
        }

        fn prior_block_provenance(
            &self,
            _msg_index: usize,
            _block_idx: u32,
        ) -> Option<session::BlockProvenance> {
            None
        }

        fn store_recoverable(
            &mut self,
            meta: session::RecoverableMeta,
            raw: std::sync::Arc<str>,
        ) -> Option<String> {
            let id = format!("r_test_{}", self.stored.len());
            self.stored.push((meta, raw));
            Some(id)
        }

        fn touch_pinned_handles(&mut self, _handle_ids: &[String]) {}
    }

    #[test]
    fn compress_with_session_skips_pre_admission_for_tiny_outputs() {
        // Tiny tool output (< 64 est tokens and < 20 lines) cannot be evicted by dedup_delta,
        // ccr, or toolout and must not speculatively allocate a RecallStore handle.
        let tiny = "ok: 3 tests passed\n";
        assert!(tiny.len().div_ceil(4) < 64);
        assert!(tiny.lines().count() < 20);

        let input = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_tiny", "name": "Bash", "input": {"command": "cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_tiny", "content": tiny}
                ]}
            ]
        })
        .to_string();

        let cfg = config::DenseConfig::preset("agent").unwrap();
        let mut sess = RecordingSession {
            route: session::RouteContext {
                session_id: "s_tiny".into(),
                backend: session::EffectiveBackend::AnthropicDirect,
                recall_cap: session::RecallCapability::McpTool,
                ..session::RouteContext::default()
            },
            stored: Vec::new(),
        };

        compress_with_session(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            Some(1),
            BTreeMap::new(),
            Vec::new(),
            &mut sess,
        )
        .expect("compress_with_session");

        assert!(
            sess.stored.is_empty(),
            "tiny output must not call store_recoverable, got {} stored",
            sess.stored.len()
        );
    }

    #[test]
    fn compress_with_session_trusts_host_cli_bash_recall_cap_even_when_ccr_cli_disabled() {
        // Host declared `RecallCapability::CliBash` (e.g. for ToolOutputStage first-arrival
        // recall) while `ccr_allow_cli_recall = false`: pre-admission must still admit non-tiny
        // outputs, while `CcrStage` independently refrains from emitting a CCR stub.
        let big_log = (0..260)
            .map(|i| format!("INFO worker {i:04}: steady-state progress payload alpha beta gamma"))
            .collect::<Vec<_>>()
            .join("\n");
        let input = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_big", "name": "Bash", "input": {"command": "cargo test"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_big", "content": big_log}
                ]}
            ]
        })
        .to_string();

        let mut cfg = config::DenseConfig::preset("agent").unwrap();
        cfg.ccr_allow_cli_recall = false;

        let mut sess = RecordingSession {
            route: session::RouteContext {
                session_id: "s_cli".into(),
                backend: session::EffectiveBackend::AnthropicDirect,
                recall_cap: session::RecallCapability::CliBash,
                ..session::RouteContext::default()
            },
            stored: Vec::new(),
        };

        let out = compress_with_session(
            &input,
            Some(ProviderKind::Anthropic),
            &cfg,
            None,
            Some(1),
            BTreeMap::new(),
            Vec::new(),
            &mut sess,
        )
        .expect("compress_with_session");

        assert_eq!(
            sess.stored.len(),
            1,
            "CliBash host capability must still admit non-tiny outputs when ccr_allow_cli_recall=false"
        );
        let body: Value = serde_json::from_str(&out.result.request_json).unwrap();
        let content = body
            .pointer("/messages/1/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert!(
            !content.starts_with("[llmtrim:ccr"),
            "CcrStage must still honor ccr_allow_cli_recall=false independently: {content}"
        );
    }

    #[test]
    fn auto_routing_preserves_assume_rtk_shell_override() {
        // Medium Bash log (<1200 tokens, >toolout_min_lines) that `ToolOutputStage` would
        // normally window, unless `assume_rtk_shell = true` survives `auto` shape-routing.
        let rtk_log = (0..65)
            .map(|i| format!("src/mod_{i:02}.rs:{i}: ok"))
            .collect::<Vec<_>>()
            .join("\n");
        let input = serde_json::json!({
            "model": "claude-sonnet-4-6",
            "tools": [{"name": "Bash", "description": "Run shell", "input_schema": {"type": "object"}}],
            "messages": [
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t_rtk", "name": "Bash", "input": {"command": "git status"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t_rtk", "content": rtk_log}
                ]}
            ]
        })
        .to_string();

        let mut cfg = config::DenseConfig::auto();
        cfg.assume_rtk_shell = true;
        let out = compress_with_config(&input, Some(ProviderKind::Anthropic), &cfg)
            .expect("auto + assume_rtk_shell");
        let body: Value = serde_json::from_str(&out.request_json).unwrap();
        let content = body
            .pointer("/messages/1/content/0/content")
            .and_then(Value::as_str)
            .unwrap();
        assert_eq!(
            content, rtk_log,
            "auto shape-routing must preserve assume_rtk_shell=true and pass through compact shell output"
        );
    }
}
