//! Per-stage gating: a transform only sticks if it earns its keep.
//!
//! The rule, applied per stage: a transform that fails returns the raw input —
//! never block the user. An [`GateKind::InputTokens`] transform that errors *or* fails
//! to reduce net input tokens is reverted, leaving the request exactly as it was.
//! [`GateKind::OutputShaping`] transforms (Stage F) change request fields whose
//! payoff is on the response side, so they are not gated on input tokens — their
//! token win is validated out-of-band (input and output evals run
//! separately).

use anyhow::Result;

use crate::ir::Request;
use crate::provider::Provider;
use crate::session::EffectiveBackend;

/// Backend-aware prompt-cache economics used to decide whether evicting a `LiveTail` payload
/// to a recallable CCR stub saves more lifetime tokens than its expected recall overhead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostWeights {
    /// Cost multiplier on the initial turn tokens enter context:
    /// `1.25` (Anthropic 5m) | `2.0` (1h) | `1.0` (implicit cache).
    pub first_turn: f32,
    /// Cost multiplier for each expected cache rebuild:
    /// `1.25` (Anthropic 5m) | `2.0` (1h) | `0.0` (implicit cache).
    pub cache_write: f32,
    /// Per-turn cached-read multiplier (`0.10` Anthropic | per-model rate).
    pub cache_read: f32,
    /// Remaining turns over which kept tokens would otherwise be re-read from cache.
    pub horizon_turns: u16,
    /// Expected number of cache TTL expirations / rebuilds across the horizon.
    pub expected_rebuilds: f32,
}

impl CostWeights {
    /// Build cost weights for `backend`, preferring explicit per-model `cache_rates`
    /// `(first_turn, cache_write, cache_read)` when supplied.
    pub fn for_backend(
        backend: EffectiveBackend,
        cache_rates: Option<(f32, f32, f32)>,
        horizon_turns: u16,
        expected_rebuilds: f32,
    ) -> Self {
        let rebuilds = expected_rebuilds.max(0.0);
        if let Some((first_turn, cache_write, cache_read)) = cache_rates {
            return Self {
                first_turn,
                cache_write,
                cache_read,
                horizon_turns,
                expected_rebuilds: if cache_write == 0.0 { 0.0 } else { rebuilds },
            };
        }
        match backend {
            EffectiveBackend::AnthropicDirect => Self {
                first_turn: 1.25,
                cache_write: 1.25,
                cache_read: 0.10,
                horizon_turns,
                expected_rebuilds: rebuilds,
            },
            EffectiveBackend::OpenAiCompatible => Self {
                first_turn: 1.0,
                cache_write: 0.0,
                cache_read: 0.50,
                horizon_turns,
                expected_rebuilds: 0.0,
            },
            EffectiveBackend::GeminiCompatible => Self {
                first_turn: 1.0,
                cache_write: 0.0,
                cache_read: 0.25,
                horizon_turns,
                expected_rebuilds: 0.0,
            },
            EffectiveBackend::Unknown => Self {
                first_turn: 1.0,
                cache_write: 0.0,
                cache_read: 0.0,
                horizon_turns: 0,
                expected_rebuilds: 0.0,
            },
        }
    }

    /// Effective lifetime cost multiplier for tokens retained across `horizon_turns`.
    pub fn effective_multiplier(&self) -> f32 {
        self.first_turn
            + (self.cache_write * self.expected_rebuilds)
            + (self.cache_read * f32::from(self.horizon_turns))
    }

    /// Returns `true` when evicting a `raw_tokens` payload to a `stub_tokens` CCR stub has
    /// strictly positive expected lifetime savings after recall overhead.
    pub fn should_evict_ccr(
        &self,
        raw_tokens: usize,
        stub_tokens: usize,
        expected_recall_prob: f32,
        recall_overhead_tokens: usize,
    ) -> bool {
        if raw_tokens <= stub_tokens {
            return false;
        }
        let lifetime_saved = (raw_tokens - stub_tokens) as f32 * self.effective_multiplier();
        let expected_recall_cost = expected_recall_prob * recall_overhead_tokens as f32;
        lifetime_saved > expected_recall_cost
    }
}

/// A rehydration-plan entry a transform records so the response can be reversed.
/// Opaque JSON for now; stages define concrete entry shapes as needed.
pub type PlanEntry = serde_json::Value;

/// How a transform's effect is validated before it is allowed to stick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateKind {
    /// Must reduce net input tokens (measured on content text). Reverted otherwise.
    InputTokens,
    /// Shapes the request for output-side savings. Always applied (validated
    /// out-of-band); never reverted on input-token grounds.
    OutputShaping,
    /// Lossless structural change whose payoff is amortized/latent (e.g. cache
    /// breakpoints — the provider discount lands on a later call). Always applied;
    /// not gated on per-call input tokens.
    Structural,
}

/// Which part of the prompt a stage can change. Lets the gate re-count only the affected
/// part instead of re-tokenizing the whole prompt after every stage (the hot path).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// System + message text (`content_text_pointers`).
    Content,
    /// Tool / function schemas.
    Tools,
    /// Both — the conservative default (always re-counts everything).
    Both,
}

/// One deterministic transform stage.
pub trait Transform {
    /// Stable, short stage name (for reports and the savings ledger).
    fn name(&self) -> &str;

    /// How the pipeline decides whether to keep this stage's output.
    fn gate_kind(&self) -> GateKind;

    /// Which part of the prompt this stage can change (default: conservatively both). A
    /// narrower scope lets the gate skip re-tokenizing the unchanged part.
    fn scope(&self) -> Scope {
        Scope::Both
    }

    /// Whether this stage's output is subject to the **quality gate** (in addition to
    /// the token gate): after the token gate accepts a lossy *content* stage, the
    /// pipeline re-checks that query-relevant source content survived
    /// ([`crate::quality_gate::coverage`] ≥ [`crate::quality_gate::COVERAGE_THRESHOLD`])
    /// and reverts if it didn't — the token gate alone can't tell a cut saved tokens by
    /// deleting the answer.
    ///
    /// Default `false` (opt-in) keeps the trait source-compatible: a stage that doesn't
    /// override this is never quality-gated, so other modules' transforms compile and
    /// behave unchanged. The two lossy content-dropping stages this protects today
    /// (retrieve, toolout) are recognized by the pipeline by name (their modules are out
    /// of this change's scope), but any future stage may opt in by overriding this — the
    /// pipeline OR's the two. Only consulted for [`GateKind::InputTokens`] stages whose
    /// [`Scope`] includes content.
    fn quality_gated(&self) -> bool {
        false
    }

    /// Apply the transform in place. `provider` gives the stage structural access
    /// (content segments, output-control fields). A stage may push rehydration
    /// entries onto `plan`. On `Err`, the pipeline restores the pre-transform
    /// request and discards any plan entries this stage added (never block).
    fn apply(
        &self,
        req: &mut Request,
        provider: &dyn Provider,
        plan: &mut Vec<PlanEntry>,
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_5m_default_multiplier_is_2_5625() {
        let w = CostWeights::for_backend(EffectiveBackend::AnthropicDirect, None, 10, 0.25);
        assert_eq!(w.first_turn, 1.25);
        assert_eq!(w.cache_write, 1.25);
        assert_eq!(w.cache_read, 0.10);
        assert_eq!(w.horizon_turns, 10);
        assert_eq!(w.expected_rebuilds, 0.25);
        // 1.25 + 1.25 * 0.25 + 0.10 * 10 = 1.25 + 0.3125 + 1.0 = 2.5625 (no 1.0 + 1.25 double-count)
        assert!((w.effective_multiplier() - 2.5625).abs() < 1e-6);
    }

    #[test]
    fn anthropic_1h_via_cache_rates_overrides_defaults() {
        let w = CostWeights::for_backend(
            EffectiveBackend::AnthropicDirect,
            Some((2.0, 2.0, 0.10)),
            10,
            0.25,
        );
        assert_eq!(w.first_turn, 2.0);
        assert_eq!(w.cache_write, 2.0);
        assert_eq!(w.cache_read, 0.10);
        // 2.0 + 2.0 * 0.25 + 0.10 * 10 = 3.5
        assert!((w.effective_multiplier() - 3.5).abs() < 1e-6);

        let w0 = CostWeights::for_backend(
            EffectiveBackend::AnthropicDirect,
            Some((2.0, 2.0, 0.10)),
            0,
            0.0,
        );
        assert!((w0.effective_multiplier() - 2.0).abs() < 1e-6);
    }

    #[test]
    fn openai_and_gemini_implicit_caches_zero_write_fee_and_rebuilds() {
        let oai = CostWeights::for_backend(EffectiveBackend::OpenAiCompatible, None, 10, 0.75);
        assert_eq!(oai.first_turn, 1.0);
        assert_eq!(oai.cache_write, 0.0);
        assert_eq!(oai.cache_read, 0.50);
        assert_eq!(oai.expected_rebuilds, 0.0);
        assert!((oai.effective_multiplier() - 6.0).abs() < 1e-6);

        let gem = CostWeights::for_backend(EffectiveBackend::GeminiCompatible, None, 10, 0.75);
        assert_eq!(gem.first_turn, 1.0);
        assert_eq!(gem.cache_write, 0.0);
        assert_eq!(gem.cache_read, 0.25);
        assert_eq!(gem.expected_rebuilds, 0.0);
        assert!((gem.effective_multiplier() - 3.5).abs() < 1e-6);

        let unk = CostWeights::for_backend(EffectiveBackend::Unknown, None, 10, 0.75);
        assert_eq!(unk.first_turn, 1.0);
        assert_eq!(unk.cache_write, 0.0);
        assert_eq!(unk.cache_read, 0.0);
        assert_eq!(unk.horizon_turns, 0);
        assert_eq!(unk.expected_rebuilds, 0.0);
        assert!((unk.effective_multiplier() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn should_evict_ccr_boundary_cases() {
        let unity = CostWeights::for_backend(EffectiveBackend::Unknown, None, 10, 0.25);
        // raw <= stub always false
        assert!(!unity.should_evict_ccr(100, 100, 0.0, 0));
        assert!(!unity.should_evict_ccr(50, 100, 0.0, 0));

        // Exact break-even: saved = (250 - 100) * 1.0 = 150, recall cost = 0.10 * 1500 = 150 -> false (strict >)
        assert!(!unity.should_evict_ccr(250, 100, 0.10, 1500));
        // One token above break-even: 151 > 150 -> true
        assert!(unity.should_evict_ccr(251, 100, 0.10, 1500));

        // High expected recall probability blocks marginal eviction even under Anthropic 5m
        let anth = CostWeights::for_backend(EffectiveBackend::AnthropicDirect, None, 10, 0.25);
        // saved = (500 - 100) * 2.5625 = 1025; recall cost = 0.90 * 1500 = 1350 -> false
        assert!(!anth.should_evict_ccr(500, 100, 0.90, 1500));
        // Large payload easily clears recall cost: (3000 - 100) * 2.5625 = 7431.25 > 1350 -> true
        assert!(anth.should_evict_ccr(3000, 100, 0.90, 1500));
    }
}
