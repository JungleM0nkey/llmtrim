//! Turn-stable compression memo: freeze prior-turn semantic content across agent turns.
//!
//! ## The problem this solves
//!
//! llmtrim is a stateless MITM proxy: it compresses each request on its own. But agent
//! loops resend the *same* conversation plus one new turn every step — recent measurement
//! puts 85–95% of an agentic request's prompt tokens at unchanged turn-to-turn ("Stateful
//! Inference for Low-Latency Multi-Agent Tool Calling", 2026). Provider prefix caches
//! (Anthropic `cache_control`, OpenAI implicit) only pay out when the cached prefix is
//! **byte-identical** across calls.
//!
//! llmtrim's stages are deterministic per request but *context-sensitive*: retrieve's query
//! and RM3 expansion, the n-gram dictionary, and dedup all read the **whole** conversation —
//! so the compressed form of an *old* message can change when a *new* turn arrives. Two
//! consecutive turns then serialize a divergent prefix → the provider cache is busted → the
//! product's headline savings leak silently on exactly the highest-traffic (agent) shape.
//!
//! FlowKV (arXiv:2505.15347) and EpiCache (2025) formalize the fix: **freeze the past turns,
//! process only the new ones.** This memo is that idea at the request-rewrite layer — it does
//! not change any stage; it freezes the *semantic* output of a stage over an already-seen
//! message prefix by reusing what we emitted last turn. Request-local `cache_control` markers
//! come from the current request so a moved Anthropic breakpoint is not replayed next to the new one.
//!
//! ## How it works (design)
//!
//! - **Key.** A cumulative 128-bit hash *chain* over the **original** bytes of the request's
//!   conversation messages (the `messages` / `input` / `contents` array, whichever the wire
//!   shape uses). `prefix_hash[k]` fingerprints original messages `0..=k`. Appending a new
//!   turn leaves every earlier `prefix_hash[k]` unchanged; changing one byte of an old message
//!   changes that boundary and every one after it.
//! - **Store.** An in-memory, size-capped, generation-evicted map from `prefix_hash[k]` to the
//!   **entire compressed conversation item** llmtrim emitted for original message `k` last time
//!   it was the head of a prefix (chat `messages[]` objects, Responses `input[]` items including
//!   `function_call` / `function_call_output`, Gemini `contents[]`, …). Storing the whole item —
//!   not only a `content` field — is required for agent wire shapes where the compressible text
//!   lives under `output` / `arguments` rather than `content`. No prompt text is read back from
//!   anywhere on disk — see *Privacy*.
//! - **Reuse.** On a new request, walk the original messages front-to-back; the longest run
//!   `0..=m` whose every boundary hash is present in the store is the *frozen prefix*. We still
//!   run the normal full-request pipeline (so all legend/injection/Stage-A logic stays exactly
//!   correct), then overwrite the frozen-prefix slots with the stored semantic items and overlay
//!   this request's `cache_control`. Semantic content stays stable for the provider cache; markers
//!   follow the client. Only the *suffix* (new messages) carries this turn's fresh compression;
//!   the input-token gate still governs whatever was freshly compressed.
//! - **Record.** After rewriting, store this request's `(prefix_hash[k] -> compressed item)`
//!   for every conversation message **that is not already memoized** (first-write-wins), so
//!   the next turn can freeze one message further without ever remutating a prior freeze.
//!
//! ## Legend / instruction interaction & the v1 carve-out
//!
//! Most content stages compress each message *self-containedly* (retrieve prunes sentences,
//! dedup folds duplicate lines, hygiene/serialize reshape a message's own JSON, toolout windows
//! a message's own log) and any legend they inject is **static** text (the TOON `FORMAT_LEGEND`
//! is a build-time constant) so reusing an earlier message's compressed semantic content is
//! always sound (`cache_control` still comes from the current request).
//!
//! The **n-gram** stage is the exception: it rewrites content with placeholders (`§1`, `§2`, …)
//! whose assignment depends on phrase frequencies across the *whole* conversation, and injects a
//! one-time legend defining them. Splicing an old turn's `§`-encoded content into a new turn
//! whose legend numbers the placeholders differently would corrupt it. Rather than reach into
//! stage internals (out of scope) to freeze the dictionary, **v1 disables reuse whenever the
//! n-gram stage is enabled** (`config.ngram`) — the one stage where post-hoc splicing is unsafe.
//! Every other preset (`agent`, `rag`, `code`, `cache`, `safe`, …) gets turn-stable prefixes.
//! Freezing the n-gram dictionary over a frozen prefix is the natural v2.
//!
//! ## Fallbacks (the memo is an optimization, never a correctness dependency)
//!
//! Any mismatch or doubt falls back to full stateless compression (today's behavior): a
//! non-array conversation, an unexpected message-count delta between the original and the
//! compressed output (some stage restructured the array), the n-gram carve-out, or simply a
//! cold prefix. The memo can only ever make an *already-correct* compressed request reuse bytes
//! it itself produced for an identical earlier message.
//!
//! ## Privacy (SECURITY.md: prompt text is never persisted to disk)
//!
//! The store lives **only in process memory** and is never written to disk, logged, or sent
//! anywhere — the same in-memory-only treatment the `serve` proxy already gives prompt bytes.
//! Keys are 128-bit hashes of the original prefix (not the text). Values are the compressed
//! conversation items — which are *already* in flight to the provider on this very request — so
//! the memo retains nothing the proxy isn't already handling in memory for the duration of the
//! call. It is size-capped (LRU/generation eviction) so memory stays bounded on a long-running
//! daemon.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use serde_json::Value;

use crate::session::BlockProvenance;

/// Default capacity (number of memoized message-prefix entries). Sized for 100+ concurrent
/// long agent sessions (~300 turns each) so active sessions never suffer mid-conversation
/// generation rollovers that drop frozen prefixes and bust upstream prompt caches.
pub const DEFAULT_CAPACITY: usize = 32_768;

/// A 128-bit fingerprint of an original message prefix. Two independent 64-bit `SipHash`
/// passes (the std default hasher, fixed-keyed so it is deterministic across calls within a
/// run) over salted input; a 128-bit width makes an accidental collision — which would splice
/// the wrong compressed content — not a practical concern even for billions of prefixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrefixHash(u64, u64);

/// Incremental hasher over original message bytes, producing one [`PrefixHash`] per message
/// boundary. Feeding message `k`'s bytes after messages `0..k` yields `prefix_hash[k]`.
struct PrefixHasher {
    lo: std::collections::hash_map::DefaultHasher,
    hi: std::collections::hash_map::DefaultHasher,
}

impl PrefixHasher {
    /// `salt` scopes the whole chain to a compression context (provider kind + effective
    /// config): the same conversation compressed under a different preset/provider produces
    /// different bytes, so replaying across contexts would splice one preset's compression
    /// into another's output. Salting makes such entries simply not match (cold start on any
    /// config flip — correct, since byte-stability is only achievable within one context).
    fn new(salt: &[u8]) -> Self {
        let mut lo = std::collections::hash_map::DefaultHasher::new();
        let mut hi = std::collections::hash_map::DefaultHasher::new();
        salt.hash(&mut lo);
        salt.hash(&mut hi);
        // Salt the second pass so the two 64-bit halves are independent (else both halves are
        // equal and the key is effectively 64-bit).
        0xA5A5_5A5A_u64.hash(&mut hi);
        Self { lo, hi }
    }

    /// Fold one original message (its canonical JSON bytes) into the chain and read off the
    /// cumulative fingerprint through this message. A length prefix makes the boundary
    /// unambiguous, so concatenation can't alias (`["ab","c"]` ≠ `["a","bc"]`).
    fn push(&mut self, msg_bytes: &[u8]) -> PrefixHash {
        (msg_bytes.len() as u64).hash(&mut self.lo);
        msg_bytes.hash(&mut self.lo);
        (msg_bytes.len() as u64).hash(&mut self.hi);
        msg_bytes.hash(&mut self.hi);
        PrefixHash(self.lo.finish(), self.hi.finish())
    }

    /// Zero-allocation streaming hash of a JSON value, skipping client-ephemeral
    /// `"cache_control"` keys at any nesting depth. Equivalent in collision resistance and
    /// cache_control invariance to hashing `serde_json::to_vec(&strip_ephemeral_fields(v))`,
    /// without deep-cloning or serializing megabyte conversation arrays on every turn.
    fn push_value(&mut self, v: &Value) -> PrefixHash {
        fn feed(h: &mut std::collections::hash_map::DefaultHasher, v: &Value) {
            match v {
                Value::Null => 0u8.hash(h),
                Value::Bool(b) => {
                    1u8.hash(h);
                    b.hash(h);
                }
                Value::Number(n) => {
                    2u8.hash(h);
                    if let Some(u) = n.as_u64() {
                        0u8.hash(h);
                        u.hash(h);
                    } else if let Some(i) = n.as_i64() {
                        1u8.hash(h);
                        i.hash(h);
                    } else if let Some(f) = n.as_f64() {
                        2u8.hash(h);
                        f.to_bits().hash(h);
                    }
                }
                Value::String(s) => {
                    3u8.hash(h);
                    (s.len() as u64).hash(h);
                    s.as_bytes().hash(h);
                }
                Value::Array(arr) => {
                    4u8.hash(h);
                    (arr.len() as u64).hash(h);
                    for item in arr {
                        feed(h, item);
                    }
                }
                Value::Object(map) => {
                    5u8.hash(h);
                    let mut count = 0u64;
                    for (k, val) in map {
                        if k == "cache_control" {
                            continue;
                        }
                        count += 1;
                        (k.len() as u64).hash(h);
                        k.as_bytes().hash(h);
                        feed(h, val);
                    }
                    count.hash(h);
                }
            }
        }
        0xFFu8.hash(&mut self.lo);
        feed(&mut self.lo, v);
        0xFFu8.hash(&mut self.hi);
        feed(&mut self.hi, v);
        PrefixHash(self.lo.finish(), self.hi.finish())
    }
}

#[derive(Debug, Clone)]
enum MemoPayload {
    /// Forwarded item was semantically identical to the incoming original item (modulo
    /// `cache_control`). Storing zero bytes avoids pinning megabyte base64 screenshots in RAM
    /// and skips deep-cloning frozen items on every turn replay.
    VerbatimOriginal,
    /// Forwarded item differed from the incoming original item (compressed/mutated).
    Compressed(Value),
}

#[derive(Debug, Clone)]
struct MemoEntry {
    payload: MemoPayload,
    provenance: BTreeMap<u32, BlockProvenance>,
    emitted_handles: Vec<String>,
}

impl MemoEntry {
    fn from_value(value: Value) -> Self {
        let emitted_handles = extract_recall_handles(&value);
        let provenance = infer_item_provenance(&value);
        Self {
            payload: MemoPayload::Compressed(value),
            provenance,
            emitted_handles,
        }
    }

    fn from_forwarded(
        original: &Value,
        forwarded: &Value,
        mut provenance: BTreeMap<u32, BlockProvenance>,
    ) -> Self {
        if values_eq_ignoring_cache_control(original, forwarded) {
            return Self {
                payload: MemoPayload::VerbatimOriginal,
                provenance,
                emitted_handles: Vec::new(),
            };
        }
        let inferred = infer_item_provenance(forwarded);
        for (idx, prov) in inferred {
            provenance.entry(idx).or_insert(prov);
        }
        let emitted_handles = extract_recall_handles(forwarded);
        Self {
            payload: MemoPayload::Compressed(forwarded.clone()),
            provenance,
            emitted_handles,
        }
    }
}

/// Zero-allocation semantic equality check ignoring client-ephemeral `"cache_control"` keys.
fn values_eq_ignoring_cache_control(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Number(x), Value::Number(y)) => x == y,
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|(xi, yi)| values_eq_ignoring_cache_control(xi, yi))
        }
        (Value::Object(x), Value::Object(y)) => {
            let x_len = x.keys().filter(|k| k.as_str() != "cache_control").count();
            let y_len = y.keys().filter(|k| k.as_str() != "cache_control").count();
            if x_len != y_len {
                return false;
            }
            for (k, xv) in x {
                if k == "cache_control" {
                    continue;
                }
                let Some(yv) = y.get(k) else {
                    return false;
                };
                if !values_eq_ignoring_cache_control(xv, yv) {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Pre-computed per-message prefix hashes for one request so `serve.rs` hashes megabyte
/// conversations ONCE and reuses the hashes across `inspect_prefix`, `replay`, and `record`.
#[derive(Debug, Clone, Default)]
pub struct PrefixHashes {
    entries: Vec<(usize, PrefixHash)>,
    envelope_key: Option<PrefixHash>,
    tools_key: Option<PrefixHash>,
}

impl PrefixHashes {
    /// Compute the full hash chain over `original` once for `salt`.
    pub fn compute(salt: &[u8], original: &Value) -> Self {
        let Some((_, orig_msgs)) = conversation(original) else {
            return Self::default();
        };
        let mut hasher = PrefixHasher::new(salt);
        let mut entries = Vec::with_capacity(orig_msgs.len());
        for (idx, orig) in orig_msgs.iter().enumerate() {
            let h = hasher.push_value(orig);
            entries.push((idx, h));
        }
        let envelope_key = orig_msgs.first().map(|first| {
            let mut eh = PrefixHasher::new(salt);
            eh.push(b"envelope|");
            eh.push_value(first)
        });
        let tools_key = tools_hash_key(salt, original);
        Self {
            entries,
            envelope_key,
            tools_key,
        }
    }
}

/// Detailed result of [`replay_detailed`] / [`replay_with_hashes`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReplayOutcome {
    /// Number of leading conversation messages matched in the memo.
    pub reused_count: usize,
    /// `true` iff at least one replayed conversation slot, envelope field, or `tools` entry
    /// differs semantically from `original` (i.e. a compressed prefix is being preserved).
    /// `false` when every matched entry was recorded verbatim (`original -> original`), so
    /// callers can still safely pass through an uncompacted turn that inflated (`after >= before`)
    /// without busting any compressed prompt cache.
    pub prefix_changed: bool,
    /// `true` iff `compressed` was actually modified in place during replay (requiring token
    /// recounting). When `false`, `compressed` already holds the exact replayed bytes.
    pub mutated_compressed: bool,
}

/// Pre-pipeline inspection of an incoming request against the turn memo.
///
/// Lets stateful stages (`dedup_delta`, `ccr`) know `live_tail_start` (`FrozenPrefix` =
/// `0..live_tail_start`, `LiveTail` = `live_tail_start..len`), prior-turn per-block compression
/// provenance (including AST-skeletonized blocks), and recall handles referenced by frozen
/// messages so the host can touch pins in `O(handles)` without scanning frozen text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrefixInspection {
    pub live_tail_start: usize,
    pub provenance: BTreeMap<(usize, u32), BlockProvenance>,
    pub emitted_handles: Vec<String>,
}

/// In-memory, size-capped map: original-message-prefix fingerprint → the compressed conversation
/// item llmtrim emitted for that message. Generation-evicted: when the live map reaches `2×`
/// cap it is demoted to a victim cache and a fresh map starts, bounding memory at ~`2×` cap
/// while keeping recently-seen prefixes hot (an entry promotes back on its next hit). No LRU
/// bookkeeping on the hot path — a single `len` check per insert.
pub struct Memo {
    cap: usize,
    inner: Mutex<Store>,
}

#[derive(Default)]
struct Store {
    live: HashMap<PrefixHash, MemoEntry>,
    /// The previous generation, consulted on a miss and promoted-from on a hit. Dropped
    /// wholesale when `live` rolls over again — this is the eviction.
    prev: HashMap<PrefixHash, MemoEntry>,
}

impl Memo {
    /// A memo holding up to ~`2 * cap` entries (live + one victim generation). `cap` of 0
    /// yields an inert memo that never reuses or stores (a hard off-switch).
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            cap,
            inner: Mutex::new(Store::default()),
        }
    }

    /// Look up a prefix entry; promotes a victim-generation hit back into the live map.
    /// `None` on a cold prefix (the common first-turn case → full stateless compression).
    fn get_entry(&self, key: PrefixHash) -> Option<MemoEntry> {
        let mut store = self.inner.lock().ok()?;
        if let Some(v) = store.live.get(&key) {
            return Some(v.clone());
        }
        if let Some(v) = store.prev.get(&key).cloned() {
            store.live.insert(key, v.clone());
            return Some(v);
        }
        None
    }

    fn get_payload(&self, key: PrefixHash) -> Option<MemoPayload> {
        self.get_entry(key).map(|e| e.payload)
    }

    fn get(&self, key: PrefixHash) -> Option<Value> {
        match self.get_payload(key)? {
            MemoPayload::Compressed(v) => Some(v),
            MemoPayload::VerbatimOriginal => None,
        }
    }

    /// Metadata-only lookup for `inspect_prefix`: avoids deep-cloning the stored message
    /// `Value` when the caller only needs provenance and emitted recall handles.
    fn get_meta(&self, key: PrefixHash) -> Option<(BTreeMap<u32, BlockProvenance>, Vec<String>)> {
        let mut store = self.inner.lock().ok()?;
        if let Some(v) = store.live.get(&key) {
            return Some((v.provenance.clone(), v.emitted_handles.clone()));
        }
        if let Some(v) = store.prev.get(&key).cloned() {
            let meta = (v.provenance.clone(), v.emitted_handles.clone());
            store.live.insert(key, v);
            return Some(meta);
        }
        None
    }

    /// Record a prefix fingerprint → its compressed conversation item. **First write wins:**
    /// once a prefix has been forwarded, later turns must not overwrite it with a divergent
    /// compression (e.g. when a freeze was discarded by the token gate and a fresh body was
    /// selected). Rolls a new generation (and drops the oldest) once the live map fills.
    fn put_entry(&self, key: PrefixHash, entry: MemoEntry) {
        if self.cap == 0 {
            return;
        }
        let Ok(mut store) = self.inner.lock() else {
            return;
        };
        // Sticky freeze: never replace an already-recorded prefix. Promote a victim hit
        // back to live so generation eviction does not thrash hot sessions, but keep bytes.
        if store.live.contains_key(&key) {
            return;
        }
        if let Some(prev) = store.prev.remove(&key) {
            store.live.insert(key, prev);
            return;
        }
        if store.live.len() >= self.cap {
            let full = std::mem::take(&mut store.live);
            store.prev = full;
        }
        store.live.insert(key, entry);
    }

    fn put(&self, key: PrefixHash, content: Value) {
        self.put_entry(key, MemoEntry::from_value(content));
    }

    /// Number of distinct prefixes currently retained (live ∪ victim). For tests/observability.
    pub fn len(&self) -> usize {
        let Ok(store) = self.inner.lock() else {
            return 0;
        };
        let mut n = store.live.len();
        for k in store.prev.keys() {
            if !store.live.contains_key(k) {
                n += 1;
            }
        }
        n
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Drop client-ephemeral fields that move across turns without changing conversation meaning.
/// Currently only `cache_control` (Anthropic prompt-cache breakpoints). Recursive so markers
/// nested under `content[]` blocks are removed too.
fn strip_ephemeral_fields(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, val) in map {
                if k == "cache_control" {
                    continue;
                }
                out.insert(k.clone(), strip_ephemeral_fields(val));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(strip_ephemeral_fields).collect()),
        other => other.clone(),
    }
}

/// Replay stored semantic content, then copy `cache_control` from `current`.
///
/// Claude Code moves Anthropic breakpoints between turns. Memo used to restore the whole
/// first-forward item, so a rolled marker stayed on an old block while the client also set a
/// new one, and Anthropic rejected the request (`Found 5` over a max of 4). Strip stored
/// markers first; only the current request may reintroduce them.
///
/// `current` is walked by key/index against `stored`. If compression changed array length or
/// object shape under a frozen item, a marker on a path that no longer exists is dropped.
fn replay_with_current_ephemeral_fields(stored: &Value, current: &Value) -> Value {
    match stored {
        Value::Object(stored_map) => {
            let current_map = current.as_object();
            let mut out = serde_json::Map::with_capacity(stored_map.len() + 1);
            for (key, val) in stored_map {
                if key == "cache_control" {
                    continue;
                }
                let merged = match current_map.and_then(|m| m.get(key)) {
                    Some(child_current) => {
                        replay_with_current_ephemeral_fields(val, child_current)
                    }
                    None => strip_ephemeral_fields(val),
                };
                out.insert(key.clone(), merged);
            }
            if let Some(cache_control) = current_map.and_then(|m| m.get("cache_control")) {
                out.insert("cache_control".into(), cache_control.clone());
            }
            Value::Object(out)
        }
        Value::Array(stored_arr) => {
            let current_arr = current.as_array();
            Value::Array(
                stored_arr
                    .iter()
                    .enumerate()
                    .map(|(idx, val)| match current_arr.and_then(|a| a.get(idx)) {
                        Some(child_current) => {
                            replay_with_current_ephemeral_fields(val, child_current)
                        }
                        None => strip_ephemeral_fields(val),
                    })
                    .collect(),
            )
        }
        other => other.clone(),
    }
}

/// The conversation array (`messages` / `input` / `contents`) and the key under which it lives,
/// or `None` for a shape with no recognizable turn array (→ no memo, full stateless path).
fn conversation(req: &Value) -> Option<(&'static str, &Vec<Value>)> {
    for key in ["messages", "input", "contents"] {
        if let Some(arr) = req.get(key).and_then(Value::as_array) {
            return Some((key, arr));
        }
    }
    None
}

/// Per-message compressed conversation item, keyed by original-prefix fingerprint, harvested
/// from a freshly compressed request so semantic content can be frozen next turn. Pairs each
/// entry with the original message index it came from, so the caller can both store it and (on
/// the reuse path) overwrite the matching slot. Items are stored whole so Responses
/// `function_call_output.output` / `function_call.arguments` freeze the same way chat
/// `message.content` does; a `content`-only memo silently dropped the OMP/Grok agent path.
struct PrefixPlan<'a> {
    /// `(original_index, prefix_hash)` for every conversation message.
    entries: Vec<(usize, PrefixHash)>,
    /// Index offset from original messages to compressed-output messages: `1` when a leading
    /// `system` message was injected (so original `k` lives at compressed `k + 1`), else `0`.
    offset: usize,
    /// The conversation array key in the compressed output (`messages` / `input` / `contents`).
    key: &'static str,
    /// Sticky top-level envelope fields (not in the conversation array) that llmtrim may
    /// reshape — `instructions` and `system`. Keyed by conversation identity so a freeze restores
    /// them with the prefix.
    envelope_key: Option<PrefixHash>,
    /// Tool-list memo key derived from `(salt, original["tools"])` independently of Turn 1 so
    /// steady-state `tools[]` stays byte-identical across turns while mid-session dynamic
    /// `tool_reference` additions never get overwritten by Turn 1's stale tool list.
    tools_key: Option<PrefixHash>,
    /// Original conversation messages (same indices as `entries`). Replay overlays this
    /// request's `cache_control` onto stored semantic content from these values.
    original_msgs: &'a [Value],
}

/// Extract opaque 256-bit recall handles (`r_<43-base64url>`) from all string leaves in `v`.
fn extract_recall_handles(v: &Value) -> Vec<String> {
    fn scan_str(s: &str, seen: &mut HashSet<String>, out: &mut Vec<String>) {
        let bytes = s.as_bytes();
        let mut search = 0usize;
        while let Some(rel) = s.get(search..).and_then(|rest| rest.find("r_")) {
            let i = search + rel;
            if i + 45 <= bytes.len()
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            {
                let cand = &bytes[i + 2..i + 45];
                let end_ok = i + 45 == bytes.len()
                    || !(bytes[i + 45].is_ascii_alphanumeric()
                        || bytes[i + 45] == b'-'
                        || bytes[i + 45] == b'_');
                if end_ok
                    && cand
                        .iter()
                        .all(|b| b.is_ascii_alphanumeric() || *b == b'-' || *b == b'_')
                {
                    let handle = &s[i..i + 45];
                    if seen.insert(handle.to_string()) {
                        out.push(handle.to_string());
                    }
                    search = i + 45;
                    continue;
                }
            }
            search = i + 1;
        }
    }

    fn walk(v: &Value, seen: &mut HashSet<String>, out: &mut Vec<String>) {
        match v {
            Value::String(s) => scan_str(s, seen, out),
            Value::Array(a) => {
                for item in a {
                    walk(item, seen, out);
                }
            }
            Value::Object(m) => {
                for val in m.values() {
                    walk(val, seen, out);
                }
            }
            _ => {}
        }
    }

    let mut seen = HashSet::new();
    let mut out = Vec::new();
    walk(v, &mut seen, &mut out);
    out
}

/// Infer per-block compression provenance from emitted llmtrim markers in a stored item.
fn infer_text_provenance(s: &str) -> Option<BlockProvenance> {
    let trimmed = s.trim_start();
    if trimmed.starts_with("[llmtrim:dedup]") {
        Some(BlockProvenance::Dedup)
    } else if trimmed.starts_with("[llmtrim:delta") {
        Some(BlockProvenance::Delta)
    } else if trimmed.starts_with("[llmtrim:ccr") {
        Some(BlockProvenance::Ccr)
    } else if trimmed.starts_with("[llmtrim: showing ")
        || s.contains("[llmtrim: full output: llmtrim recall ")
    {
        Some(BlockProvenance::Toolout)
    } else {
        None
    }
}

fn infer_item_provenance(item: &Value) -> BTreeMap<u32, BlockProvenance> {
    let mut out = BTreeMap::new();
    if let Some(s) = item.get("content").and_then(Value::as_str) {
        if let Some(p) = infer_text_provenance(s) {
            out.insert(0, p);
        }
    } else if let Some(arr) = item.get("content").and_then(Value::as_array) {
        for (idx, block) in arr.iter().enumerate() {
            let text = block
                .get("content")
                .and_then(Value::as_str)
                .or_else(|| block.get("text").and_then(Value::as_str));
            if let Some(p) = text.and_then(infer_text_provenance) {
                out.insert(idx as u32, p);
            }
        }
    } else if let Some(s) = item.get("output").and_then(Value::as_str) {
        if let Some(p) = infer_text_provenance(s) {
            out.insert(0, p);
        }
    } else if let Some(parts) = item.get("parts").and_then(Value::as_array) {
        for (idx, part) in parts.iter().enumerate() {
            let text = part.get("text").and_then(Value::as_str).or_else(|| {
                part.pointer("/functionResponse/response/output")
                    .and_then(Value::as_str)
            });
            if let Some(p) = text.and_then(infer_text_provenance) {
                out.insert(idx as u32, p);
            }
        }
    }
    out
}

fn tools_hash_key(salt: &[u8], original: &Value) -> Option<PrefixHash> {
    let tools = original.get("tools")?;
    let mut h = PrefixHasher::new(salt);
    h.push(b"tools|");
    Some(h.push_value(tools))
}

/// Inspect the longest already-memoized prefix of `original` BEFORE running compression stages.
///
/// Returns `live_tail_start` (`FrozenPrefix = 0..live_tail_start`, `LiveTail = live_tail_start..`),
/// prior per-block compression provenance, and deduplicated recall handles emitted in frozen
/// turns so the host can touch active pins in `O(handles)` time.
pub fn inspect_prefix(memo: &Memo, salt: &[u8], original: &Value) -> PrefixInspection {
    inspect_prefix_with_hashes(memo, salt, original).0
}

/// Like [`inspect_prefix`], also returning the pre-computed [`PrefixHashes`] for reuse in
/// [`replay_with_hashes`] and [`record_with_provenance_and_hashes`] (single hash pass per turn).
pub fn inspect_prefix_with_hashes(
    memo: &Memo,
    salt: &[u8],
    original: &Value,
) -> (PrefixInspection, PrefixHashes) {
    if memo.cap == 0 {
        return (PrefixInspection::default(), PrefixHashes::default());
    }
    let hashes = PrefixHashes::compute(salt, original);
    let mut inspection = PrefixInspection::default();
    let mut seen_handles = HashSet::new();
    for &(idx, h) in &hashes.entries {
        let Some((provenance, handles)) = memo.get_meta(h) else {
            break;
        };
        inspection.live_tail_start = idx + 1;
        for (block_idx, prov) in provenance {
            inspection.provenance.insert((idx, block_idx), prov);
        }
        for handle in handles {
            if seen_handles.insert(handle.clone()) {
                inspection.emitted_handles.push(handle);
            }
        }
    }
    (inspection, hashes)
}

fn plan_from_hashes<'a>(
    hashes: &PrefixHashes,
    original: &'a Value,
    compressed: &Value,
) -> Option<PrefixPlan<'a>> {
    let (_, orig_msgs) = conversation(original)?;
    let (key, comp_msgs) = conversation(compressed)?;

    let role0 = |arr: &[Value]| -> Option<String> {
        arr.first()
            .and_then(|m| m.get("role"))
            .and_then(Value::as_str)
            .map(str::to_string)
    };
    let offset = match comp_msgs.len().checked_sub(orig_msgs.len()) {
        Some(0) => 0usize,
        Some(1)
            if role0(comp_msgs).as_deref() == Some("system")
                && role0(orig_msgs).as_deref() != Some("system") =>
        {
            1
        }
        _ => return None,
    };

    let mut entries = Vec::with_capacity(hashes.entries.len());
    for &(idx, h) in &hashes.entries {
        if comp_msgs.get(idx + offset).is_some() {
            entries.push((idx, h));
        } else {
            break;
        }
    }
    Some(PrefixPlan {
        entries,
        offset,
        key,
        envelope_key: hashes.envelope_key,
        tools_key: hashes.tools_key,
        original_msgs: orig_msgs.as_slice(),
    })
}

/// Reuse + record around a freshly compressed request, in place. Given the **original** request
/// JSON and the pipeline's **compressed** output JSON, this:
///
/// 1. finds the longest original-message prefix already in `memo`,
/// 2. overwrites those conversation slots in `compressed` with the stored (last-turn)
///    semantic content, then overlays this request's `cache_control` markers,
/// 3. records this turn's `(prefix_hash -> compressed item)` for every conversation message,
///    so next turn can freeze one further.
///
/// Returns how many prefix messages had their semantic content reused (0 = nothing reused,
/// i.e. behavior identical to no memo). Pure and synchronous; never panics; on any
/// structural surprise it makes no change and returns 0 (full stateless fallback).
pub fn apply(memo: &Memo, salt: &[u8], original: &Value, compressed: &mut Value) -> usize {
    let hashes = PrefixHashes::compute(salt, original);
    let outcome = replay_with_hashes(memo, &hashes, original, compressed);
    record_with_provenance_and_hashes(memo, &hashes, original, compressed, &BTreeMap::new());
    outcome.reused_count
}

/// Replay an already-recorded contiguous prefix without mutating the memo. This split lets callers
/// decide whether the resulting request is actually forwarded before committing new entries.
pub fn replay(memo: &Memo, salt: &[u8], original: &Value, compressed: &mut Value) -> usize {
    replay_detailed(memo, salt, original, compressed).reused_count
}

/// Replay with full [`ReplayOutcome`] (distinguishing verbatim passthrough hits from compressed
/// prefix hits, and reporting whether `compressed` was actually mutated).
pub fn replay_detailed(
    memo: &Memo,
    salt: &[u8],
    original: &Value,
    compressed: &mut Value,
) -> ReplayOutcome {
    if memo.cap == 0 {
        return ReplayOutcome::default();
    }
    let hashes = PrefixHashes::compute(salt, original);
    replay_with_hashes(memo, &hashes, original, compressed)
}

/// Zero-rehash variant of [`replay_detailed`] reusing [`PrefixHashes`] from
/// [`inspect_prefix_with_hashes`].
pub fn replay_with_hashes(
    memo: &Memo,
    hashes: &PrefixHashes,
    original: &Value,
    compressed: &mut Value,
) -> ReplayOutcome {
    if memo.cap == 0 {
        return ReplayOutcome::default();
    }
    let Some(plan) = plan_from_hashes(hashes, original, compressed) else {
        return ReplayOutcome::default();
    };
    let mut reused: Vec<(usize, MemoPayload)> = Vec::new();
    for (idx, h) in &plan.entries {
        match memo.get_payload(*h) {
            Some(payload) => reused.push((*idx, payload)),
            None => break,
        }
    }
    let reused_count = reused.len();
    let mut prefix_changed = false;
    let mut mutated_compressed = false;
    if reused_count > 0
        && let Some(comp_msgs) = compressed.get_mut(plan.key).and_then(Value::as_array_mut)
    {
        for (idx, payload) in reused {
            let Some(slot) = comp_msgs.get_mut(idx + plan.offset) else {
                continue;
            };
            let current = plan.original_msgs.get(idx).unwrap_or(slot);
            match payload {
                MemoPayload::VerbatimOriginal => {
                    // Frozen item was forwarded verbatim previously: keep `slot` untouched if
                    // it still matches `current` (0 clones!), else restore `current` verbatim
                    // (which already carries this turn's `cache_control`).
                    if !values_eq_ignoring_cache_control(slot, current) {
                        *slot = current.clone();
                        mutated_compressed = true;
                    }
                }
                MemoPayload::Compressed(stored) => {
                    if !values_eq_ignoring_cache_control(&stored, current) {
                        prefix_changed = true;
                    }
                    if !values_eq_ignoring_cache_control(slot, &stored) {
                        *slot = replay_with_current_ephemeral_fields(&stored, current);
                        mutated_compressed = true;
                    }
                }
            }
        }
        // Restore sticky envelope (instructions/system) from the first forward of this
        // conversation. `tools` is keyed separately by `(salt, hash(original["tools"]))` so
        // steady-state tool lists stay frozen while mid-session dynamic `tool_reference`
        // additions are never overwritten by Turn 1's stale list.
        if let Some(ek) = plan.envelope_key
            && let Some(env) = memo.get(ek)
            && let Some(obj) = env.as_object()
            && let Some(root) = compressed.as_object_mut()
        {
            for (k, v) in obj {
                if k == "tools" {
                    continue;
                }
                let orig_field = original.get(k);
                if orig_field.is_none_or(|o| !values_eq_ignoring_cache_control(v, o)) {
                    prefix_changed = true;
                }
                if root
                    .get(k)
                    .is_some_and(|cur| values_eq_ignoring_cache_control(v, cur))
                {
                    continue;
                }
                let current = orig_field.or_else(|| root.get(k)).cloned();
                let replayed = current
                    .as_ref()
                    .map(|current| replay_with_current_ephemeral_fields(v, current))
                    .unwrap_or_else(|| strip_ephemeral_fields(v));
                root.insert(k.clone(), replayed);
                mutated_compressed = true;
            }
        }
        if let Some(tk) = plan.tools_key
            && let Some(stored_tools) = memo.get(tk)
            && let Some(root) = compressed.as_object_mut()
        {
            let orig_tools = original.get("tools");
            if orig_tools.is_none_or(|o| !values_eq_ignoring_cache_control(&stored_tools, o)) {
                prefix_changed = true;
            }
            if !root
                .get("tools")
                .is_some_and(|cur| values_eq_ignoring_cache_control(&stored_tools, cur))
            {
                let current = orig_tools.or_else(|| root.get("tools")).cloned();
                let replayed = current
                    .as_ref()
                    .map(|current| replay_with_current_ephemeral_fields(&stored_tools, current))
                    .unwrap_or_else(|| strip_ephemeral_fields(&stored_tools));
                root.insert("tools".into(), replayed);
                mutated_compressed = true;
            }
        }
    }
    ReplayOutcome {
        reused_count,
        prefix_changed,
        mutated_compressed,
    }
}

/// Record exactly the conversation items that the caller selected for forwarding.
pub fn record(memo: &Memo, salt: &[u8], original: &Value, forwarded: &Value) {
    record_with_provenance(memo, salt, original, forwarded, &BTreeMap::new());
}

/// Record selected conversation items alongside explicit per-block compression provenance
/// (for stages such as `skeleton` that do not emit `[llmtrim:...]` text prefixes).
pub fn record_with_provenance(
    memo: &Memo,
    salt: &[u8],
    original: &Value,
    forwarded: &Value,
    provenance: &BTreeMap<(usize, u32), BlockProvenance>,
) {
    if memo.cap == 0 {
        return;
    }
    let hashes = PrefixHashes::compute(salt, original);
    record_with_provenance_and_hashes(memo, &hashes, original, forwarded, provenance);
}

/// Zero-rehash variant of [`record_with_provenance`] reusing [`PrefixHashes`] from
/// [`inspect_prefix_with_hashes`].
pub fn record_with_provenance_and_hashes(
    memo: &Memo,
    hashes: &PrefixHashes,
    original: &Value,
    forwarded: &Value,
    provenance: &BTreeMap<(usize, u32), BlockProvenance>,
) {
    if memo.cap == 0 {
        return;
    }
    let Some(plan) = plan_from_hashes(hashes, original, forwarded) else {
        return;
    };
    let forwarded_msgs = forwarded.get(plan.key).and_then(Value::as_array);
    for (idx, h) in plan.entries {
        let Some(to_store) = forwarded_msgs.and_then(|a| a.get(idx + plan.offset)) else {
            continue;
        };
        let msg_prov: BTreeMap<u32, BlockProvenance> = provenance
            .range((idx, 0)..=(idx, u32::MAX))
            .map(|(&(_, b), &p)| (b, p))
            .collect();
        let entry = match plan.original_msgs.get(idx) {
            Some(orig_msg) => MemoEntry::from_forwarded(orig_msg, to_store, msg_prov),
            None => MemoEntry::from_value(to_store.clone()),
        };
        memo.put_entry(h, entry);
    }
    if let Some(ek) = plan.envelope_key {
        let mut env = serde_json::Map::new();
        if let Some(v) = forwarded.get("instructions") {
            env.insert("instructions".into(), v.clone());
        }
        if let Some(v) = forwarded.get("system") {
            env.insert("system".into(), v.clone());
        }
        if !env.is_empty() {
            memo.put(ek, Value::Object(env));
        }
    }
    if let Some(tk) = plan.tools_key
        && let Some(v) = forwarded.get("tools")
    {
        memo.put(tk, v.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::hash::{Hash, Hasher};

    /// Runtime-derived test salt. Avoids hard-coded byte-string salts that static
    /// analysis flags as weak crypto material; memo salts are domain separation only.
    fn test_salt(label: &str) -> Vec<u8> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        "llmtrim::memo::tests".hash(&mut h);
        label.hash(&mut h);
        h.finish().to_le_bytes().to_vec()
    }

    /// Stand-in for "the pipeline": prune each user message's content to its first sentence,
    /// *biased by the last (query) message* — a deliberately context-sensitive transform, like
    /// retrieve. This makes an OLD message's "compressed" form depend on the NEW turn, which is
    /// exactly the divergence the memo neutralizes.
    fn fake_compress(req: &Value) -> Value {
        let mut out = req.clone();
        let query = req
            .get("messages")
            .and_then(Value::as_array)
            .and_then(|a| a.last())
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if let Some(msgs) = out.get_mut("messages").and_then(Value::as_array_mut) {
            for m in msgs.iter_mut() {
                if let Some(c) = m.get("content").and_then(Value::as_str) {
                    // Context-sensitive: keep the first sentence, then append how many chars the
                    // CURRENT query has — so the "compression" of every message shifts when the
                    // last turn changes (divergent prefix, the real-world cache-buster).
                    let first = c.split('.').next().unwrap_or(c).to_string();
                    let shaped = format!("{first} <q{}>", query.len());
                    if let Some(obj) = m.as_object_mut() {
                        obj.insert("content".to_string(), Value::String(shaped));
                    }
                }
            }
        }
        out
    }

    fn user(content: &str) -> Value {
        json!({"role": "user", "content": content})
    }

    /// Full compressed bytes of the conversation messages `0..n`, for prefix-identity asserts.
    fn prefix_contents(compressed: &Value, n: usize) -> Vec<String> {
        compressed
            .get("messages")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .take(n)
            .map(|m| m.get("content").unwrap().to_string())
            .collect()
    }

    #[test]
    fn different_salt_never_reuses_across_contexts() {
        // Same conversation, different compression context (auto-routing flipped the preset,
        // or the provider kind changed): the fingerprint chain is salted with the context, so
        // one context's entries must never splice into another's output — cold start instead.
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"messages": [
            user("the revenue report grew across all regions. lots of detail here"),
            user("what was the revenue"),
        ]});
        let mut ca = fake_compress(&a);
        assert_eq!(apply(&memo, &test_salt("ctx-rag"), &a, &mut ca), 0); // records under one context
        let b = json!({"messages": [
            user("the revenue report grew across all regions. lots of detail here"),
            user("what was the revenue"),
            user("now also tell me about costs"),
        ]});
        let mut cb = fake_compress(&b);
        assert_eq!(
            apply(&memo, &test_salt("ctx-agent"), &b, &mut cb),
            0,
            "a different context salt must not reuse the other context's bytes"
        );
        // Same context still works (the salt isn't accidentally over-invalidating).
        let mut cb2 = fake_compress(&b);
        assert_eq!(apply(&memo, &test_salt("ctx-rag"), &b, &mut cb2), 2);
    }

    #[test]
    fn replay_is_transactional_until_selected_body_is_recorded() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .to_le_bytes();
        let a = json!({"messages": [user("context one. detail"), user("question one")]});
        let mut ca = fake_compress(&a);
        assert_eq!(replay(&memo, &salt, &a, &mut ca), 0);
        assert!(memo.is_empty(), "a candidate replay must not record itself");
        record(&memo, &salt, &a, &ca);
        assert!(
            !memo.is_empty(),
            "the selected wire body is committed explicitly"
        );

        let b = json!({"messages": [
            user("context one. detail"),
            user("question one"),
            user("new appended turn")
        ]});
        let mut cb = fake_compress(&b);
        assert_eq!(replay(&memo, &salt, &b, &mut cb), 2);
    }

    #[test]
    fn headline_two_turn_prefix_is_byte_identical() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);

        // Turn A: two messages.
        let a = json!({"messages": [
            user("the revenue report grew across all regions. lots of detail here"),
            user("what was the revenue"),
        ]});
        let mut ca = fake_compress(&a);
        // First turn: nothing to reuse, but it records A's prefix.
        assert_eq!(apply(&memo, &test_salt("t"), &a, &mut ca), 0);
        let a_msg0 = prefix_contents(&ca, 1);

        // Turn B = A + one appended user turn (the agent-loop shape).
        let b = json!({"messages": [
            user("the revenue report grew across all regions. lots of detail here"),
            user("what was the revenue"),
            user("now also tell me about costs and the very long winded margin analysis"),
        ]});
        let cb_no_memo = fake_compress(&b);
        // Sanity: WITHOUT the memo, message 0 diverges between turns (context-sensitive).
        let b_msg0_fresh = prefix_contents(&cb_no_memo, 1);
        assert_ne!(
            a_msg0, b_msg0_fresh,
            "precondition: the stateless compressor diverges on the old message across turns \
             (otherwise the memo would be testing nothing)"
        );

        // WITH the memo: the two shared messages reuse turn A's bytes verbatim.
        let mut cb = fake_compress(&b);
        let reused = apply(&memo, &test_salt("t"), &b, &mut cb);
        assert_eq!(reused, 2, "both shared messages frozen from turn A");

        // THE HEADLINE PROPERTY: every compressed byte of A's messages inside B equals A's.
        assert_eq!(
            prefix_contents(&ca, 2),
            prefix_contents(&cb, 2),
            "frozen prefix must be byte-identical to last turn (provider cache stays warm)"
        );
        // And the new suffix message is this turn's fresh compression (not frozen).
        let suffix = cb.get("messages").and_then(Value::as_array).unwrap()[2]
            .get("content")
            .unwrap()
            .to_string();
        assert!(
            suffix.contains("costs"),
            "the new turn carries fresh content: {suffix}"
        );
    }

    #[test]
    fn third_turn_extends_the_frozen_prefix_transitively() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let base = vec![
            user("alpha context paragraph one. detail detail detail"),
            user("beta question about alpha"),
        ];

        let a = json!({ "messages": base });
        let mut ca = fake_compress(&a);
        apply(&memo, &test_salt("t"), &a, &mut ca);

        let mut b_msgs = base.clone();
        b_msgs.push(user("gamma follow up question number two"));
        let b = json!({ "messages": b_msgs.clone() });
        let mut cb = fake_compress(&b);
        assert_eq!(apply(&memo, &test_salt("t"), &b, &mut cb), 2);

        let mut c_msgs = b_msgs.clone();
        c_msgs.push(user(
            "delta a third follow up that is appended at the very end",
        ));
        let c = json!({ "messages": c_msgs });
        let mut cc = fake_compress(&c);
        // Turn C freezes all THREE earlier messages (the prefix grew by one each turn).
        assert_eq!(
            apply(&memo, &test_salt("t"), &c, &mut cc),
            3,
            "the frozen prefix extends transitively as the conversation grows"
        );
        // Transitive identity: C's first 3 messages == B's first 3 (and B's first 2 == A's).
        assert_eq!(prefix_contents(&cc, 3), prefix_contents(&cb, 3));
        assert_eq!(prefix_contents(&cb, 2), prefix_contents(&ca, 2));
    }

    #[test]
    fn divergent_history_does_not_reuse() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"messages": [
            user("original first message about the budget"),
            user("a question"),
        ]});
        let mut ca = fake_compress(&a);
        apply(&memo, &test_salt("t"), &a, &mut ca);

        // Same prefix LENGTH, but one byte changed in the OLD (first) message → the prefix
        // fingerprint diverges at message 0, so nothing reuses; fresh compression, no panic.
        let b = json!({"messages": [
            user("original first message about the BUDGET"), // one byte differs
            user("a question"),
            user("a new appended turn"),
        ]});
        let mut cb = fake_compress(&b);
        assert_eq!(
            apply(&memo, &test_salt("t"), &b, &mut cb),
            0,
            "a changed old message busts the prefix → no reuse (correctness over caching)"
        );
        // The first message is B's own fresh compression, untouched by A's stored bytes.
        let fresh = fake_compress(&b);
        assert_eq!(prefix_contents(&cb, 2), prefix_contents(&fresh, 2));
    }

    #[test]
    fn appended_turn_after_changed_prefix_does_not_reuse_a_later_match() {
        // The second message is shared+identical even though the first diverged → reuse must be
        // a *contiguous prefix from the front*, so a divergence at message 0 blocks message 1
        // too (the provider cache is prefix-keyed: a busted byte 0 invalidates everything after).
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"messages": [user("AAAA first"), user("BBBB second shared verbatim")]});
        let mut ca = fake_compress(&a);
        apply(&memo, &test_salt("t"), &a, &mut ca);

        let b =
            json!({"messages": [user("ZZZZ first changed"), user("BBBB second shared verbatim")]});
        let mut cb = fake_compress(&b);
        assert_eq!(
            apply(&memo, &test_salt("t"), &b, &mut cb),
            0,
            "message 1 is identical but message 0 diverged → no contiguous prefix from the front"
        );
    }

    #[test]
    fn memory_cap_evicts_and_stays_bounded() {
        // cap=4 ⇒ at most 2×cap=8 entries retained across the live + victim generations.
        let memo = Memo::with_capacity(4);
        for i in 0..1000 {
            // Each request is a unique single-message conversation → one new prefix entry.
            let req = json!({"messages": [user(&format!("unique conversation number {i}"))]});
            let mut c = fake_compress(&req);
            apply(&memo, &test_salt("t"), &req, &mut c);
        }
        assert!(
            memo.len() <= 8,
            "generation eviction bounds the memo at 2×cap; got {}",
            memo.len()
        );
        assert!(!memo.is_empty(), "but it is not empty after inserts");
    }

    #[test]
    fn zero_capacity_is_an_inert_off_switch() {
        let memo = Memo::with_capacity(0);
        let a = json!({"messages": [user("first"), user("second")]});
        let mut ca = fake_compress(&a);
        assert_eq!(apply(&memo, &test_salt("t"), &a, &mut ca), 0);
        let b = json!({"messages": [user("first"), user("second"), user("third")]});
        let mut cb = fake_compress(&b);
        assert_eq!(
            apply(&memo, &test_salt("t"), &b, &mut cb),
            0,
            "cap 0 never reuses or stores — a hard off-switch (flag off ⇒ stateless behavior)"
        );
        assert!(memo.is_empty());
    }

    #[test]
    fn leading_system_injection_offsets_alignment() {
        // The compressed output has a freshly INJECTED leading `system` message (as Stage F /
        // the n-gram legend do): original message `k` then lives at compressed slot `k + 1`.
        // The memo must align across that offset and still freeze the right conversation turns.
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);

        // A compressor that prunes content AND prepends a system instruction (index shift).
        let compress_with_system = |req: &Value| -> Value {
            let mut out = fake_compress(req);
            if let Some(msgs) = out.get_mut("messages").and_then(Value::as_array_mut) {
                msgs.insert(0, json!({"role": "system", "content": "be terse"}));
            }
            out
        };

        let a = json!({"messages": [user("context here. plenty of it"), user("the query")]});
        let mut ca = compress_with_system(&a);
        assert_eq!(apply(&memo, &test_salt("t"), &a, &mut ca), 0);

        let b = json!({"messages": [
            user("context here. plenty of it"),
            user("the query"),
            user("a brand new appended turn changing the query bias entirely"),
        ]});
        let mut cb = compress_with_system(&b);
        assert_eq!(
            apply(&memo, &test_salt("t"), &b, &mut cb),
            2,
            "alignment across the injected leading system message freezes both shared turns"
        );
        // Compressed slots 1..=2 (the conversation turns after the injected system) match A's.
        let conv = |c: &Value| -> Vec<String> {
            c.get("messages").and_then(Value::as_array).unwrap()[1..=2]
                .iter()
                .map(|m| m.get("content").unwrap().to_string())
                .collect()
        };
        assert_eq!(
            conv(&ca),
            conv(&cb),
            "frozen turns byte-identical across the offset"
        );
        // The injected system message itself is fresh each turn (never frozen), as it must be.
        assert_eq!(
            cb.get("messages").and_then(Value::as_array).unwrap()[0]
                .get("content")
                .unwrap(),
            "be terse"
        );
    }

    #[test]
    fn unrecognized_shape_falls_back_without_panic() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        // No `messages` / `input` / `contents` array → no memo, no change, no panic.
        let weird = json!({"prompt": "just a string completion request", "max_tokens": 5});
        let mut c = weird.clone();
        assert_eq!(apply(&memo, &test_salt("t"), &weird, &mut c), 0);
        assert_eq!(c, weird, "untouched when there's no conversation array");
    }

    #[test]
    fn message_count_mismatch_falls_back() {
        // If the compressed output's array differs from the original by something other than a
        // single injected leading system message, we can't align slots → no reuse, no panic.
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let original = json!({"messages": [user("a"), user("b"), user("c")]});
        // Compressed output dropped a message (no stage does this, but guard it anyway).
        let mut compressed = json!({"messages": [user("a"), user("c")]});
        assert_eq!(apply(&memo, &test_salt("t"), &original, &mut compressed), 0);
    }

    #[test]
    fn responses_input_shape_is_supported() {
        // The OpenAI Responses wire shape keys its turns under `input`, not `messages`.
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"input": [
            {"role": "user", "content": "first turn long context here"},
            {"role": "user", "content": "the query"},
        ]});
        // A compressor that just tags content (context-free here; we only test array plumbing).
        let comp = |req: &Value| -> Value {
            let mut out = req.clone();
            if let Some(arr) = out.get_mut("input").and_then(Value::as_array_mut) {
                for (i, m) in arr.iter_mut().enumerate() {
                    if let Some(obj) = m.as_object_mut() {
                        obj.insert("content".to_string(), json!(format!("c{i}")));
                    }
                }
            }
            out
        };
        let mut ca = comp(&a);
        assert_eq!(apply(&memo, &test_salt("t"), &a, &mut ca), 0);

        let b = json!({"input": [
            {"role": "user", "content": "first turn long context here"},
            {"role": "user", "content": "the query"},
            {"role": "user", "content": "appended turn"},
        ]});
        let mut cb = comp(&b);
        assert_eq!(
            apply(&memo, &test_salt("t"), &b, &mut cb),
            2,
            "the `input` (Responses) shape is memoized like `messages`"
        );
    }

    /// OMP / Grok (and Codex agent) wire tool results as Responses `function_call_output`
    /// items with text under `output`, not `content`. The memo must freeze the whole item or
    /// every subsequent turn rewrites earlier toolouts and busts the provider prefix cache.
    #[test]
    fn responses_function_call_output_freezes_across_turns() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);

        let find_toolout = |req: &Value, call_id: &str| -> Value {
            req.get("input")
                .and_then(Value::as_array)
                .unwrap()
                .iter()
                .find(|m| {
                    m.get("type").and_then(Value::as_str) == Some("function_call_output")
                        && m.get("call_id").and_then(Value::as_str) == Some(call_id)
                })
                .cloned()
                .unwrap_or_else(|| panic!("missing function_call_output {call_id}"))
        };

        let tool_out_v1 = format!(
            "{}{}",
            "ERROR boom\n".repeat(40),
            "INFO noise\n".repeat(200)
        );
        let a = json!({
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"look at the log"}]},
                {"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"cat log\"}"},
                {"type":"function_call_output","call_id":"c1","output": tool_out_v1},
                {"role":"user","content":[{"type":"input_text","text":"why did it fail?"}]},
            ]
        });

        // Context-sensitive "compressor": rewrite every function_call_output.output using the
        // *last* item's length, so without the memo the old toolout would diverge each turn.
        let comp = |req: &Value| -> Value {
            let mut out = req.clone();
            let qlen = out
                .get("input")
                .and_then(Value::as_array)
                .and_then(|arr| arr.last())
                .map(|m| m.to_string().len())
                .unwrap_or(0);
            if let Some(arr) = out.get_mut("input").and_then(Value::as_array_mut) {
                for m in arr.iter_mut() {
                    let is_toolout =
                        m.get("type").and_then(Value::as_str) == Some("function_call_output");
                    if !is_toolout {
                        continue;
                    }
                    if let Some(obj) = m.as_object_mut() {
                        let raw = obj
                            .get("output")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        let kept = raw.lines().take(3).collect::<Vec<_>>().join("\n");
                        obj.insert("output".into(), json!(format!("{kept}\n[trimmed q{qlen}]")));
                    }
                }
            }
            out
        };

        let mut ca = comp(&a);
        assert_eq!(
            apply(&memo, &test_salt("omp-grok"), &a, &mut ca),
            0,
            "cold prefix"
        );
        let frozen_c1 = find_toolout(&ca, "c1");

        let b = json!({
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"look at the log"}]},
                {"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"cat log\"}"},
                {"type":"function_call_output","call_id":"c1","output": tool_out_v1},
                {"role":"user","content":[{"type":"input_text","text":"why did it fail?"}]},
                {"type":"function_call","call_id":"c2","name":"bash","arguments":"{\"command\":\"ls\"}"},
                {"type":"function_call_output","call_id":"c2","output":"file1\nfile2\n"},
                {"role":"user","content":[{"type":"input_text","text":"continue investigating with more context please"}]},
            ]
        });
        let mut cb = comp(&b);
        assert_ne!(
            find_toolout(&cb, "c1").get("output"),
            frozen_c1.get("output"),
            "sanity: context-sensitive compress would diverge without memo"
        );

        let reused = apply(&memo, &test_salt("omp-grok"), &b, &mut cb);
        assert!(
            reused >= 3,
            "shared prefix including function_call_output must freeze, got {reused}"
        );
        assert_eq!(
            find_toolout(&cb, "c1"),
            frozen_c1,
            "function_call_output item must be byte-identical to the prior turn"
        );
        let frozen_c2 = find_toolout(&cb, "c2");

        let c = json!({
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"look at the log"}]},
                {"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"cat log\"}"},
                {"type":"function_call_output","call_id":"c1","output": tool_out_v1},
                {"role":"user","content":[{"type":"input_text","text":"why did it fail?"}]},
                {"type":"function_call","call_id":"c2","name":"bash","arguments":"{\"command\":\"ls\"}"},
                {"type":"function_call_output","call_id":"c2","output":"file1\nfile2\n"},
                {"role":"user","content":[{"type":"input_text","text":"continue investigating with more context please"}]},
                {"role":"user","content":[{"type":"input_text","text":"one more question about the same logs"}]},
            ]
        });
        let mut cc = comp(&c);
        let reused_c = apply(&memo, &test_salt("omp-grok"), &c, &mut cc);
        assert!(
            reused_c >= 6,
            "prefix through c2 must freeze on turn C, got {reused_c}"
        );
        assert_eq!(
            find_toolout(&cc, "c1"),
            frozen_c1,
            "c1 must never remutate after first forward"
        );
        assert_eq!(
            find_toolout(&cc, "c2"),
            frozen_c2,
            "c2 must never remutate after first forward"
        );
    }

    /// Even if a later turn re-records the same original prefix with different compressed
    /// bytes (e.g. freeze discarded by a token gate), the memo must keep the first forward.
    #[test]
    fn first_write_wins_never_overwrites_frozen_prefix() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"input": [
            {"role":"user","content":"stable history blob one"},
            {"role":"user","content":"query a"},
        ]});
        let mut ca = json!({"input": [
            {"role":"user","content":"COMPRESSED-A"},
            {"role":"user","content":"query a"},
        ]});
        assert_eq!(apply(&memo, &test_salt("t"), &a, &mut ca), 0);

        // Same original prefix, different compressed bytes for message 0.
        let b = json!({"input": [
            {"role":"user","content":"stable history blob one"},
            {"role":"user","content":"query a"},
            {"role":"user","content":"query b appended"},
        ]});
        let mut cb = json!({"input": [
            {"role":"user","content":"COMPRESSED-B-DIVERGENT"},
            {"role":"user","content":"query a"},
            {"role":"user","content":"query b appended"},
        ]});
        let reused = apply(&memo, &test_salt("t"), &b, &mut cb);
        assert!(reused >= 1, "prefix message 0 must hit memo, got {reused}");
        assert_eq!(
            cb["input"][0]["content"], "COMPRESSED-A",
            "first forwarded compression must stick forever"
        );
        // And recording the divergent body must not poison the memo for turn C.
        let mut cc = json!({"input": [
            {"role":"user","content":"COMPRESSED-C-ALSO-DIVERGENT"},
            {"role":"user","content":"query a"},
            {"role":"user","content":"query b appended"},
            {"role":"user","content":"query c"},
        ]});
        let c = json!({"input": [
            {"role":"user","content":"stable history blob one"},
            {"role":"user","content":"query a"},
            {"role":"user","content":"query b appended"},
            {"role":"user","content":"query c"},
        ]});
        apply(&memo, &test_salt("t"), &c, &mut cc);
        assert_eq!(cc["input"][0]["content"], "COMPRESSED-A");
    }

    /// Top-level `instructions` (Responses system prompt) must freeze with the conversation.
    /// Output-control appends mid-session otherwise bust the cache at the prompt head even
    /// when every `input[]` item is byte-stable.
    #[test]
    fn instructions_envelope_freezes_across_turns() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({
            "instructions": "SYSTEM-A",
            "tools": [{"name":"bash","description":"run"}],
            "input": [
                {"role":"user","content":"hello world context"},
                {"type":"function_call_output","call_id":"c1","output":"log line\n".repeat(50)},
            ]
        });
        // Fresh compress "grows" instructions and trims toolout using query length.
        let mut ca = a.clone();
        ca["instructions"] = json!("SYSTEM-A\nBe concise appended");
        ca["tools"] = json!([{"name":"bash","description":"r"}]);
        ca["input"][1]["output"] = json!("log line\nlog line\n[trim]");
        assert_eq!(apply(&memo, &test_salt("env"), &a, &mut ca), 0);
        let frozen_instr = ca["instructions"].clone();
        let frozen_tools = ca["tools"].clone();
        let frozen_out = ca["input"][1].clone();

        let b = json!({
            "instructions": "SYSTEM-A",
            "tools": [{"name":"bash","description":"run"}],
            "input": [
                {"role":"user","content":"hello world context"},
                {"type":"function_call_output","call_id":"c1","output":"log line\n".repeat(50)},
                {"role":"user","content":"follow up with a much longer query that would change trims"},
            ]
        });
        let mut cb = b.clone();
        cb["instructions"] = json!("SYSTEM-A\nBe concise appended\nEXTRA-SHOULD-NOT-STICK");
        cb["tools"] = json!([{"name":"bash","description":"DIFFERENT"}]);
        cb["input"][1]["output"] = json!("totally different trim");
        let reused = apply(&memo, &test_salt("env"), &b, &mut cb);
        assert!(reused >= 1, "history must freeze, got {reused}");
        assert_eq!(cb["instructions"], frozen_instr, "instructions must stick");
        assert_eq!(cb["tools"], frozen_tools, "tools must stick");
        assert_eq!(cb["input"][1], frozen_out, "toolout item must stick");
    }

    // ---------------------------------------------------------------------
    // Cache-stability contract suite
    //
    // These tests encode the product rule: once a conversation prefix (history
    // items + envelope) has been forwarded, later turns MUST emit those bytes
    // unchanged. Any future "optimization" that rewrites old toolouts,
    // instructions, tools, or function_call args should fail this suite.
    // ---------------------------------------------------------------------

    /// Context-sensitive compressor stand-in: every compressible field is tagged
    /// with the *current* turn count so a naive per-request compress diverges.
    fn divergent_compress(req: &Value, turn: usize) -> Value {
        let mut out = req.clone();
        // Stamp turn markers onto every field a real compressor might touch. Clone-then-write
        // avoids holding a borrow across the mutable insert.
        if let Some(s) = out
            .get("instructions")
            .and_then(Value::as_str)
            .map(str::to_string)
        {
            out.as_object_mut()
                .unwrap()
                .insert("instructions".into(), json!(format!("{s}|t{turn}")));
        }
        if let Some(s) = out
            .get("system")
            .and_then(Value::as_str)
            .map(str::to_string)
        {
            out.as_object_mut()
                .unwrap()
                .insert("system".into(), json!(format!("{s}|t{turn}")));
        }
        if let Some(tools) = out.get_mut("tools").and_then(Value::as_array_mut) {
            for tool in tools.iter_mut() {
                if let Some(obj) = tool.as_object_mut() {
                    let d = obj
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    obj.insert("description".into(), json!(format!("{d}|t{turn}")));
                }
            }
        }
        let key = if out.get("input").is_some() {
            "input"
        } else {
            "messages"
        };
        if let Some(arr) = out.get_mut(key).and_then(Value::as_array_mut) {
            for item in arr.iter_mut() {
                let Some(obj) = item.as_object_mut() else {
                    continue;
                };
                if let Some(o) = obj
                    .get("output")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                {
                    obj.insert("output".into(), json!(format!("{o}|t{turn}")));
                }
                if let Some(a) = obj
                    .get("arguments")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                {
                    obj.insert("arguments".into(), json!(format!("{a}|t{turn}")));
                }
                let content = obj.get("content").cloned();
                if let Some(c) = content {
                    if let Some(s) = c.as_str() {
                        obj.insert("content".into(), json!(format!("{s}|t{turn}")));
                    } else if let Some(parts) = c.as_array() {
                        let mut new_parts = Vec::new();
                        for p in parts {
                            if let Some(po) = p.as_object() {
                                let mut np = po.clone();
                                if let Some(tx) =
                                    np.get("text").and_then(Value::as_str).map(str::to_string)
                                {
                                    np.insert("text".into(), json!(format!("{tx}|t{turn}")));
                                }
                                if let Some(inner) = np
                                    .get("content")
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                                {
                                    np.insert("content".into(), json!(format!("{inner}|t{turn}")));
                                }
                                new_parts.push(Value::Object(np));
                            } else {
                                new_parts.push(p.clone());
                            }
                        }
                        obj.insert("content".into(), Value::Array(new_parts));
                    }
                }
            }
        }
        out
    }

    /// Full OMP-shaped multi-turn contract: after turn 1 is recorded, turns 2..N must keep
    /// the entire prior prefix (envelope + every prior input item) byte-identical.
    #[test]
    fn cache_stability_contract_omp_multiturn_never_rewrites_prefix() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt = test_salt("cache-contract-omp");

        // Growing original conversation (what the client resends).
        let mut original_items = vec![
            json!({"role":"user","content":[{"type":"input_text","text":"debug this failure"}]}),
            json!({"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"cat log\"}"}),
            json!({"type":"function_call_output","call_id":"c1","output":"ERROR boom\n".repeat(30)}),
        ];

        let base = |items: &[Value], turn_label: &str| {
            json!({
                "instructions": "You are omp",
                "tools": [
                    {"name":"bash","description":"run a shell command with a long schema text"},
                    {"name":"read","description":"read a file from disk carefully"},
                ],
                "input": items,
                "prompt_cache_key": "session-contract",
                "meta_turn": turn_label, // ignored by memo (not hashed); just for humans
            })
        };

        // Turn 1: cold
        let o1 = base(&original_items, "1");
        let mut c1 = divergent_compress(&o1, 1);
        assert_eq!(apply(&memo, &salt, &o1, &mut c1), 0);
        let mut frozen_prefix = c1.clone();

        // Turns 2..6: append user/tool pairs; divergent compress would rewrite everything.
        for turn in 2..=6 {
            original_items.push(json!({
                "role":"user",
                "content":[{"type":"input_text","text": format!("follow-up {turn}")}],
            }));
            original_items.push(json!({
                "type":"function_call",
                "call_id": format!("c{turn}"),
                "name":"bash",
                "arguments": format!("{{\"command\":\"echo {turn}\"}}"),
            }));
            original_items.push(json!({
                "type":"function_call_output",
                "call_id": format!("c{turn}"),
                "output": format!("output for turn {turn}\n").repeat(10),
            }));

            let ot = base(&original_items, &turn.to_string());
            let mut ct = divergent_compress(&ot, turn);
            // Sanity: without memo the old toolout would differ
            assert_ne!(
                ct["input"][2], frozen_prefix["input"][2],
                "turn {turn}: divergent_compress must change history without memo"
            );
            let reused = apply(&memo, &salt, &ot, &mut ct);
            assert!(
                reused >= 3,
                "turn {turn}: must reuse at least the initial 3-item prefix, got {reused}"
            );

            // CONTRACT: every previously frozen item + envelope stays identical.
            assert_eq!(
                ct["instructions"], frozen_prefix["instructions"],
                "turn {turn}: instructions rewritten — cache break at prompt head"
            );
            assert_eq!(
                ct["tools"], frozen_prefix["tools"],
                "turn {turn}: tools rewritten — cache break in tool prefix"
            );
            let n_frozen = frozen_prefix["input"].as_array().unwrap().len();
            for i in 0..n_frozen {
                assert_eq!(
                    &ct["input"][i], &frozen_prefix["input"][i],
                    "turn {turn}: input[{i}] rewritten — mid-history cache break"
                );
            }

            // Extend frozen snapshot to include newly committed suffix items for next loop.
            // After apply+record, the memo holds the frozen prefix; capture current full
            // forwarded body as the new freeze baseline for items 0..len.
            frozen_prefix = ct.clone();
            let _ = frozen_prefix; // used next iteration via reassignment below
            // actually need mut - fix by outer mut
            let _ = turn;
        }
    }

    /// `function_call.arguments` (not only function_call_output.output) must freeze.
    #[test]
    fn cache_stability_contract_function_call_arguments_freeze() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({
            "input": [
                {"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"long args\"}"},
                {"type":"function_call_output","call_id":"c1","output":"ok"},
            ]
        });
        let mut ca = divergent_compress(&a, 1);
        apply(&memo, &test_salt("args"), &a, &mut ca);
        let frozen_args = ca["input"][0].clone();

        let b = json!({
            "input": [
                {"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"long args\"}"},
                {"type":"function_call_output","call_id":"c1","output":"ok"},
                {"role":"user","content":"next"},
            ]
        });
        let mut cb = divergent_compress(&b, 2);
        assert!(apply(&memo, &test_salt("args"), &b, &mut cb) >= 1);
        assert_eq!(
            cb["input"][0], frozen_args,
            "function_call item (arguments) must be frozen whole"
        );
    }

    /// Anthropic-style `system` + `messages` tool_result content must freeze.
    #[test]
    fn cache_stability_contract_anthropic_system_and_tool_result_freeze() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({
            "system": "SYS",
            "messages": [
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"t1","content":"TOOLLOG\n".repeat(40)}
                ]},
                {"role":"user","content":"why?"},
            ]
        });
        let mut ca = divergent_compress(&a, 1);
        apply(&memo, &test_salt("anth"), &a, &mut ca);
        let frozen_sys = ca["system"].clone();
        let frozen_msg0 = ca["messages"][0].clone();

        let b = json!({
            "system": "SYS",
            "messages": [
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"t1","content":"TOOLLOG\n".repeat(40)}
                ]},
                {"role":"user","content":"why?"},
                {"role":"user","content":"more?"},
            ]
        });
        let mut cb = divergent_compress(&b, 2);
        assert!(apply(&memo, &test_salt("anth"), &b, &mut cb) >= 1);
        assert_eq!(cb["system"], frozen_sys, "system envelope must freeze");
        assert_eq!(
            cb["messages"][0], frozen_msg0,
            "tool_result message must freeze"
        );
    }

    /// Production residual after #254 (session 8c8a03b7…, v0.12.4): Claude Code packs multiple
    /// `tool_result` blocks into **one** user message and parks `cache_control` on the last block.
    /// Next turn the marker moves off that message onto a newer boundary, so a naive original-byte
    /// hash misses at that multi-tool_result message. First-arrival toolout then leaves the
    /// historical results full (or recompresses differently) → same `tool_use_id` / `call_id`
    /// remutates on the Anthropic after *and* the Responses `function_call_output` wire.
    ///
    /// The memo must treat cache_control as ephemeral and freeze the first-forward multi-tool
    /// message (truncated toolouts) even when the client moves the marker.
    #[test]
    fn multi_tool_result_cache_control_move_freezes_first_forward_toolouts() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt = test_salt("multi-tr-cc");

        let tool_body = |id: &str, n: usize| -> String { format!("TOOL-{id}-LINE\n").repeat(n) };

        // Turn A: four tool_results in one user message; cache_control on the last block
        // (Claude Code first-arrival boundary). Compressor windows each tool_result body.
        let a = json!({
            "messages": [
                {"role":"user","content":"look at these outputs"},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"call-2","name":"Bash","input":{"command":"gh pr view"}},
                    {"type":"tool_use","id":"call-3","name":"Bash","input":{"command":"pwd"}},
                    {"type":"tool_use","id":"call-4","name":"Bash","input":{"command":"ps"}},
                    {"type":"tool_use","id":"call-5","name":"Bash","input":{"command":"find"}},
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"call-2","content": tool_body("2", 80), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-3","content": tool_body("3", 10), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-4","content": tool_body("4", 60), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-5","content": tool_body("5", 50), "is_error": false,
                     "cache_control": {"type":"ephemeral"}},
                ]},
            ]
        });

        // Context-sensitive "toolout": window each tool_result using the *last* message length,
        // so without the memo a later turn would remutate historical toolouts. Also strips
        // cache_control from compressed output sometimes (pipeline may or may not keep it).
        let toolout_compress = |req: &Value, turn: usize| -> Value {
            let mut out = req.clone();
            let qlen = out
                .get("messages")
                .and_then(Value::as_array)
                .and_then(|a| a.last())
                .map(|m| m.to_string().len())
                .unwrap_or(0);
            if let Some(msgs) = out.get_mut("messages").and_then(Value::as_array_mut) {
                for m in msgs.iter_mut() {
                    let Some(blocks) = m.get_mut("content").and_then(Value::as_array_mut) else {
                        continue;
                    };
                    for b in blocks.iter_mut() {
                        if b.get("type").and_then(Value::as_str) != Some("tool_result") {
                            continue;
                        }
                        let raw = b
                            .get("content")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_string();
                        // Keep first 3 lines + a turn/query-sensitive trailer (the remutation).
                        let kept: String = raw.lines().take(3).collect::<Vec<_>>().join("\n");
                        let shaped = format!(
                            "[llmtrim: showing 3 of {} lines — re-run the tool for the full output]\n{kept}\n[trim t{turn} q{qlen}]",
                            raw.lines().count()
                        );
                        if let Some(obj) = b.as_object_mut() {
                            obj.insert("content".into(), json!(shaped));
                        }
                    }
                }
            }
            out
        };

        let mut ca = toolout_compress(&a, 1);
        assert_eq!(apply(&memo, &salt, &a, &mut ca), 0, "cold prefix");
        let frozen_multi = ca["messages"][2].clone();
        let frozen_call2 = ca["messages"][2]["content"][0]["content"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(
            frozen_call2.contains("showing 3 of"),
            "sanity: turn A toolout must window call-2"
        );

        // Turn B: same logical history but Claude Code *moved* cache_control off the multi
        // tool_result message onto a new trailing system reminder. Appended new tool turn.
        // Fresh toolout would re-window historical toolouts with a different qlen trailer.
        let b = json!({
            "messages": [
                {"role":"user","content":"look at these outputs"},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"call-2","name":"Bash","input":{"command":"gh pr view"}},
                    {"type":"tool_use","id":"call-3","name":"Bash","input":{"command":"pwd"}},
                    {"type":"tool_use","id":"call-4","name":"Bash","input":{"command":"ps"}},
                    {"type":"tool_use","id":"call-5","name":"Bash","input":{"command":"find"}},
                ]},
                // SAME tool_result bodies, NO cache_control (marker moved).
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"call-2","content": tool_body("2", 80), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-3","content": tool_body("3", 10), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-4","content": tool_body("4", 60), "is_error": false},
                    {"type":"tool_result","tool_use_id":"call-5","content": tool_body("5", 50), "is_error": false},
                ]},
                {"role":"assistant","content":[
                    {"type":"tool_use","id":"call-6","name":"Bash","input":{"command":"echo next"}},
                ]},
                {"role":"user","content":[
                    {"type":"tool_result","tool_use_id":"call-6","content": tool_body("6", 40), "is_error": false},
                ]},
                {"role":"system","content":[
                    {"type":"text","text":"system reminder","cache_control":{"type":"ephemeral"}},
                ]},
            ]
        });

        let cb_fresh = toolout_compress(&b, 2);
        assert_ne!(
            cb_fresh["messages"][2]["content"][0]["content"], frozen_call2,
            "sanity: without memo, call-2 remutates across turns"
        );
        // Original msg[2] bytes differ solely by cache_control — must NOT bust the hash chain.
        assert_ne!(
            serde_json::to_vec(&a["messages"][2]).unwrap(),
            serde_json::to_vec(&b["messages"][2]).unwrap(),
            "sanity: raw original multi-tool_result JSON differs by cache_control"
        );

        let mut cb = toolout_compress(&b, 2);
        let reused = apply(&memo, &salt, &b, &mut cb);
        assert!(
            reused >= 3,
            "prefix through multi-tool_result message must freeze despite cache_control move, got {reused}"
        );
        assert_eq!(
            strip_ephemeral_fields(&cb["messages"][2]),
            strip_ephemeral_fields(&frozen_multi),
            "multi-tool_result content must be byte-identical to first forward"
        );
        assert!(
            cb["messages"][2]["content"][3]
                .get("cache_control")
                .is_none(),
            "the old cache breakpoint must not be replayed"
        );
        assert_eq!(
            cb["messages"][2]["content"][0]["content"].as_str().unwrap(),
            frozen_call2,
            "call-2 toolout must not remutate"
        );
        // Sibling tool_results in the same user message freeze together.
        for i in 0..4 {
            assert_eq!(
                strip_ephemeral_fields(&cb["messages"][2]["content"][i]),
                strip_ephemeral_fields(&frozen_multi["content"][i]),
                "tool_result block {i} must freeze with the multi-tool message"
            );
        }

        // Responses-shaped twin: same multi-item history as separate function_call_output
        // items (what Grok sees after Anthropic→Responses reshape). Whole-item freeze already
        // covers this shape; assert cache_control-free identity still chains.
        let memo_r = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt_r = test_salt("multi-tr-cc-responses");
        let ar = json!({
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"look"}]},
                {"type":"function_call","call_id":"call-2","name":"Bash","arguments":"{}"},
                {"type":"function_call_output","call_id":"call-2","output": tool_body("2", 80)},
                {"type":"function_call","call_id":"call-3","name":"Bash","arguments":"{}"},
                {"type":"function_call_output","call_id":"call-3","output": tool_body("3", 10)},
            ]
        });
        let comp_r = |req: &Value, turn: usize| -> Value {
            let mut out = req.clone();
            let qlen = out
                .get("input")
                .and_then(Value::as_array)
                .map(|a| a.len())
                .unwrap_or(0);
            if let Some(arr) = out.get_mut("input").and_then(Value::as_array_mut) {
                for m in arr.iter_mut() {
                    if m.get("type").and_then(Value::as_str) != Some("function_call_output") {
                        continue;
                    }
                    let raw = m
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let kept = raw.lines().take(2).collect::<Vec<_>>().join("\n");
                    if let Some(obj) = m.as_object_mut() {
                        obj.insert(
                            "output".into(),
                            json!(format!("{kept}\n[trim t{turn} n{qlen}]")),
                        );
                    }
                }
            }
            out
        };
        let mut car = comp_r(&ar, 1);
        apply(&memo_r, &salt_r, &ar, &mut car);
        let frozen_fco = car["input"][2].clone();

        let br = json!({
            "input": [
                {"role":"user","content":[{"type":"input_text","text":"look"}]},
                {"type":"function_call","call_id":"call-2","name":"Bash","arguments":"{}"},
                {"type":"function_call_output","call_id":"call-2","output": tool_body("2", 80)},
                {"type":"function_call","call_id":"call-3","name":"Bash","arguments":"{}"},
                {"type":"function_call_output","call_id":"call-3","output": tool_body("3", 10)},
                {"role":"user","content":[{"type":"input_text","text":"continue"}]},
            ]
        });
        let mut cbr = comp_r(&br, 2);
        assert!(apply(&memo_r, &salt_r, &br, &mut cbr) >= 3);
        assert_eq!(
            cbr["input"][2], frozen_fco,
            "Responses function_call_output must stay frozen across turns"
        );
    }

    /// Claude Code already uses Anthropic's four-breakpoint allowance: three stable markers on
    /// the prompt envelope and one rolling marker in message history. When the rolling marker
    /// moves, replay must not retain its old location and create a fifth provider breakpoint.
    #[test]
    fn moving_cache_control_preserves_current_breakpoint_count() {
        fn count_cache_control(value: &Value) -> usize {
            match value {
                Value::Object(map) => {
                    usize::from(map.contains_key("cache_control"))
                        + map.values().map(count_cache_control).sum::<usize>()
                }
                Value::Array(values) => values.iter().map(count_cache_control).sum(),
                _ => 0,
            }
        }

        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let salt = test_salt("moving-cache-control-count");
        let envelope = || {
            json!({
                "system": [{
                    "type": "text",
                    "text": "stable instructions",
                    "cache_control": {"type": "ephemeral"}
                }],
                "tools": [
                    {
                        "name": "read",
                        "description": "read a file",
                        "cache_control": {"type": "ephemeral"}
                    },
                    {
                        "name": "bash",
                        "description": "run a command",
                        "cache_control": {"type": "ephemeral"}
                    }
                ]
            })
        };

        let mut first = envelope();
        first["messages"] = json!([
            {"role": "user", "content": "inspect"},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "call-1",
                "content": "first result",
                "cache_control": {"type": "ephemeral"}
            }]}
        ]);
        assert_eq!(count_cache_control(&first), 4);
        let mut forwarded_first = first.clone();
        assert_eq!(apply(&memo, &salt, &first, &mut forwarded_first), 0);

        let mut second = envelope();
        second["messages"] = json!([
            {"role": "user", "content": "inspect"},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "call-1",
                "content": "first result"
            }]},
            {"role": "assistant", "content": [{
                "type": "tool_use",
                "id": "call-2",
                "name": "bash",
                "input": {"command": "echo next"}
            }]},
            {"role": "user", "content": [{
                "type": "tool_result",
                "tool_use_id": "call-2",
                "content": "next result",
                "cache_control": {"type": "ephemeral"}
            }]}
        ]);
        assert_eq!(count_cache_control(&second), 4, "client request is valid");

        let mut forwarded_second = second.clone();
        assert_eq!(apply(&memo, &salt, &second, &mut forwarded_second), 2);
        assert!(
            forwarded_second["messages"][1]["content"][0]
                .get("cache_control")
                .is_none(),
            "memo replay must remove the stale breakpoint location"
        );
        assert!(
            forwarded_second["messages"][3]["content"][0]
                .get("cache_control")
                .is_some(),
            "memo replay must retain the current breakpoint location"
        );
        assert_eq!(
            count_cache_control(&forwarded_second),
            4,
            "memo replay must preserve the client's current cache breakpoints"
        );
    }

    /// Editing an old original message invalidates from that point; earlier prefix stays.
    #[test]
    fn cache_stability_contract_edit_invalidates_only_from_edit_point() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"input":[
            {"role":"user","content":"one"},
            {"role":"user","content":"two"},
            {"role":"user","content":"three"},
        ]});
        let mut ca = divergent_compress(&a, 1);
        apply(&memo, &test_salt("edit"), &a, &mut ca);
        let frozen0 = ca["input"][0].clone();
        let frozen1 = ca["input"][1].clone();

        // Client edited message 1 ("two" -> "TWO-EDITED"); message 0 unchanged.
        let b = json!({"input":[
            {"role":"user","content":"one"},
            {"role":"user","content":"TWO-EDITED"},
            {"role":"user","content":"three"},
            {"role":"user","content":"four"},
        ]});
        let mut cb = divergent_compress(&b, 2);
        let reused = apply(&memo, &test_salt("edit"), &b, &mut cb);
        assert_eq!(reused, 1, "only message 0 still matches the hash chain");
        assert_eq!(
            cb["input"][0], frozen0,
            "pre-edit prefix must remain frozen"
        );
        assert_ne!(
            cb["input"][1], frozen1,
            "edited message must NOT reuse stale compressed bytes"
        );
    }

    /// replay alone must not record; only record()/apply() commits. Prevents poisoning
    /// the memo with a body that was never forwarded.
    #[test]
    fn cache_stability_contract_unforwarded_replay_does_not_poison_memo() {
        let memo = Memo::with_capacity(DEFAULT_CAPACITY);
        let a = json!({"input":[{"role":"user","content":"x"}]});
        let mut ca = json!({"input":[{"role":"user","content":"X-FORWARDED"}]});
        apply(&memo, &test_salt("poison"), &a, &mut ca);

        // Candidate compress for turn B (must keep array length aligned with original).
        let b = json!({"input":[
            {"role":"user","content":"x"},
            {"role":"user","content":"y"},
        ]});
        let mut bad = json!({"input":[
            {"role":"user","content":"X-BAD-NOT-FORWARDED"},
            {"role":"user","content":"Y-BAD"},
        ]});
        // replay only — must restore FORWARDED for msg0, and must not record BAD.
        let reused = replay(&memo, &test_salt("poison"), &b, &mut bad);
        assert!(
            reused >= 1,
            "msg0 must hit memo on replay-only, got {reused}"
        );
        assert_eq!(bad["input"][0]["content"], "X-FORWARDED");

        // Explicit record of a *different* body must still first-write-win on msg0.
        let forwarded_bad = json!({"input":[
            {"role":"user","content":"X-BAD-NOT-FORWARDED"},
            {"role":"user","content":"Y-BAD"},
        ]});
        record(&memo, &test_salt("poison"), &b, &forwarded_bad);

        let c_orig = json!({"input":[
            {"role":"user","content":"x"},
            {"role":"user","content":"y"},
            {"role":"user","content":"z"},
        ]});
        let mut c = divergent_compress(&c_orig, 9);
        apply(&memo, &test_salt("poison"), &c_orig, &mut c);
        assert_eq!(
            c["input"][0]["content"], "X-FORWARDED",
            "first real forward must win over later record attempts"
        );
    }
}
