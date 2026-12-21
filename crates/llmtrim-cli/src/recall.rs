//! Ephemeral recovery storage for lossy first-arrival tool-output shaping.
//!
//! Entries live only in the proxy process (volatile RAM, never persisted to disk).
//! The local control endpoint uses a bounded, length-delimited protocol over an
//! OS-ACL-protected Unix domain socket (`~/.llmtrim/recall.sock`) or Windows named
//! pipe (`\\.\pipe\llmtrim-recall-<user>`) and is deliberately separate from HTTPS
//! proxy traffic.

use regex::RegexBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

#[cfg(any(feature = "intercept", feature = "mcp"))]
use anyhow::Context;
use anyhow::{Result, bail};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};

pub const DEFAULT_TTL: Duration = Duration::from_secs(18_000);
pub const DEFAULT_MAX_ENTRIES: usize = 256;
pub const DEFAULT_MAX_BYTES: usize = 64 * 1024 * 1024;
/// v1.1 recommended RAM budget for two-tier active-pinned + cold recall storage.
pub const DEFAULT_V1_1_MAX_BYTES: usize = 256 * 1024 * 1024;
pub const DEFAULT_MAX_ENTRY_BYTES: usize = 8 * 1024 * 1024;
/// Hard upper bound for a single control-protocol response, even if configuration is corrupt.
pub const MAX_PROTOCOL_RESPONSE_BYTES: usize = DEFAULT_MAX_ENTRY_BYTES;
/// Default duration during which a touched handle stays in the Active-Pinned tier.
pub const DEFAULT_PIN_WINDOW: Duration = Duration::from_secs(1_800);
/// Global maximum fraction of `max_bytes` that Active-Pinned entries may occupy.
pub const DEFAULT_ACTIVE_PIN_MAX_RATIO: f32 = 0.75;
/// Per-session fair-share maximum fraction of `max_bytes` that Active-Pinned entries may occupy.
pub const DEFAULT_SESSION_PIN_MAX_RATIO: f32 = 0.25;
/// Default hard cap on lines returned by a single `RecallStore::query` response.
pub const DEFAULT_MAX_SLICE_LINES: usize = 200;
/// Maximum number of tool schemas retained in the in-memory `DESCRIBE` registry.
pub const DEFAULT_MAX_TOOL_SCHEMAS: usize = 4_096;

const BM25_CHUNK_LINES: usize = 32;
const BM25_K1: f32 = 1.2;
const BM25_B: f32 = 0.75;
const MAX_REGEX_COMPILED_SIZE: usize = 1024 * 1024;

#[cfg(any(feature = "intercept", feature = "mcp"))]
const MAX_HANDLE_BYTES: usize = 45;
#[cfg(any(feature = "intercept", feature = "mcp"))]
const MAX_HEADER_BYTES: usize = 64;
#[cfg(any(feature = "intercept", feature = "mcp"))]
const MAX_ERROR_BYTES: usize = 1024;
#[cfg(any(feature = "intercept", feature = "mcp"))]
const MAX_QUERY_REQUEST_BYTES: usize = 64 * 1024;
const MAX_DESCRIBE_REQUEST_BYTES: usize = 1024;
#[cfg(any(feature = "intercept", feature = "mcp"))]
const IO_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub ttl: Duration,
    pub max_entries: usize,
    pub max_bytes: usize,
    pub max_entry_bytes: usize,
    pub pin_window: Duration,
    pub active_pin_max_ratio: f32,
    pub session_pin_max_ratio: f32,
    pub max_slice_lines: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            ttl: DEFAULT_TTL,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_bytes: DEFAULT_MAX_BYTES,
            max_entry_bytes: DEFAULT_MAX_ENTRY_BYTES,
            pin_window: DEFAULT_PIN_WINDOW,
            active_pin_max_ratio: DEFAULT_ACTIVE_PIN_MAX_RATIO,
            session_pin_max_ratio: DEFAULT_SESSION_PIN_MAX_RATIO,
            max_slice_lines: DEFAULT_MAX_SLICE_LINES,
        }
    }
}

/// Request payload for `RecallStore::query` and the `QUERY` control verb.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecallQuery {
    pub handle: String,
    /// 1-indexed inclusive `(start, end)` line range.
    #[serde(default)]
    pub lines: Option<(usize, usize)>,
    /// Linear-time NFA regex (`regex::Regex`) filter over lines.
    #[serde(default)]
    pub grep: Option<String>,
    /// Natural-language / keyword query scored over 32-line chunks via Okapi BM25.
    #[serde(default)]
    pub query: Option<String>,
    /// Maximum lines to return, clamped to `Limits::max_slice_lines` (default 200).
    #[serde(default)]
    pub max_lines: Option<usize>,
}

/// Structured response for `RecallStore::query` and the `QUERY` control verb.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecallQueryResult {
    pub handle: String,
    pub text: String,
    pub total_lines: usize,
    pub returned_lines: usize,
    /// 1-indexed inclusive `(start, end)` line ranges represented in `text`.
    pub ranges: Vec<(usize, usize)>,
    pub truncated: bool,
    pub expired: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hint: Option<String>,
}

#[derive(Debug)]
struct ChunkStats {
    start_line: usize,
    end_line: usize,
    len: u32,
    tf: HashMap<String, u32>,
}

#[derive(Debug)]
struct SearchIndex {
    line_offsets: Box<[usize]>,
    bm25_chunks: Vec<ChunkStats>,
    avg_chunk_len: f32,
    df: HashMap<String, u32>,
}

impl SearchIndex {
    fn build(text: &str) -> Self {
        let line_offsets = compute_line_offsets(text);
        let total_lines = line_offsets.len();
        let mut bm25_chunks = Vec::with_capacity(total_lines.div_ceil(BM25_CHUNK_LINES));
        let mut df: HashMap<String, u32> = HashMap::new();
        let mut total_tokens: u64 = 0;

        let mut chunk_start = 0;
        while chunk_start < total_lines {
            let chunk_end = (chunk_start + BM25_CHUNK_LINES).min(total_lines);
            let byte_start = line_offsets[chunk_start];
            let byte_end = if chunk_end < total_lines {
                line_offsets[chunk_end]
            } else {
                text.len()
            };
            let chunk_text = &text[byte_start..byte_end];
            let mut tf: HashMap<String, u32> = HashMap::new();
            let mut len: u32 = 0;
            for token in tokenize(chunk_text) {
                *tf.entry(token).or_insert(0) += 1;
                len = len.saturating_add(1);
            }
            for term in tf.keys() {
                *df.entry(term.clone()).or_insert(0) += 1;
            }
            total_tokens += u64::from(len);
            bm25_chunks.push(ChunkStats {
                start_line: chunk_start + 1,
                end_line: chunk_end,
                len,
                tf,
            });
            chunk_start = chunk_end;
        }

        let avg_chunk_len = if bm25_chunks.is_empty() {
            0.0
        } else {
            (total_tokens as f32) / (bm25_chunks.len() as f32)
        };

        Self {
            line_offsets,
            bm25_chunks,
            avg_chunk_len,
            df,
        }
    }

    fn total_lines(&self) -> usize {
        self.line_offsets.len()
    }

    /// Returns the 1-indexed line without trailing `\r` or `\n`.
    fn line<'a>(&self, text: &'a str, line_no_1: usize) -> &'a str {
        let idx = line_no_1 - 1;
        let start = self.line_offsets[idx];
        let end = if idx + 1 < self.line_offsets.len() {
            self.line_offsets[idx + 1]
        } else {
            text.len()
        };
        let slice = &text[start..end];
        let slice = slice.strip_suffix('\n').unwrap_or(slice);
        slice.strip_suffix('\r').unwrap_or(slice)
    }

    fn score_bm25(&self, query: &str, window: Option<(usize, usize)>) -> Vec<(usize, f32)> {
        if self.bm25_chunks.is_empty() || self.avg_chunk_len <= 0.0 {
            return Vec::new();
        }
        let unique_terms: Vec<String> = {
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for term in tokenize(query) {
                if seen.insert(term.clone()) {
                    out.push(term);
                }
            }
            out
        };
        if unique_terms.is_empty() {
            return Vec::new();
        }

        let n = self.bm25_chunks.len() as f32;
        let mut scored = Vec::new();
        for (idx, chunk) in self.bm25_chunks.iter().enumerate() {
            if let Some((w_start, w_end)) = window
                && (chunk.end_line < w_start || chunk.start_line > w_end)
            {
                continue;
            }
            if chunk.len == 0 {
                continue;
            }
            let dl = chunk.len as f32;
            let mut score = 0.0_f32;
            for term in &unique_terms {
                let Some(&tf_raw) = chunk.tf.get(term) else {
                    continue;
                };
                let tf = tf_raw as f32;
                let df = *self.df.get(term).unwrap_or(&0) as f32;
                // Lucene-style non-negative BM25 IDF stays positive even on 1-chunk payloads.
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * (dl / self.avg_chunk_len));
                score += idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
            if score > 0.0 {
                scored.push((idx, score));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        scored
    }
}

fn compute_line_offsets(text: &str) -> Box<[usize]> {
    if text.is_empty() {
        return Box::new([]);
    }
    let bytes = text.as_bytes();
    let mut offsets = vec![0_usize];
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' && i + 1 < bytes.len() {
            offsets.push(i + 1);
        }
    }
    offsets.into_boxed_slice()
}

fn tokenize(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(str::to_lowercase)
}

#[derive(Debug)]
struct Entry {
    bytes: Arc<[u8]>,
    expires_at: Instant,
    sequence: u64,
    access_sequence: u64,
    pin_sequence: u64,
    /// Present only for transactional first-arrival admissions. Ordinary IPC/store inserts have
    /// no rerun fingerprint.
    fingerprint: Option<[u8; 32]>,
    session_id: Option<String>,
    target_hint: Option<String>,
    last_pinned_at: Option<Instant>,
    last_accessed_at: Instant,
    index: Arc<OnceLock<SearchIndex>>,
}

#[derive(Debug)]
struct Inner {
    entries: HashMap<String, Entry>,
    bytes: usize,
    next_sequence: u64,
    next_access_sequence: u64,
    next_pin_sequence: u64,
    /// Hashed `(session, content)` keys. These intentionally outlive raw entries for one TTL so
    /// an expired/restarted recovery cannot create a compression loop.
    fingerprints: HashMap<[u8; 32], Instant>,
    fingerprint_secret: [u8; 32],
    /// Bounded metadata for recently expired/evicted handles so `query()` can emit actionable
    /// `[llmtrim:recall_expired ...]` recovery hints including `target_hint`.
    expired_hints: HashMap<String, (Option<String>, Instant)>,
}

#[derive(Debug)]
struct ToolSchemaStore {
    max_entries: usize,
    next_sequence: u64,
    schemas: HashMap<String, (String, u64)>,
}

impl ToolSchemaStore {
    fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            next_sequence: 0,
            schemas: HashMap::new(),
        }
    }

    fn register(&mut self, schemas: Vec<(String, String)>) {
        if self.max_entries == 0 {
            return;
        }
        for (name, schema) in schemas {
            let trimmed = name.trim();
            if trimmed.is_empty() || trimmed.len() > MAX_DESCRIBE_REQUEST_BYTES {
                continue;
            }
            if !self.schemas.contains_key(trimmed)
                && self.schemas.len() >= self.max_entries
                && let Some(oldest) = self
                    .schemas
                    .iter()
                    .min_by_key(|(_, (_, seq))| *seq)
                    .map(|(k, _)| k.clone())
            {
                self.schemas.remove(&oldest);
            }
            let seq = self.next_sequence;
            self.next_sequence = self.next_sequence.wrapping_add(1);
            self.schemas.insert(trimmed.to_owned(), (schema, seq));
        }
    }

    fn describe(&self, name: &str) -> Option<String> {
        let trimmed = name.trim();
        if let Some((schema, _)) = self.schemas.get(trimmed) {
            return Some(schema.clone());
        }
        // Fallback: if schemas were keyed as `<toolset_hash>:<tool_name>`, allow lookup by bare
        // `<tool_name>`, returning the most recently registered match.
        if !trimmed.contains(':') {
            let suffix = format!(":{trimmed}");
            return self
                .schemas
                .iter()
                .filter(|(k, _)| k.ends_with(&suffix))
                .max_by_key(|(_, (_, seq))| *seq)
                .map(|(_, (schema, _))| schema.clone());
        }
        None
    }
}

/// Admission distinguishes a retrievable new entry from a known rerun that must pass through.
pub enum Admission {
    Stored(String),
    Seen,
}

/// Bounded, process-local raw-byte store. Handles are opaque capabilities rather than paths.
#[derive(Debug)]
pub struct RecallStore {
    limits: Limits,
    inner: Mutex<Inner>,
    tool_schemas: Mutex<ToolSchemaStore>,
}

impl RecallStore {
    pub fn new(limits: Limits) -> Self {
        let mut fingerprint_secret = [0_u8; 32];
        rand::fill(&mut fingerprint_secret);
        Self {
            limits,
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                bytes: 0,
                next_sequence: 0,
                next_access_sequence: 0,
                next_pin_sequence: 0,
                fingerprints: HashMap::new(),
                fingerprint_secret,
                expired_hints: HashMap::new(),
            }),
            tool_schemas: Mutex::new(ToolSchemaStore::new(DEFAULT_MAX_TOOL_SCHEMAS)),
        }
    }

    /// Transactionally admits bytes for one session-scoped tool result. Only a hash is retained
    /// after the raw entry expires; the bounded map is capped at `max_entries`. The fingerprint
    /// deliberately excludes the JSON pointer/tool-use id: a recall arrives in a new turn at a new
    /// pointer, but must still be recognized as the same raw result and pass through in full.
    pub fn admit(&self, session: &str, bytes: Vec<u8>) -> Result<Admission> {
        self.admit_with_meta(session, bytes, None)
    }

    /// Like [`Self::admit`], also recording an optional human-readable `target_hint` (such as a
    /// command or file path) and enforcing two-tier active-pinned vs. cold LRU eviction with
    /// per-session fair-share and global active-pin caps.
    pub fn admit_with_meta(
        &self,
        session: &str,
        bytes: Vec<u8>,
        target_hint: Option<String>,
    ) -> Result<Admission> {
        if bytes.len() > self.limits.max_entry_bytes || bytes.len() > self.limits.max_bytes {
            bail!("recall entry exceeds the configured size limit")
        }
        if self.limits.max_entries == 0 {
            bail!("recall store has no capacity for entry")
        }
        let now = Instant::now();
        let mut inner = self.inner.lock().expect("recall store lock poisoned");
        purge_expired(&mut inner, now, self.limits.ttl, self.limits.max_entries);
        let key = fingerprint(&inner.fingerprint_secret, session, &bytes);
        if inner.fingerprints.contains_key(&key) {
            return Ok(Admission::Seen);
        }

        let session_pin_cap = ratio_bytes(self.limits.max_bytes, self.limits.session_pin_max_ratio);
        let global_pin_cap = ratio_bytes(self.limits.max_bytes, self.limits.active_pin_max_ratio);
        let pin_window = self.limits.pin_window;
        let will_pin = pin_window > Duration::ZERO
            && session_pin_cap > 0
            && global_pin_cap > 0
            && bytes.len() <= session_pin_cap;

        // 1. Evict Cold Tier entries (not active-pinned) by LRU until capacity is available.
        while inner.entries.len() >= self.limits.max_entries
            || inner.bytes.saturating_add(bytes.len()) > self.limits.max_bytes
        {
            let Some(cold) = oldest_cold_handle(&inner, now, pin_window) else {
                break;
            };
            evict_with_hint(
                &mut inner,
                &cold,
                now,
                self.limits.ttl,
                self.limits.max_entries,
            );
        }

        // 2. Per-session fair-share cap: if this session's active-pinned bytes would exceed the
        //    session cap, evict THAT session's oldest pinned entry first (never another session's).
        if will_pin {
            while session_active_pinned_bytes(&inner, session, now, pin_window)
                .saturating_add(bytes.len())
                > session_pin_cap
            {
                let Some(oldest_session_pin) =
                    oldest_session_pinned_handle(&inner, session, now, pin_window)
                else {
                    break;
                };
                evict_with_hint(
                    &mut inner,
                    &oldest_session_pin,
                    now,
                    self.limits.ttl,
                    self.limits.max_entries,
                );
            }
        }

        // If capacity is still tight (e.g. max_entries or max_bytes), this session may still
        // rotate its own oldest pinned entry without ever touching another session's pinned entries.
        while inner.entries.len() >= self.limits.max_entries
            || inner.bytes.saturating_add(bytes.len()) > self.limits.max_bytes
        {
            let Some(oldest_session_pin) =
                oldest_session_pinned_handle(&inner, session, now, pin_window)
            else {
                break;
            };
            evict_with_hint(
                &mut inner,
                &oldest_session_pin,
                now,
                self.limits.ttl,
                self.limits.max_entries,
            );
        }

        // 3. Global active-pin cap: never orphan another session's active-pinned handles.
        if will_pin {
            let active_pinned = total_active_pinned_bytes(&inner, now, pin_window);
            if active_pinned >= global_pin_cap
                || active_pinned.saturating_add(bytes.len()) > global_pin_cap
            {
                bail!("recall store active-pin cap reached; refusing to evict pinned handles")
            }
        }

        if inner.entries.len() >= self.limits.max_entries
            || inner.bytes.saturating_add(bytes.len()) > self.limits.max_bytes
        {
            bail!("recall store has no capacity for entry")
        }

        if inner.fingerprints.len() >= self.limits.max_entries
            && let Some(oldest) = inner
                .fingerprints
                .iter()
                .min_by_key(|(_, when)| *when)
                .map(|(k, _)| *k)
        {
            inner.fingerprints.remove(&oldest);
        }

        let handle = new_handle(&inner);
        let sequence = inner.next_sequence;
        inner.next_sequence = inner.next_sequence.wrapping_add(1);
        let access_sequence = inner.next_access_sequence;
        inner.next_access_sequence = inner.next_access_sequence.wrapping_add(1);
        let (last_pinned_at, pin_sequence) = if will_pin {
            let pseq = inner.next_pin_sequence;
            inner.next_pin_sequence = inner.next_pin_sequence.wrapping_add(1);
            (Some(now), pseq)
        } else {
            (None, 0)
        };
        inner.bytes += bytes.len();
        inner.entries.insert(
            handle.clone(),
            Entry {
                bytes: Arc::from(bytes),
                expires_at: now + self.limits.ttl,
                sequence,
                access_sequence,
                pin_sequence,
                fingerprint: Some(key),
                session_id: Some(session.to_owned()),
                target_hint,
                last_pinned_at,
                last_accessed_at: now,
                index: Arc::new(OnceLock::new()),
            },
        );
        inner
            .fingerprints
            .insert(key, now + self.limits.ttl.saturating_mul(2));
        Ok(Admission::Stored(handle))
    }

    /// Stores exact bytes in the Cold Tier and returns an unguessable, URL-safe opaque handle.
    pub fn insert(&self, bytes: Vec<u8>) -> Result<String> {
        if bytes.len() > self.limits.max_entry_bytes || bytes.len() > self.limits.max_bytes {
            bail!("recall entry exceeds the configured size limit")
        }
        if self.limits.max_entries == 0 {
            bail!("recall store has no capacity for entry")
        }
        let now = Instant::now();
        let mut inner = self.inner.lock().expect("recall store lock poisoned");
        purge_expired(&mut inner, now, self.limits.ttl, self.limits.max_entries);
        let pin_window = self.limits.pin_window;
        while inner.entries.len() >= self.limits.max_entries
            || inner.bytes.saturating_add(bytes.len()) > self.limits.max_bytes
        {
            let Some(cold) = oldest_cold_handle(&inner, now, pin_window) else {
                break;
            };
            evict_with_hint(
                &mut inner,
                &cold,
                now,
                self.limits.ttl,
                self.limits.max_entries,
            );
        }
        if inner.entries.len() >= self.limits.max_entries
            || inner.bytes.saturating_add(bytes.len()) > self.limits.max_bytes
        {
            bail!("recall store has no capacity for entry")
        }
        let handle = new_handle(&inner);
        let sequence = inner.next_sequence;
        inner.next_sequence = inner.next_sequence.wrapping_add(1);
        let access_sequence = inner.next_access_sequence;
        inner.next_access_sequence = inner.next_access_sequence.wrapping_add(1);
        inner.bytes += bytes.len();
        inner.entries.insert(
            handle.clone(),
            Entry {
                bytes: Arc::from(bytes),
                expires_at: now + self.limits.ttl,
                sequence,
                access_sequence,
                pin_sequence: 0,
                fingerprint: None,
                session_id: None,
                target_hint: None,
                last_pinned_at: None,
                last_accessed_at: now,
                index: Arc::new(OnceLock::new()),
            },
        );
        Ok(handle)
    }

    /// Refreshes `last_pinned_at` for handles currently referenced in an active conversation.
    /// Runs in O(`handles.len()`) on the hot path for already-pinned handles while respecting
    /// per-session and global active-pin caps when re-pinning cold handles.
    pub fn touch_pinned(&self, handles: &[String]) {
        if handles.is_empty() || self.limits.pin_window.is_zero() {
            return;
        }
        let now = Instant::now();
        let pin_window = self.limits.pin_window;
        let session_pin_cap = ratio_bytes(self.limits.max_bytes, self.limits.session_pin_max_ratio);
        let global_pin_cap = ratio_bytes(self.limits.max_bytes, self.limits.active_pin_max_ratio);
        let mut inner = self.inner.lock().expect("recall store lock poisoned");

        let mut cached_global_pinned: Option<usize> = None;
        let mut cached_session_pinned: HashMap<String, usize> = HashMap::new();

        for handle in handles {
            let Some(entry) = inner.entries.get(handle) else {
                continue;
            };
            if entry.expires_at <= now {
                continue;
            }
            if is_active_pinned(entry, now, pin_window) {
                let seq = inner.next_pin_sequence;
                inner.next_pin_sequence = inner.next_pin_sequence.wrapping_add(1);
                if let Some(entry_mut) = inner.entries.get_mut(handle) {
                    entry_mut.last_pinned_at = Some(now);
                    entry_mut.pin_sequence = seq;
                }
                continue;
            }

            // Re-pinning a cold entry: enforce global and per-session pin caps lazily.
            let entry_len = entry.bytes.len();
            let entry_session = entry.session_id.clone();
            let global_used = *cached_global_pinned
                .get_or_insert_with(|| total_active_pinned_bytes(&inner, now, pin_window));
            if global_used.saturating_add(entry_len) > global_pin_cap {
                continue;
            }
            if let Some(ref sid) = entry_session {
                let sess_used = *cached_session_pinned
                    .entry(sid.clone())
                    .or_insert_with(|| session_active_pinned_bytes(&inner, sid, now, pin_window));
                if sess_used.saturating_add(entry_len) > session_pin_cap {
                    continue;
                }
                if let Some(slot) = cached_session_pinned.get_mut(sid) {
                    *slot = slot.saturating_add(entry_len);
                }
            }
            if let Some(slot) = cached_global_pinned.as_mut() {
                *slot = slot.saturating_add(entry_len);
            }
            let seq = inner.next_pin_sequence;
            inner.next_pin_sequence = inner.next_pin_sequence.wrapping_add(1);
            if let Some(entry_mut) = inner.entries.get_mut(handle) {
                entry_mut.last_pinned_at = Some(now);
                entry_mut.pin_sequence = seq;
            }
        }
    }

    /// Rolls back an uncommitted admission after a later gate rejects its marker. The rerun
    /// fingerprint must go too: the agent never saw this handle, so a later identical result is
    /// still a legitimate first arrival.
    pub fn rollback(&self, handle: &str) {
        let mut inner = self.inner.lock().expect("recall store lock poisoned");
        if let Some(entry) = remove(&mut inner, handle)
            && let Some(fingerprint) = entry.fingerprint
        {
            inner.fingerprints.remove(&fingerprint);
        }
    }

    /// Retrieves a copy. Entries are multi-use until their fixed expiry.
    pub fn get(&self, handle: &str) -> Result<Vec<u8>> {
        if !valid_handle(handle) {
            bail!("malformed recall handle")
        }
        let now = Instant::now();
        let mut inner = self.inner.lock().expect("recall store lock poisoned");
        purge_expired(&mut inner, now, self.limits.ttl, self.limits.max_entries);
        let next_access = inner.next_access_sequence;
        if let Some(entry) = inner.entries.get_mut(handle) {
            entry.last_accessed_at = now;
            entry.access_sequence = next_access;
            let copy = entry.bytes.to_vec();
            inner.next_access_sequence = next_access.wrapping_add(1);
            Ok(copy)
        } else {
            bail!("unknown or expired recall handle")
        }
    }

    /// Queries a stored recall entry by line range, linear NFA regex (`grep`), or Okapi BM25
    /// over 32-line chunks (`query`). Search indexing happens lazily via `OnceLock` on the first
    /// `query()` call for a handle, outside the store mutex.
    pub fn query(&self, req: &RecallQuery) -> Result<RecallQueryResult> {
        if !valid_handle(&req.handle) {
            bail!("malformed recall handle")
        }

        let snapshot = {
            let now = Instant::now();
            let mut inner = self.inner.lock().expect("recall store lock poisoned");
            purge_expired(&mut inner, now, self.limits.ttl, self.limits.max_entries);
            let next_access = inner.next_access_sequence;
            if let Some(entry) = inner.entries.get_mut(&req.handle) {
                entry.last_accessed_at = now;
                entry.access_sequence = next_access;
                let data = (
                    Arc::clone(&entry.bytes),
                    Arc::clone(&entry.index),
                    entry.target_hint.clone(),
                );
                inner.next_access_sequence = next_access.wrapping_add(1);
                Ok(data)
            } else {
                let expired_target = inner
                    .expired_hints
                    .get(&req.handle)
                    .and_then(|(hint, _)| hint.clone());
                Err(expired_target)
            }
        };

        let (bytes, index_cell, target_hint) = match snapshot {
            Ok(data) => data,
            Err(expired_target) => {
                let hint = format_expired_hint(&req.handle, expired_target.as_deref());
                return Ok(RecallQueryResult {
                    handle: req.handle.clone(),
                    text: hint.clone(),
                    total_lines: 0,
                    returned_lines: 0,
                    ranges: Vec::new(),
                    truncated: false,
                    expired: true,
                    target_hint: expired_target,
                    hint: Some(hint),
                });
            }
        };

        let max_cap = self.limits.max_slice_lines.max(1);
        let max_lines = req.max_lines.unwrap_or(max_cap).clamp(1, max_cap);
        let text_cow = String::from_utf8_lossy(&bytes);
        let text = text_cow.as_ref();
        let index = index_cell.get_or_init(|| SearchIndex::build(text));
        let total_lines = index.total_lines();

        if total_lines == 0 {
            return Ok(RecallQueryResult {
                handle: req.handle.clone(),
                text: String::new(),
                total_lines: 0,
                returned_lines: 0,
                ranges: Vec::new(),
                truncated: false,
                expired: false,
                target_hint,
                hint: None,
            });
        }

        // Optional 1-indexed inclusive window filter.
        let window = match req.lines {
            Some((start, end)) => {
                if end == 0 || start > total_lines || start > end {
                    return Ok(RecallQueryResult {
                        handle: req.handle.clone(),
                        text: String::new(),
                        total_lines,
                        returned_lines: 0,
                        ranges: Vec::new(),
                        truncated: false,
                        expired: false,
                        target_hint,
                        hint: None,
                    });
                }
                Some((start.max(1), end.min(total_lines)))
            }
            None => None,
        };

        if let Some(ref pattern) = req.grep {
            let re = RegexBuilder::new(pattern)
                .size_limit(MAX_REGEX_COMPILED_SIZE)
                .build()
                .map_err(|err| anyhow::anyhow!("invalid recall grep regex: {err}"))?;
            let (w_start, w_end) = window.unwrap_or((1, total_lines));
            let mut matched_lines: Vec<usize> = Vec::new();
            let mut out_lines: Vec<String> = Vec::new();
            let mut truncated = false;
            for line_no in w_start..=w_end {
                let line = index.line(text, line_no);
                if re.is_match(line) {
                    if matched_lines.len() >= max_lines {
                        truncated = true;
                        break;
                    }
                    matched_lines.push(line_no);
                    out_lines.push(format!("{line_no}: {line}"));
                }
            }
            let ranges = collapse_line_numbers(&matched_lines);
            return Ok(RecallQueryResult {
                handle: req.handle.clone(),
                text: out_lines.join("\n"),
                total_lines,
                returned_lines: matched_lines.len(),
                ranges,
                truncated,
                expired: false,
                target_hint,
                hint: None,
            });
        }

        if let Some(ref bm25_query) = req.query {
            let ranked = index.score_bm25(bm25_query, window);
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let mut chunk_blocks: Vec<String> = Vec::new();
            let mut returned_lines: usize = 0;
            let mut truncated = false;

            for (chunk_idx, _score) in ranked {
                if returned_lines >= max_lines {
                    truncated = true;
                    break;
                }
                let chunk = &index.bm25_chunks[chunk_idx];
                let (c_start, c_end) = match window {
                    Some((w_start, w_end)) => (chunk.start_line.max(w_start), chunk.end_line.min(w_end)),
                    None => (chunk.start_line, chunk.end_line),
                };
                if c_start > c_end {
                    continue;
                }
                let remaining = max_lines - returned_lines;
                let available = c_end - c_start + 1;
                let take = available.min(remaining);
                if take < available {
                    truncated = true;
                }
                let actual_end = c_start + take - 1;
                let mut block = Vec::with_capacity(take);
                for line_no in c_start..=actual_end {
                    block.push(index.line(text, line_no));
                }
                chunk_blocks.push(block.join("\n"));
                ranges.push((c_start, actual_end));
                returned_lines += take;
            }

            let joined = if chunk_blocks.len() <= 1 {
                chunk_blocks.into_iter().next().unwrap_or_default()
            } else {
                chunk_blocks
                    .into_iter()
                    .zip(ranges.iter())
                    .map(|(block, (s, e))| format!("--- lines {s}-{e} ---\n{block}"))
                    .collect::<Vec<_>>()
                    .join("\n")
            };

            return Ok(RecallQueryResult {
                handle: req.handle.clone(),
                text: joined,
                total_lines,
                returned_lines,
                ranges,
                truncated,
                expired: false,
                target_hint,
                hint: None,
            });
        }

        // Line-slice mode (or default head slice when no filter is supplied).
        let (start, end) = window.unwrap_or((1, total_lines));
        let available = end - start + 1;
        let truncated = available > max_lines;
        let take = available.min(max_lines);
        let actual_end = start + take - 1;
        let mut out_lines = Vec::with_capacity(take);
        for line_no in start..=actual_end {
            out_lines.push(index.line(text, line_no));
        }

        Ok(RecallQueryResult {
            handle: req.handle.clone(),
            text: out_lines.join("\n"),
            total_lines,
            returned_lines: take,
            ranges: vec![(start, actual_end)],
            truncated,
            expired: false,
            target_hint,
            hint: None,
        })
    }

    /// Registers `(name, schema_json)` pairs in the bounded in-memory tool-schema store served by
    /// the `DESCRIBE` control verb.
    pub fn register_tool_schemas(&self, schemas: Vec<(String, String)>) {
        let mut store = self
            .tool_schemas
            .lock()
            .expect("tool schema store lock poisoned");
        store.register(schemas);
    }

    /// Retrieves a registered tool schema JSON string by name (or `<toolset_hash>:<name>`).
    pub fn describe_tool(&self, name: &str) -> Option<String> {
        let store = self
            .tool_schemas
            .lock()
            .expect("tool schema store lock poisoned");
        store.describe(name)
    }

    #[cfg(test)]
    fn is_indexed(&self, handle: &str) -> bool {
        let inner = self.inner.lock().expect("recall store lock poisoned");
        inner
            .entries
            .get(handle)
            .is_some_and(|e| e.index.get().is_some())
    }
}

fn format_expired_hint(handle: &str, target_hint: Option<&str>) -> String {
    match target_hint {
        Some(target) if !target.is_empty() => format!(
            "[llmtrim:recall_expired handle={handle} target={target} reason=expired_or_evicted; re-run the original tool to recover]"
        ),
        _ => format!(
            "[llmtrim:recall_expired handle={handle} reason=expired_or_evicted; re-run the original tool to recover]"
        ),
    }
}

fn collapse_line_numbers(lines: &[usize]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut iter = lines.iter().copied();
    let Some(mut start) = iter.next() else {
        return ranges;
    };
    let mut end = start;
    for line in iter {
        if line == end + 1 {
            end = line;
        } else {
            ranges.push((start, end));
            start = line;
            end = line;
        }
    }
    ranges.push((start, end));
    ranges
}

fn ratio_bytes(max_bytes: usize, ratio: f32) -> usize {
    if !ratio.is_finite() || ratio <= 0.0 {
        return 0;
    }
    let clamped = f64::from(ratio.clamp(0.0, 1.0));
    ((max_bytes as f64) * clamped).floor() as usize
}

fn is_active_pinned(entry: &Entry, now: Instant, pin_window: Duration) -> bool {
    entry
        .last_pinned_at
        .is_some_and(|t| now.saturating_duration_since(t) < pin_window)
}

fn total_active_pinned_bytes(inner: &Inner, now: Instant, pin_window: Duration) -> usize {
    inner
        .entries
        .values()
        .filter(|e| is_active_pinned(e, now, pin_window))
        .map(|e| e.bytes.len())
        .sum()
}

fn session_active_pinned_bytes(
    inner: &Inner,
    session: &str,
    now: Instant,
    pin_window: Duration,
) -> usize {
    inner
        .entries
        .values()
        .filter(|e| e.session_id.as_deref() == Some(session) && is_active_pinned(e, now, pin_window))
        .map(|e| e.bytes.len())
        .sum()
}

fn oldest_cold_handle(inner: &Inner, now: Instant, pin_window: Duration) -> Option<String> {
    inner
        .entries
        .iter()
        .filter(|(_, e)| !is_active_pinned(e, now, pin_window))
        .min_by_key(|(_, e)| (e.last_accessed_at, e.access_sequence, e.sequence))
        .map(|(h, _)| h.clone())
}

fn oldest_session_pinned_handle(
    inner: &Inner,
    session: &str,
    now: Instant,
    pin_window: Duration,
) -> Option<String> {
    inner
        .entries
        .iter()
        .filter(|(_, e)| {
            e.session_id.as_deref() == Some(session) && is_active_pinned(e, now, pin_window)
        })
        .min_by_key(|(_, e)| (e.last_pinned_at, e.pin_sequence, e.sequence))
        .map(|(h, _)| h.clone())
}

fn new_handle(inner: &Inner) -> String {
    loop {
        let mut raw = [0_u8; 32];
        rand::fill(&mut raw);
        let handle = format!("r_{}", URL_SAFE_NO_PAD.encode(raw));
        if !inner.entries.contains_key(&handle) {
            return handle;
        }
    }
}

fn valid_handle(handle: &str) -> bool {
    let Some(encoded) = handle.strip_prefix("r_") else {
        return false;
    };
    encoded.len() == 43
        && encoded
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

fn fingerprint(secret: &[u8; 32], session: &str, bytes: &[u8]) -> [u8; 32] {
    // Domain separation and length prefixes prevent tuple ambiguity; the random process secret
    // keeps session-derived keys unlinkable outside this daemon lifetime.
    let mut h = Sha256::new();
    h.update(secret);
    for part in [session.as_bytes(), bytes] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().into()
}

fn record_expired_hint(
    inner: &mut Inner,
    handle: &str,
    target_hint: Option<String>,
    now: Instant,
    ttl: Duration,
    max_entries: usize,
) {
    let cap = max_entries.saturating_mul(2).max(1);
    if inner.expired_hints.len() >= cap
        && let Some(oldest) = inner
            .expired_hints
            .iter()
            .min_by_key(|(_, (_, exp))| *exp)
            .map(|(k, _)| k.clone())
    {
        inner.expired_hints.remove(&oldest);
    }
    inner
        .expired_hints
        .insert(handle.to_owned(), (target_hint, now + ttl.saturating_mul(2)));
}

fn evict_with_hint(
    inner: &mut Inner,
    handle: &str,
    now: Instant,
    ttl: Duration,
    max_entries: usize,
) {
    if let Some(entry) = remove(inner, handle) {
        record_expired_hint(inner, handle, entry.target_hint, now, ttl, max_entries);
    }
}

fn purge_expired(inner: &mut Inner, now: Instant, ttl: Duration, max_entries: usize) {
    inner.fingerprints.retain(|_, expires| *expires > now);
    inner.expired_hints.retain(|_, (_, expires)| *expires > now);
    let expired: Vec<String> = inner
        .entries
        .iter()
        .filter(|(_, e)| e.expires_at <= now)
        .map(|(h, _)| h.clone())
        .collect();
    for handle in expired {
        evict_with_hint(inner, &handle, now, ttl, max_entries);
    }
}

fn remove(inner: &mut Inner, handle: &str) -> Option<Entry> {
    let entry = inner.entries.remove(handle)?;
    inner.bytes -= entry.bytes.len();
    Some(entry)
}

pub type SharedStore = Arc<RecallStore>;

pub fn from_runtime(config: &llmtrim_core::config::RuntimeConfig) -> SharedStore {
    Arc::new(RecallStore::new(Limits {
        ttl: Duration::from_secs(
            config
                .first_arrival_recall_ttl_secs
                .unwrap_or(DEFAULT_TTL.as_secs()),
        ),
        max_entries: config
            .first_arrival_recall_max_entries
            .unwrap_or(DEFAULT_MAX_ENTRIES),
        max_bytes: config
            .first_arrival_recall_max_bytes
            .unwrap_or(DEFAULT_V1_1_MAX_BYTES),
        max_entry_bytes: config
            .first_arrival_recall_max_entry_bytes
            .unwrap_or(DEFAULT_MAX_ENTRY_BYTES)
            .min(MAX_PROTOCOL_RESPONSE_BYTES),
        ..Limits::default()
    }))
}

/// Framed local IPC protocol over the OS-ACL Unix socket / Windows named pipe.
///
/// Supported verbs:
/// - `GET <length>\n<handle>` -> `OK <length>\n<raw_bytes>` | `ERR <length>\n<message>`
/// - `QUERY <length>\n<json(RecallQuery)>` -> `OK <length>\n<json(RecallQueryResult)>` | `ERR <length>\n<message>`
/// - `DESCRIBE <length>\n<tool_name>` -> `OK <length>\n<schema_json>` | `ERR <length>\n<message>`
///
/// Every declared length is checked against a hard upper bound before allocation or reading.
#[cfg(any(feature = "intercept", feature = "mcp"))]
pub mod wire {
    use super::*;
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

    pub async fn read_header<R: AsyncRead + Unpin>(stream: &mut R) -> Result<(String, usize)> {
        let mut header = Vec::new();
        loop {
            let mut byte = [0_u8; 1];
            if stream.read_exact(&mut byte).await.is_err() {
                bail!("truncated recall frame")
            }
            if byte[0] == b'\n' {
                break;
            }
            if header.len() == MAX_HEADER_BYTES {
                bail!("overlong recall frame header")
            }
            header.push(byte[0]);
        }
        let header = std::str::from_utf8(&header).context("non-UTF-8 recall frame header")?;
        let Some((status, len)) = header.split_once(' ') else {
            bail!("malformed recall frame header")
        };
        if status.is_empty() || len.is_empty() || len.contains(' ') {
            bail!("malformed recall frame header")
        }
        let len = len
            .parse::<usize>()
            .context("invalid recall frame length")?;
        Ok((status.to_owned(), len))
    }

    pub async fn read_exact_bounded<R: AsyncRead + Unpin>(
        stream: &mut R,
        len: usize,
        max: usize,
    ) -> Result<Vec<u8>> {
        if len > max {
            bail!("recall frame exceeds size limit")
        }
        let mut body = vec![0; len];
        stream
            .read_exact(&mut body)
            .await
            .context("truncated recall frame payload")?;
        Ok(body)
    }

    pub async fn write_frame<W: AsyncWrite + Unpin>(
        stream: &mut W,
        status: &str,
        body: &[u8],
        max: usize,
    ) -> Result<()> {
        if body.len() > max {
            bail!("recall frame exceeds size limit")
        }
        stream
            .write_all(format!("{status} {}\n", body.len()).as_bytes())
            .await?;
        stream.write_all(body).await?;
        stream.flush().await?;
        Ok(())
    }

    pub async fn serve_connection<S: AsyncRead + AsyncWrite + Unpin>(
        mut stream: S,
        store: SharedStore,
        max_response: usize,
    ) {
        let result = tokio::time::timeout(IO_TIMEOUT, async {
            let (verb, len) = read_header(&mut stream).await?;
            match verb.as_str() {
                "GET" => {
                    let request = read_exact_bounded(&mut stream, len, MAX_HANDLE_BYTES).await?;
                    let handle = std::str::from_utf8(&request).context("malformed recall handle")?;
                    store.get(handle)
                }
                "QUERY" => {
                    let request =
                        read_exact_bounded(&mut stream, len, MAX_QUERY_REQUEST_BYTES).await?;
                    let query: RecallQuery =
                        serde_json::from_slice(&request).context("malformed recall query")?;
                    let response = store.query(&query)?;
                    serde_json::to_vec(&response).context("failed to encode recall query result")
                }
                "DESCRIBE" => {
                    let request =
                        read_exact_bounded(&mut stream, len, MAX_DESCRIBE_REQUEST_BYTES).await?;
                    let name = std::str::from_utf8(&request).context("malformed tool name")?;
                    let name = name.trim();
                    if name.is_empty() {
                        bail!("empty tool name")
                    }
                    let schema = store
                        .describe_tool(name)
                        .ok_or_else(|| anyhow::anyhow!("unknown tool schema: {name}"))?;
                    Ok(schema.into_bytes())
                }
                _ => bail!("malformed recall request"),
            }
        })
        .await;
        match result {
            Ok(Ok(bytes)) if bytes.len() <= max_response => {
                let _ = tokio::time::timeout(
                    IO_TIMEOUT,
                    write_frame(&mut stream, "OK", &bytes, max_response),
                )
                .await;
            }
            Ok(Ok(_)) => {
                let _ = tokio::time::timeout(
                    IO_TIMEOUT,
                    write_frame(
                        &mut stream,
                        "ERR",
                        b"recall response exceeds size limit",
                        MAX_ERROR_BYTES,
                    ),
                )
                .await;
            }
            Ok(Err(error)) => {
                let message = error.to_string();
                let message = &message.as_bytes()[..message.len().min(MAX_ERROR_BYTES)];
                let _ = tokio::time::timeout(
                    IO_TIMEOUT,
                    write_frame(&mut stream, "ERR", message, MAX_ERROR_BYTES),
                )
                .await;
            }
            Err(_) => {
                let _ = tokio::time::timeout(
                    IO_TIMEOUT,
                    write_frame(
                        &mut stream,
                        "ERR",
                        b"recall request timed out",
                        MAX_ERROR_BYTES,
                    ),
                )
                .await;
            }
        }
    }

    pub async fn request_over<S: AsyncRead + AsyncWrite + Unpin>(
        mut stream: S,
        handle: &str,
        max_response: usize,
    ) -> Result<Vec<u8>> {
        tokio::time::timeout(IO_TIMEOUT, async {
            write_frame(&mut stream, "GET", handle.as_bytes(), MAX_HANDLE_BYTES).await?;
            let (status, len) = read_header(&mut stream).await?;
            let max = if status == "ERR" {
                MAX_ERROR_BYTES
            } else {
                max_response
            };
            let body = read_exact_bounded(&mut stream, len, max).await?;
            match status.as_str() {
                "OK" => Ok(body),
                "ERR" if len <= MAX_ERROR_BYTES => bail!("{}", String::from_utf8_lossy(&body)),
                _ => bail!("malformed recall response"),
            }
        })
        .await
        .context("recall request timed out")?
    }

    pub async fn request_query_over<S: AsyncRead + AsyncWrite + Unpin>(
        mut stream: S,
        query: &RecallQuery,
        max_response: usize,
    ) -> Result<RecallQueryResult> {
        let payload = serde_json::to_vec(query).context("failed to encode recall query")?;
        tokio::time::timeout(IO_TIMEOUT, async {
            write_frame(&mut stream, "QUERY", &payload, MAX_QUERY_REQUEST_BYTES).await?;
            let (status, len) = read_header(&mut stream).await?;
            let max = if status == "ERR" {
                MAX_ERROR_BYTES
            } else {
                max_response
            };
            let body = read_exact_bounded(&mut stream, len, max).await?;
            match status.as_str() {
                "OK" => serde_json::from_slice(&body).context("malformed recall query response"),
                "ERR" if len <= MAX_ERROR_BYTES => bail!("{}", String::from_utf8_lossy(&body)),
                _ => bail!("malformed recall response"),
            }
        })
        .await
        .context("recall query timed out")?
    }

    pub async fn request_describe_over<S: AsyncRead + AsyncWrite + Unpin>(
        mut stream: S,
        tool_name: &str,
        max_response: usize,
    ) -> Result<String> {
        tokio::time::timeout(IO_TIMEOUT, async {
            write_frame(
                &mut stream,
                "DESCRIBE",
                tool_name.as_bytes(),
                MAX_DESCRIBE_REQUEST_BYTES,
            )
            .await?;
            let (status, len) = read_header(&mut stream).await?;
            let max = if status == "ERR" {
                MAX_ERROR_BYTES
            } else {
                max_response
            };
            let body = read_exact_bounded(&mut stream, len, max).await?;
            match status.as_str() {
                "OK" => String::from_utf8(body).context("non-UTF-8 tool schema response"),
                "ERR" if len <= MAX_ERROR_BYTES => bail!("{}", String::from_utf8_lossy(&body)),
                _ => bail!("malformed recall response"),
            }
        })
        .await
        .context("recall describe timed out")?
    }
}

#[cfg(all(unix, any(feature = "intercept", feature = "mcp")))]
fn socket_path() -> Result<std::path::PathBuf> {
    Ok(crate::daemon::home_dir()?.join("recall.sock"))
}

#[cfg(any(feature = "intercept", feature = "mcp"))]
fn client_max_response() -> usize {
    llmtrim_core::config::RuntimeConfig::get()
        .first_arrival_recall_max_entry_bytes
        .unwrap_or(DEFAULT_MAX_ENTRY_BYTES)
        .min(MAX_PROTOCOL_RESPONSE_BYTES)
}

#[cfg(all(unix, any(feature = "intercept", feature = "mcp")))]
async fn connect_client() -> Result<tokio::net::UnixStream> {
    let path = socket_path()?;
    tokio::time::timeout(IO_TIMEOUT, tokio::net::UnixStream::connect(&path))
        .await
        .context("recall connect timed out")?
        .with_context(|| format!("recall daemon unavailable at {}", path.display()))
}

#[cfg(windows)]
fn pipe_name() -> Result<String> {
    let user = std::env::var("USERNAME").or_else(|_| std::env::var("USER"))?;
    Ok(format!(r"\\.\pipe\llmtrim-recall-{user}"))
}

#[cfg(all(windows, any(feature = "intercept", feature = "mcp")))]
async fn connect_client() -> Result<tokio::net::windows::named_pipe::NamedPipeClient> {
    use tokio::net::windows::named_pipe::ClientOptions;
    let name = pipe_name()?;
    tokio::time::timeout(IO_TIMEOUT, async {
        loop {
            match ClientOptions::new().open(&name) {
                Ok(pipe) => return Ok(pipe),
                Err(error)
                    if error.kind() == std::io::ErrorKind::NotFound
                        || error.raw_os_error()
                            == Some(windows_sys::Win32::Foundation::ERROR_PIPE_BUSY as i32) =>
                {
                    tokio::time::sleep(Duration::from_millis(20)).await
                }
                Err(error) => return Err(error),
            }
        }
    })
    .await
    .context("recall connect timed out")?
    .map_err(Into::into)
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub async fn request_async(handle: &str) -> Result<Vec<u8>> {
    if !valid_handle(handle) {
        bail!("malformed recall handle")
    }
    let stream = connect_client().await?;
    wire::request_over(stream, handle, client_max_response()).await
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub async fn request_query_async(query: &RecallQuery) -> Result<RecallQueryResult> {
    if !valid_handle(&query.handle) {
        bail!("malformed recall handle")
    }
    let stream = connect_client().await?;
    wire::request_query_over(stream, query, client_max_response()).await
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub async fn request_describe_async(tool_name: &str) -> Result<String> {
    let trimmed = tool_name.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_DESCRIBE_REQUEST_BYTES {
        bail!("malformed tool name")
    }
    let stream = connect_client().await?;
    wire::request_describe_over(stream, trimmed, client_max_response()).await
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub fn request(handle: &str) -> Result<Vec<u8>> {
    if !valid_handle(handle) {
        bail!("malformed recall handle")
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?;
    runtime.block_on(request_async(handle))
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub fn request_query(query: &RecallQuery) -> Result<RecallQueryResult> {
    if !valid_handle(&query.handle) {
        bail!("malformed recall handle")
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?;
    runtime.block_on(request_query_async(query))
}

#[cfg(all(any(unix, windows), any(feature = "intercept", feature = "mcp")))]
pub fn request_describe(tool_name: &str) -> Result<String> {
    let trimmed = tool_name.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_DESCRIBE_REQUEST_BYTES {
        bail!("malformed tool name")
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_io()
        .enable_time()
        .build()?;
    runtime.block_on(request_describe_async(trimmed))
}

#[cfg(all(any(unix, windows), not(any(feature = "intercept", feature = "mcp"))))]
pub fn request(_handle: &str) -> Result<Vec<u8>> {
    bail!("recall requires the interceptor build feature")
}

#[cfg(all(any(unix, windows), not(any(feature = "intercept", feature = "mcp"))))]
pub fn request_query(_query: &RecallQuery) -> Result<RecallQueryResult> {
    bail!("recall requires the interceptor build feature")
}

#[cfg(all(any(unix, windows), not(any(feature = "intercept", feature = "mcp"))))]
pub fn request_describe(_tool_name: &str) -> Result<String> {
    bail!("recall requires the interceptor build feature")
}

#[cfg(not(any(unix, windows)))]
pub fn request(_handle: &str) -> Result<Vec<u8>> {
    bail!("recall is unsupported on this platform")
}

#[cfg(not(any(unix, windows)))]
pub fn request_query(_query: &RecallQuery) -> Result<RecallQueryResult> {
    bail!("recall is unsupported on this platform")
}

#[cfg(not(any(unix, windows)))]
pub fn request_describe(_tool_name: &str) -> Result<String> {
    bail!("recall is unsupported on this platform")
}

#[cfg(all(unix, feature = "intercept"))]
struct SocketOwner(std::path::PathBuf);
#[cfg(all(unix, feature = "intercept"))]
impl Drop for SocketOwner {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(all(unix, feature = "intercept"))]
fn ensure_private_socket_parent(path: &std::path::Path) -> Result<()> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    let parent = path
        .parent()
        .context("recall socket has no parent directory")?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("failed to create {}", parent.display()))?;
    let metadata = std::fs::symlink_metadata(parent)?;
    if !metadata.is_dir()
        || metadata.file_type().is_symlink()
        || metadata.uid() != nix::unistd::geteuid().as_raw()
    {
        bail!("recall socket parent is not a private directory owned by this user")
    }
    if metadata.mode() & 0o077 != 0 {
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
    }
    if std::fs::symlink_metadata(parent)?.mode() & 0o077 != 0 {
        bail!("recall socket parent is accessible by other users")
    }
    Ok(())
}

#[cfg(all(unix, feature = "intercept"))]
pub async fn serve(store: SharedStore) -> Result<()> {
    use std::os::unix::fs::{FileTypeExt, PermissionsExt};
    let path = socket_path()?;
    ensure_private_socket_parent(&path)?;
    if let Ok(metadata) = std::fs::symlink_metadata(&path) {
        if !metadata.file_type().is_socket() {
            bail!("refusing to replace non-socket recall endpoint")
        }
        match tokio::time::timeout(IO_TIMEOUT, tokio::net::UnixStream::connect(&path)).await {
            Ok(Ok(_)) | Err(_) => bail!("recall endpoint is already owned by a running daemon"),
            Ok(Err(error)) if error.kind() == std::io::ErrorKind::ConnectionRefused => {
                std::fs::remove_file(&path)
                    .with_context(|| format!("failed to remove stale {}", path.display()))?
            }
            Ok(Err(error)) => return Err(error).context("failed to probe recall endpoint"),
        }
    }
    let listener = tokio::net::UnixListener::bind(&path)
        .with_context(|| format!("failed to bind {}", path.display()))?;
    let owner = SocketOwner(path.clone());
    if let Err(error) = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)) {
        drop(owner);
        return Err(error.into());
    }
    let max_response = store.limits.max_entry_bytes;
    tokio::spawn(async move {
        let _owner = owner;
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(wire::serve_connection(stream, store.clone(), max_response));
        }
    });
    Ok(())
}

#[cfg(all(windows, feature = "intercept"))]
pub async fn serve(store: SharedStore) -> Result<()> {
    use tokio::net::windows::named_pipe::ServerOptions;
    let name = pipe_name()?;
    let max_response = store.limits.max_entry_bytes;
    tokio::spawn(async move {
        // Tokio's default security descriptor uses the creating user's default DACL; reject
        // remote clients and FIRST_PIPE_INSTANCE prevent network peers and pipe-name takeover.
        let mut first = true;
        loop {
            let pipe = match ServerOptions::new()
                .first_pipe_instance(first)
                .reject_remote_clients(true)
                .create(&name)
            {
                Ok(pipe) => pipe,
                Err(_) => break,
            };
            first = false;
            if pipe.connect().await.is_err() {
                continue;
            }
            tokio::spawn(wire::serve_connection(pipe, store.clone(), max_response));
        }
    });
    Ok(())
}

#[cfg(not(all(any(unix, windows), feature = "intercept")))]
pub async fn serve(_store: SharedStore) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(any(feature = "intercept", feature = "mcp"))]
    use tokio::io::AsyncWriteExt;

    #[test]
    fn exact_bytes_and_multi_use() {
        let s = RecallStore::new(Limits::default());
        let bytes = b"nul\0unicode: \xF0\x9F\xA6\x80".to_vec();
        let h = s.insert(bytes.clone()).unwrap();
        assert!(valid_handle(&h));
        assert_eq!(s.get(&h).unwrap(), bytes);
        assert_eq!(s.get(&h).unwrap(), bytes);
    }

    #[test]
    fn limits_evict_oldest_and_reject_oversized() {
        let s = RecallStore::new(Limits {
            ttl: Duration::from_secs(60),
            max_entries: 2,
            max_bytes: 4,
            max_entry_bytes: 3,
            ..Limits::default()
        });
        let a = s.insert(vec![1]).unwrap();
        let b = s.insert(vec![2]).unwrap();
        let _ = s.insert(vec![3, 4, 5]).unwrap();
        assert!(s.get(&a).is_err());
        assert!(s.get(&b).is_ok());
        assert!(s.insert(vec![0; 4]).is_err());
    }

    #[test]
    fn seen_session_scoped_rerun_is_not_readmitted() {
        let s = RecallStore::new(Limits::default());
        assert!(matches!(
            s.admit("s1", b"raw".to_vec()).unwrap(),
            Admission::Stored(_)
        ));
        assert!(matches!(
            s.admit("s1", b"raw".to_vec()).unwrap(),
            Admission::Seen
        ));
        assert!(matches!(
            s.admit("s2", b"raw".to_vec()).unwrap(),
            Admission::Stored(_)
        ));
    }

    #[test]
    fn rolled_back_admission_can_be_admitted_again() {
        let s = RecallStore::new(Limits::default());
        let Admission::Stored(handle) = s.admit("s1", b"raw".to_vec()).unwrap() else {
            panic!("first result must be stored");
        };
        s.rollback(&handle);
        assert!(s.get(&handle).is_err());
        assert!(matches!(
            s.admit("s1", b"raw".to_vec()).unwrap(),
            Admission::Stored(_)
        ));
    }

    #[test]
    fn malformed_and_unknown_fail() {
        let s = RecallStore::new(Limits::default());
        assert!(s.get("bad").is_err());
        assert!(s.get(&format!("r_{}", "A".repeat(43))).is_err());
    }

    #[test]
    fn immediate_expiry() {
        let s = RecallStore::new(Limits {
            ttl: Duration::ZERO,
            ..Limits::default()
        });
        let h = s.insert(vec![1]).unwrap();
        assert!(s.get(&h).is_err());
    }

    #[test]
    fn handles_are_256_bit_and_rerun_fingerprint_outlives_evicted_entry() {
        let s = RecallStore::new(Limits {
            ttl: Duration::from_secs(60),
            max_entries: 4,
            max_bytes: 100,
            max_entry_bytes: 25,
            ..Limits::default()
        });
        let Admission::Stored(h1) = s.admit("sess", vec![b'a'; 20]).unwrap() else {
            panic!("expected Stored");
        };
        // 256-bit CSPRNG handle: "r_" + 43 URL-safe base64 chars (no padding).
        assert_eq!(h1.len(), 45);
        assert!(valid_handle(&h1));
        assert_eq!(URL_SAFE_NO_PAD.decode(&h1[2..]).unwrap().len(), 32);

        // Evict h1 by admitting another entry for the same session exceeding its 25% cap (25 bytes).
        let Admission::Stored(h2) = s.admit("sess", vec![b'b'; 20]).unwrap() else {
            panic!("expected Stored");
        };
        assert!(s.get(&h1).is_err());
        assert!(s.get(&h2).is_ok());

        // Fingerprint must outlive the evicted raw entry for 2x TTL to prevent compression loops.
        assert!(matches!(
            s.admit("sess", vec![b'a'; 20]).unwrap(),
            Admission::Seen
        ));
    }

    #[test]
    fn lazy_indexing_and_slice_grep_bm25_queries() {
        let s = RecallStore::new(Limits {
            max_slice_lines: 50,
            ..Limits::default()
        });
        let mut lines = Vec::new();
        for i in 1..=100 {
            if i == 70 {
                lines.push("ERROR postgres connection timeout on primary shard".to_string());
            } else if i == 71 {
                lines.push("ERROR postgres connection retry failed timeout".to_string());
            } else if i == 10 {
                lines.push("WARN minor timeout in healthcheck".to_string());
            } else {
                lines.push(format!("line {i}: routine log entry payload"));
            }
        }
        let body = lines.join("\n").into_bytes();
        let Admission::Stored(handle) = s
            .admit_with_meta("s1", body, Some("cargo test".to_string()))
            .unwrap()
        else {
            panic!("expected Stored");
        };

        // Zero indexing work during admit or raw get.
        assert!(!s.is_indexed(&handle));
        let _ = s.get(&handle).unwrap();
        assert!(!s.is_indexed(&handle));

        // First query triggers lazy OnceLock indexing.
        let slice = s
            .query(&RecallQuery {
                handle: handle.clone(),
                lines: Some((69, 72)),
                grep: None,
                query: None,
                max_lines: None,
            })
            .unwrap();
        assert!(s.is_indexed(&handle));
        assert!(!slice.expired);
        assert_eq!(slice.total_lines, 100);
        assert_eq!(slice.returned_lines, 4);
        assert_eq!(slice.ranges, vec![(69, 72)]);
        assert_eq!(slice.target_hint.as_deref(), Some("cargo test"));
        assert!(slice.text.contains("postgres connection timeout"));
        assert!(!slice.truncated);

        // Regex grep query.
        let grep = s
            .query(&RecallQuery {
                handle: handle.clone(),
                lines: None,
                grep: Some(r"ERROR postgres .*timeout".to_string()),
                query: None,
                max_lines: None,
            })
            .unwrap();
        assert_eq!(grep.returned_lines, 2);
        assert_eq!(grep.ranges, vec![(70, 71)]);
        assert!(grep.text.contains("70: ERROR postgres connection timeout"));
        assert!(grep.text.contains("71: ERROR postgres connection retry"));

        // BM25 ranking over 32-line chunks: chunk 3 (lines 65-96) must rank ahead of chunk 1 (1-32).
        let bm25 = s
            .query(&RecallQuery {
                handle: handle.clone(),
                lines: None,
                grep: None,
                query: Some("postgres connection timeout".to_string()),
                max_lines: Some(40),
            })
            .unwrap();
        assert_eq!(bm25.ranges[0], (65, 96));
        assert_eq!(bm25.returned_lines, 40);
        assert!(bm25.truncated);
        assert!(bm25.text.contains("postgres connection timeout on primary shard"));

        // max_lines is clamped to Limits::max_slice_lines (50).
        let clamped = s
            .query(&RecallQuery {
                handle,
                lines: Some((1, 100)),
                grep: None,
                query: None,
                max_lines: Some(999),
            })
            .unwrap();
        assert_eq!(clamped.returned_lines, 50);
        assert_eq!(clamped.ranges, vec![(1, 50)]);
        assert!(clamped.truncated);
    }

    #[test]
    fn expired_and_unknown_query_returns_structured_hint() {
        let s = RecallStore::new(Limits {
            ttl: Duration::ZERO,
            ..Limits::default()
        });
        let Admission::Stored(expired_handle) = s
            .admit_with_meta("s1", b"hello\nworld".to_vec(), Some("git diff".to_string()))
            .unwrap()
        else {
            panic!("expected Stored");
        };

        let expired_res = s
            .query(&RecallQuery {
                handle: expired_handle.clone(),
                lines: None,
                grep: None,
                query: None,
                max_lines: None,
            })
            .unwrap();
        assert!(expired_res.expired);
        assert_eq!(expired_res.returned_lines, 0);
        let hint = expired_res.hint.as_deref().unwrap();
        assert!(hint.contains("[llmtrim:recall_expired"));
        assert!(hint.contains(&format!("handle={expired_handle}")));
        assert!(hint.contains("target=git diff"));

        let unknown_handle = format!("r_{}", "B".repeat(43));
        let unknown_res = s
            .query(&RecallQuery {
                handle: unknown_handle.clone(),
                lines: None,
                grep: None,
                query: None,
                max_lines: None,
            })
            .unwrap();
        assert!(unknown_res.expired);
        assert!(
            unknown_res
                .hint
                .as_deref()
                .unwrap()
                .contains(&format!("[llmtrim:recall_expired handle={unknown_handle}"))
        );
    }

    #[test]
    fn fair_share_pinning_and_global_pin_cap() {
        let s = RecallStore::new(Limits {
            ttl: Duration::from_secs(600),
            max_entries: 64,
            max_bytes: 1000,
            max_entry_bytes: 250,
            pin_window: Duration::from_secs(1800),
            active_pin_max_ratio: 0.75,  // 750 bytes global cap
            session_pin_max_ratio: 0.25, // 250 bytes per-session cap
            max_slice_lines: 200,
        });

        // Session A fills its 25% cap (2 x 125 = 250), then admits a 3rd entry:
        // its own oldest entry (a1) is evicted while A stays capped at 250.
        let Admission::Stored(a1) = s.admit("sess-a", vec![1; 125]).unwrap() else {
            panic!("expected Stored");
        };
        let Admission::Stored(a2) = s.admit("sess-a", vec![2; 125]).unwrap() else {
            panic!("expected Stored");
        };
        let Admission::Stored(a3) = s.admit("sess-a", vec![3; 125]).unwrap() else {
            panic!("expected Stored");
        };
        assert!(s.get(&a1).is_err());
        assert!(s.get(&a2).is_ok());
        assert!(s.get(&a3).is_ok());

        // Session B admits cleanly up to its 25% cap without A starving B or B evicting A.
        let Admission::Stored(b1) = s.admit("sess-b", vec![4; 250]).unwrap() else {
            panic!("expected Stored");
        };
        assert!(s.get(&a2).is_ok());
        assert!(s.get(&a3).is_ok());
        assert!(s.get(&b1).is_ok());

        // Session C fills the remaining 25% up to the 75% global active-pin cap (750 bytes).
        let Admission::Stored(c1) = s.admit("sess-c", vec![5; 250]).unwrap() else {
            panic!("expected Stored");
        };
        assert!(s.get(&c1).is_ok());

        // Refresh active pins via touch_pinned.
        s.touch_pinned(&[a2.clone(), a3.clone(), b1.clone(), c1.clone()]);

        // Session D must be rejected cleanly rather than evicting any active-pinned handles.
        assert!(s.admit("sess-d", vec![6; 100]).is_err());
        assert!(s.get(&a2).is_ok());
        assert!(s.get(&a3).is_ok());
        assert!(s.get(&b1).is_ok());
        assert!(s.get(&c1).is_ok());

        // Meanwhile, Session A rotating within its own fair share still works cleanly.
        let Admission::Stored(a4) = s.admit("sess-a", vec![7; 125]).unwrap() else {
            panic!("expected Stored");
        };
        assert!(s.get(&a2).is_err());
        assert!(s.get(&a3).is_ok());
        assert!(s.get(&a4).is_ok());
        assert!(s.get(&b1).is_ok());
        assert!(s.get(&c1).is_ok());
    }

    #[test]
    fn tool_schema_store_registers_describes_and_bounds() {
        let s = RecallStore::new(Limits::default());
        s.register_tool_schemas(vec![
            ("bash".to_string(), r#"{"name":"bash","params":{}}"#.to_string()),
            (
                "hash123:read_file".to_string(),
                r#"{"name":"read_file","params":{"path":"string"}}"#.to_string(),
            ),
        ]);
        assert_eq!(
            s.describe_tool("bash").as_deref(),
            Some(r#"{"name":"bash","params":{}}"#)
        );
        assert_eq!(
            s.describe_tool("hash123:read_file").as_deref(),
            Some(r#"{"name":"read_file","params":{"path":"string"}}"#)
        );
        assert_eq!(
            s.describe_tool("read_file").as_deref(),
            Some(r#"{"name":"read_file","params":{"path":"string"}}"#)
        );
        assert!(s.describe_tool("missing").is_none());

        // Verify bounded cap evicts oldest-registered tool schema.
        let mut bounded = ToolSchemaStore::new(2);
        bounded.register(vec![
            ("t1".to_string(), "s1".to_string()),
            ("t2".to_string(), "s2".to_string()),
            ("t3".to_string(), "s3".to_string()),
        ]);
        assert!(bounded.describe("t1").is_none());
        assert_eq!(bounded.describe("t2").as_deref(), Some("s2"));
        assert_eq!(bounded.describe("t3").as_deref(), Some("s3"));
    }

    #[test]
    fn pin_window_expiry_demotes_to_cold_lru() {
        let s = RecallStore::new(Limits {
            ttl: Duration::from_secs(600),
            max_entries: 16,
            max_bytes: 400,
            max_entry_bytes: 100,
            pin_window: Duration::from_millis(15),
            active_pin_max_ratio: 0.75,  // 300 bytes
            session_pin_max_ratio: 0.25, // 100 bytes
            max_slice_lines: 200,
        });
        let Admission::Stored(a) = s.admit("sess-a", vec![1; 100]).unwrap() else {
            panic!("expected Stored");
        };
        let Admission::Stored(b) = s.admit("sess-b", vec![2; 100]).unwrap() else {
            panic!("expected Stored");
        };
        let Admission::Stored(c) = s.admit("sess-c", vec![3; 100]).unwrap() else {
            panic!("expected Stored");
        };
        // Global 75% pin cap (300/400) blocks sess-d while a/b/c are active-pinned.
        assert!(s.admit("sess-d", vec![4; 100]).is_err());

        // Wait past pin_window so a/b/c transition to Cold Tier; touch b and c to re-pin them.
        std::thread::sleep(Duration::from_millis(25));
        s.touch_pinned(&[b.clone(), c.clone()]);

        // Now a is Cold Tier (active-pinned is 200 < 300), so sess-d admits cleanly;
        // once store reaches capacity, Cold entry `a` is evicted while pinned `b`/`c` survive.
        let Admission::Stored(d) = s.admit("sess-d", vec![4; 100]).unwrap() else {
            panic!("expected Stored");
        };
        let _cold = s.insert(vec![5; 100]).unwrap();
        assert!(s.get(&a).is_err());
        assert!(s.get(&b).is_ok());
        assert!(s.get(&c).is_ok());
        assert!(s.get(&d).is_ok());
    }

    #[test]
    fn from_runtime_defaults_to_v1_1_256_mib_budget() {
        let cfg = llmtrim_core::config::RuntimeConfig::default();
        let store = from_runtime(&cfg);
        assert_eq!(store.limits.max_bytes, DEFAULT_V1_1_MAX_BYTES);
        assert_eq!(Limits::default().max_bytes, DEFAULT_MAX_BYTES);
    }

    #[cfg(any(feature = "intercept", feature = "mcp"))]
    #[tokio::test]
    async fn framed_response_preserves_err_prefix_nul_and_unicode() {
        let payload = b"ERR \0unicode: \xF0\x9F\xA6\x80".to_vec();
        let (mut client, mut server) = tokio::io::duplex(256);
        let handle = format!("r_{}", "A".repeat(43));
        let expected = payload.clone();
        let peer = tokio::spawn(async move {
            let (verb, len) = wire::read_header(&mut server).await.unwrap();
            assert_eq!(verb, "GET");
            let _ = wire::read_exact_bounded(&mut server, len, MAX_HANDLE_BYTES)
                .await
                .unwrap();
            wire::write_frame(&mut server, "OK", &expected, 128)
                .await
                .unwrap();
        });
        assert_eq!(
            wire::request_over(&mut client, &handle, 128).await.unwrap(),
            payload
        );
        peer.await.unwrap();
    }

    #[cfg(any(feature = "intercept", feature = "mcp"))]
    #[tokio::test]
    async fn protocol_rejects_overlong_headers_and_payloads() {
        let (mut writer, mut reader) = tokio::io::duplex(256);
        let peer = tokio::spawn(async move {
            writer
                .write_all(&[b'x'; MAX_HEADER_BYTES + 1])
                .await
                .unwrap();
            writer.write_all(b"\n").await.unwrap();
        });
        assert!(wire::read_header(&mut reader).await.is_err());
        peer.await.unwrap();
        let (mut writer, _reader) = tokio::io::duplex(256);
        assert!(
            wire::write_frame(&mut writer, "OK", &[0; 129], 128)
                .await
                .is_err()
        );
    }

    #[cfg(any(feature = "intercept", feature = "mcp"))]
    #[tokio::test]
    async fn wire_query_and_describe_roundtrip_over_duplex() {
        let store = Arc::new(RecallStore::new(Limits::default()));
        let Admission::Stored(handle) = store
            .admit_with_meta(
                "s1",
                b"alpha line\nbeta target match\ngamma line".to_vec(),
                Some("grep logs".to_string()),
            )
            .unwrap()
        else {
            panic!("expected Stored");
        };
        store.register_tool_schemas(vec![(
            "search_docs".to_string(),
            r#"{"name":"search_docs","input_schema":{"type":"object"}}"#.to_string(),
        )]);

        // QUERY round-trip
        let (client, server) = tokio::io::duplex(4096);
        let server_task = tokio::spawn(wire::serve_connection(
            server,
            store.clone(),
            DEFAULT_MAX_ENTRY_BYTES,
        ));
        let query = RecallQuery {
            handle: handle.clone(),
            lines: None,
            grep: Some("target match".to_string()),
            query: None,
            max_lines: Some(10),
        };
        let res = wire::request_query_over(client, &query, DEFAULT_MAX_ENTRY_BYTES)
            .await
            .unwrap();
        server_task.await.unwrap();
        assert!(!res.expired);
        assert_eq!(res.total_lines, 3);
        assert_eq!(res.returned_lines, 1);
        assert_eq!(res.ranges, vec![(2, 2)]);
        assert!(res.text.contains("beta target match"));

        // DESCRIBE round-trip (hit)
        let (client, server) = tokio::io::duplex(4096);
        let server_task = tokio::spawn(wire::serve_connection(
            server,
            store.clone(),
            DEFAULT_MAX_ENTRY_BYTES,
        ));
        let schema = wire::request_describe_over(client, "search_docs", DEFAULT_MAX_ENTRY_BYTES)
            .await
            .unwrap();
        server_task.await.unwrap();
        assert_eq!(
            schema,
            r#"{"name":"search_docs","input_schema":{"type":"object"}}"#
        );

        // DESCRIBE round-trip (miss -> ERR)
        let (client, server) = tokio::io::duplex(4096);
        let server_task = tokio::spawn(wire::serve_connection(
            server,
            store.clone(),
            DEFAULT_MAX_ENTRY_BYTES,
        ));
        let err = wire::request_describe_over(client, "nonexistent", DEFAULT_MAX_ENTRY_BYTES)
            .await
            .unwrap_err();
        server_task.await.unwrap();
        assert!(err.to_string().contains("unknown tool schema"));

        // Bounded length enforcement on oversized QUERY request frame
        let (mut client, server) = tokio::io::duplex(4096);
        let server_task = tokio::spawn(wire::serve_connection(
            server,
            store.clone(),
            DEFAULT_MAX_ENTRY_BYTES,
        ));
        let oversized_len = MAX_QUERY_REQUEST_BYTES + 1;
        client
            .write_all(format!("QUERY {oversized_len}\n").as_bytes())
            .await
            .unwrap();
        client.flush().await.unwrap();
        let (status, len) = wire::read_header(&mut client).await.unwrap();
        assert_eq!(status, "ERR");
        let msg = wire::read_exact_bounded(&mut client, len, MAX_ERROR_BYTES)
            .await
            .unwrap();
        server_task.await.unwrap();
        assert!(String::from_utf8_lossy(&msg).contains("exceeds size limit"));
    }

    #[cfg(all(unix, feature = "intercept"))]
    #[test]
    fn private_parent_is_created_and_restricted() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("llmtrim-recall-test-{}", std::process::id()));
        let path = dir.join("recall.sock");
        ensure_private_socket_parent(&path).unwrap();
        assert_eq!(
            std::fs::metadata(&dir).unwrap().permissions().mode() & 0o077,
            0
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}
