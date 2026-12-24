//! kestrel-grammar: DFA-based token selection and validation.
//! # Purpose
//! Deterministic finite automata for constrained token generation and grammar-aided decoding.

use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFAState {
    pub id: usize,
    pub is_final: bool,
    pub output: Option<String>,
    pub transitions: HashMap<u8, usize>,
}

impl DFAState {
    #[must_use]
    pub fn new(id: usize, is_final: bool, output: Option<String>) -> Self {
        DFAState {
            id,
            is_final,
            output,
            transitions: HashMap::new(),
        }
    }

    pub fn add_transition(&mut self, symbol: u8, target: usize) {
        self.transitions.insert(symbol, target);
    }

    #[must_use]
    pub fn get_transition(&self, symbol: u8) -> Option<usize> {
        self.transitions.get(&symbol).copied()
    }

    #[must_use]
    pub fn is_accepting(&self) -> bool {
        self.is_final
    }

    #[must_use]
    pub fn get_output(&self) -> Option<&str> {
        self.output.as_deref()
    }
}

#[derive(Debug, Clone)]
pub struct DFA {
    start_state: usize,
    states: HashMap<usize, DFAState>,
    current_state: usize,
}

impl Default for DFA {
    fn default() -> Self {
        Self::new()
    }
}

impl DFA {
    /// Create a DFA holding only the (non-final) start state 0.
    #[must_use]
    pub fn new() -> Self {
        let mut states = HashMap::new();
        states.insert(0, DFAState::new(0, false, None));
        DFA {
            start_state: 0,
            states,
            current_state: 0,
        }
    }

    /// Add (or replace) a state. Acceptance is read from the state itself,
    /// so replacing a final state can no longer leave a stale accept flag
    /// (the previous `has_final_state` cache reported accepting at the
    /// start state whenever *any* state was final).
    pub fn add_state(&mut self, state: DFAState) {
        self.states.insert(state.id, state);
    }

    /// Advance the cursor on `symbol`. Returns `false` (cursor unchanged)
    /// when no transition exists.
    pub fn transition(&mut self, symbol: u8) -> bool {
        let Some(state) = self.states.get(&self.current_state) else {
            return false;
        };
        match state.get_transition(symbol) {
            Some(target) => {
                self.current_state = target;
                true
            }
            None => false,
        }
    }

    /// Whether the *current* state is final.
    #[must_use]
    pub fn is_accepting(&self) -> bool {
        self.states
            .get(&self.current_state)
            .is_some_and(|s| s.is_final)
    }

    /// Output attached to the current state, if any.
    #[must_use]
    pub fn get_output(&self) -> Option<&str> {
        self.states
            .get(&self.current_state)
            .and_then(|s| s.get_output())
    }

    /// Return the cursor to the start state.
    pub fn reset(&mut self) {
        self.current_state = self.start_state;
    }

    /// Simulate `input` from the start state with a local cursor (no clone
    /// of the whole automaton per call). Returns the end state, or `None`
    /// as soon as a symbol has no transition.
    fn walk(&self, input: &[u8]) -> Option<usize> {
        let mut cursor = self.start_state;
        for &symbol in input {
            cursor = self.states.get(&cursor)?.get_transition(symbol)?;
        }
        Some(cursor)
    }

    /// Whether `input` leads from the start state to a final state without
    /// a missing transition. (Previously the clone-and-transition result
    /// was discarded per symbol, so `b"ba"` accepted on a DFA with only an
    /// `a` edge.)
    #[must_use]
    pub fn accepts(&self, input: &[u8]) -> bool {
        self.walk(input)
            .and_then(|end| self.states.get(&end))
            .is_some_and(|s| s.is_final)
    }

    /// Output of the end state for `input`, but only when the walk succeeds
    /// *and* ends in a final state; otherwise `None`.
    #[must_use]
    pub fn simulate_output(&self, input: &[u8]) -> Option<&str> {
        let end = self.walk(input)?;
        let state = self.states.get(&end)?;
        if state.is_final {
            state.get_output()
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub enum DFAError {
    InvalidTransition(String),
    StateNotFound(usize),
    NonAcceptingState,
}

impl std::fmt::Display for DFAError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DFAError::InvalidTransition(msg) => write!(f, "Invalid DFA transition: {msg}"),
            DFAError::StateNotFound(id) => write!(f, "DFA state not found: {id}"),
            DFAError::NonAcceptingState => write!(f, "Input did not lead to an accepting state"),
        }
    }
}

impl std::error::Error for DFAError {}

#[derive(Debug, Clone)]
pub struct GrammarRule {
    pub name: String,
    pub dfa: DFA,
    pub active: bool,
}

impl GrammarRule {
    #[must_use]
    pub fn new(name: String, dfa: DFA) -> Self {
        GrammarRule {
            name,
            dfa,
            active: true,
        }
    }

    /// Simulate `input` and return the accepting end state's output.
    /// Returns `None` when inactive, when any transition is missing, or
    /// when the end state is not final. (Previously this discarded the
    /// simulation result and always returned the start state's output.)
    #[must_use]
    pub fn apply(&self, input: &[u8]) -> Option<&str> {
        if self.active {
            self.dfa.simulate_output(input)
        } else {
            None
        }
    }

    pub fn set_active(&mut self, active: bool) {
        self.active = active;
    }
}

// ===========================================================================
// Token-level DFA (§9): flat tables over token ids, bitmask rows over the
// vocabulary, allowed-token lists below the 4096 threshold, LRU mask cache.
// ===========================================================================

/// Errors from the token-DFA compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarError {
    Parse(String),
    UnknownChar(char),
}

impl core::fmt::Display for GrammarError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            GrammarError::Parse(m) => write!(f, "grammar parse: {m}"),
            GrammarError::UnknownChar(c) => write!(f, "char {c:?} has no token id"),
        }
    }
}

impl std::error::Error for GrammarError {}

/// Mask representation chosen per §9: bitset row when the allowed set is
/// large, explicit list below 4096 tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MaskChoice {
    Row(Vec<u64>),
    List(Vec<u32>),
}

/// Deterministic automaton over u32 token ids with flat transition tables.
#[derive(Debug, Clone)]
pub struct TokenDfa {
    vocab: usize,
    start: usize,
    /// Per-state `(token, next)` sorted by token.
    transitions: Vec<Vec<(u32, usize)>>,
    accepting: Vec<bool>,
    outputs: Vec<Option<String>>,
}

impl TokenDfa {
    /// Empty DFA over `vocab` tokens with only the start state (id 0).
    #[must_use]
    pub fn new(vocab: usize) -> Self {
        Self {
            vocab,
            start: 0,
            transitions: vec![Vec::new()],
            accepting: vec![false],
            outputs: vec![None],
        }
    }

    /// Grow state vectors so `id` exists.
    pub fn ensure_state(&mut self, id: usize) {
        while self.transitions.len() <= id {
            self.transitions.push(Vec::new());
            self.accepting.push(false);
            self.outputs.push(None);
        }
    }

    /// Set the start state.
    pub fn set_start(&mut self, id: usize) {
        self.ensure_state(id);
        self.start = id;
    }

    #[must_use]
    pub fn start_state(&self) -> usize {
        self.start
    }

    /// Number of states.
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.transitions.len()
    }

    /// Vocabulary size used for mask rows.
    #[must_use]
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    /// Add/replace a transition.
    pub fn add_transition(&mut self, from: usize, token: u32, to: usize) {
        self.ensure_state(from);
        self.ensure_state(to);
        let row = &mut self.transitions[from];
        if let Some(slot) = row.iter_mut().find(|(t, _)| *t == token) {
            slot.1 = to;
            return;
        }
        let at = row.partition_point(|(t, _)| *t < token);
        row.insert(at, (token, to));
    }

    /// Mark a state accepting, optionally with output text.
    pub fn set_accepting(&mut self, state: usize, output: Option<String>) {
        self.ensure_state(state);
        self.accepting[state] = true;
        self.outputs[state] = output;
    }

    /// Next state on `token`, if any.
    #[must_use]
    pub fn step(&self, state: usize, token: u32) -> Option<usize> {
        self.transitions
            .get(state)?
            .iter()
            .find(|(t, _)| *t == token)
            .map(|&(_, n)| n)
    }

    #[must_use]
    pub fn is_accepting(&self, state: usize) -> bool {
        self.accepting.get(state).copied().unwrap_or(false)
    }

    /// Output text attached to a state, if any.
    #[must_use]
    pub fn output(&self, state: usize) -> Option<&str> {
        self.outputs.get(state).and_then(|o| o.as_deref())
    }

    /// Sorted allowed tokens from `state`.
    #[must_use]
    pub fn allowed_tokens(&self, state: usize) -> Vec<u32> {
        self.transitions
            .get(state)
            .map_or_else(Vec::new, |row| row.iter().map(|(t, _)| *t).collect())
    }

    /// The single allowed token, when the choice is forced.
    #[must_use]
    pub fn forced_token(&self, state: usize) -> Option<u32> {
        let row = self.transitions.get(state)?;
        match row.as_slice() {
            [(t, _)] => Some(*t),
            _ => None,
        }
    }

    /// Bitset row over the vocabulary (`(vocab+63)/64` words).
    #[must_use]
    pub fn mask_row(&self, state: usize) -> Vec<u64> {
        let mut row = vec![0u64; self.vocab.div_ceil(64)];
        for token in self.allowed_tokens(state) {
            let w = token as usize / 64;
            if w < row.len() {
                row[w] |= 1u64 << (token % 64);
            }
        }
        row
    }

    /// List below 4096 allowed tokens, row otherwise (§9).
    #[must_use]
    pub fn mask_choice(&self, state: usize) -> MaskChoice {
        let allowed = self.allowed_tokens(state);
        if allowed.len() < 4096 {
            MaskChoice::List(allowed)
        } else {
            MaskChoice::Row(self.mask_row(state))
        }
    }

    /// Walk `tokens` from the start state; end state on success.
    #[must_use]
    pub fn simulate(&self, tokens: &[u32]) -> Option<usize> {
        let mut cur = self.start;
        for &t in tokens {
            cur = self.step(cur, t)?;
        }
        Some(cur)
    }

    /// Whether `tokens` drive the automaton to an accepting state.
    #[must_use]
    pub fn accepts(&self, tokens: &[u32]) -> bool {
        self.simulate(tokens).is_some_and(|s| self.is_accepting(s))
    }

    /// Flat `(from, token, to)` table dump for GPU upload.
    #[must_use]
    pub fn flat_transitions(&self) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for (from, row) in self.transitions.iter().enumerate() {
            let from = u32::try_from(from).unwrap_or(u32::MAX);
            for &(token, to) in row {
                let to = u32::try_from(to).unwrap_or(u32::MAX);
                out.push((from, token, to));
            }
        }
        out
    }
}

/// Accept exactly one token sequence.
#[must_use]
pub fn compile_literal_tokens(vocab: usize, tokens: &[u32]) -> TokenDfa {
    let mut dfa = TokenDfa::new(vocab);
    for (i, &t) in tokens.iter().enumerate() {
        dfa.add_transition(i, t, i + 1);
    }
    dfa.set_accepting(tokens.len(), None);
    dfa
}

/// LRU cache of mask rows, default capacity 128 (§9).
#[derive(Debug)]
pub struct MaskCache {
    cap: usize,
    rows: Vec<(usize, Vec<u64>)>, // front = least recently used
}

impl Default for MaskCache {
    fn default() -> Self {
        Self::new(128)
    }
}

impl MaskCache {
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            rows: Vec::new(),
        }
    }

    /// Cached rows currently held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Row for `state`, computing + caching on miss (LRU eviction).
    ///
    /// # Panics
    /// Panics only if the cache invariant breaks (a row is always pushed
    /// before the final lookup below, so the `unwrap` cannot fire).
    pub fn row_for(&mut self, dfa: &TokenDfa, state: usize) -> &[u64] {
        if let Some(at) = self.rows.iter().position(|(s, _)| *s == state) {
            let entry = self.rows.remove(at);
            self.rows.push(entry);
        } else {
            let row = dfa.mask_row(state);
            self.rows.push((state, row));
            if self.rows.len() > self.cap {
                self.rows.remove(0);
            }
        }
        &self.rows.last().unwrap().1
    }
}

// ---------- Regex-subset compiler (Thompson NFA → subset-construction DFA) ----------

struct Nfa {
    eps: Vec<Vec<usize>>,
    trans: Vec<Vec<(u32, usize)>>,
}

impl Nfa {
    fn new_state(&mut self) -> usize {
        self.eps.push(Vec::new());
        self.trans.push(Vec::new());
        self.eps.len() - 1
    }
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    vocab: usize,
    lookup: &'a dyn Fn(char) -> Option<u32>,
    nfa: Nfa,
}

impl Parser<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn atom(&mut self) -> Result<(usize, usize), GrammarError> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let inner = self.alternation()?;
                if self.peek() != Some(')') {
                    return Err(GrammarError::Parse("expected ')'".to_string()));
                }
                self.pos += 1;
                Ok(inner)
            }
            Some('<') => {
                self.pos += 1;
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.pos += 1;
                }
                if start == self.pos || self.peek() != Some('>') {
                    return Err(GrammarError::Parse("bad <id> atom".to_string()));
                }
                let text: String = self.chars[start..self.pos].iter().collect();
                let id: u32 = text
                    .parse()
                    .map_err(|_| GrammarError::Parse("bad token id".to_string()))?;
                self.pos += 1;
                if usize::try_from(id).unwrap_or(usize::MAX) >= self.vocab {
                    return Err(GrammarError::Parse(format!("token id {id} outside vocab")));
                }
                let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
                self.nfa.trans[a].push((id, b));
                Ok((a, b))
            }
            Some('\\') => {
                self.pos += 1;
                let c = self
                    .peek()
                    .ok_or_else(|| GrammarError::Parse("trailing escape".to_string()))?;
                self.pos += 1;
                self.char_atom(c)
            }
            Some(c) if !"()|*+?".contains(c) => {
                self.pos += 1;
                self.char_atom(c)
            }
            other => Err(GrammarError::Parse(format!("unexpected {other:?}"))),
        }
    }

    fn char_atom(&mut self, c: char) -> Result<(usize, usize), GrammarError> {
        let id = (self.lookup)(c).ok_or(GrammarError::UnknownChar(c))?;
        let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
        self.nfa.trans[a].push((id, b));
        Ok((a, b))
    }

    fn concat(&mut self) -> Result<(usize, usize), GrammarError> {
        let mut cur: Option<(usize, usize)> = None;
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let piece = self.repeated()?;
            cur = Some(match cur {
                None => piece,
                Some((s, e)) => {
                    self.nfa.eps[e].push(piece.0);
                    (s, piece.1)
                }
            });
        }
        if let Some(v) = cur {
            Ok(v)
        } else {
            let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
            self.nfa.eps[a].push(b);
            Ok((a, b))
        }
    }

    fn repeated(&mut self) -> Result<(usize, usize), GrammarError> {
        let (s, e) = self.atom()?;
        match self.peek() {
            Some('*') => {
                self.pos += 1;
                let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
                self.nfa.eps[a].push(s);
                self.nfa.eps[a].push(b);
                self.nfa.eps[e].push(s);
                self.nfa.eps[e].push(b);
                Ok((a, b))
            }
            Some('+') => {
                self.pos += 1;
                let b = self.nfa.new_state();
                self.nfa.eps[e].push(s);
                self.nfa.eps[e].push(b);
                Ok((s, b))
            }
            Some('?') => {
                self.pos += 1;
                let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
                self.nfa.eps[a].push(s);
                self.nfa.eps[a].push(b);
                self.nfa.eps[e].push(b);
                Ok((a, b))
            }
            _ => Ok((s, e)),
        }
    }

    fn alternation(&mut self) -> Result<(usize, usize), GrammarError> {
        let mut cur = self.concat()?;
        while self.peek() == Some('|') {
            self.pos += 1;
            let rhs = self.concat()?;
            let (a, b) = (self.nfa.new_state(), self.nfa.new_state());
            self.nfa.eps[a].push(cur.0);
            self.nfa.eps[a].push(rhs.0);
            self.nfa.eps[cur.1].push(b);
            self.nfa.eps[rhs.1].push(b);
            cur = (a, b);
        }
        Ok(cur)
    }
}

fn closure(nfa: &Nfa, seeds: &[usize]) -> std::collections::BTreeSet<usize> {
    let mut set: std::collections::BTreeSet<usize> = seeds.iter().copied().collect();
    let mut stack: Vec<usize> = seeds.to_vec();
    while let Some(s) = stack.pop() {
        for &n in &nfa.eps[s] {
            if set.insert(n) {
                stack.push(n);
            }
        }
    }
    set
}

/// Compile a regex-subset pattern over token ids to a flat [`TokenDfa`].
///
/// Syntax: concatenation, `|` alternation, `*`/`+`/`?` postfix, `(...)`
/// groups, `<id>` token-id atoms, single-char atoms resolved through
/// `char_token`, and `\x` literal escapes. This is the flat-table
/// compiler lane of §9; full JSON-Schema compilation is layered on the
/// same NFA/DFA machinery by callers building literal token sequences.
///
/// # Errors
/// [`GrammarError::Parse`] on syntax errors / out-of-vocab ids,
/// [`GrammarError::UnknownChar`] when `char_token` misses.
pub fn compile_regex_subset(
    pattern: &str,
    vocab: usize,
    char_token: &dyn Fn(char) -> Option<u32>,
) -> Result<TokenDfa, GrammarError> {
    let mut parser = Parser {
        chars: pattern.chars().collect(),
        pos: 0,
        vocab,
        lookup: char_token,
        nfa: Nfa {
            eps: Vec::new(),
            trans: Vec::new(),
        },
    };
    let (start, accept) = parser.alternation()?;
    if parser.pos != parser.chars.len() {
        return Err(GrammarError::Parse("trailing input".to_string()));
    }
    let nfa = &parser.nfa;
    // Subset construction.
    let mut dfa = TokenDfa::new(vocab);
    let start_set = closure(nfa, &[start]);
    let mut ids: std::collections::HashMap<std::collections::BTreeSet<usize>, usize> =
        std::collections::HashMap::new();
    let mut queue: Vec<std::collections::BTreeSet<usize>> = vec![start_set.clone()];
    ids.insert(start_set, 0);
    dfa.set_start(0);
    let mut head = 0usize;
    while head < queue.len() {
        let set = queue[head].clone();
        let here = head;
        head += 1;
        if set.contains(&accept) {
            dfa.set_accepting(here, None);
        }
        let mut by_token: std::collections::BTreeMap<u32, Vec<usize>> =
            std::collections::BTreeMap::new();
        for &s in &set {
            for &(tok, to) in &nfa.trans[s] {
                by_token.entry(tok).or_default().push(to);
            }
        }
        for (tok, targets) in by_token {
            let next_set = closure(nfa, &targets);
            let next_id = if let Some(&id) = ids.get(&next_set) {
                id
            } else {
                let id = queue.len();
                ids.insert(next_set.clone(), id);
                queue.push(next_set);
                id
            };
            dfa.add_transition(here, tok, next_id);
        }
    }
    Ok(dfa)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dfa_a_to_final() -> DFA {
        let mut dfa = DFA::new();
        let mut start = DFAState::new(0, false, Some("START".to_string()));
        start.add_transition(b'a', 1);
        dfa.add_state(start);
        dfa.add_state(DFAState::new(1, true, Some("FINAL".to_string())));
        dfa
    }

    #[test]
    fn accepts_only_valid_final_walks() {
        let dfa = dfa_a_to_final();
        assert!(dfa.accepts(b"a"));
        assert!(!dfa.accepts(b"ba"));
        assert!(!dfa.accepts(b""));
        assert!(!dfa.accepts(b"ab"));
    }

    #[test]
    fn is_accepting_reflects_current_state() {
        let mut dfa = dfa_a_to_final();
        assert!(!dfa.is_accepting());
        assert!(dfa.transition(b'a'));
        assert!(dfa.is_accepting());
        dfa.reset();
        assert!(!dfa.is_accepting());
        assert!(!dfa.transition(b'b'));
        assert!(!dfa.is_accepting());
    }

    #[test]
    fn apply_returns_end_output_only_when_accepting() {
        let rule = GrammarRule::new("r".to_string(), dfa_a_to_final());
        assert_eq!(rule.apply(b"a"), Some("FINAL"));
        assert_eq!(rule.apply(b"b"), None);
        assert_eq!(rule.apply(b""), None);
    }

    #[test]
    fn replacing_final_state_updates_acceptance() {
        let mut dfa = dfa_a_to_final();
        dfa.add_state(DFAState::new(1, false, None));
        assert!(!dfa.accepts(b"a"));
    }

    #[test]
    fn token_dfa_literal_and_masks() {
        let dfa = compile_literal_tokens(100, &[7, 9]);
        assert!(dfa.accepts(&[7, 9]));
        assert!(!dfa.accepts(&[7]));
        assert!(!dfa.accepts(&[7, 9, 9]));
        assert_eq!(dfa.allowed_tokens(0), vec![7]);
        assert_eq!(dfa.forced_token(0), Some(7));
        let row = dfa.mask_row(0);
        assert_eq!(row.len(), 2);
        assert_eq!(row[0] & (1u64 << 7), 1u64 << 7);
        assert_eq!(dfa.mask_choice(0), MaskChoice::List(vec![7]));
        assert!(dfa.flat_transitions().contains(&(0, 7, 1)));
        assert!(dfa.flat_transitions().contains(&(1, 9, 2)));
    }

    #[test]
    fn token_dfa_regex_subset() {
        let lookup = |c: char| match c {
            'a' => Some(1),
            'b' => Some(2),
            'c' => Some(3),
            _ => None,
        };
        let dfa = compile_regex_subset("ab|c+", 100, &lookup).unwrap();
        assert!(dfa.accepts(&[1, 2]));
        assert!(dfa.accepts(&[3]));
        assert!(dfa.accepts(&[3, 3, 3]));
        assert!(!dfa.accepts(&[1]));
        assert!(!dfa.accepts(&[2]));
        assert!(!dfa.accepts(&[]));
        let star = compile_regex_subset("a?<2>*<3>", 100, &lookup).unwrap();
        assert!(star.accepts(&[3]));
        assert!(star.accepts(&[1, 2, 2, 3]));
        assert!(!star.accepts(&[2]));
        assert!(compile_regex_subset("<999>", 100, &lookup).is_err());
        assert!(matches!(
            compile_regex_subset("z", 100, &lookup),
            Err(GrammarError::UnknownChar('z'))
        ));
        assert!(compile_regex_subset("(a", 100, &lookup).is_err());
    }

    #[test]
    fn mask_cache_lru_eviction() {
        let mut dfa = TokenDfa::new(512);
        for s in 0..4u32 {
            dfa.add_transition(s as usize, s, (s + 1) as usize);
        }
        let mut cache = MaskCache::new(2);
        let _ = cache.row_for(&dfa, 0).to_vec();
        let _ = cache.row_for(&dfa, 1).to_vec();
        assert_eq!(cache.len(), 2);
        let _ = cache.row_for(&dfa, 0).to_vec(); // touch 0 → 1 is LRU
        let _ = cache.row_for(&dfa, 2).to_vec(); // evicts 1
        assert_eq!(cache.len(), 2);
        // Row for state 0 still cached with its bit set.
        let row = cache.row_for(&dfa, 0).to_vec();
        assert_ne!(row[0] & 1, 0);
    }
}
