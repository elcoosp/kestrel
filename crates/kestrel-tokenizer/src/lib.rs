//! kestrel-tokenizer: Tokenization and preprocessing.
//! # Purpose
//! Tokenizer models and preprocessing pipelines for the kestrel runtime.

//! # Tokenizer
//!
//! Provides tokenizer models and preprocessing pipelines for the kestrel runtime.

/// Token types produced by the tokenizer
#[derive(Debug, Clone, PartialEq)]
pub enum TokenType {
    /// Word/identifier token
    Word,
    /// Number token
    Number,
    /// Punctuation token
    Punctuation,
    /// Whitespace token (ignored in most contexts)
    Whitespace,
    /// End-of-sequence token
    Eos,
}

/// A single token from the tokenizer
#[derive(Debug, Clone)]
pub struct Token {
    /// The type of token
    pub token_type: TokenType,
    /// The actual text/value of the token
    pub value: String,
    /// Position in the original input
    pub position: usize,
}

impl Token {
    /// Create a new word token
    #[must_use]
    pub fn word(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Word,
            value,
            position,
        }
    }

    /// Create a new number token
    #[must_use]
    pub fn number(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Number,
            value,
            position,
        }
    }

    /// Create a new punctuation token
    #[must_use]
    pub fn punctuation(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Punctuation,
            value,
            position,
        }
    }

    /// Create a new whitespace token
    #[must_use]
    pub fn whitespace(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Whitespace,
            value,
            position,
        }
    }

    /// Create a new EOS token
    #[must_use]
    pub fn eos(position: usize) -> Self {
        Token {
            token_type: TokenType::Eos,
            value: String::new(),
            position,
        }
    }
}
/// Tokenizer result containing tokens and any errors
#[derive(Debug, Clone)]
pub struct TokenizerResult {
    /// The tokens produced
    pub tokens: Vec<Token>,
    /// Whether tokenization was successful
    pub success: bool,
    /// Error message if tokenization failed
    pub error: Option<String>,
}

impl TokenizerResult {
    /// Create a successful tokenization result
    #[must_use]
    pub fn success(tokens: Vec<Token>) -> Self {
        TokenizerResult {
            tokens,
            success: true,
            error: None,
        }
    }

    /// Create a failed tokenization result
    #[must_use]
    pub fn failure(error: String) -> Self {
        TokenizerResult {
            tokens: Vec::new(),
            success: false,
            error: Some(error),
        }
    }
}
/// Main tokenizer struct
pub struct Tokenizer {
    /// Vocabulary size
    vocab_size: usize,
    /// Whether to lowercase tokens
    lowercase: bool,
}

impl Tokenizer {
    /// Create a new tokenizer
    #[must_use]
    pub fn new(vocab_size: usize, lowercase: bool) -> Self {
        Tokenizer {
            vocab_size,
            lowercase,
        }
    }

    /// Vocabulary size this tokenizer was configured with (informational;
    /// this crate ships no BPE vocab/merges, so no token IDs are emitted).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Tokenize `input` over the original string (no whole-input copy).
    ///
    /// Positions are byte offsets into the *original* input, including when
    /// `lowercase` is set (lowercasing is applied per token value only).
    /// Whitespace is skipped and never emitted as `TokenType::Whitespace`.
    /// Numbers include one decimal point (`3.14` is one token); words may
    /// contain digits, `_`, and internal `-`/`'` between alphanumerics
    /// (`hello-world`, `don't` are single words). Any other character is a
    /// single-char punctuation token.
    #[must_use]
    pub fn tokenize(&self, input: &str) -> TokenizerResult {
        // Rough capacity avoids repeated growth without a full copy.
        let mut tokens: Vec<Token> = Vec::with_capacity(input.len() / 4 + 2);
        let chars: Vec<(usize, char)> = input.char_indices().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let (pos, ch) = chars[i];
            if ch.is_whitespace() {
                i += 1;
                continue;
            }
            if ch.is_ascii_digit() {
                let mut seen_dot = false;
                while i < chars.len() {
                    let c = chars[i].1;
                    if c.is_ascii_digit() {
                        i += 1;
                    } else if c == '.' && !seen_dot {
                        // Decimal point only when a digit follows.
                        let next_is_digit =
                            chars.get(i + 1).is_some_and(|&(_, n)| n.is_ascii_digit());
                        if !next_is_digit {
                            break;
                        }
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                let end_pos = chars.get(i).map_or(input.len(), |&(p, _)| p);
                tokens.push(Token::number(self.value(&input[pos..end_pos]), pos));
                continue;
            }
            if ch.is_alphabetic() || ch == '_' {
                while i < chars.len() {
                    let c = chars[i].1;
                    if c.is_alphanumeric() || c == '_' {
                        i += 1;
                    } else if c == '-' || c == '\'' {
                        // Internal joiners only between alphanumerics.
                        let next_ok = chars.get(i + 1).is_some_and(|&(_, n)| n.is_alphanumeric());
                        if next_ok {
                            i += 1;
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                let end_pos = chars.get(i).map_or(input.len(), |&(p, _)| p);
                tokens.push(Token::word(self.value(&input[pos..end_pos]), pos));
                continue;
            }
            // Single-character punctuation (ASCII punctuation and any
            // non-alphanumeric symbol alike).
            tokens.push(Token::punctuation(
                self.value(&input[pos..pos + ch.len_utf8()]),
                pos,
            ));
            i += 1;
        }
        tokens.push(Token::eos(input.len()));
        TokenizerResult::success(tokens)
    }

    fn value(&self, slice: &str) -> String {
        if self.lowercase {
            slice.to_lowercase()
        } else {
            slice.to_string()
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_types() {
        let word = TokenType::Word;
        let number = TokenType::Number;
        let punct = TokenType::Punctuation;
        let ws: TokenType = TokenType::Whitespace;
        let eos = TokenType::Eos;

        assert_ne!(word, number);
        assert_ne!(number, punct);
        assert_ne!(punct, ws);
        assert_ne!(eos, word);
    }

    #[test]
    fn test_token_creation() {
        let word = Token::word("hello".to_string(), 0);
        assert_eq!(word.token_type, TokenType::Word);
        assert_eq!(word.value, "hello");
        assert_eq!(word.position, 0);

        let num = Token::number("42".to_string(), 5);
        assert_eq!(num.token_type, TokenType::Number);
        assert_eq!(num.value, "42");
        assert_eq!(num.position, 5);

        let punc = Token::punctuation(",".to_string(), 10);
        assert_eq!(punc.token_type, TokenType::Punctuation);
        assert_eq!(punc.value, ",");
        assert_eq!(punc.position, 10);

        let ws = Token::whitespace(" ".to_string(), 15);
        assert_eq!(ws.token_type, TokenType::Whitespace);
        assert_eq!(ws.value, " ");
        assert_eq!(ws.position, 15);

        let eos = Token::eos(20);
        assert_eq!(eos.token_type, TokenType::Eos);
        assert_eq!(eos.value.len(), 0);
        assert_eq!(eos.position, 20);
    }

    #[test]
    fn test_tokenizer_result() {
        let success =
            TokenizerResult::success(vec![Token::word("hello".to_string(), 0), Token::eos(5)]);
        assert!(success.success);
        assert_eq!(success.tokens.len(), 2);

        let failure = TokenizerResult::failure("test error".to_string());
        assert!(!failure.success);
        assert!(failure.error.is_some());
        assert_eq!(failure.error.unwrap(), "test error");
    }

    #[test]
    fn test_tokenizer_tokenize() {
        let tokenizer = Tokenizer::new(10000, true);
        let result = tokenizer.tokenize("Hello World 42!");

        assert!(result.success);
        assert!(result.tokens.len() > 1);

        let token_types: Vec<_> = result.tokens.iter().map(|t| &t.token_type).collect();
        assert!(token_types.contains(&&TokenType::Word));
        assert!(token_types.contains(&&TokenType::Number));
    }

    #[test]
    fn test_tokenizer_lowercase() {
        let tokenizer = Tokenizer::new(10000, true);
        let result = tokenizer.tokenize("HELLO WORLD");

        let words: Vec<&Token> = result
            .tokens
            .iter()
            .filter(|t| t.token_type == TokenType::Word)
            .collect();
        for word in &words {
            assert_eq!(word.value, word.value.to_lowercase());
        }
    }

    #[test]
    fn test_tokenizer_no_lowercase() {
        let tokenizer = Tokenizer::new(10000, false);
        let result = tokenizer.tokenize("HELLO WORLD");

        let words: Vec<&Token> = result
            .tokens
            .iter()
            .filter(|t| t.token_type == TokenType::Word)
            .collect();
        assert!(words.iter().any(|t| t.value == "HELLO"));
    }

    fn values(result: &TokenizerResult) -> Vec<(&str, usize)> {
        result
            .tokens
            .iter()
            .filter(|t| t.token_type != TokenType::Eos)
            .map(|t| (t.value.as_str(), t.position))
            .collect()
    }

    #[test]
    fn test_decimal_and_word_rules() {
        let tk = Tokenizer::new(10000, false);
        assert_eq!(values(&tk.tokenize("3.14")), vec![("3.14", 0)]);
        assert_eq!(
            values(&tk.tokenize("hello-world")),
            vec![("hello-world", 0)]
        );
        assert_eq!(values(&tk.tokenize("don't")), vec![("don't", 0)]);
        assert_eq!(values(&tk.tokenize("abc123")), vec![("abc123", 0)]);
        assert_eq!(values(&tk.tokenize("123abc")), vec![("123", 0), ("abc", 3)]);
        assert_eq!(
            values(&tk.tokenize("a/b")),
            vec![("a", 0), ("/", 1), ("b", 2)]
        );
    }

    #[test]
    fn test_positions_are_original_byte_offsets() {
        let tk = Tokenizer::new(10000, true);
        // İ lowercases to a longer string; positions must still index the
        // original input (the old copy-first lexer shifted them by +1).
        let input = "İx y";
        let result = tk.tokenize(input);
        let y = result.tokens.iter().find(|t| t.value == "y").unwrap();
        assert_eq!(y.position, input.find('y').unwrap());
        assert_eq!(result.tokens.last().unwrap().position, input.len());
        // Multibyte word keeps correct byte position for following token.
        let tk2 = Tokenizer::new(10000, false);
        let cafe = tk2.tokenize("café x");
        let v = values(&cafe);
        assert_eq!(v, vec![("café", 0), ("x", 6)]);
    }
}

// ===========================================================================
// BPE tokenizer (byte-level, Qwen/HF `vocab.json` + `merges.txt` format)
// ===========================================================================

/// Why BPE loading/encoding failed.
#[derive(Debug)]
pub enum BpeError {
    Io(std::io::Error),
    InvalidVocab(String),
    InvalidMerge(String),
    UnknownSymbol(String),
}

impl std::fmt::Display for BpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BpeError::Io(e) => write!(f, "io: {e}"),
            BpeError::InvalidVocab(m) => write!(f, "invalid vocab: {m}"),
            BpeError::InvalidMerge(m) => write!(f, "invalid merges: {m}"),
            BpeError::UnknownSymbol(s) => write!(f, "unknown BPE symbol: {s:?}"),
        }
    }
}

impl std::error::Error for BpeError {}

impl From<std::io::Error> for BpeError {
    fn from(e: std::io::Error) -> Self {
        BpeError::Io(e)
    }
}

/// GPT-2 byte→unicode alphabet (printable bytes map to themselves).
fn byte_encoder() -> [char; 256] {
    let mut bs: Vec<u8> = (b'!'..=b'~').collect();
    bs.extend(b'\xa1'..=b'\xac');
    bs.extend(b'\xae'..=b'\xff');
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for i in 0..256u32 {
        let byte = u8::try_from(i).unwrap_or(0);
        if !bs.contains(&byte) {
            bs.push(byte);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(&cs) {
        table[b as usize] = char::from_u32(c).unwrap_or('?');
    }
    table
}

fn byte_decoder() -> std::collections::HashMap<char, u8> {
    byte_encoder()
        .iter()
        .enumerate()
        .map(|(b, &c)| (c, u8::try_from(b).unwrap_or(0)))
        .collect()
}

/// Byte-level BPE tokenizer emitting u32 ids (§3 `encode`).
#[derive(Debug)]
pub struct BpeTokenizer {
    vocab: std::collections::HashMap<String, u32>,
    id_to_token: Vec<String>,
    ranks: std::collections::HashMap<(String, String), u32>,
    specials: Vec<String>,
}

impl BpeTokenizer {
    /// Load `vocab.json` (`{token: id}`) + `merges.txt` (`A B` per line,
    /// `#` comments/`#version` allowed) from disk.
    ///
    /// # Errors
    /// I/O, malformed JSON, duplicate ids, or malformed merge lines.
    pub fn load(
        vocab_path: &std::path::Path,
        merges_path: &std::path::Path,
    ) -> Result<Self, BpeError> {
        let vocab_text = std::fs::read_to_string(vocab_path)?;
        let merges_text = std::fs::read_to_string(merges_path)?;
        Self::from_parts(&vocab_text, &merges_text)
    }

    /// Load from in-memory file contents (tests, embedded fixtures).
    ///
    /// # Errors
    /// See [`BpeTokenizer::load`].
    pub fn from_parts(vocab_json: &str, merges_text: &str) -> Result<Self, BpeError> {
        let parsed: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(vocab_json).map_err(|e| BpeError::InvalidVocab(e.to_string()))?;
        let mut vocab = std::collections::HashMap::new();
        let mut max_id = 0u32;
        let mut specials = Vec::new();
        for (token, id) in &parsed {
            let id64 = id
                .as_u64()
                .ok_or_else(|| BpeError::InvalidVocab(format!("non-integer id for {token:?}")))?;
            let id = u32::try_from(id64).map_err(|_| {
                BpeError::InvalidVocab(format!("id {id64} exceeds u32 for {token:?}"))
            })?;
            if vocab.insert(token.clone(), id).is_some() {
                return Err(BpeError::InvalidVocab(format!("duplicate token {token:?}")));
            }
            max_id = max_id.max(id);
            if token.starts_with('<') && token.ends_with('>') {
                specials.push(token.clone());
            }
        }
        let mut id_to_token = vec![String::new(); max_id as usize + 1];
        for (token, &id) in &vocab {
            id_to_token[id as usize].clone_from(token);
        }
        let mut ranks = std::collections::HashMap::new();
        for (rank, line) in merges_text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut parts = line.split_whitespace();
            let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(BpeError::InvalidMerge(format!(
                    "line {}: {line:?}",
                    rank + 1
                )));
            };
            let rank = u32::try_from(ranks.len()).unwrap_or(u32::MAX);
            ranks.insert((a.to_string(), b.to_string()), rank);
        }
        // Longest specials first so overlapping names match greedily.
        specials.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Ok(Self {
            vocab,
            id_to_token,
            ranks,
            specials,
        })
    }

    /// Number of ids (max id + 1).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    /// Id for a (byte-unicode-encoded) token string.
    #[must_use]
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }
}

impl BpeTokenizer {
    fn split_specials<'a>(&self, text: &'a str) -> Vec<(bool, &'a str)> {
        // (is_special, slice) covering the whole input in order.
        let mut out: Vec<(bool, &'a str)> = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut best: Option<(usize, usize)> = None; // (at, len)
            for sp in &self.specials {
                if let Some(at) = rest.find(sp.as_str())
                    && best
                        .is_none_or(|(b_at, b_len)| at < b_at || (at == b_at && sp.len() > b_len))
                {
                    best = Some((at, sp.len()));
                }
            }
            match best {
                None => {
                    out.push((false, rest));
                    break;
                }
                Some((0, len)) => {
                    out.push((true, &rest[..len]));
                    rest = &rest[len..];
                }
                Some((at, _)) => {
                    out.push((false, &rest[..at]));
                    rest = &rest[at..];
                }
            }
        }
        out
    }

    /// GPT-2-style pre-tokenization (documented approximation: optional
    /// leading space before words/punctuation, contractions split,
    /// numbers in 1–3 digit chunks, whitespace runs with the final
    /// space left for the next chunk). Returns byte ranges.
    fn pretokenize(text: &str) -> Vec<(usize, usize)> {
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut ranges = Vec::new();
        let end_of = |i: usize| chars.get(i).map_or(text.len(), |&(p, _)| p);
        let mut i = 0usize;
        while i < chars.len() {
            let (start, ch) = chars[i];
            // Optional single leading space attaches to a following word
            // or punctuation chunk (GPT-2 ` ?\p{L}+` / ` ?[^\s\p{L}\p{N}]+`).
            let attach_space = ch == ' '
                && chars.get(i + 1).is_some_and(|&(_, n)| {
                    n.is_alphabetic() || (!n.is_alphanumeric() && !n.is_whitespace())
                });
            if ch.is_whitespace() && !attach_space {
                if ch == '\n' || ch == '\r' {
                    let mut j = i + 1;
                    while j < chars.len() && (chars[j].1 == '\n' || chars[j].1 == '\r') {
                        j += 1;
                    }
                    ranges.push((start, end_of(j)));
                    i = j;
                } else {
                    // Spaces run: leave the last space for the next chunk
                    // when a word/punctuation follows.
                    let mut j = i;
                    while j < chars.len()
                        && chars[j].1.is_whitespace()
                        && chars[j].1 != '\n'
                        && chars[j].1 != '\r'
                    {
                        j += 1;
                    }
                    let next = chars.get(j);
                    let leave_one = next.is_some_and(|&(_, n)| !n.is_whitespace()) && j > i + 1;
                    let chunk_end = if leave_one { j - 1 } else { j };
                    ranges.push((start, end_of(chunk_end)));
                    i = chunk_end;
                }
                continue;
            }
            let body = if attach_space { i + 1 } else { i };
            let bch = chars[body].1;
            if bch.is_alphabetic() {
                let mut j = body;
                while j < chars.len() && chars[j].1.is_alphabetic() {
                    j += 1;
                }
                if j < chars.len() && chars[j].1 == '\'' {
                    let rest: String = chars[j..]
                        .iter()
                        .take(3)
                        .map(|&(_, c)| c.to_ascii_lowercase())
                        .collect();
                    let suffix_len = ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"]
                        .iter()
                        .find(|s| rest.starts_with(**s))
                        .map_or(0, |s| s.len() - 1);
                    if suffix_len > 0 {
                        ranges.push((start, end_of(j)));
                        ranges.push((end_of(j), end_of(j + 1 + suffix_len)));
                        i = j + 1 + suffix_len;
                        continue;
                    }
                }
                ranges.push((start, end_of(j)));
                i = j;
                continue;
            }
            if bch.is_ascii_digit() {
                let mut j = body;
                while j < chars.len() && chars[j].1.is_ascii_digit() && j - body < 3 {
                    j += 1;
                }
                ranges.push((start, end_of(j)));
                i = j;
                continue;
            }
            // Single punctuation/symbol character (plus trailing newlines).
            let mut j = body + 1;
            while j < chars.len() && (chars[j].1 == '\n' || chars[j].1 == '\r') {
                j += 1;
            }
            ranges.push((start, end_of(j)));
            i = j;
        }
        ranges
    }

    fn bpe_symbols(&self, chunk: &str, chunk_start: usize) -> Vec<(String, usize, usize)> {
        let enc = byte_encoder();
        // (symbol, byte_start, byte_end) in the original text.
        let mut symbols: Vec<(String, usize, usize)> = chunk
            .char_indices()
            .map(|(off, ch)| {
                let mut s = String::new();
                let mut buf = [0u8; 4];
                for b in ch.encode_utf8(&mut buf).as_bytes() {
                    s.push(enc[*b as usize]);
                }
                (s, chunk_start + off, chunk_start + off + ch.len_utf8())
            })
            .collect();
        loop {
            let mut best: Option<(u32, usize)> = None; // (rank, index)
            for w in symbols.windows(2).enumerate() {
                let (i, pair) = w;
                if let Some(&rank) = self.ranks.get(&(pair[0].0.clone(), pair[1].0.clone()))
                    && best.is_none_or(|(br, _)| rank < br)
                {
                    best = Some((rank, i));
                }
            }
            let Some((_, i)) = best else { break };
            let (a, a_s, _a_e) = symbols[i].clone();
            let (b, _, b_e) = symbols[i + 1].clone();
            symbols[i] = (format!("{a}{b}"), a_s, b_e);
            symbols.remove(i + 1);
        }
        symbols
    }

    /// Encode to token ids.
    ///
    /// # Errors
    /// [`BpeError::UnknownSymbol`] if a merged (or single-byte) symbol is
    /// absent from the vocab.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, BpeError> {
        Ok(self
            .encode_with_offsets(text)?
            .into_iter()
            .map(|(id, _, _)| id)
            .collect())
    }

    /// Encode with original-text byte ranges `(id, start, end)`.
    ///
    /// # Errors
    /// As [`BpeTokenizer::encode`].
    pub fn encode_with_offsets(&self, text: &str) -> Result<Vec<(u32, usize, usize)>, BpeError> {
        let mut out: Vec<(u32, usize, usize)> = Vec::new();
        let mut already = 0usize;
        for (is_special, slice) in self.split_specials(text) {
            // Slices from `split_specials` are consecutive and cover `text`.
            let slice_start = already;
            already += slice.len();
            if is_special {
                let id = self
                    .vocab
                    .get(slice)
                    .copied()
                    .ok_or_else(|| BpeError::UnknownSymbol(slice.to_string()))?;
                out.push((id, slice_start, slice_start + slice.len()));
                continue;
            }
            for (s, e) in Self::pretokenize(slice) {
                let chunk = &slice[s..e];
                for (sym, bs, be) in self.bpe_symbols(chunk, slice_start + s) {
                    let id = self
                        .vocab
                        .get(sym.as_str())
                        .copied()
                        .ok_or_else(|| BpeError::UnknownSymbol(sym.clone()))?;
                    out.push((id, bs, be));
                }
            }
        }
        Ok(out)
    }

    /// Decode ids back to text (unknown ids decode as U+FFFD).
    #[must_use]
    pub fn decode(&self, ids: &[u32]) -> String {
        let dec = byte_decoder();
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(token) = self.id_to_token.get(id as usize) else {
                bytes.extend_from_slice("\u{FFFD}".as_bytes());
                continue;
            };
            if token.starts_with('<') && token.ends_with('>') {
                bytes.extend_from_slice(token.as_bytes());
            } else {
                for ch in token.chars() {
                    bytes.push(dec.get(&ch).copied().unwrap_or(b'?'));
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod bpe_tests {
    use super::*;

    fn fixture() -> BpeTokenizer {
        // Byte-unicode alphabet: 'Ġ' is the encoded space (GPT-2 style).
        let vocab = serde_json::json!({
            "<|endoftext|>": 0,
            "h": 1, "e": 2, "l": 3, "o": 4, "Ġ": 5, "w": 6, "r": 7, "d": 8,
            "lo": 9, "hel": 10, "hello": 11, "Ġw": 12, "Ġworld": 13, "world": 14,
            "1": 15, "12": 16, "123": 17, "45": 18, "don": 19, "'t": 20,
            "'": 21, "n": 22, "a": 23, "b": 24, "c": 25, "ab": 26, "abc": 27,
            ".": 28, "x": 29, "t": 30, "he": 31
        });
        let vocab_json = vocab.to_string();
        // Rank order matters: l+o first, then h+e enables he+l, hel+lo.
        let merges_text = "#version: 0.2\nl o\nh e\nhe l\nhel lo\nd o\ndo n\n' t\n1 2\n12 3\n4 5\n";
        BpeTokenizer::from_parts(&vocab_json, merges_text).unwrap()
    }

    #[test]
    fn merges_apply_in_rank_order() {
        let tk = fixture();
        // l+o merges first (rank0), enabling he+l, then hel+lo.
        assert_eq!(tk.encode("hello").unwrap(), vec![11]);
        assert_eq!(tk.encode("lo").unwrap(), vec![9]);
        assert_eq!(tk.decode(&[11]), "hello");
    }

    #[test]
    fn numbers_split_one_to_three_digits() {
        let tk = fixture();
        assert_eq!(tk.encode("12345").unwrap(), vec![17, 18]);
    }

    #[test]
    fn contraction_splits() {
        let tk = fixture();
        assert_eq!(tk.encode("don't").unwrap(), vec![19, 20]);
    }

    #[test]
    fn special_token_is_atomic() {
        let tk = fixture();
        assert_eq!(tk.encode("x<|endoftext|>").unwrap(), vec![29, 0]);
        assert_eq!(tk.decode(&[29, 0]), "x<|endoftext|>");
    }

    #[test]
    fn offsets_cover_input_bytes() {
        let tk = fixture();
        let text = "hello";
        let with = tk.encode_with_offsets(text).unwrap();
        assert_eq!(with, vec![(11, 0, 5)]);
        let text2 = "lo";
        assert_eq!(tk.encode_with_offsets(text2).unwrap(), vec![(9, 0, 2)]);
    }

    #[test]
    fn load_from_files() {
        let dir = std::env::temp_dir().join(format!("kestrel-bpe-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vocab.json"), r#"{"a":0,"b":1,"ab":2}"#).unwrap();
        std::fs::write(dir.join("merges.txt"), "a b\n").unwrap();
        let tk = BpeTokenizer::load(&dir.join("vocab.json"), &dir.join("merges.txt")).unwrap();
        assert_eq!(tk.encode("ab").unwrap(), vec![2]);
        assert_eq!(tk.vocab_size(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
