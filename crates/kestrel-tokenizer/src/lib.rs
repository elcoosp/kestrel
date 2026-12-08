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
    pub fn word(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Word,
            value,
            position,
        }
    }

    /// Create a new number token
    pub fn number(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Number,
            value,
            position,
        }
    }

    /// Create a new punctuation token
    pub fn punctuation(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Punctuation,
            value,
            position,
        }
    }

    /// Create a new whitespace token
    pub fn whitespace(value: String, position: usize) -> Self {
        Token {
            token_type: TokenType::Whitespace,
            value,
            position,
        }
    }

    /// Create a new EOS token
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
    pub fn success(tokens: Vec<Token>) -> Self {
        TokenizerResult {
            tokens,
            success: true,
            error: None,
        }
    }

    /// Create a failed tokenization result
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
    _vocab_size: usize,
    /// Whether to lowercase tokens
    lowercase: bool,
}

impl Tokenizer {
    /// Create a new tokenizer
    pub fn new(vocab_size: usize, lowercase: bool) -> Self {
        Tokenizer {
            _vocab_size: vocab_size,
            lowercase,
        }
    }

    /// Tokenize a string input
    pub fn tokenize(&self, input: &str) -> TokenizerResult {
        let mut tokens = Vec::new();
        let input = if self.lowercase { input.to_lowercase() } else { input.to_string() };
        
        let mut pos = 0;
        let bytes = input.as_bytes();
        
        while pos < bytes.len() {
            // Skip whitespace
            if bytes[pos].is_ascii_whitespace() {
                pos += 1;
                continue;
            }
            
            // Handle numbers
            if bytes[pos].is_ascii_digit() {
                let end = Self::find_number_end(&bytes, pos);
                let num_str = std::str::from_utf8(&bytes[pos..end]).unwrap_or("").to_string();
                tokens.push(Token::number(num_str, pos));
                pos = end;
                continue;
            }
            
            // Handle punctuation
            if Self::is_punctuation(bytes[pos]) {
                let char_str = std::char::from_u32(bytes[pos] as u32).unwrap_or('?');
                tokens.push(Token::punctuation(char_str.to_string(), pos));
                pos += 1;
                continue;
            }
            
            // Handle word/identifier - consume until whitespace or punctuation
            let end = Self::find_word_end(&bytes, pos);
            let word_str = std::str::from_utf8(&bytes[pos..end]).unwrap_or("").to_string();
            tokens.push(Token::word(word_str, pos));
            pos = end;
        }
        
        // Add EOS token at the end
        tokens.push(Token::eos(input.len()));
        
        TokenizerResult::success(tokens)
    }
    
    fn find_number_end(bytes: &[u8], pos: usize) -> usize {
        let mut end = pos;
        while end < bytes.len() && bytes[end].is_ascii_digit() {
            end += 1;
        }
        end
    }
    
    fn find_word_end(bytes: &[u8], pos: usize) -> usize {
        let mut end = pos;
        while end < bytes.len() && !bytes[end].is_ascii_whitespace() && !Self::is_punctuation(bytes[end]) {
            end += 1;
        }
        end
    }
    
    fn is_punctuation(byte: u8) -> bool {
        matches!(byte, b'.' | b',' | b';' | b':' | b'!' | b'?' | b'@' | b'#' | b'$' | b'%' | b'^' | b'&' | b'*' | b'+' | b'=' | b'|' | b'\\' | b'<' | b'>' | b'(' | b')' | b'[' | b']' | b'{' | b'}')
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
        let _eos = TokenType::Eos;

        assert!(word != number);
        assert!(number != punct);
        assert!(punct != ws);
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
        assert!(eos.value.is_empty());
        assert_eq!(eos.position, 20);
    }

    #[test]
    fn test_tokenizer_result() {
        let success = TokenizerResult::success(vec![
            Token::word("hello".to_string(), 0),
            Token::eos(5),
        ]);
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
        assert!(!result.tokens.is_empty());
        
        let token_types: Vec<_> = result.tokens.iter().map(|t| &t.token_type).collect();
        assert!(token_types.contains(&&TokenType::Word));
        assert!(token_types.contains(&&TokenType::Number));
    }

    #[test]
    fn test_tokenizer_lowercase() {
        let tokenizer = Tokenizer::new(10000, true);
        let result = tokenizer.tokenize("HELLO WORLD");
        
        let words: Vec<&Token> = result.tokens.iter().filter(|t| t.token_type == TokenType::Word).collect();
        for word in &words {
            assert!(word.value == word.value.to_lowercase());
        }
    }

    #[test]
    fn test_tokenizer_no_lowercase() {
        let tokenizer = Tokenizer::new(10000, false);
        let result = tokenizer.tokenize("HELLO WORLD");
        
        let words: Vec<&Token> = result.tokens.iter().filter(|t| t.token_type == TokenType::Word).collect();
        assert!(words.iter().any(|t| t.value == "HELLO"));
    }
}