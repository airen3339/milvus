use icu_properties::props::{EmojiPresentation, ExtendedPictographic, RegionalIndicator};
use icu_properties::{CodePointSetData, CodePointSetDataBorrowed};
use serde_json as json;
use tantivy::tokenizer::{SimpleTokenStream, SimpleTokenizer, Token, TokenStream, Tokenizer};
use unicode_segmentation::UnicodeSegmentation;

use crate::error::{Result, TantivyBindingError};

const DEFAULT_MAX_TOKEN_LENGTH: usize = 255;
const EXTENDED_PICTOGRAPHIC: CodePointSetDataBorrowed<'static> =
    CodePointSetData::new::<ExtendedPictographic>();
const EMOJI_PRESENTATION: CodePointSetDataBorrowed<'static> =
    CodePointSetData::new::<EmojiPresentation>();
const REGIONAL_INDICATOR: CodePointSetDataBorrowed<'static> =
    CodePointSetData::new::<RegionalIndicator>();

/// Preserves Milvus' legacy standard tokenization unless UAX #29 is explicitly requested.
#[derive(Clone)]
pub struct StandardTokenizer {
    uax29: bool,
    simple: SimpleTokenizer,
    max_token_length: usize,
}

impl Default for StandardTokenizer {
    fn default() -> Self {
        Self {
            uax29: false,
            simple: SimpleTokenizer::default(),
            max_token_length: DEFAULT_MAX_TOKEN_LENGTH,
        }
    }
}

impl StandardTokenizer {
    pub(crate) fn from_json(params: &json::Map<String, json::Value>) -> Result<Self> {
        let uax29 = match params.get("uax29") {
            None => false,
            Some(value) => value.as_bool().ok_or_else(|| {
                TantivyBindingError::InvalidArgument(
                    "standard tokenizer uax29 must be a boolean".to_string(),
                )
            })?,
        };

        if !uax29 && params.contains_key("max_token_length") {
            return Err(TantivyBindingError::InvalidArgument(
                "standard tokenizer max_token_length requires uax29 to be true".to_string(),
            ));
        }

        let max_token_length = match params.get("max_token_length") {
            None => DEFAULT_MAX_TOKEN_LENGTH,
            Some(value) => {
                let max_token_length = value.as_u64().ok_or_else(|| {
                    TantivyBindingError::InvalidArgument(
                        "standard tokenizer max_token_length must be a positive integer"
                            .to_string(),
                    )
                })?;
                let max_token_length = usize::try_from(max_token_length).map_err(|_| {
                    TantivyBindingError::InvalidArgument(
                        "standard tokenizer max_token_length is too large".to_string(),
                    )
                })?;
                if max_token_length == 0 {
                    return Err(TantivyBindingError::InvalidArgument(
                        "standard tokenizer max_token_length must be greater than zero".to_string(),
                    ));
                }
                max_token_length
            }
        };

        Ok(Self {
            uax29,
            simple: SimpleTokenizer::default(),
            max_token_length,
        })
    }

    fn tokenize_uax29(text: &str, max_token_length: usize) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut position = 0;

        for (offset, segment) in text.split_word_bound_indices() {
            if !is_word_or_emoji(segment) {
                continue;
            }

            push_token_chunks(
                &mut tokens,
                segment,
                offset,
                max_token_length,
                &mut position,
            );
        }

        tokens
    }
}

fn is_word_or_emoji(segment: &str) -> bool {
    segment
        .chars()
        .any(|ch| ch.is_alphanumeric() || is_emoji_character(ch))
}

fn is_emoji_character(ch: char) -> bool {
    EXTENDED_PICTOGRAPHIC.contains(ch)
        || EMOJI_PRESENTATION.contains(ch)
        || REGIONAL_INDICATOR.contains(ch)
        || ch == '\u{20e3}'
}

fn push_token_chunks(
    tokens: &mut Vec<Token>,
    segment: &str,
    segment_offset: usize,
    max_token_length: usize,
    position: &mut usize,
) {
    let mut chunk_start = 0;
    let mut char_count = 0;

    for (char_offset, _) in segment.char_indices() {
        if char_count == max_token_length {
            push_token(
                tokens,
                &segment[chunk_start..char_offset],
                segment_offset + chunk_start,
                segment_offset + char_offset,
                position,
            );
            chunk_start = char_offset;
            char_count = 0;
        }
        char_count += 1;
    }

    if chunk_start < segment.len() {
        push_token(
            tokens,
            &segment[chunk_start..],
            segment_offset + chunk_start,
            segment_offset + segment.len(),
            position,
        );
    }
}

fn push_token(
    tokens: &mut Vec<Token>,
    text: &str,
    offset_from: usize,
    offset_to: usize,
    position: &mut usize,
) {
    tokens.push(Token {
        text: text.to_string(),
        offset_from,
        offset_to,
        position: *position,
        position_length: 1,
    });
    *position += 1;
}

pub struct Uax29TokenStream {
    tokens: Vec<Token>,
    index: usize,
}

impl TokenStream for Uax29TokenStream {
    fn advance(&mut self) -> bool {
        if self.index >= self.tokens.len() {
            return false;
        }
        self.index += 1;
        true
    }

    fn token(&self) -> &Token {
        &self.tokens[self.index - 1]
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.tokens[self.index - 1]
    }
}

pub enum StandardTokenStream<'a> {
    Simple(SimpleTokenStream<'a>),
    Uax29(Uax29TokenStream),
}

impl TokenStream for StandardTokenStream<'_> {
    fn advance(&mut self) -> bool {
        match self {
            Self::Simple(stream) => stream.advance(),
            Self::Uax29(stream) => stream.advance(),
        }
    }

    fn token(&self) -> &Token {
        match self {
            Self::Simple(stream) => stream.token(),
            Self::Uax29(stream) => stream.token(),
        }
    }

    fn token_mut(&mut self) -> &mut Token {
        match self {
            Self::Simple(stream) => stream.token_mut(),
            Self::Uax29(stream) => stream.token_mut(),
        }
    }
}

impl Tokenizer for StandardTokenizer {
    type TokenStream<'a> = StandardTokenStream<'a>;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> StandardTokenStream<'a> {
        if self.uax29 {
            StandardTokenStream::Uax29(Uax29TokenStream {
                tokens: Self::tokenize_uax29(text, self.max_token_length),
                index: 0,
            })
        } else {
            StandardTokenStream::Simple(self.simple.token_stream(text))
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json as json;
    use tantivy::tokenizer::{SimpleTokenizer, Token, TokenStream, Tokenizer};

    use super::StandardTokenizer;

    fn collect(tokenizer: &mut StandardTokenizer, text: &str) -> Vec<Token> {
        let mut stream = tokenizer.token_stream(text);
        let mut tokens = Vec::new();
        while stream.advance() {
            tokens.push(stream.token().clone());
        }
        tokens
    }

    fn uax29_tokenizer() -> StandardTokenizer {
        let params = json::json!({"uax29": true});
        StandardTokenizer::from_json(params.as_object().unwrap()).unwrap()
    }

    #[test]
    fn test_standard_tokenizer_default_matches_tantivy_simple_tokenizer() {
        let text = "The 2 QUICK Brown-Foxes dog's 32.3 中文 👩‍🔬";
        let standard_tokens = collect(&mut StandardTokenizer::default(), text);
        let params = json::json!({"uax29": false});
        let explicitly_disabled_tokens = collect(
            &mut StandardTokenizer::from_json(params.as_object().unwrap()).unwrap(),
            text,
        );
        let mut simple = SimpleTokenizer::default();
        let mut simple_stream = simple.token_stream(text);
        let mut simple_tokens = Vec::new();
        while simple_stream.advance() {
            simple_tokens.push(simple_stream.token().clone());
        }

        assert_eq!(standard_tokens, simple_tokens);
        assert_eq!(explicitly_disabled_tokens, simple_tokens);
    }

    #[test]
    fn test_standard_tokenizer_uses_uax29_word_boundaries() {
        let text = "O'Reilly can't jump 32.3 feet from 216.239.63.104";
        let tokens = collect(&mut uax29_tokenizer(), text);

        assert_eq!(
            tokens
                .iter()
                .map(|token| token.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "O'Reilly",
                "can't",
                "jump",
                "32.3",
                "feet",
                "from",
                "216.239.63.104"
            ]
        );
        for token in tokens {
            assert_eq!(&text[token.offset_from..token.offset_to], token.text);
        }
    }

    #[test]
    fn test_standard_tokenizer_handles_cjk_and_emoji() {
        let tokens = collect(
            &mut uax29_tokenizer(),
            "中文 仮名遣い カタカナ 한국어 👩‍🔬 🇨🇳 1️⃣",
        );

        assert_eq!(
            tokens
                .iter()
                .map(|token| token.text.as_str())
                .collect::<Vec<_>>(),
            vec![
                "中",
                "文",
                "仮",
                "名",
                "遣",
                "い",
                "カタカナ",
                "한국어",
                "👩‍🔬",
                "🇨🇳",
                "1️⃣"
            ]
        );
    }

    #[test]
    fn test_standard_tokenizer_splits_long_tokens_on_character_boundaries() {
        let params = json::json!({"uax29": true, "max_token_length": 5});
        let mut tokenizer = StandardTokenizer::from_json(params.as_object().unwrap()).unwrap();
        let text = "jumped 日本語日本語";
        let tokens = collect(&mut tokenizer, text);

        assert_eq!(
            tokens
                .iter()
                .map(|token| token.text.as_str())
                .collect::<Vec<_>>(),
            vec!["jumpe", "d", "日", "本", "語", "日", "本", "語"]
        );
        for token in tokens {
            assert_eq!(&text[token.offset_from..token.offset_to], token.text);
        }
    }

    #[test]
    fn test_standard_tokenizer_rejects_invalid_max_token_length() {
        for params in [
            json::json!({"uax29": true, "max_token_length": 0}),
            json::json!({"uax29": true, "max_token_length": -1}),
            json::json!({"uax29": true, "max_token_length": "255"}),
        ] {
            assert!(StandardTokenizer::from_json(params.as_object().unwrap()).is_err());
        }
    }

    #[test]
    fn test_standard_tokenizer_rejects_invalid_uax29_options() {
        for params in [
            json::json!({"uax29": "true"}),
            json::json!({"uax29": 1}),
            json::json!({"max_token_length": 5}),
        ] {
            assert!(StandardTokenizer::from_json(params.as_object().unwrap()).is_err());
        }
    }
}
