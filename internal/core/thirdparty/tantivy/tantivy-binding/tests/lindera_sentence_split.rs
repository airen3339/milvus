use tantivy::tokenizer::TokenStream;
use tantivy_binding::analyzer::create_analyzer;

const USER_DICT_ENTRY: &str = "結巴、分詞器,カスタム名詞,ケッパブンシキ";
const INPUT: &str = "milvus結巴、分詞器中文測試";

fn write_user_dict() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join("milvus_lindera_split_chars_integration_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ipadic_userdic.csv");
    std::fs::write(&path, USER_DICT_ENTRY).unwrap();
    path
}

fn lindera_params(path: &str, sentence_split_chars: &str) -> String {
    format!(
        r#"{{
            "tokenizer": {{
                "type": "lindera",
                "dict_kind": "ipadic",
                "sentence_split_chars": {sentence_split_chars},
                "user_dict": {{"type": "local", "path": "{path}"}}
            }}
        }}"#
    )
}

fn tokenize(params: &str, text: &str) -> Vec<String> {
    let mut analyzer = create_analyzer(params, "").unwrap();
    let mut stream = analyzer.token_stream(text);
    let mut tokens = Vec::new();
    while stream.advance() {
        tokens.push(stream.token().text.clone());
    }
    tokens
}

#[test]
fn verify_empty_sentence_split_chars() {
    let path = write_user_dict();
    let path = path.to_str().unwrap();

    // With the default sentence split chars ('。', '、', '\n', '\t') the input is
    // pre-split at '、', so a user dict entry containing that character can never
    // match as a whole. This preserves the existing behavior.
    let default_params = lindera_params(path, r#"["。", "、", "\n", "\t"]"#);
    let default_tokens = tokenize(&default_params, INPUT);
    assert!(
        !default_tokens.iter().any(|t| t == "結巴、分詞器"),
        "default sentence split chars should preserve existing behavior, tokens: {:?}",
        default_tokens
    );

    // With an empty sentence_split_chars list the pre-splitting is disabled, so the
    // user dict entry "結巴、分詞器" (which contains '、') matches as a single token.
    let empty_params = lindera_params(path, "[]");
    let tokens = tokenize(&empty_params, INPUT);
    assert!(
        tokens.iter().any(|t| t == "結巴、分詞器"),
        "empty sentence split chars should allow punctuation in user dict token, tokens: {:?}",
        tokens
    );
}
