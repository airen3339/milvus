# UAX #29 Standard Tokenizer and ICU Position Modes

## Summary

Milvus maps the `standard` tokenizer name to Tantivy's `SimpleTokenizer`.
That tokenizer splits whenever it encounters a character that is not
alphanumeric, so it does not provide the Unicode word-boundary behavior
associated with the Lucene and Elasticsearch standard tokenizer.

This change introduces a `StandardTokenizer` that preserves the existing
`SimpleTokenizer` behavior by default and enables UAX #29 boundaries through
an explicit Boolean option. It also adds a configurable position model to the
ICU tokenizer so applications can choose token-based positions for phrase
matching without changing either existing default.

## Standard Tokenizer

The string form and the object form without `uax29` delegate directly to
Tantivy's `SimpleTokenizer`. Their terms, byte offsets, positions, and position
lengths therefore remain unchanged:

```json
{
  "tokenizer": "standard"
}
```

UAX #29 behavior is enabled explicitly:

```json
{
  "tokenizer": {
    "type": "standard",
    "uax29": true
  }
}
```

When enabled, the tokenizer uses the Unicode 16.0 word-boundary rules
implemented by `unicode-segmentation` 1.12. It emits word and emoji segments,
removes punctuation segments, and assigns consecutive positions with
`position_length` set to one. Examples include:

| Input | Standard tokens |
|---|---|
| `dog's` | `dog's` |
| `32.3` | `32.3` |
| `Brown-Foxes` | `Brown`, `Foxes` |
| `中文` | `中`, `文` |
| `👩‍🔬` | `👩‍🔬` |

UAX #29 mode supports `max_token_length`, defaulting to 255 Unicode scalar
values. Longer word segments are split at that interval and each resulting
token receives its own position:

```json
{
  "tokenizer": {
    "type": "standard",
    "uax29": true,
    "max_token_length": 255
  }
}
```

`uax29` must be a Boolean. `max_token_length` must be a positive integer and is
accepted only when `uax29` is `true`, so a configuration is never silently
ignored.

### Compatibility

Existing `standard`, default, `english`, and `arabic` analyzers continue to use
the same Tantivy `SimpleTokenizer` boundaries. They do not require index
rebuilds because UAX #29 is opt-in.

Enabling or disabling `uax29` changes both indexed terms and positions for
inputs that contain punctuation, CJK text, emoji, or tokens longer than the
configured limit. Index and query analyzers must use the same value. Changing
the option on an existing field requires rebuilding its index; otherwise term
differences can cause false negatives.

## ICU Position Modes

The ICU tokenizer continues to use ICU4X automatic word segmentation and
continues to emit every segment returned by ICU, including whitespace and
punctuation segments. This change only controls how positions are assigned.

`position_mode` accepts two values:

- `char`: the position advances by the number of Unicode scalar values in each
  segment, and `position_length` is set to the same value. This is the existing
  behavior and remains the default for backward compatibility.
- `token`: the position advances by one for every emitted segment, and
  `position_length` is one. This prevents long words from magnifying phrase
  distances and is suitable when phrase slop should be measured in segmented
  tokens.

For example, ICU segments `hello world` as `hello`, a space, and `world`:

| Mode | Positions | Position lengths |
|---|---|---|
| `char` | `0`, `5`, `6` | `5`, `1`, `5` |
| `token` | `0`, `1`, `2` | `1`, `1`, `1` |

The token-based mode is enabled with:

```json
{
  "tokenizer": {
    "type": "icu",
    "position_mode": "token"
  }
}
```

The string form (`"tokenizer": "icu"`) and an ICU object without
`position_mode` continue to use `char` mode. An index and its query analyzer
must use the same position mode; changing the mode requires rebuilding the
index for phrase-query behavior to remain consistent.

## Validation

Unit coverage verifies:

- exact default-token parity with Tantivy's `SimpleTokenizer`;
- explicit UAX #29 boundaries for apostrophes, decimal numbers, CJK text, and
  emoji;
- byte offsets, consecutive token positions, and token position lengths;
- configurable maximum token length and invalid values;
- invalid `uax29` and `max_token_length` combinations;
- both ICU position modes and invalid mode values;
- analyzer JSON dispatch for the new options; and
- an end-to-end phrase query showing that ICU `token` mode measures slop by
  emitted segments instead of character length.
