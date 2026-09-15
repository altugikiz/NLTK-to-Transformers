# 04 — Tokenization, Stemming, Lemmatization (NLTK book, Ch. 3)

Up through Week 3 we only ever worked with NLTK's already-tokenized texts
(`text1`, `brown.words()`). This week starts from raw text — the situation
any real project (a scraped article, a PDF, a web page) actually starts
from.

## Word tokenization

```python
from nltk import word_tokenize

raw = "This is Andrew's book. It's not cheap at $9.99, but it's worth it!"
word_tokenize(raw)
```

```
['This', 'is', 'Andrew', "'s", 'book', '.', 'It', "'s", 'not', 'cheap',
 'at', '$', '9.99', ',', 'but', 'it', "'s", 'worth', 'it', '!']
```

Notable, non-obvious splits:
- `Andrew's` → `Andrew` + `'s` — the possessive clitic is split off as its
  own token, a deliberate linguistic choice (it's a separate grammatical
  unit).
- `$9.99` → `$` + `9.99` — the currency symbol is split from the number,
  but the decimal point inside `9.99` is correctly *not* split (not
  confused with a sentence-ending period).
- Punctuation (`.`, `!`, `,`) stays as separate tokens rather than stuck to
  words.

This isn't a naive `text.split(" ")` — `word_tokenize` applies Penn
Treebank tokenization conventions, splitting into grammatically meaningful
units.

**Setup note:** newer NLTK versions require a separate `punkt_tab`
resource beyond the `punkt` package downloaded in Week 0:
```python
nltk.download('punkt_tab')
```

## Sentence tokenization

```python
from nltk import sent_tokenize

paragraph = "Dr. Smith went to Washington. He works at the U.S. Department of State. It's a big job!"
sent_tokenize(paragraph)
```

```
['Dr. Smith went to Washington.',
 'He works at the U.S. Department of State.',
 "It's a big job!"]
```

Correctly produced 3 sentences — the periods inside "Dr." and "U.S." were
**not** mistaken for sentence boundaries. This works because `sent_tokenize`
(the Punkt algorithm) is a trained statistical model that has learned which
abbreviations are common, rather than a naive "split on every period"
rule — which is exactly why it needs a downloaded resource (`punkt`/
`punkt_tab`) instead of being a fixed rule list.

## Stemming — mechanical suffix stripping

```python
from nltk.stem import PorterStemmer, LancasterStemmer

porter = PorterStemmer()
lancaster = LancasterStemmer()

words = ["running", "runs", "ran", "easily", "fairly",
         "connection", "connected", "connecting"]

for w in words:
    print(w, "->", porter.stem(w), "|", lancaster.stem(w))
```

```
running    -> run    | run
runs       -> run    | run
ran        -> ran    | ran
easily     -> easili | easy
fairly     -> fairli | fair
connection -> connect| connect
connected  -> connect| connect
connecting -> connect| connect
```

Key observations:
- **"ran" is left unchanged by both stemmers.** Stemmers are purely
  rule-based suffix strippers with no dictionary or grammar knowledge —
  they can't know "ran" is the irregular past tense of "run". Regular
  suffixes ("-ing", "-s") get stripped fine; irregular forms don't.
- **Porter can produce non-words**: "easily" → "easili" is not a real
  English word. Stemmers only guarantee that related words collapse to
  the same stem — not that the stem itself is meaningful.
- **Lancaster is more aggressive**: "easily" → "easy", "fairly" → "fair"
  happen to be real words here, but that's incidental to Lancaster's
  general tendency to strip more aggressively (which can also
  over-stem and lose meaning on other inputs).
- Both handle the regular "connect" family consistently.

## Lemmatization — dictionary-based reduction

```python
from nltk.stem import WordNetLemmatizer
lemmatizer = WordNetLemmatizer()

for w in words:
    print(w, "->", lemmatizer.lemmatize(w))
```

With no part-of-speech hint, `lemmatize()` defaults to treating every word
as a **noun** — so most words in the list came back unchanged (e.g.
"running" and "connected" are valid as nouns/adjectives, so nothing to
reduce).

Specifying the correct part of speech changes this substantially:

```python
for w in words:
    print(w, "->", lemmatizer.lemmatize(w, pos='v'))
```

```
running    -> run
runs       -> run
ran        -> run
easily     -> easily
fairly     -> fairly
connection -> connection
connected  -> connect
connecting -> connect
```

With `pos='v'`, **"ran" correctly lemmatizes to "run"** — something neither
stemmer managed, because `WordNetLemmatizer` looks up real dictionary
relationships (including irregular verb forms) instead of mechanically
stripping suffixes. "easily", "fairly", "connection" stay unchanged even
with `pos='v'` forced, because they genuinely aren't verbs — WordNet
recognizes that and leaves them alone rather than guessing.

## Stemming vs. lemmatization

| | Stemming | Lemmatization |
|---|---|---|
| Method | Mechanical suffix stripping (rule-based) | Dictionary lookup (WordNet) |
| Speed | Very fast | Slower (dictionary lookup) |
| Output | May not be a real word ("easili") | Always a real word |
| Irregular forms | Fails ("ran" -> "ran") | Succeeds ("ran" -> "run") |
| Requirement | None | Needs to know the word's part of speech |

## Takeaways

- Raw text needs explicit tokenization before any of the Week 1–3 tools
  apply — and tokenization itself is non-trivial (possessives, decimals,
  abbreviations all need special handling).
- Sentence tokenization is a trained model, not a fixed rule, because
  "period = sentence end" fails on abbreviations.
- Stemming is fast but crude: no dictionary knowledge, can produce
  non-words, fails on irregular forms.
- Lemmatization is more accurate but needs part-of-speech information to
  work correctly — without it, it silently assumes "noun" and does very
  little. Automatically determining a word's part of speech is the
  subject of Week 6 (POS tagging).