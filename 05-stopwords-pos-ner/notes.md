# 05 — Stop Words, POS Tagging, NER (NLTK book, Ch. 5, 7)

## Stop words — finally solving the FreqDist problem

Week 1 and Week 3 both ran into the same issue: raw `FreqDist` results are
dominated by function words ("the", "of", "and"...) that say nothing about
a text's actual content.

```python
from nltk.corpus import stopwords
stop_words = stopwords.words('english')
len(stop_words)  # 198
```

Applying the list to Moby Dick:

```python
filtered = [w.lower() for w in text1 if w.isalpha() and w.lower() not in stop_words]
fdist_filtered = FreqDist(filtered)
fdist_filtered.most_common(20)
```

This combines three cleanup steps at once:
- `.lower()` — normalize case (the same case-sensitivity issue seen with
  "lol"/"LOL" in Week 4's chat corpus exercise, and "and"/"And" in Genesis)
- `.isalpha()` — drop punctuation tokens
- exclude stopwords

Result: `whale` (1226), `one`, `like`, `upon`, `man`, `ship`, `ahab`, `ye`,
`sea`, `old`, `would`... — now a genuinely informative list ("this book is
about a ship, a captain, the sea, and a whale").

**Important caveat:** the 198-word list doesn't catch everything. Words
like "one", "upon", "would", "though", "yet", "still" survived the filter
even though they're mostly generic/functional in this context — the same
kind of gap seen with "unto" in Genesis (Week 4). Stopword filtering is
not a fixed, complete solution — it's an iterative process: filter, inspect
the result, extend the list with corpus-specific stopwords if needed.

## POS tagging — part-of-speech tags

```python
from nltk import pos_tag, word_tokenize

tagged = pos_tag(word_tokenize("The quick brown fox jumps over the lazy dog"))
```

```
[('The', 'DT'), ('quick', 'JJ'), ('brown', 'NN'), ('fox', 'NN'),
 ('jumps', 'VBZ'), ('over', 'IN'), ('the', 'DT'), ('lazy', 'JJ'), ('dog', 'NN')]
```

Key tags: `DT` = determiner, `JJ` = adjective, `NN` = singular noun,
`VBZ` = verb (3rd person singular present), `IN` = preposition.

**Tagger error:** "brown" was tagged `NN` (noun) instead of `JJ`
(adjective) — a mistake, since in "quick brown fox" it's clearly
describing the fox's color. The tagger is a statistical (Perceptron-based)
model, not a source of true grammatical understanding, and it isn't 100%
accurate — especially on ambiguous or unusual word placements.

**Genuine ambiguity test:**

```python
pos_tag(word_tokenize("I saw her duck"))
# [('I', 'PRP'), ('saw', 'VBD'), ('her', 'PRP'), ('duck', 'NN')]
```

"duck" is genuinely ambiguous here — it could be a noun ("her pet duck")
or a verb ("she ducked"). The tagger chose noun, most likely because
"her + noun" ("her car", "her book"...) is a far more common statistical
pattern than "her + verb". This shows the core limitation of POS tagging:
it relies on local statistical patterns, not true semantic understanding
of context — the same fundamental limitation stemmers have (Week 4), just
one level up the pipeline.

## Named Entity Recognition (NER)

NER builds directly on POS tagging — you need to know a word is a noun
(NNP, proper noun) before you can decide whether it's a named entity, which
is why POS tagging comes first in the pipeline.

```python
from nltk import ne_chunk

tagged = pos_tag(word_tokenize("Barack Obama was born in Hawaii and worked at Google."))
ne_chunk(tagged)
```

```
(S
  (PERSON Barack/NNP)
  (PERSON Obama/NNP)
  was/VBD born/VBN in/IN
  (GPE Hawaii/NNP)
  and/CC worked/VBD at/IN
  (ORGANIZATION Google/NNP)
  ./.)
```

`GPE` = Geo-Political Entity (country/state/city). Hawaii and Google were
correctly tagged. **Error:** "Barack" and "Obama" were tagged as two
separate PERSON entities instead of being merged into one — the chunker
doesn't always merge consecutive proper nouns into a single entity.

**A harder example, more errors surfaced:**

```python
tagged = pos_tag(word_tokenize("Elon Musk founded SpaceX and later acquired Twitter, now called X Corp."))
ne_chunk(tagged)
```

```
(S
  (PERSON Elon/NNP) (PERSON Musk/NNP)
  founded/VBD
  (ORGANIZATION SpaceX/NNP)
  and/CC later/RB acquired/VBD
  (PERSON Twitter/NNP)
  ,/, now/RB called/VBN X/NNP Corp/NNP ./.)
```

- "Elon"/"Musk" split into two PERSON entities again (same merging issue).
- "Twitter" **incorrectly** tagged PERSON instead of ORGANIZATION.
- "X Corp" was **not detected as an entity at all** — left as plain NNP
  tokens.

## Takeaways

- Stopword removal isn't a solved, fixed problem — the standard list
  needs iterative, corpus-specific extension.
- POS tagging and NER are both statistical models trained on a fixed
  corpus, not true language understanding — they make errors especially
  on genuine ambiguity ("duck") or names outside their training data
  ("X Corp", a newer/rebranded company name the classic NLTK NER model
  had likely never seen).
- NER errors compound POS tagging errors, since NER is built on top of
  POS tags — a pipeline where each stage's limitations carry forward
  into the next.