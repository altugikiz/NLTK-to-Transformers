# 01 — NLP Concepts (NLTK book, Ch. 1)

## Loading the book's texts

```python
from nltk.book import *
```

Loads `text1`...`text9` — nine texts of different genres (novel, religious
text, political speeches, chat logs, screenplay, newspaper, personal ads),
deliberately varied so different techniques produce meaningfully different
results across them.

## Concordance — viewing a word in context

```python
text1.concordance("monstrous")
```

Shows every occurrence of a word together with its surrounding context.
In Moby Dick, "monstrous" consistently appears in contexts about size and
dread ("monstrous size", "monstrous bulk", "monstrous cannibal") — this
shows a word's real usage pattern, not just its dictionary definition.

## Similar — statistical context-based similarity

```python
text1.similar("monstrous")
```

Finds words that appear in similar surrounding contexts. For "monstrous"
in Moby Dick this returned mostly adjectives (true, contemptible,
abundant, curious...) — NLTK found this purely from context statistics,
with no grammar knowledge at all. This is a frequency-based ancestor of
the idea behind Word2Vec (Week 8), where similarity is learned from
context instead of counted from it.

## Common contexts — shared usage between two words

```python
text2.common_contexts(["monstrous", "very"])
```

On Sense and Sensibility, this returned patterns like `am_glad`,
`a_pretty`, `is_pretty`, `be_glad` — showing that in Austen's language,
"monstrous" is used exactly like "very" (as an intensity adverb, e.g.
"monstrous pretty"), not in its literal sense of "monster-like." This is
a period/dialect usage difference the word's dictionary definition alone
wouldn't reveal.

## Dispersion plot — usage over the length of a text

```python
text4.dispersion_plot(["citizens", "democracy", "freedom", "duties", "America"])
```

Plots where in the text (x-axis = word position) each chosen word occurs.
Run on the Inaugural Address Corpus (chronologically ordered presidential
speeches), this revealed a clear shift in political rhetoric over time:

- **"citizens"** and **"freedom"** appear consistently dense throughout.
- **"democracy"** is almost absent early on, then becomes noticeably
  dense toward the end of the corpus — the word became more central in
  later speeches.
- **"duties"** shows the opposite pattern: dense early, sparse later —
  early speeches lean on a duty/responsibility-oriented vocabulary that
  fades in modern ones.
- **"America"** also becomes markedly denser toward the end.

This showed that a single visualization can surface a real shift in theme
(duty-oriented language → democracy/nation-oriented language) across two
centuries of speeches.

## FreqDist — frequency distribution

```python
fdist1 = FreqDist(text1)
fdist1.most_common(20)
```

Returns the most frequent tokens in a text. The result for Moby Dick was
almost entirely punctuation and **stopwords** (the, of, and, a, to, in,
that...) — none of it tells you anything about what the book is actually
about, since these are the most frequent tokens in nearly any English
text. This is the core motivation for **stopword removal**, covered later
in Week 6 (`05-stopwords-pos-ner`): raw frequency alone doesn't surface
meaningful content, it has to be filtered first.

## Lexical diversity

```python
len(set(text)) / len(text)
```

Ratio of distinct words to total tokens — its inverse roughly tells you
how many times each distinct word is reused on average.

| Text | Tokens | Vocabulary | Lexical diversity | Avg. reuse per word |
|---|---|---|---|---|
| Moby Dick (text1) | 260,819 | 19,317 | 0.074 | ~13.5x |
| Sense and Sensibility (text2) | 141,576 | 6,833 | 0.048 | ~20.7x |

Melville's vocabulary is more diverse than Austen's. The likely explanation
isn't a difference in writing style so much as **subject matter**: Moby
Dick covers many different domains (seafaring terminology, philosophy,
scientific description), which pulls in a wider vocabulary, while Sense
and Sensibility centers mostly on social relationships and dialogue — a
narrower but deeper word pool. (Caveat: lexical diversity is also
sensitive to text length — the rate of new-word introduction naturally
slows as a text gets longer — so this comparison isn't fully
length-normalized.)

## Collocations — words that co-occur more than chance predicts

```python
text4.collocations()
```

Finds word pairs that appear together far more often than their individual
frequencies would predict by chance — not just "two common words next to
each other," but a statistically unusual pairing. On the Inaugural Address
Corpus this returned expected political/formal phrases: "United States",
"fellow citizens", "Vice President", "Federal Government". Like `similar()`,
this uses no grammar rules — purely bigram frequency compared against
expected frequency under independence.

## Takeaways

- Several of these tools (`similar`, `collocations`) find structure in
  language using pure statistics, with zero grammatical knowledge — a
  useful contrast to keep in mind once we get to embedding-based methods.
- Raw frequency is dominated by stopwords and is not useful on its own —
  a recurring problem that motivates the next stage of preprocessing.
- Corpus choice matters: dispersion plots and collocations are far more
  informative on a chronological/formal corpus (Inaugural Addresses) than
  they would be on a single static novel.