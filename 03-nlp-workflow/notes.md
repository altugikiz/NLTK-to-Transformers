# 03 — NLP Workflow: Working with Corpora (NLTK book, Ch. 2 start)

## What a corpus is

A **corpus** (plural: corpora) is a structured collection of text
assembled for a specific purpose — as opposed to a single text, a corpus
is usually organized (categorized, labeled) so it supports comparison
across different types of writing.

`text1..text9` (Week 1) were technically corpora too, but in their
simplest form — flat lists of tokens. The **Brown Corpus** is a more
"real" example of a corpus because it is:

1. **Categorized** — split into 15 genres: adventure, belles_lettres,
   editorial, fiction, government, hobbies, humor, learned, lore, mystery,
   news, religion, reviews, romance, science_fiction.
2. **Deliberately balanced** — compiled at Brown University in 1961 to
   represent a broad, balanced sample of American English writing.
3. **A standard linguistic reference** — long used to compare how English
   is used differently across genres.

The value of a categorized corpus is comparison: a pattern found in one
text alone (e.g. Moby Dick) might just be that author's style, but the
same pattern checked *across categories* reveals genre-level tendencies.

## Accessing categories

```python
from nltk.corpus import brown
brown.categories()
```

Returns the 15 genre labels. Words for a specific category:

```python
news_text = brown.words(categories='news')
```

Behaves like the `text1..text9` objects from Week 1 — a flat list of
tokens, just filtered to one genre.

## Comparing word usage across categories

```python
from nltk import FreqDist

for category in ['news', 'romance', 'government', 'humor']:
    words = brown.words(categories=category)
    fdist = FreqDist(w.lower() for w in words)
    print(category, fdist['can'], fdist['could'])
```

Result:

| Category | can | could |
|---|---|---|
| news | 94 | 87 |
| romance | 79 | 195 |
| government | 119 | 38 |
| humor | 17 | 33 |

**romance** strongly favors "could" — narrative fiction told largely in
past tense. **government** strongly favors "can" — formal/authoritative
writing tends toward present-tense permission/capability statements
("the committee can..."). **news** is roughly balanced. This shows that a
single word's raw frequency means little on its own; the same count
compared *across genres* reveals a genre's grammatical tendencies (here,
tense preference tied to narrative vs. formal register).

## ConditionalFreqDist — generalizing the comparison

```python
from nltk import ConditionalFreqDist

cfd = ConditionalFreqDist(
    (genre, word)
    for genre in ['news', 'romance', 'government', 'humor']
    for word in brown.words(categories=genre)
)
cfd.tabulate(
    conditions=['news', 'romance', 'government', 'humor'],
    samples=['can', 'could', 'may', 'might', 'must', 'will']
)
```

Result:

```
           can could   may might  must  will
      news  93    86    66    38    50   389
   romance  74   193    11    51    45    43
government 117    38   153    13   102   244
     humor  16    30     8     8     9    13
```

This is the general-purpose tool for "which word occurs how often, per
condition/category" questions — the manual loop above is what
`ConditionalFreqDist` does automatically, extended to more modal verbs at
once. New patterns emerge with the fuller set: **government** also favors
"may" (153) and "must" (102) — authoritative/permission language. **news**
has a strikingly high "will" (389) — news writing frequently refers to
future events ("prices will rise", "the committee will meet").
`ConditionalFreqDist` + `tabulate` is the standard NLTK combination for
this kind of cross-category comparison — a far more primitive, purely
statistical ancestor of the "semantic comparison" work embeddings will do
later (Week 8–9).

## Corpus file structure

```python
brown.fileids(categories='news')
# -> ['ca01', 'ca02', 'ca03', 'ca04', 'ca05', ...]
```

A "category" isn't literally one document — it's a group of many separate
source files (Brown Corpus is composed of hundreds of short documents,
grouped by genre). This is how most real corpora are organized: labeled
groups of many individual files, not single monolithic texts.

## Takeaways

- A corpus's value comes from being organized/categorized — comparison
  across categories reveals patterns a single text can't.
- Raw word counts are only meaningful in a comparative frame (across
  genres, across texts) — this echoes the stopword-dominance lesson from
  Week 1 from a different angle.
- `ConditionalFreqDist` is the standard tool for "frequency broken down by
  condition" questions, and scales the manual per-category loop pattern
  to many categories/words at once.
- Real corpora are typically many small files grouped under category
  labels, not one large document per category.