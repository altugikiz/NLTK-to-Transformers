# 02 — Python Text Basics (NLTK book, Ch. 1 continued)

## Texts as Python lists

`text1`, `text2`, etc. behave like ordinary Python lists — each token is a
list element, so standard list operations apply directly:

```python
text1[0]     # first token
text1[-1]    # last token
```

For Moby Dick, `text1[0]` is `'['` and `text1[1]` is `'Moby'` — not a word
at all. This is because the raw Project Gutenberg source starts with a
metadata line, `[Moby Dick by Herman Melville 1851]`, which NLTK tokenizes
like any other text — the `[` and `]` end up as their own tokens. Real-world
text data is rarely clean by default; source-specific noise like this
usually needs a preprocessing/cleanup step (see Week 4).

## Indexing and slicing

```python
text1.index("monstrous")   # -> 899: first position where the word occurs
text1[6:8]                 # -> ['1851', ']']: tokens at index 6 and 7
```

`index()` finds the first occurrence position of a value. Slicing follows
standard Python rules — start inclusive, end exclusive.

## List comprehensions

```python
[len(w) for w in text1[:20]]
```

Builds a new list of word lengths for the first 20 tokens. Comprehensions
are the standard way to transform/map over a text's tokens without an
explicit `for` loop.

## Filtering with comprehensions

```python
[w for w in text1[:20] if len(w) > 4]
```

Same idea but with a condition — only keeps tokens longer than 4
characters. Combined with `set()` for uniqueness and `sorted()` for
readability, this becomes a simple way to surface a text's more
distinctive vocabulary:

```python
sorted(set(w for w in text1 if len(w) > 15))
```

returned Moby Dick's long/technical words (circumnavigation,
uncomfortableness, indiscriminately...) — reflecting Melville's
descriptive, multi-domain vocabulary already noted in Week 1's lexical
diversity comparison.

## Combining length and frequency

Long words alone don't tell you what's actually characteristic of a text —
a 15-letter word used once is just noise. Combining a length filter with
`FreqDist` surfaces words that are both non-trivial **and** genuinely
frequent in that specific text:

```python
fdist1 = FreqDist(text1)
sorted(w for w in set(text1) if len(w) > 7 and fdist1[w] > 7)
```

For Moby Dick this returned the book's actual "signature" vocabulary —
character names (Bulkington, Fedallah, Jeroboam), place names (Nantucket,
Greenland, Mediterranean), and thematic words (Leviathan) — rather than
generic long words. This is a much better way to characterize what a text
is actually about than raw `FreqDist.most_common()` (which is dominated by
stopwords, per Week 1) or a bare length filter (which surfaces rare
one-off words).

## Frequency distribution of word lengths

```python
fdist_len = FreqDist(len(w) for w in text1)
fdist_len.most_common()
```

This applies `FreqDist` to word *lengths* instead of words themselves —
each entry is `(length, count)`. For Moby Dick, 3-letter words are the
most common (50,223), followed by 1-letter (47,933, mostly punctuation and
"I"/"a"), then 4-letter, 2-letter, and so on, with a long tail down to a
handful of 15+ letter words. `most_common()` sorts by count, not by
length, so the output order looks unordered by length at first glance.

This confirms, from a different angle, what Week 1's `FreqDist` on raw
words already showed: short words (mostly stopwords and punctuation)
dominate any English text by sheer count, while longer, more meaningful
words are comparatively rare individually — even if collectively they
carry most of a text's actual content.

## Takeaways

- A text object in NLTK is just a list of tokens — all standard Python
  list/indexing/comprehension tools apply.
- Raw tokenized text includes source artifacts (metadata brackets, etc.)
  that need cleanup before serious analysis.
- Filtering by length + frequency together is a much better way to find a
  text's characteristic vocabulary than either alone.
- The word-length distribution reinforces the stopword-dominance problem
  from Week 1 from a structural angle: short words are simply far more
  numerous in English.