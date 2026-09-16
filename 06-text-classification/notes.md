# 06 — Text Classification (NLTK book, Ch. 6)

## The dataset: movie_reviews

```python
from nltk.corpus import movie_reviews
movie_reviews.categories()   # ['neg', 'pos']
len(movie_reviews.fileids()) # 2000
```

2000 movie reviews, pre-labeled positive/negative, stored as many small
files grouped by category (`neg/cv000_29416.txt`, ...) — the same
many-files-per-category structure seen in the Brown Corpus (Week 3).

## Why text needs to become numbers/features

A model like Naive Bayes can't take raw text as input — it only works with
numeric/boolean features. So every review has to be converted into a
feature representation before training.

The approach used here: pick the N most frequent words across the whole
corpus, then represent each review as a True/False table of "does this
word appear in this review?" for each of those N words.

```python
from nltk import FreqDist

all_words = FreqDist(w.lower() for w in movie_reviews.words())
word_features = list(all_words)[:2000]
```

As expected, the top of this list is dominated by stopwords/punctuation
(",", "the", ".", "a", "and"...) — the same pattern from Week 1's raw
FreqDist. Unlike earlier weeks, we deliberately don't filter these out
here: Naive Bayes will statistically learn on its own that a word
appearing equally often in both classes isn't a useful signal, so leaving
them in costs little.

## Turning a review into a feature set

```python
def document_features(document):
    document_words = set(document)
    features = {}
    for word in word_features:
        features['contains({})'.format(word)] = (word in document_words)
    return features
```

For each of the 2000 chosen words, this asks "is this word present in this
review?" and records True/False. A review becomes a 2000-entry True/False
table — e.g. `{"contains(boring)": True, "contains(great)": False, ...}`.

## Where the model learns "sentiment" from

The model has no built-in notion that "boring" is negative. What it
actually does: since every review in the corpus already comes with a
human-assigned label (`pos`/`neg`), training means counting — across all
labeled examples, how often does a given word's presence (True) coincide
with each label? If reviews containing "boring" are labeled `neg` 90% of
the time, the model learns "boring present -> likely neg" purely as a
statistical correlation, not as an understanding of what "boring" means.

## Building the labeled dataset

```python
documents = [(list(movie_reviews.words(fileid)), category)
             for category in movie_reviews.categories()
             for fileid in movie_reviews.fileids(category)]

featuresets = [(document_features(doc), category) for (doc, category) in documents]
```

Produces 2000 `(feature_table, label)` pairs — one per review.

## Train/test split

```python
import random
random.shuffle(featuresets)

train_set = featuresets[200:]  # 1800
test_set = featuresets[:200]   # 200
```

Shuffling first is essential — the raw file order is grouped by category
(`neg` files first, then `pos`), so an unshuffled split would put only
negative reviews in the test set. Splitting into train/test is the basic
principle of evaluating a model honestly: testing on the same data it was
trained on would let it "memorize" and look artificially accurate.

## Training and evaluating

```python
from nltk import NaiveBayesClassifier, classify

classifier = NaiveBayesClassifier.train(train_set)
classify.accuracy(classifier, test_set)  # 0.79
```

79% accuracy on unseen data — well above the 50% baseline for a random
guess on a binary task, so the model is genuinely learning something, even
if far from perfect.

## Most informative features

```python
classifier.show_most_informative_features(15)
```

Two distinct kinds of signal showed up:

- **Genuine sentiment words**, matching human intuition: "outstanding"
  (10.8:1 pos), "wonderfully" (6.4:1 pos), and on the negative side
  "waste"/"wasted"/"awful"/"poorly"/"ridiculous"/"unfunny"/"lame".
- **Proper nouns acting as sentiment proxies**: "mulan" (9.0:1 pos),
  "seagal" (7.8:1 **neg**), "flynt" (5.7:1 pos), "damon" (5.2:1 pos),
  "jedi" (4.7:1 pos). These are actor/film names, not sentiment words at
  all — "seagal" carries no inherent negative meaning, but in this
  specific corpus, reviews mentioning Steven Seagal skewed heavily
  negative, so the model picked it up as a strong negative signal.

This shows the model has no real understanding of sentiment — only
corpus-specific statistical correlations. A word like "seagal" is a signal
here purely because of this dataset's composition (which films happened to
get reviewed, and how they were received); it likely wouldn't be
predictive at all on a different movie review dataset. This is a small,
concrete example of a model overfitting to dataset-specific quirks rather
than learning a generalizable concept.

## Takeaways

- Text classification with Naive Bayes requires converting text into
  fixed-size boolean/numeric feature vectors first — the model can't see
  raw text.
- "Learning sentiment" here just means counting word/label co-occurrence
  statistics across labeled training examples — no semantic understanding
  involved.
- A proper train/test split is essential to measure real generalization,
  not memorization.
- `show_most_informative_features` makes the model's reasoning
  inspectable, and reveals that some of its strongest signals are
  dataset-specific artifacts (proper nouns) rather than genuine sentiment
  indicators — a concrete illustration of overfitting to a specific
  corpus.