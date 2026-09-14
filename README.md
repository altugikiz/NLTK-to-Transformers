# NLTK-to-Transformers

Personal study notes and code, following the NLTK book chapter by chapter
alongside the companion Deep Learning Specialization slides.

## Sources

- **Main textbook:** Steven Bird, Ewan Klein, Edward Loper — *Natural Language
  Processing with Python* (O'Reilly), free online at https://www.nltk.org/book/
- **Secondary source:** Andrew Ng's Deep Learning Specialization — Course 5
  (Sequence Models), used for the word embeddings / seq2seq / attention /
  transformers portion

## Structure

Each folder corresponds to a study week and contains:
- `notebook.ipynb` — code walkthrough and hands-on exercises
- `notes.md` — concept summary, formulas, and key code snippets for quick review

## Week-to-folder mapping

| Folder | Week | Topic | Primary source |
|---|---|---|---|
| `00-introduction` | 0 | Introduction, environment setup | — |
| `01-nlp-concepts` | 1 | NLP concepts | NLTK book Ch. 1 |
| `02-python-text-basics` | 2 | Python text basics | NLTK book Ch. 1 |
| `03-nlp-workflow` | 3 | Basic NLP workflow | NLTK book Ch. 1–2 |
| `04-tokenization-stemming` | 4 | Tokenization, stemming | NLTK book Ch. 3 |
| — | 5 | Midterm I | — |
| `05-stopwords-pos-ner` | 6 | Stop words, sentence matching, POS tagging, NER | NLTK book Ch. 5, 7 |
| `06-text-classification` | 7 | Text classification basics | NLTK book Ch. 6 |
| `07-word2vec` | 8 | ANN for NLP, Word2Vec | Andrew Ng C5_W1 |
| `08-semantic-analysis` | 9 | Semantic analysis | NLTK book Ch. 2/5 (WordNet) + embeddings |
| — | 10 | Midterm II | — |
| `09-topic-modeling` | 11 | Topic modeling | external source (TBD) |
| `10-lstm` | 12 | LSTM | external source (TBD) |
| `11-seq2seq-attention` | 13 | Seq2Seq and attention mechanisms | Andrew Ng C5_W2/W3 |
| `12-transformers` | 14 | Transformers | Andrew Ng C5_W4 |

## Setup

\`\`\`bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader book
\`\`\`