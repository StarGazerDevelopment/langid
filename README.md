# langid

Zero-dependency **language identification** for text datasets (Python 3.8+
stdlib only). Character n-grams with word-boundary padding and a
Laplace-smoothed naive Bayes classifier over per-language profiles. Train it
in memory or from the CLI, save the model as JSON, and classify text.

## Usage

```bash
python -m langid train --lang en=en.txt --lang es=es.txt --lang fr=fr.txt --out model.json
python -m langid detect --model model.json --text "hoy hace buen tiempo y vamos al parque"
python -m langid detect --model model.json --file corpus.txt --lines --json
```

```python
from langid import LangId, text_ngrams, train_langid

model = train_langid({"en": english_text, "es": spanish_text, "de": german_text})
lang, confidence, scores = model.classify("heute ist das wetter schön")
ranking = model.rank("le renard saute par-dessus le chien")   # [("fr", 0.98), ...]
model.save("model.json")
loaded = LangId.load("model.json")
```

## How it works

- `text_ngrams(text, n=3)` — lowercases, splits on non-alphabetic characters
  (Unicode-aware: any script works), pads each word with `_` on both sides,
  and returns character n-grams of the padded words with counts. Example:
  `text_ngrams("Hi there", 2)` → `_h, hi, i_, _t, th, he, er, re, e_`.
- Training counts n-grams per language; classification sums
  `count(ngram) * log P(ngram | language)` where
  `P(ngram | lang) = (count + 1) / (total_ngrams + V)` and `V` is the shared
  vocabulary size (Laplace smoothing). Scores are softmaxed into posterior
  probabilities; classification returns `(language, confidence, scores)`.
- `LangId(model=None, n=3)` supports incremental `add_language(code, text)`
  then `classify` (finalisation is lazy, so adding text later invalidates the
  cache). `to_dict()` / `from_dict()` / `save()` / `load()` serialise counts
  only (vocab/probabilities are recomputed).
- `train_langid(samples, n=3)` — convenience wrapper.

## Honest scope

- Statistical classifier: accuracy depends on training data size and language
  similarity. Short strings (a few characters, brand names, code identifiers)
  are unreliable; closely related languages (e.g. Spanish/Portuguese,
  Norwegian/Danish) need more data and may still be confused.
- No built-in pre-trained model is shipped: train on your own corpus (a few
  hundred KB per language is typically plenty). No script/language code
  normalisation beyond Unicode lowercasing.
- Character n-grams only: no word dictionaries or script detection; digits
  and punctuation are discarded.
- Scores are model-relative posteriors, not calibrated probabilities.
- `min_count` pruning is not implemented; very large corpora produce large
  JSON models (vocab = union of n-grams, typically tens of thousands of
  entries for a few languages).

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover exact n-gram extraction (including boundary padding and
punctuation handling), correct classification of held-out sentences in
English/Spanish/French/German, probability normalisation and ranking,
incremental training, `to_dict`/`from_dict` and file round-trip, CLI
`train`/`detect` (text, file, `--lines`, `--json`), and error handling
(empty text, no languages, untrained model, missing file).

## License

MIT
