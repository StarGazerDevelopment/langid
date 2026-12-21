"""Character n-gram language identification (stdlib only)."""
from __future__ import annotations

import json
import math
import os


class LangIdError(ValueError):
    pass


def _words(text):
    words = []
    current = []
    for ch in text.lower():
        if ch.isalpha():
            current.append(ch)
        else:
            if current:
                words.append("".join(current))
                current = []
    if current:
        words.append("".join(current))
    return words


def text_ngrams(text, n=3):
    """Return {ngram: count} over '_'-padded lowercased words."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise LangIdError("n must be a positive integer")
    counts = {}
    for word in _words(text):
        padded = "_" + word + "_"
        # a short word still yields at least one n-gram of its padded form
        if len(padded) < n:
            padded = padded + "_" * (n - len(padded))
        for i in range(len(padded) - n + 1):
            gram = padded[i:i + n]
            counts[gram] = counts.get(gram, 0) + 1
    return counts


class LangId:
    def __init__(self, n=3, model=None):
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise LangIdError("n must be a positive integer")
        self.n = n
        self.counts = {}  # language -> {ngram: count}
        self._cache = None
        if model is not None:
            for code, grams in model.items():
                if not isinstance(grams, dict):
                    raise LangIdError(f"profile for {code!r} must be a mapping")
                self.counts[str(code)] = {str(k): int(v) for k, v in grams.items()}

    @property
    def languages(self):
        return sorted(self.counts)

    def add_language(self, code, text):
        if not isinstance(code, str) or not code:
            raise LangIdError("language code must be a non-empty string")
        grams = text_ngrams(text, self.n)
        if not grams:
            raise LangIdError(f"no alphabetic text to train language {code!r}")
        profile = self.counts.setdefault(code, {})
        for gram, count in grams.items():
            profile[gram] = profile.get(gram, 0) + count
        self._cache = None
        return self

    def _finalise(self):
        if self._cache is not None:
            return self._cache
        if not self.counts:
            raise LangIdError("model has no languages; train it first")
        vocab = set()
        for profile in self.counts.values():
            vocab.update(profile)
        v = len(vocab)
        if v == 0:
            raise LangIdError("model vocabulary is empty")
        tables = {}
        defaults = {}
        for code, profile in self.counts.items():
            total = sum(profile.values())
            if total == 0:
                raise LangIdError(f"language {code!r} has no training n-grams")
            denominator = total + v
            tables[code] = {gram: math.log((count + 1) / denominator) for gram, count in profile.items()}
            defaults[code] = math.log(1.0 / denominator)
        self._cache = (tables, defaults, v)
        return self._cache

    def scores(self, text):
        """Return {language: unnormalised log score}."""
        grams = text_ngrams(text, self.n)
        if not grams:
            raise LangIdError("no alphabetic text to classify")
        tables, defaults, _v = self._finalise()
        result = {}
        for code in self.counts:
            table = tables[code]
            default = defaults[code]
            total = 0.0
            for gram, count in grams.items():
                total += count * table.get(gram, default)
            result[code] = total
        return result

    def rank(self, text):
        """Sorted [(language, posterior_probability), ...], most likely first."""
        raw = self.scores(text)
        if len(raw) == 1:
            only = next(iter(raw))
            return [(only, 1.0)]
        max_v = max(raw.values())
        exps = {code: math.exp(value - max_v) for code, value in raw.items()}
        total = sum(exps.values())
        ranked = [(code, exps[code] / total) for code in raw]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked

    def classify(self, text):
        """Return (language, confidence, {language: probability})."""
        ranked = self.rank(text)
        language, confidence = ranked[0]
        return language, confidence, dict(ranked)

    def to_dict(self):
        return {"n": self.n, "profiles": {code: dict(profile) for code, profile in self.counts.items()}}

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or "profiles" not in payload:
            raise LangIdError("model payload must be a dict with 'profiles'")
        n = payload.get("n", 3)
        return cls(n=n, model=payload["profiles"])

    def save(self, path):
        payload = self.to_dict()
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, path):
        if not os.path.isfile(path):
            raise LangIdError(f"model file not found: {path}")
        try:
            with open(path, "r", encoding="utf-8-sig") as fh:
                payload = json.load(fh)
        except (OSError, ValueError) as exc:
            raise LangIdError(f"cannot load model {path}: {exc}")
        return cls.from_dict(payload)


def train_langid(samples, n=3):
    """samples: {language_code: training_text}."""
    if not isinstance(samples, dict) or not samples:
        raise LangIdError("samples must be a non-empty {language: text} mapping")
    model = LangId(n=n)
    for code, text in samples.items():
        model.add_language(code, text)
    return model
