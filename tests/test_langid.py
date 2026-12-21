import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from langid import LangId, LangIdError, text_ngrams, train_langid
from langid.cli import main

SAMPLES = {
    "en": ("the quick brown fox jumps over the lazy dog while people are walking through the quiet village "
           "and talking about the weather. every morning the children go to school and later they play in "
           "the garden until the sun goes down behind the hills."),
    "es": ("el rápido zorro marrón salta sobre el perro perezoso mientras la gente camina por el tranquilo "
           "pueblo y habla sobre el tiempo. cada mañana los niños van a la escuela y más tarde juegan en "
           "el jardín hasta que el sol se pone detrás de las colinas."),
    "fr": ("le rapide renard brun saute par-dessus le chien paresseux pendant que les gens se promènent dans "
           "le village tranquille et parlent du temps. chaque matin les enfants vont à l'école et plus tard "
           "ils jouent dans le jardin jusqu'à ce que le soleil se couche derrière les collines."),
    "de": ("der schnelle braune fuchs springt über den faulen hund, während die leute durch das ruhige dorf "
           "gehen und über das wetter sprechen. jeden morgen gehen die kinder zur schule und später spielen "
           "sie im garten, bis die sonne hinter den hügeln untergeht."),
}

HELD_OUT = {
    "en": "the weather is nice today and we are going to the park",
    "es": "hoy hace buen tiempo y vamos a caminar por el parque",
    "fr": "il fait beau aujourd'hui et nous allons nous promener dans le parc",
    "de": "heute ist das wetter schön und wir gehen im park spazieren",
}


class TestNgrams(unittest.TestCase):
    def test_padding_and_counts(self):
        grams = text_ngrams("Hi there", 2)
        expected = {"_h": 1, "hi": 1, "i_": 1, "_t": 1, "th": 1, "he": 1, "er": 1, "re": 1, "e_": 1}
        self.assertEqual(grams, expected)

    def test_punctuation_and_case(self):
        grams = text_ngrams("A, a! a", 2)
        self.assertEqual(grams, {"_a": 3, "a_": 3})

    def test_short_word(self):
        self.assertEqual(text_ngrams("a", 3), {"_a_": 1})
        # "_go_" has length 4, so n=4 yields the single padded gram "_go_"
        self.assertEqual(text_ngrams("go", 4), {"_go_": 1})

    def test_no_letters(self):
        self.assertEqual(text_ngrams("1234 !!! ---", 3), {})
        with self.assertRaises(LangIdError):
            text_ngrams("x", 0)


class TestClassification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_langid(SAMPLES, n=3)

    def test_held_out_sentences(self):
        for lang, text in HELD_OUT.items():
            got, conf, scores = self.model.classify(text)
            self.assertEqual(got, lang, f"{text!r} -> {got} {scores}")
            self.assertGreater(conf, 0.5)
            self.assertAlmostEqual(sum(scores.values()), 1.0, places=9)

    def test_rank_order_and_scores(self):
        ranked = self.model.rank("le renard brun saute par-dessus le chien paresseux dans le jardin")
        self.assertEqual(ranked[0][0], "fr")
        self.assertEqual([c for c, _ in ranked[:1]], ["fr"])
        self.assertAlmostEqual(sum(p for _, p in ranked), 1.0, places=9)
        self.assertTrue(all(ranked[i][1] >= ranked[i + 1][1] for i in range(len(ranked) - 1)))
        scores = self.model.scores("the quick brown fox")
        self.assertEqual(set(scores), {"en", "es", "fr", "de"})
        self.assertTrue(all(isinstance(v, float) for v in scores.values()))

    def test_add_language_incremental(self):
        model = LangId(n=3)
        with self.assertRaises(LangIdError):
            model.classify("hello there")
        model.add_language("en", SAMPLES["en"])
        lang, conf, _ = model.classify("the quick brown fox jumps over the lazy dog")
        self.assertEqual(lang, "en")
        self.assertEqual(conf, 1.0)
        self.assertEqual(model.languages, ["en"])
        model.add_language("en", "hello world this is more english text about the garden and the children")
        self.assertEqual(model.classify("hello world")[0], "en")
        with self.assertRaises(LangIdError):
            model.add_language("xx", "12345 !!!")
        with self.assertRaises(LangIdError):
            model.add_language("", "hello")
        with self.assertRaises(LangIdError):
            LangId(n=0)
        with self.assertRaises(LangIdError):
            train_langid({})
        with self.assertRaises(LangIdError):
            LangId().classify("hello")

    def test_errors_on_empty_text(self):
        with self.assertRaises(LangIdError):
            self.model.classify("12345 !!!")
        with self.assertRaises(LangIdError):
            self.model.classify("")

    def test_serialisation_roundtrip(self):
        payload = self.model.to_dict()
        clone = LangId.from_dict(payload)
        for text in HELD_OUT.values():
            self.assertEqual(clone.classify(text)[0], self.model.classify(text)[0])
            self.assertAlmostEqual(clone.classify(text)[1], self.model.classify(text)[1], places=9)
        with self.assertRaises(LangIdError):
            LangId.from_dict({"bad": 1})
        with self.assertRaises(LangIdError):
            LangId(n=3, model={"en": "not a dict"})


class TestCli(unittest.TestCase):
    def test_train_and_detect(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ["train"]
            for lang, text in SAMPLES.items():
                path = os.path.join(tmp, f"{lang}.txt")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(text)
                args += ["--lang", f"{lang}={path}"]
            model_path = os.path.join(tmp, "model.json")
            args += ["--out", model_path]
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(args)
            self.assertEqual(rc, 0)
            self.assertIn("trained de, en, es, fr", buf.getvalue())
            self.assertTrue(os.path.isfile(model_path))

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--text", HELD_OUT["es"], "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["language"], "es")
            self.assertGreater(payload["confidence"], 0.5)
            self.assertAlmostEqual(sum(payload["scores"].values()), 1.0, places=4)

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--text", HELD_OUT["de"]])
            self.assertEqual(rc, 0)
            self.assertTrue(buf.getvalue().startswith("de "))

            corpus = os.path.join(tmp, "lines.txt")
            with open(corpus, "w", encoding="utf-8") as fh:
                fh.write(HELD_OUT["en"] + "\n\n" + HELD_OUT["fr"] + "\n12345 !!!\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--file", corpus, "--lines", "--json"])
            self.assertEqual(rc, 0)
            records = json.loads(buf.getvalue())
            self.assertEqual([r["line"] for r in records], [1, 3, 4])
            self.assertEqual(records[0]["language"], "en")
            self.assertEqual(records[1]["language"], "fr")
            self.assertIsNone(records[2]["language"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--file", corpus, "--lines"])
            self.assertEqual(rc, 0)
            self.assertIn("line 1: en", buf.getvalue())
            self.assertIn("(no text)", buf.getvalue())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--file", corpus])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().split()[0], "en")

            # utf-8-sig model + BOM corpus
            with open(corpus, "w", encoding="utf-8-sig") as fh:
                fh.write(HELD_OUT["es"] + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["detect", "--model", model_path, "--file", corpus, "--lines", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())[0]["language"], "es")

    def test_cli_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["train", "--lang", "en", "--out", os.path.join(tmp, "m.json")]), 2)
                self.assertEqual(main(["train", "--lang", f"en={os.path.join(tmp, 'missing.txt')}",
                                       "--out", os.path.join(tmp, "m.json")]), 2)
                self.assertEqual(main(["train", "--lang", f"en={os.path.join(tmp, 'missing.txt')}",
                                       "--out", os.path.join(tmp, "nodir", "m.json")]), 2)
                self.assertEqual(main(["detect", "--model", os.path.join(tmp, "missing.json"), "--text", "hi"]), 2)
                model_path = os.path.join(tmp, "m.json")
                en_path = os.path.join(tmp, "en.txt")
                with open(en_path, "w", encoding="utf-8") as fh:
                    fh.write(SAMPLES["en"])
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(main(["train", "--lang", f"en={en_path}", "--out", model_path]), 0)
                self.assertEqual(main(["detect", "--model", model_path]), 2)
                self.assertEqual(main(["detect", "--model", model_path, "--text", "hi",
                                       "--file", en_path]), 2)
                self.assertEqual(main(["detect", "--model", model_path, "--text", "123 !!!"]), 2)
                bad_model = os.path.join(tmp, "bad.json")
                with open(bad_model, "w", encoding="utf-8") as fh:
                    fh.write("{not json")
                self.assertEqual(main(["detect", "--model", bad_model, "--text", "hello"]), 2)


if __name__ == "__main__":
    unittest.main()
