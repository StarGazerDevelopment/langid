"""CLI for langid (stdlib only)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from langid.langid import LangId, LangIdError


def _read_text_file(path):
    if not os.path.isfile(path):
        raise LangIdError(f"file not found: {path}")
    with open(path, "r", encoding="utf-8-sig") as fh:
        return fh.read()


def _split_lang_spec(spec):
    if "=" not in spec:
        raise LangIdError(f"expected CODE=FILE, got {spec!r}")
    code, _, path = spec.partition("=")
    code = code.strip()
    path = path.strip()
    if not code or not path:
        raise LangIdError(f"expected CODE=FILE, got {spec!r}")
    return code, path


def build_parser():
    parser = argparse.ArgumentParser(prog="langid", description="Character n-gram language identifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="Build a model from CODE=FILE samples and save JSON")
    p.add_argument("--lang", action="append", required=True, help="CODE=FILE (repeatable)")
    p.add_argument("--n", type=int, default=3, help="n-gram size (default 3)")
    p.add_argument("--out", required=True, help="Output model JSON path")

    p = sub.add_parser("detect", help="Classify text using a trained model")
    p.add_argument("--model", required=True, help="Model JSON path")
    p.add_argument("--text", default=None)
    p.add_argument("--file", default=None)
    p.add_argument("--lines", action="store_true", help="Classify each non-empty line of --file")
    p.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        if args.command == "train":
            model = LangId(n=args.n)
            for spec in args.lang:
                code, path = _split_lang_spec(spec)
                model.add_language(code, _read_text_file(path))
            parent = os.path.dirname(os.path.abspath(args.out))
            if parent and not os.path.isdir(parent):
                raise LangIdError(f"output directory does not exist: {parent}")
            model.save(args.out)
            vocab = len(set().union(*[set(p) for p in model.counts.values()]))
            print(f"trained {', '.join(model.languages)} (n={model.n}, shared vocab={vocab}) -> {args.out}")
            return 0
        if args.command == "detect":
            model = LangId.load(args.model)
            if bool(args.text) == bool(args.file):
                raise LangIdError("pass exactly one of --text or --file")
            if args.file:
                content = _read_text_file(args.file)
                if not args.lines:
                    args.text = content
                else:
                    records = []
                    for line_no, line in enumerate(content.splitlines(), start=1):
                        if not line.strip():
                            continue
                        try:
                            lang, conf, _scores = model.classify(line)
                        except LangIdError:
                            records.append({"line": line_no, "text": line, "language": None, "confidence": None})
                            continue
                        records.append({"line": line_no, "text": line, "language": lang,
                                        "confidence": round(conf, 6)})
                    if args.json:
                        print(json.dumps(records, ensure_ascii=False, indent=2))
                    else:
                        for rec in records:
                            if rec["language"] is None:
                                print(f"line {rec['line']}: (no text)")
                            else:
                                print(f"line {rec['line']}: {rec['language']} {rec['confidence']:.2f}  {rec['text']}")
                    return 0
            lang, conf, scores = model.classify(args.text)
            payload = {
                "language": lang,
                "confidence": round(conf, 6),
                "scores": {code: round(p, 6) for code, p in sorted(scores.items(), key=lambda kv: -kv[1])},
            }
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"{lang} ({conf:.2f})")
            return 0
    except (LangIdError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 1


if __name__ == "__main__":
    sys.exit(main())
