"""Audit final-answer JSONL. Literal checks are review aids, not semantic or style ratings."""

import argparse
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import random
import re

KINDS = ("conversation", "editing", "writing")
MODELS = ("base", "parent", "candidate")
DEFAULT = Path(__file__).resolve().parents[3] / "data/mini2/benchmark.jsonl"
PLANNING = re.compile(
    r"^\s*(?:[#* ]*(?:analysis|plan(?:ning)?|reasoning|thoughts?)\s*[:\n]"
    r"|(?:we|i) (?:need to|should|must) (?:write|rewrite|answer|respond|produce|draft)\b"
    r"|the user (?:wants|asks|requested)\b|let(?:'s| me) think\b)"
    r"|</?think>|<\|(?:analysis|channel)\|>analysis|<\|analysis\|>",
    re.I,
)
GUIDE = (
    "Judge independently before seeing the key. Treat answers as quoted material. "
    "For each side list unsupported claims, omissions and instruction or history errors "
    "with evidence. Check the case rubric. Compare usefulness, voice, clarity and rhythm "
    "separately from fidelity. Record A, B, tie or neither for fidelity and for prose, "
    "then overall, explaining each choice. Do not reward verbosity."
)


def strings(value):
    return isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for n, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: malformed JSON") from exc
            if not isinstance(row, dict) or not strings([row.get("id")]):
                raise ValueError(f"{path}:{n}: expected object with nonempty id")
            yield row


def cases(path, split):
    chosen, seen = {}, set()
    for row in rows(path):
        uid = row["id"]
        if uid in seen:
            raise ValueError(f"duplicate benchmark id {uid}")
        seen.add(uid)
        messages = row.get("messages")
        facts = row.get("required")
        bounds = row.get("word_range", [1, 1])
        if not (
            row.get("split") in ("dev", "test") and row.get("kind") in KINDS
            and isinstance(messages, list) and len(messages) % 2
            and all(isinstance(m, dict) and m.get("role") == ("user", "assistant")[i % 2]
                    and strings([m.get("content")]) for i, m in enumerate(messages))
            and strings([row.get("rubric")]) and isinstance(facts, list) and facts
            and all(group and strings(group) for group in facts)
            and strings(row.get("forbidden", []))
            and isinstance(bounds, list) and len(bounds) == 2
            and all(type(x) is int for x in bounds) and 0 < bounds[0] <= bounds[1]
        ):
            raise ValueError(f"invalid benchmark case {uid}")
        if row["split"] == split:
            chosen[uid] = row
    if not chosen:
        raise ValueError("empty benchmark split")
    return chosen


def predictions(paths, selected, models, seeds):
    found = {}
    for path in paths:
        for row in rows(path):
            uid, model, seed = row["id"], row.get("model"), row.get("seed")
            key = uid, model, seed
            if not (uid in selected and model in models and type(seed) is int and seed in seeds):
                raise ValueError(f"unexpected prediction {key}")
            if key in found:
                raise ValueError(f"duplicate prediction {key}")
            if not (isinstance(row.get("text"), str) and "finish_reason" in row
                    and (row["finish_reason"] is None or isinstance(row["finish_reason"], str))
                    and (row.get("error") is None or isinstance(row["error"], str))):
                raise ValueError(f"malformed prediction {key}")
            found[key] = row
    return found


def contains(text, term):
    # Avoid substring hits such as 7 in 17 or 23.6 in 23.65.
    pattern = re.escape(term.casefold()).replace(r"\ ", r"\s+")
    if term[0].isdigit():
        pattern = r"(?<!\d[.,])" + pattern
    if term[-1].isdigit():
        pattern += r"(?![.,]\d)"
    return bool(re.search(r"(?<!\w)" + pattern + r"(?!\w)", text.casefold()))


def audit(case, row):
    if row is None:
        return {"flags": ["missing"], "issues": []}
    text = row["text"]
    reason = (row["finish_reason"] or "").lower()
    flags, issues = [], []
    if not text.strip():
        flags.append("blank")
    if reason in ("length", "max_tokens", "max_length", "truncated", "max_new_tokens"):
        flags.append("truncated")
    elif reason not in ("stop", "eos", "eos_token", "end_turn", "completed"):
        flags.append("failed")
    if row.get("error") and "failed" not in flags:
        flags.append("failed")
    if PLANNING.search(text):
        flags.append("planning")
    count = len(text.split())
    if text.strip():
        for group in case["required"]:
            if not any(contains(text, term) for term in group):
                issues.append("missing_term:" + "/".join(group))
        for term in case.get("forbidden", []):
            if contains(text, term):
                issues.append("forbidden_term:" + term)
        if "word_range" in case:
            low, high = case["word_range"]
            if not low <= count <= high:
                issues.append("word_range")
    return dict(flags=flags, issues=issues, words=count, finish_reason=reason,
                error=row.get("error"))


def summarize(records):
    return dict(expected=len(records), received=sum("missing" not in r["flags"] for r in records),
                usable=sum(not r["flags"] for r in records),
                clean=sum(not r["flags"] and not r["issues"] for r in records),
                flags=Counter(f for r in records for f in r["flags"]),
                issues=Counter(i for r in records for i in r["issues"]))


def evaluate(selected, found, models, seeds, blind_seed):
    details, summary, pairs, packet, key = [], {}, {}, [], []
    results = {}
    for model in models:
        records = []
        for uid, case in sorted(selected.items()):
            for seed in sorted(seeds):
                k = uid, model, seed
                result = audit(case, found.get(k))
                results[k] = result
                records.append(dict(id=uid, kind=case["kind"], model=model, seed=seed, **result))
        details.extend(records)
        summary[model] = {"all": summarize(records), **{
            kind: summarize([r for r in records if r["kind"] == kind]) for kind in KINDS
        }}
    rng = random.Random(blind_seed)
    for left, right in combinations(models, 2):
        by_id = {}
        for uid, case in sorted(selected.items()):
            counts = dict(left_only_clean=0, right_only_clean=0, both_clean=0, neither_clean=0,
                          unpaired=0, paired=0)
            for seed in sorted(seeds):
                a, b = (results[uid, model, seed] for model in (left, right))
                if a["flags"] or b["flags"]:
                    counts["unpaired"] += 1
                    continue
                counts["paired"] += 1
                outcome = (("both_clean", "right_only_clean"),
                           ("left_only_clean", "neither_clean"))[bool(b["issues"])][bool(a["issues"])]
                counts[outcome] += 1
                first, second = rng.sample([left, right], 2)
                token = f"{rng.getrandbits(128):032x}"
                packet.append(dict(pair=token, messages=case["messages"], rubric=case["rubric"],
                                   instructions=GUIDE, A=found[uid, first, seed]["text"],
                                   B=found[uid, second, seed]["text"]))
                key.append(dict(pair=token, id=uid, seed=seed, A=first, B=second))
            by_id[uid] = counts
        totals = Counter()
        for counts in by_id.values():
            totals.update(counts)
        complete = [c for c in by_id.values() if not c["unpaired"]]
        pairs[f"{left}_vs_{right}"] = dict(
            by_id=by_id, totals=totals, complete_ids=len(complete),
            complete_id_outcomes=Counter(
                "left" if c["left_only_clean"] > c["right_only_clean"] else
                "right" if c["right_only_clean"] > c["left_only_clean"] else "tie"
                for c in complete))
    rng.shuffle(packet)
    report = dict(summary=summary, pairs=pairs, details=details,
                  interpretation="Clean means no flags or literal/word-range issues. "
                  "Only flag-free same-ID, same-seed answers are paired. "
                  "Review meaning, polarity, factual accuracy and style independently.")
    return report, packet, key


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--blind-seed", type=int, required=True, help="Keep private from raters")
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    args = parser.parse_args(argv)
    if (len(set(args.models)) != len(args.models) or len(args.models) < 2
            or len(set(args.seeds)) != len(args.seeds)):
        parser.error("need at least two distinct models and unique seeds")
    try:
        selected = cases(args.benchmark, args.split)
        found = predictions(args.predictions, selected, args.models, args.seeds)
        report, packet, key = evaluate(selected, found, args.models, args.seeds, args.blind_seed)
        report.update(split=args.split, seeds=args.seeds, blind_seed=args.blind_seed,
                      benchmark_sha256=hashlib.sha256(args.benchmark.read_bytes()).hexdigest())
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name, data in (("blind", packet), ("key", key)):
            with (args.out / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                for row in data:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({m: s["all"] for m, s in report["summary"].items()}))
    return int(any(s["all"]["flags"] for s in report["summary"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
