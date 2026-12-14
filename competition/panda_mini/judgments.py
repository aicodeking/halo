"""Validate sharded blind reviews and count candidate preferences by seed and prompt.

Offline replay (place grade shards before the prediction list):
python -m halo_rewriter.mini2.judgments --scored DIR grades.jsonl --benchmark cases.jsonl --predictions run1.jsonl run2.jsonl

Replay adds descriptive per_seed counts within each opponent and kind.
Seeds repeat prompts and should not be treated as independent samples.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import score

AXES = ("fidelity", "prose", "overall")
OUTCOMES = ("wins", "losses", "ties", "neither")
FLAGS = ("missing", "failed", "blank", "truncated", "planning")
BLIND_FIELDS = {"pair", "messages", "rubric", "instructions", "A", "B"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(items):
    require(len(dict(items)) == len(items), "duplicate JSON field")
    return dict(items)


def indexed(paths, fields):
    rows = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as stream:
            for n, line in enumerate(stream, 1):
                row = json.loads(line, object_pairs_hook=unique_object)
                require(isinstance(row, dict) and row.keys() == fields
                        and score.strings([row["pair"]]), f"{path}:{n}: invalid row")
                require(row["pair"] not in rows, f"{path}:{n}: duplicate pair")
                rows[row["pair"]] = row
    return rows


def slot(row):
    return row["id"], row["seed"], frozenset((row["A"], row["B"]))


def coverage(report, key):
    models = list(report["summary"])
    require("candidate" in models and len(models) >= 2 and set(models) <= set(score.MODELS),
            "expected candidate and at least one opponent")
    kinds, details = {}, {}
    for row in report["details"]:
        uid, seed, model, flags = row["id"], row["seed"], row["model"], row["flags"]
        require(score.strings([uid]) and type(seed) is int and model in models
                and row["kind"] in score.KINDS and kinds.setdefault(uid, row["kind"]) == row["kind"]
                and score.strings(flags) and set(flags) <= set(FLAGS)
                and len(set(flags)) == len(flags) and score.strings(row["issues"]),
                "invalid report detail")
        require((uid, model, seed) not in details, "duplicate report detail")
        details[uid, model, seed] = row

    seeds = report.get("seeds", sorted({s for _, _, s in details}))
    require(kinds and isinstance(seeds, list) and seeds and all(type(s) is int for s in seeds)
            and len(set(seeds)) == len(seeds) and len(details) == len(kinds)*len(models)*len(seeds),
            "incomplete report grid")
    for model in models:
        rows = [details[u, model, s] for u in kinds for s in seeds]
        for kind in ("all", *score.KINDS):
            group = [r for r in rows if kind == "all" or r["kind"] == kind]
            require(report["summary"][model][kind] == score.summarize(group),
                    "inconsistent report summary")

    # Replay only eligibility and side assignment. Literal issues never determine votes.
    cases = {u: dict(kind=k, messages=[], rubric="", required=[]) for u, k in kinds.items()}
    usable = {k: dict(text="x", finish_reason="stop") for k, r in details.items() if not r["flags"]}
    # Pair names preserve the scorer's model order even if JSON object keys were sorted.
    pairs = report["pairs"]
    models = sorted(models, key=lambda m: sum(name.endswith("_vs_" + m) for name in pairs))
    replay, _, expected = score.evaluate(cases, usable, models, seeds, report.get("blind_seed", 0))
    require(pairs.keys() == replay["pairs"].keys(), "unexpected report comparisons")
    for name, comparison in replay["pairs"].items():
        actual = pairs[name]
        require(actual["complete_ids"] == comparison["complete_ids"]
                and actual["by_id"].keys() == kinds.keys(), "inconsistent prompt coverage")
        for group, counts in [("totals", comparison["totals"]), *comparison["by_id"].items()]:
            observed = actual["totals"] if group == "totals" else actual["by_id"][group]
            for field in ("paired", "unpaired"):
                require(type(observed[field]) is int and observed[field] == counts[field],
                        "inconsistent paired counts")

    for r in key.values():
        require(score.strings([r["id"], r["A"], r["B"]]) and type(r["seed"]) is int,
                "invalid key")
    require(Counter(map(slot, expected)) == Counter(map(slot, key.values())), "key coverage mismatch")
    if "blind_seed" in report:
        require(key == {r["pair"]: r for r in expected}, "key disagrees with blind assignment")
    return kinds, seeds, models, details


def check_blind_row(row):
    messages = row["messages"]
    require(isinstance(messages, list) and len(messages) % 2
            and all(isinstance(m, dict) and m.get("role") == ("user", "assistant")[i % 2]
                    and score.strings([m.get("content")]) for i, m in enumerate(messages))
            and score.strings([row["rubric"], row["A"], row["B"]])
            and row["instructions"] == score.GUIDE, "invalid blind prompt or sides")


def view(path, first, last):
    packet = indexed([path], BLIND_FIELDS)
    last = len(packet) if last is None else last
    require(1 <= first <= last <= len(packet), "invalid 1-based inclusive range")
    for row in packet.values():
        check_blind_row(row)
        require(all(m.keys() == {"role", "content"} for m in row["messages"]),
                "unexpected message fields")
    for row in list(packet.values())[first - 1:last]:
        print(json.dumps(dict(row, A_words=len(row["A"].split()), B_words=len(row["B"].split()))))


def check_packet(packet, key, details):
    require(packet.keys() == key.keys(), "blind packet coverage mismatch")
    prompts, answers = {}, {}
    for token, row in packet.items():
        labels = key[token]
        check_blind_row(row)
        uid = labels["id"]
        prompt = row["messages"], row["rubric"]
        require(prompts.setdefault(uid, prompt) == prompt, "inconsistent blind prompt")
        for side in ("A", "B"):
            k = uid, labels[side], labels["seed"]
            require(answers.setdefault(k, row[side]) == row[side]
                    and len(row[side].split()) == details[k]["words"], "inconsistent blind answer")


def verify_replay(report, key, packet, models, seeds, benchmark, predictions):
    split = report["split"]
    require(split in ("dev", "test"), "invalid replay split")
    digest = hashlib.sha256(Path(benchmark).read_bytes()).hexdigest()
    require(report["benchmark_sha256"] == digest, "benchmark hash mismatch")
    selected = score.cases(benchmark, split)
    found = score.predictions(predictions, selected, models, seeds)
    expected, blind, labels = score.evaluate(selected, found, models, seeds, report["blind_seed"])
    expected.update(split=split, seeds=seeds, blind_seed=report["blind_seed"], benchmark_sha256=digest)
    # Preserve row order and distinguish true, 1 and 1.0 regardless of object field order.
    for name, actual, original in (("report", report, expected), ("key", list(key.values()), labels),
                                   ("blind packet", list(packet.values()), blind)):
        require(json.dumps(actual, sort_keys=True) == json.dumps(original, sort_keys=True),
                f"{name} disagrees with replay")


def summarize(ids, seeds, votes, *, per_seed=False):
    incomplete = [u for u in ids if len(votes[u]) != len(seeds)]
    result = dict(incomplete_ids=incomplete, complete_ids=len(ids) - len(incomplete),
                  unpaired=sum(len(seeds) - len(votes[u]) for u in ids))
    for axis in AXES:
        counts = Counter(dict.fromkeys(OUTCOMES, 0))
        prompts = counts.copy()
        for uid in ids:
            outcomes = Counter(v[axis] for v in votes[uid])
            counts.update(outcomes)
            if len(votes[uid]) == len(seeds):
                margin = outcomes["wins"] - outcomes["losses"]
                if outcomes["neither"] == len(seeds):
                    prompts["neither"] += 1
                else:
                    prompts["wins" if margin > 0 else "losses" if margin < 0 else "ties"] += 1
        result[axis] = dict(seeds=counts, prompts=prompts)
    if per_seed:
        result["per_seed"] = {}
        for seed in sorted(seeds):
            paired = [v for u in ids for v in votes[u] if v["seed"] == seed]
            counts = dict(unpaired=len(ids) - len(paired))
            for axis in AXES:
                counts[axis] = Counter(dict.fromkeys(OUTCOMES, 0))
                counts[axis].update(v[axis] for v in paired)
            result["per_seed"][str(seed)] = counts
    return result


def tally(scored, paths, *, benchmark=None, predictions=None):
    replay = benchmark is not None
    require((replay and predictions) or (not replay and predictions is None),
            "provide both --benchmark and --predictions for replay")
    scored = Path(scored)
    report = json.loads((scored / "report.json").read_text(encoding="utf-8"),
                        object_pairs_hook=unique_object)
    key = indexed([scored / "key.jsonl"], {"pair", "id", "seed", "A", "B"})
    packet = indexed([scored / "blind.jsonl"], BLIND_FIELDS)
    try:
        if replay:
            require("seeds" in report and type(report.get("blind_seed")) is int,
                    "replay requires seeds and an integer blind_seed")
        kinds, seeds, models, details = coverage(report, key)
        if replay:
            verify_replay(report, key, packet, models, seeds, benchmark, predictions)
        check_packet(packet, key, details)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("malformed scoring artifacts") from exc

    grades = indexed(paths, {"pair", *AXES, "reason"})
    # Raters see every blind pair; non-candidate reviews are validated but not tallied.
    targets = {p for p, r in key.items() if "candidate" in (r["A"], r["B"])}
    missing, unknown = targets - grades.keys(), grades.keys() - key.keys()
    require(not missing and not unknown,
            f"missing {len(missing)} candidate reviews, unknown {len(unknown)}")
    for token, grade in grades.items():
        require(score.strings([grade["reason"]])
                and all(isinstance(grade[a], str) and grade[a] in ("A", "B", "tie", "neither")
                        for a in AXES),
                f"invalid review for {token}")
        if packet[token]["A"] == packet[token]["B"]:
            require(all(grade[a] in ("tie", "neither") for a in AXES),
                    f"preference for identical answers on {token}")
    votes = {m: defaultdict(list) for m in models if m != "candidate"}
    for token in sorted(targets):
        grade, row = grades[token], key[token]
        side, other = ("A", "B") if row["A"] == "candidate" else ("B", "A")
        labels = {side: "wins", other: "losses", "tie": "ties", "neither": "neither"}
        vote = {a: labels[grade[a]] for a in AXES}
        votes[row[other]][row["id"]].append(dict(vote, seed=row["seed"]))
    opponents = {model: {
        kind: summarize(sorted(u for u in kinds if kind == "all" or kinds[u] == kind),
                        seeds, reviews, per_seed=replay)
        for kind in ("all", *score.KINDS)
    } for model, reviews in votes.items()}
    return dict(opponents=opponents, seeds=sorted(seeds),
                reviews=dict(candidate=len(targets), ignored_non_candidate=len(grades) - len(targets)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scored", type=Path)
    mode.add_argument("--view", type=Path, help="Print blind JSONL with word counts")
    parser.add_argument("--benchmark", type=Path, metavar="FILE", help="Original benchmark for replay")
    parser.add_argument("--predictions", type=Path, nargs="+", metavar="FILE",
                        help="Original prediction files for replay (place grades first)")
    parser.add_argument("--first", type=int, help="First line to view (inclusive, starts at 1)")
    parser.add_argument("--last", type=int, help="Last line to view (inclusive, defaults to end)")
    parser.add_argument("grades", nargs="*", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.view is not None:
            require(args.benchmark is None and args.predictions is None, "replay requires --scored")
            require(not args.grades, "--view does not accept grades")
            return view(args.view, 1 if args.first is None else args.first, args.last)
        require(args.first is None and args.last is None, "line bounds require --view")
        require(args.grades, "--scored requires grades")
        result = tally(args.scored, args.grades, benchmark=args.benchmark, predictions=args.predictions)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
