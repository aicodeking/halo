"""Build a deterministic Mini mix, original-only unless --with-oasst. The seed directory is trusted
team input. A source string on arbitrary outside material cannot verify rights.
"""

import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from halo_rewriter.mini2 import human

DEFAULT_INPUT = Path(__file__).resolve().parents[3] / "data" / "mini2"
KINDS = ("conversation", "editing", "writing")
WORKSHOPS = {"workshop_facts": range(101, 113), "workshop_voice": range(201, 213)}
REVISIONS = {
    "dialog_context": ("conversation", range(101, 121)),
    "dialog_reasoning": ("conversation", range(201, 221)),
    "revision_facts": ("editing", range(101, 117)),
    "revision_narrative": ("writing", range(301, 317)),
}
ENRICHMENT = {
    "context_drafts": ("conversation", range(301, 317)),
    "context_decisions": ("conversation", range(401, 417)),
    "edit_precision": ("editing", range(301, 317)),
    "voice_explanations": ("writing", range(401, 409)),
    "voice_scenes": ("writing", range(501, 509)),
    "voice_columns": ("writing", range(601, 609)),
    "voice_work": ("writing", range(701, 709)),
}
BRIEFS = {
    "followup_budgets": ("conversation", range(501, 517)),
    "followup_limits": ("conversation", range(601, 617)),
    "followup_requests": ("conversation", range(701, 717)),
    "followup_repairs": ("conversation", range(801, 817)),
    "followup_choices": ("conversation", range(901, 917)),
    "brief_comedy": ("writing", range(801, 811)),
    "brief_profiles": ("writing", range(901, 911)),
    "brief_places": ("writing", range(1001, 1011)),
    "brief_action": ("writing", range(1101, 1111)),
    "brief_speech": ("writing", range(1201, 1211)),
    "brief_story": ("writing", range(1301, 1311)),
    "brief_letters": ("writing", range(1401, 1411)),
    "brief_source": ("writing", range(1501, 1511)),
}
SOURCE = "team-authored-synthetic"


def encode(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def tokens(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return tuple(re.findall(r"[^\W_]+", "".join(
        c for c in folded if unicodedata.category(c) != "Cf"
    )))


def windows(words, size):
    return {words[i:i + size] for i in range(len(words) - size + 1)}


class TurnIndex:
    """Compare across roles, including embedded passages in longer turns."""

    def __init__(self):
        self.exact = {}
        self.passages = {}
        self.by_word = defaultdict(set)

    def add(self, turns, ident):
        for words in turns:
            self.exact["".join(words)] = ident
            for span in windows(words, 12):
                self.passages[span] = ident
            for word in set(words):
                self.by_word[word].add(words)

    def match(self, turns):
        for words in turns:
            key = "".join(words)
            if key in self.exact:
                return "exact", self.exact[key]
            for span in sorted(windows(words, 12)):
                if span in self.passages:
                    return "passage", self.passages[span]
            candidates = set().union(*(self.by_word.get(w, ()) for w in words))
            for other in sorted(candidates):
                small, large = sorted((words, other), key=len)
                common = len(set(small) & set(large))
                if len(small) >= 5 and common >= 0.8 * len(set(small)):
                    # Catch a shorter prompt quoted inside instructions.
                    if " " + " ".join(small) + " " in " " + " ".join(large) + " ":
                        return "embedded", self.exact["".join(other)]
                if len(small) < 0.7 * len(large):
                    continue
                if len(small) >= 5 and common >= 0.85 * len(set(small + large)):
                    return "near", self.exact["".join(other)]
                if common >= 0.5 * len(set(large)) and len(key) >= 15:
                    if (SequenceMatcher(None, key, "".join(other), autojunk=False).ratio() >= 0.9
                            or (len(small) >= 5 and SequenceMatcher(
                                None, words, other, autojunk=False
                            ).ratio() >= 0.8)):
                        return "near", self.exact["".join(other)]
        return None


def read_rows(directory, stem, inputs, ids):
    filename = stem + ".jsonl"
    kind = "writing" if stem in WORKSHOPS else stem
    if spec := REVISIONS.get(stem) or ENRICHMENT.get(stem) or BRIEFS.get(stem):
        kind = spec[0]
    raw = (directory / filename).read_bytes()
    lines = raw.splitlines()
    inputs[filename] = {"sha256": digest(raw), "rows": len(lines)}
    for number, line in enumerate(lines, 1):
        where = f"{filename} line {number}"
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("kind") not in KINDS:
            raise ValueError(f"invalid kind at {where}")
        ident = row.get("id")
        if not isinstance(ident, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", ident):
            raise ValueError(f"invalid id at {where}")
        if ident in ids:
            raise ValueError(f"duplicate id at {where}")
        ids.add(ident)
        evaluation = stem == "benchmark"
        if evaluation:
            if row.get("split") not in ("dev", "test"):
                raise ValueError(f"invalid split at {where}")
        elif (row["kind"] != kind or not re.fullmatch(kind + r"-[0-9]+", ident)
              or row.get("source") != SOURCE or "split" in row):
            raise ValueError(f"untrusted seed at {where}")
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) % 2 != int(evaluation):
            raise ValueError(f"invalid messages at {where}")
        turns = []
        for i, message in enumerate(messages):
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] != ("user", "assistant")[i % 2]
                    or not isinstance(message["content"], str)
                    or not (words := tokens(message["content"]))):
                raise ValueError(f"invalid turn at {where}")
            turns.append(words)
        yield row, turns, number, digest(line)


def reference_turns(value):
    if isinstance(value, str):
        if words := tokens(value):
            yield words
    elif isinstance(value, (list, dict)):
        for item in value.values() if isinstance(value, dict) else value:
            yield from reference_turns(item)


def build(directory: Path, out: Path, *, with_oasst=False, with_workshops=False,
          with_revisions=False, with_enrichment=False, with_briefs=False):
    inputs, ids = {}, set()
    held = TurnIndex()
    splits = Counter()
    for row, turns, _, _ in read_rows(directory, "benchmark", inputs, ids):
        for field, value in row.items():
            if field.startswith(("answer", "reference", "response", "target", "expected_answer",
                                 "gold", "completion", "source_text", "prompt")):
                turns.extend(reference_turns(value))
        if collision := held.match(turns):
            reason, prior = collision
            raise ValueError(f"benchmark {reason} overlap: {row['id']} with {prior}")
        held.add(turns, row["id"])
        splits[row["split"]] += 1
    if set(splits) != {"dev", "test"}:
        raise ValueError("both dev and test required")

    extras = {}
    if with_workshops:
        extras.update({stem: ("writing", numbers) for stem, numbers in WORKSHOPS.items()})
    if with_revisions:
        extras.update(REVISIONS)
    if with_enrichment:
        extras.update(ENRICHMENT)
    if with_briefs:
        extras.update(BRIEFS)

    groups = {}
    rejected = Counter()
    accepted = TurnIndex()
    originals = TurnIndex()
    for kind in KINDS:
        group = []
        for row, turns, number, checksum in read_rows(directory, kind, inputs, ids):
            if with_oasst or extras:
                originals.add(turns, row["id"])
            if collision := held.match(turns):
                reason, prior = collision
                raise ValueError(f"holdout {reason} overlap: {row['id']} with {prior}")
            if collision := accepted.match(turns):
                rejected["duplicate_" + collision[0]] += 1
                continue
            accepted.add(turns, row["id"])
            group.append((row, number, checksum, kind + ".jsonl"))
        if not group:
            raise ValueError(f"no usable {kind} seeds")
        groups[kind] = group

    # Retain at least one third conversation, cap each other kind at its size.
    count = len(groups["conversation"])
    selected = []
    for kind, group in groups.items():
        group.sort(key=lambda item: digest(item[0]["id"].encode()))
        limit = count if kind != "conversation" else (
            len(groups["editing"]) + len(groups["writing"])
        )
        if len(group) > limit:
            rejected["balance_" + kind] += len(group) - limit
        selected.extend(group[:limit])

    def screen_extra(turns, ident):
        for label, pool in (("holdout", held), ("training", originals)):
            if collision := pool.match(turns):
                raise ValueError(f"{label} {collision[0]} overlap: {ident} with {collision[1]}")
        originals.add(turns, ident)

    # Add complete sets after balancing so no original rows are displaced.
    for stem, (kind, numbers) in extras.items():
        expected = {f"{kind}-{n}" for n in numbers}
        for row, turns, number, checksum in read_rows(directory, stem, inputs, ids):
            ident = row["id"]
            if ident not in expected:
                raise ValueError(f"unexpected id {ident} in {stem}.jsonl line {number}")
            expected.remove(ident)
            screen_extra(turns, ident)
            selected.append((row, number, checksum, stem + ".jsonl"))
        if expected:
            raise ValueError(f"missing ids in {stem}.jsonl: {sorted(expected)}")
    if with_oasst:
        lines, notice = human.sample(directory)
        inputs[human.SAMPLE] = {"sha256": human.PINS[human.SAMPLE], "rows": len(lines)}
        for number, line in enumerate(lines, 1):
            row = json.loads(line)
            ident = "oasst-" + row["message_ids"][0]
            if ident in ids:
                raise ValueError("duplicate OASST id")
            ids.add(ident)
            turns = [tokens(m["content"]) for m in row["messages"]]
            screen_extra(turns, ident)
            row.update(id=ident, kind="conversation", source=human.DATASET)
            selected.append((row, number, digest(line), human.SAMPLE))
    selected.sort(key=lambda item: digest(("mini2/" + item[0]["id"]).encode()))
    train, provenance = bytearray(), bytearray()
    kinds, lengths = Counter(), Counter()
    for index, (row, number, checksum, filename) in enumerate(selected, 1):
        record = encode({"messages": row["messages"]})
        train.extend(record)
        provenance.extend(encode({
            "train_line": index, "sha256": digest(record), "id": row["id"],
            "kind": row["kind"], "source": row["source"],
            "file": filename,
            **({"message_ids": row["message_ids"], "revision": human.REVISION,
                "license": "Apache-2.0"} if row["source"] == human.DATASET else {}),
            "source_line": number, "source_sha256": checksum,
        }))
        kinds[row["kind"]] += 1
        lengths[str(len(row["messages"]) // 2)] += 1
    stats = {
        "rows": len(selected), "by_kind": kinds, "by_assistant_turns": lengths,
        "benchmark": splits, "rejected": rejected, "rejected_count": sum(rejected.values()),
    }
    files = {"train.jsonl": train, "provenance.jsonl": provenance, "stats.json": encode(stats)}
    if with_oasst:
        files[human.NOTICE] = notice
    manifest = {
        "version": 1, "inputs": inputs, "source": SOURCE, "stats": stats,
        "sha256": {name: digest(content) for name, content in files.items()},
    }
    if with_oasst:
        manifest.update(version=2, source="team-synthetic+oasst1", oasst={
            "dataset": human.DATASET, "revision": human.REVISION, "license": "Apache-2.0",
            "rows": len(lines), "split": "train", "parquet_sha256": human.PINS[human.PARQUET],
        })
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError("output directory must be empty")
    for name, content in {**files, "manifest.json": encode(manifest)}.items():
        with (out / name).open("xb") as dest:
            dest.write(content)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--with-oasst", action="store_true")
    parser.add_argument("--with-workshops", action="store_true",
                        help="Include all 24 additional writing examples")
    parser.add_argument("--with-revisions", action="store_true",
                        help="Include all 72 additional conversations and revisions")
    parser.add_argument("--with-enrichment", action="store_true",
                        help="Include all 80 additional conversations, edits and writing examples")
    parser.add_argument("--with-briefs", action="store_true",
                        help="Include all 80 follow-up conversations and 80 writing briefs")
    args = parser.parse_args()
    manifest = build(args.input_dir, args.out, with_oasst=args.with_oasst,
                     with_workshops=args.with_workshops, with_revisions=args.with_revisions,
                     with_enrichment=args.with_enrichment, with_briefs=args.with_briefs)
    print(json.dumps(manifest["stats"], sort_keys=True))


if __name__ == "__main__":
    main()
