"""Offline reviewed sample and optional in-memory upstream verification."""

import hashlib
import io
import json
from pathlib import Path
import subprocess

DATASET = "OpenAssistant/oasst1"
REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
PARQUET = "data/train-00000-of-00001-b42a775f407cee45.parquet"
SAMPLE = "oasst_sample.jsonl"
NOTICE = "OASST_NOTICE.md"
PINS = {
    SAMPLE: "5f10af474e7425494793a330969a3cf758a04cbac54fa7c3843a2201a4fd17a8",
    NOTICE: "fd8921a729c64418cff25aab32dc9b2160cdb1574349363c9d7a3961a9140496",
    PARQUET: "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}


def checked(name, raw):
    if hashlib.sha256(raw).hexdigest() != PINS[name]:
        raise ValueError(f"unexpected OASST checksum for {name}")
    return raw


def sample(directory):
    raw = checked(SAMPLE, (directory / SAMPLE).read_bytes())
    notice = checked(NOTICE, (directory / NOTICE).read_bytes())
    return raw.splitlines(), notice


def verify(directory):
    import pyarrow.parquet as pq

    def fetch(name):
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}"
        return checked(name, subprocess.check_output(
            ["curl", "-q", "-fsSL", "--max-time", "120", url]
        ))

    lines, notice = sample(directory)
    if not notice.endswith(fetch("LICENSE")):
        raise ValueError("missing upstream license")
    paths = [json.loads(line) for line in lines]
    wanted = {mid for path in paths for mid in path["message_ids"]}
    found = {}
    source = pq.ParquetFile(io.BytesIO(fetch(PARQUET)))
    columns = ("message_id message_tree_id parent_id text role lang review_result "
               "deleted synthetic model_name rank labels").split()
    for batch in source.iter_batches(4096, columns=columns):
        for row in batch.to_pylist():
            mid = row["message_id"]
            if mid in wanted:
                if mid in found:
                    raise ValueError("duplicate upstream message")
                found[mid] = row
    for path in paths:
        parent = None
        for i, (mid, message) in enumerate(zip(path["message_ids"], path["messages"], strict=True)):
            row = found[mid]
            labels = dict(zip(row["labels"]["name"], row["labels"]["value"]))
            if (row["parent_id"] != parent or row["message_tree_id"] != path["message_ids"][0]
                    or row["role"] != ("prompter", "assistant")[i % 2]
                    or message != {"role": ("user", "assistant")[i % 2], "content": row["text"]}
                    or row["lang"] != "en" or row["deleted"] or not row["review_result"]
                    or row["synthetic"] or row["model_name"] or labels["pii"] != 0
                    or labels["quality"] < (0.5 if i % 2 else 0.25)
                    or (i % 2 and row["rank"] != 0)):
                raise ValueError(f"upstream mismatch for message {mid}")
            parent = mid
    return len(paths), len(found)


if __name__ == "__main__":
    paths, messages = verify(Path(__file__).resolve().parents[3] / "data" / "mini2")
    print(f"Verified license, {paths} paths and {messages} messages")
