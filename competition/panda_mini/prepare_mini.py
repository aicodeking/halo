"""Reproduce the frozen Mini training set and sft.jsonl (320 rows by default).

Place the original data.py and human.py in halo_rewriter/mini2/ next to this
script. Local builds use only Python 3.10+ and the standard library. Hub builds
also require huggingface_hub. The builder uses benchmark.jsonl for overlap
checks only.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import NamedTuple

from halo_rewriter.mini2 import data


class BuildPins(NamedTuple):
    sources: dict[str, str]
    rows: int
    manifest: str
    sft: str


# R2 manifest inputs plus the OpenAssistant notice shipped with the build.
SOURCES = {
    "benchmark.jsonl": "48256861a1387f58b25ee8e13c54249c946f0643704db5564aa61cb682182557",
    "conversation.jsonl": "99cbfc04bbaef19305203c62a13225b9a34af07d4ebe85741a97526cafbd7140",
    "dialog_context.jsonl": "cce79333ea5e3e362f84e8b89a7e907e27aa9cf246986b5883a7c382245726e9",
    "dialog_reasoning.jsonl": "8b0efb586ee622fb3bb501dace527979412b25284ca23fa697d5c3d1ec28609d",
    "editing.jsonl": "2375aaba41f5004a589868ab02f1a27bd2a4ad641862298369492be629c5e1fb",
    "oasst_sample.jsonl": "5f10af474e7425494793a330969a3cf758a04cbac54fa7c3843a2201a4fd17a8",
    "revision_facts.jsonl": "a30e97f911949ad9446318ec1abcbf5d61273874d16bff243f014d59ff1b7a4b",
    "revision_narrative.jsonl": "65c4dbb38b5766ba66df1a97f30feac86117b55895824f95f996994b76f5f007",
    "workshop_facts.jsonl": "115fe48136aa9e224c206d1fec74547f69c49b0c8394a26a3d8ede0ae3810f8e",
    "workshop_voice.jsonl": "8867879c5c1aedb6342e49175c832bcb4ce8943f9bb760d055709fba05746a01",
    "writing.jsonl": "ae5c29b85381cce4982f93c7f9bf20e02c8d6dc6d42912cb80ab74caf61960f9",
    "OASST_NOTICE.md": "fd8921a729c64418cff25aab32dc9b2160cdb1574349363c9d7a3961a9140496",
}
DEFAULT = BuildPins(
    sources=SOURCES,
    rows=320,
    manifest="63a5eae1806b398466c48af5b29f2d6bc81b6c0f8eb9b8dbe2bace4e13e7a0ad",
    sft="1fb382a7617367e0a1f19e28cf61e65d5b447116ae97da89302a6226a1af8d0c",
)
ENRICHED = BuildPins(
    sources={
        **SOURCES,
        "context_decisions.jsonl": "f4907c0b01e5c483245d67b644ebe9edf2dea02a9bd562de1cd223fd74e9e2ff",
        "context_drafts.jsonl": "51aa01d43005cb8a522d1262822e3b4ec718ca3f0b82d625fb353c6a7df96c5e",
        "edit_precision.jsonl": "0386e98d8b401c3df4ceb1d30f851d3c13d7e499d6e80026d494e017a765aa9f",
        "voice_columns.jsonl": "f1380d986cdddc2dcd08eb8d85bd19ff47d83bcc296d84e7fd73a05bb9ddcd9e",
        "voice_explanations.jsonl": "95f6dded696f0241298f14eb6e3385e0bb4f692934259d0287753564d6e71e92",
        "voice_scenes.jsonl": "a915abf77ea197ed26def996b596e5ae3891195f2a0949ca5b5c41da898b4948",
        "voice_work.jsonl": "ccdbc444be7bdb76ea48970a159433a137232289c927fb5723b5cd8aecc0e57b",
    },
    rows=400,
    manifest="583dd2c5220092b10c3217c8d2462c27575bcf20cfc542acb7c0e8c26f33b511",
    sft="14c44ca18e220af16c76751a62b5a6d1f371b8f360d960347cae17f526f06682",
)
BRIEFS = BuildPins(
    sources={
        **ENRICHED.sources,
        "brief_action.jsonl": "1c13962811928dbb5cb101b75fa20eaf2f666671079eda28fd9097646b38e029",
        "brief_comedy.jsonl": "76b7bfacc848c53c5e63d0ffd19d5d0c4801667065791ea77535bd5556fb503e",
        "brief_letters.jsonl": "6b5a5fdd15cb92c7f563d15398420aeaab5d70b09f001e6be19562983f13981d",
        "brief_places.jsonl": "a13148ca5ae17d0b945fde739d20fc6999cb7c90d5da2c8691bd4db7f8b1f45b",
        "brief_profiles.jsonl": "f9e5f8ebe95ef0a0ac960cfc714796664631966aca5302252e9c15ba7a429895",
        "brief_source.jsonl": "22a2ec7adccad18954b94f6adcb16261479c3c11b7a659dee2419b1eb26a32ba",
        "brief_speech.jsonl": "26822b487740665c6d768d6f54bf2c924f2278977e080d4138e26df3e6486a8f",
        "brief_story.jsonl": "fb6054a71d0a096e01b31961630a72d4f13ec421c3669983c8f0fb6b3520f918",
        "followup_budgets.jsonl": "84d55291f984965ad7385dfd903555971e4a5168a6523501692927d127f4a4ce",
        "followup_choices.jsonl": "8c5cb60661b369bcb9073d3f478f6db54f068b7325d09628ebb057eed02ea833",
        "followup_limits.jsonl": "15fd9939394418d409fb587e3ebf8d77b7f88a8630149b22c6c15dd4f26355da",
        "followup_repairs.jsonl": "f2fcb859e978f8ea8593f948cb4627458efd66ed5a07a44faf5bf58e9ae1af47",
        "followup_requests.jsonl": "ddb914487ca552b19f032ba6ecf4dbf2a11bf0afdedfc301bf17f37e964acbf0",
    },
    rows=560,
    manifest="4429e74aad42fefc8db56d2e621d0aab6aa73e6fd923b893a975f2fba24935a6",
    sft="259ea1083a70a9594af7fbf111b9ac5c6cf5f60734bda1dbf7b23d2d6dcaea50",
)


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}")
    return raw


def stage_sources(args, directory, sources):
    for name, pin in sources.items():
        if args.source_dir is not None:
            path = args.source_dir / name
        else:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(repo_id=args.dataset_repo, repo_type="dataset",
                                        revision=args.dataset_revision, filename=name, token=False))
        # Snapshot the exact bytes verified, including when the Hub returns cache links.
        (directory / name).write_bytes(checked(path, pin))


def verified_files(build, pins):
    # Authenticate the manifest before trusting its train, provenance, stats and notice pins.
    meta = checked(build / "manifest.json", pins.manifest)
    manifest = json.loads(meta)
    stats = manifest["stats"]
    if stats["rows"] != pins.rows or stats["rejected_count"] != 0:
        raise ValueError(f"expected {pins.rows} rows and zero rejections")
    files = {name: checked(build / name, pin) for name, pin in manifest["sha256"].items()}
    files["manifest.json"] = meta

    # Match the training recipe's key order, default JSON spacing, UTF-8 and final LF.
    rows = files["train.jsonl"].splitlines()
    if len(rows) != stats["rows"]:
        raise ValueError("wrong training row count")
    sft = "".join(
        json.dumps({"messages": json.loads(row)["messages"], "reasoning_effort": "none"},
                   ensure_ascii=False) + "\n"
        for row in rows
    ).encode()
    if sha256(sft).hexdigest() != pins.sft:
        raise ValueError("SHA256 mismatch for sft.jsonl")
    files["sft.jsonl"] = sft
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-dir", type=Path, help="Directory of pinned source files (12 by default)")
    source.add_argument("--dataset-repo", help="Public Hugging Face dataset with files at its root")
    parser.add_argument("--dataset-revision", help="Full dataset commit ID")
    parser.add_argument("--with-enrichment", action="store_true",
                        help="Build the 400-row set from all 19 pinned source files")
    parser.add_argument("--with-briefs", action="store_true",
                        help="Build the 560-row set from 32 pinned files (implies --with-enrichment)")
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    args = parser.parse_args(argv)
    if args.source_dir is not None:
        if args.dataset_revision is not None:
            parser.error("--dataset-revision requires --dataset-repo")
    elif not args.dataset_repo or not re.fullmatch("[0-9a-f]{40}", args.dataset_revision or ""):
        parser.error("provide a dataset repo and full lowercase 40-hex commit ID")
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a new directory")

    if args.with_briefs:
        args.with_enrichment = True
        pins = BRIEFS
    else:
        pins = ENRICHED if args.with_enrichment else DEFAULT
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        stage_sources(args, directory, pins.sources)
        build = directory / "build"
        data.build(directory, build, with_oasst=True, with_workshops=True, with_revisions=True,
                   with_enrichment=args.with_enrichment, with_briefs=args.with_briefs)
        files = verified_files(build, pins)

    args.out.mkdir(parents=True)
    for name, raw in files.items():
        with (args.out / name).open("xb") as dest:
            dest.write(raw)
    print(json.dumps({name: sha256(raw).hexdigest() for name, raw in files.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
