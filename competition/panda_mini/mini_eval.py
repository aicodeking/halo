"""Evaluate stock Inkling-2 Mini and/or one standalone LoRA on one H200 (Halo 1.3.0).

Run alongside decode.py and score.py. HF inputs require public, full commit IDs.
For offline use supply --base-dir, --benchmark and --adapter-dir instead of Hub
arguments. Both modes require identical SHA256 pins. --model base omits all
adapter arguments. Only settings with status "complete" describe a finished run.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

if __package__:
    from . import decode, score
else:
    import decode
    import score

# Frozen stock release. Short pins are Git blob IDs, long pins are LFS SHA256s.
BASE = "thinkingmachines/Inkling-2-Mini"
BASE_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
BASE_PINS = {
    "chat_template.jinja": "cae99e08917fe3d9ff21551a7c9a835981c69032",
    "processor_config.json": "0e6df76a75a15f8af795dc08346dad6741f6421e",
    "tokenizer.json": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    "config.json": "e6c170c3fb666c50e3b509493b6b7a8f948b7d15",
    "generation_config.json": "1b5d49d129001d2be58c2f254bfae3221eab6d96",
    "hf_quant_config.json": "ec915fa4d2b07bfe26240f71e981d34778022baf",
    "model-00001-of-00001.safetensors": "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1",
    "model.safetensors.index.json": "3b835a38066039133931b604a0734dfae89a644e",
    "mtp.safetensors": "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
    "special_tokens_map.json": "e4fe9735b528be1c630eb832d655fc8c4c2c309f",
    "tokenizer_config.json": "abf8fb60451e6c33d2cfa3c4dfab9f8c1e7516aa",
}
CONTEXT = 8192
BATCH = 8
SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.95, top_k=0,
                max_new_tokens=1536, use_cache=True, num_beams=1)


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", choices=("base", "candidate", "both"), default="both")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--seeds", default="42,43,44", help="Three comma-separated seeds")
    parser.add_argument("--out", type=Path, required=True, help="New directory")
    parser.add_argument("--base-dir", type=Path, help=f"Local snapshot of {BASE}@{BASE_REV}")
    bench = parser.add_mutually_exclusive_group(required=True)
    bench.add_argument("--benchmark", type=Path, help="Local JSONL file")
    bench.add_argument("--benchmark-repo", help="HF dataset repo")
    parser.add_argument("--benchmark-revision")
    parser.add_argument("--benchmark-file", help="Repo-relative JSONL path (default benchmark.jsonl)")
    parser.add_argument("--benchmark-sha256", required=True)
    parser.add_argument("--inputs-sha256", help="Expected SHA256 of json.dumps(inputs).encode() after tokenization")
    adapter = parser.add_mutually_exclusive_group()
    adapter.add_argument("--adapter-dir", type=Path, help="Local directory containing PEFT files")
    adapter.add_argument("--adapter-repo", help="HF model repo")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--adapter-subfolder", help="Repo-relative PEFT directory (default root)")
    parser.add_argument("--adapter-sha256", help="SHA256 of adapter_model.safetensors")
    parser.add_argument("--adapter-config-sha256", help="SHA256 of adapter_config.json")
    args = parser.parse_args(argv)
    if args.model == "base":
        if any(v is not None for k, v in vars(args).items() if k.startswith("adapter_")):
            parser.error("omit adapter options for base")
    elif not (args.adapter_dir or args.adapter_repo):
        parser.error("candidate requires --adapter-dir or --adapter-repo")
    hashes = [args.benchmark_sha256]
    if args.inputs_sha256 is not None:
        hashes.append(args.inputs_sha256)
    if args.model != "base":
        hashes.extend([args.adapter_sha256, args.adapter_config_sha256])
    if not all(re.fullmatch("[0-9a-f]{64}", pin or "") for pin in hashes):
        parser.error("provide all required lowercase SHA256 pins")
    for repo, revision, path in (
        (args.benchmark_repo, args.benchmark_revision, args.benchmark_file),
        (args.adapter_repo, args.adapter_revision, args.adapter_subfolder),
    ):
        if repo is None:
            if revision is not None or path is not None:
                parser.error("revision and repo-relative path require a Hub repo")
            continue
        if not repo or not re.fullmatch("[0-9a-f]{40}", revision or ""):
            parser.error("Hub sources require a repo and full lowercase commit ID")
        if path is not None and ("\\" in path or set(path.split("/")) & {"", ".", ".."}):
            parser.error("invalid repo-relative path")
    return args


def download(repo, revision, filename, repo_type="model"):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo, revision=revision, filename=filename,
                                repo_type=repo_type, token=False))


def stage(dest, pins, local, repo, revision, subfolder=None):
    """Expose only verified inputs to Halo, even for a larger local snapshot."""
    dest.mkdir()
    hashes = {}
    for name, pin in pins.items():
        filename = f"{subfolder}/{name}" if subfolder else name
        path = local / name if local else download(repo, revision, filename)
        with path.open("rb") as stream:
            actual = hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if len(pin) == 40:
            raw = path.read_bytes()
            actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != pin:
            raise ValueError(f"pinned file mismatch: {name}")
        (dest / name).symlink_to(path.resolve(strict=True))
    return dict(repo=repo, revision=revision, subfolder=subfolder,
                local=str(local) if local else None, sha256=hashes)


def stage_adapter(args, dest):
    pins = {"adapter_config.json": args.adapter_config_sha256,
            "adapter_model.safetensors": args.adapter_sha256}
    # The older public parent also names this stock revision in its config.
    if args.adapter_sha256 == "0a465aadfd33e249a28b24e1d2f50b3a5b58593a0aa14d77213a0f08e141b433":
        raise ValueError("legacy adapter is not a standalone submission")
    source = stage(dest, pins, args.adapter_dir, args.adapter_repo,
                   args.adapter_revision, args.adapter_subfolder)
    config = json.loads((dest / "adapter_config.json").read_bytes())
    if (config.get("peft_type") != "LORA" or config.get("base_model_name_or_path") != BASE
            or config.get("revision") != BASE_REV or config.get("task_type") not in (None, "CAUSAL_LM")
            or not (dest / "adapter_model.safetensors").stat().st_size):
        raise ValueError("expected a LoRA for the pinned stock Mini")
    return source


def check_model(network, torch):
    cfg = network.config.text_config
    if (network.config.model_type != "inkling2_loop" or cfg.hidden_size != 2304
            or (cfg.num_hidden_layers, cfg.loop_layer_index_start, cfg.loop_layer_index_end,
                cfg.loop_num_passes) != (24, 6, 18, 3)):
        raise ValueError("wrong Mini loop configuration")
    experts = [p for name, p in network.named_parameters()
               if name.endswith((".experts.gate_up_proj", ".experts.down_proj"))]
    if len(experts) != 48 or any(p.dtype != torch.bfloat16 for p in experts):
        raise ValueError("expected 48 BF16 expert projections")
    if any(p.device.type != "cuda" for p in network.parameters()):
        raise ValueError("unexpected model offload")


def summarize(cases, rows, seeds):
    records = []
    for row in rows:
        case = cases[row["id"]]
        audit = score.audit(case, row)
        status = row["parse_status"]
        if status not in ("ok", "ok_after_thinking") and not audit["flags"]:
            audit["flags"].append("failed")
        records.append(dict(kind=case["kind"], seed=row["seed"], parse_status=status, **audit))

    def counts(group):
        result = score.summarize(group)
        total = result["expected"]
        return dict(result, failed=total - result["usable"],
                    clean_rate=result["clean"] / total if total else None,
                    parse_counts=Counter(r["parse_status"] for r in group),
                    finish_counts=Counter(r["finish_reason"] for r in group))

    def breakdown(group):
        return {"all": counts(group), **{
            kind: counts([r for r in group if r["kind"] == kind]) for kind in score.KINDS
        }}

    return dict(breakdown(records), by_seed={
        seed: breakdown([r for r in records if r["seed"] == seed]) for seed in seeds
    })


def halo_version():
    for pkg in ("halo", "whitehalo"):
        try:
            return pkg, version(pkg)
        except PackageNotFoundError:
            continue
    return None, None


def run(args, scratch):
    import torch
    from halo.checkpoint.tools.adapter_merge import _load_adapter
    from halo.checkpoint.tools.offline_export import load_task_model
    from tokenizers import Tokenizer

    halo_pkg, halo_ver = halo_version()
    if (halo_ver != "1.3.0" or torch.cuda.device_count() != 1
            or "H200" not in torch.cuda.get_device_name(0)):
        raise RuntimeError("expected Halo 1.3.0 on one H200")
    versions = {halo_pkg: halo_ver, **{
        pkg: version(pkg) for pkg in ("transformers", "torch", "peft", "tokenizers", "huggingface_hub")
    }}
    arms = ["base", "candidate"] if args.model == "both" else [args.model]
    filename = args.benchmark_file or "benchmark.jsonl"
    path = args.benchmark or download(args.benchmark_repo, args.benchmark_revision, filename, "dataset")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.benchmark_sha256:
        raise ValueError("benchmark SHA256 mismatch")
    messages, seeds = decode.prepare(raw, args.split, args.seeds, "mini_eval", arms[0])
    if len(seeds) != 3:
        raise ValueError("expected three seeds")
    # Validate and audit the very same bytes used for prompts.
    benchmark = scratch / "benchmark.jsonl"
    benchmark.write_bytes(raw)
    cases = score.cases(benchmark, args.split)
    base, adapter = scratch / "base", scratch / "adapter"
    candidate = stage_adapter(args, adapter) if "candidate" in arms else None
    stock = stage(base, BASE_PINS, args.base_dir, BASE, BASE_REV)
    inputs = decode.prompts(messages, base)
    inputs_sha256 = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()
    if args.inputs_sha256 is not None and inputs_sha256 != args.inputs_sha256:
        raise ValueError("rendered inputs SHA256 mismatch")
    if list(inputs) != sorted(cases):
        raise ValueError("prompt IDs differ from the full benchmark split")
    if max(map(len, inputs.values())) + SAMPLING["max_new_tokens"] > CONTEXT:
        raise ValueError("prompt exceeds context budget")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    settings = dict(
        versions=versions, gpu=torch.cuda.get_device_name(0), models=arms, split=args.split, seeds=seeds,
        base=stock, adapter=candidate, benchmark_sha256=args.benchmark_sha256,
        benchmark=dict(repo=args.benchmark_repo, revision=args.benchmark_revision,
                       file=str(args.benchmark or filename)),
        inputs_sha256=inputs_sha256,
        context=CONTEXT, sampling=dict(SAMPLING, eos_token_id=decode.EOS, pad_token_id=decode.PAD),
        batch_size=BATCH, padding_side="left", dtype="bfloat16", attention="eager",
        reasoning_effort="none", prefill="<|message_model|><|content_text|>",
    )
    summary = {}
    with (args.out / "settings.json").open("x", encoding="utf-8") as meta:
        json.dump(dict(settings, status="incomplete"), meta, indent=2)
        meta.flush()
        torch.manual_seed(0)
        network = load_task_model(str(base), "causal_lm", excuse_task_head=False, local_files_only=True,
                                  dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="eager")
        check_model(network, torch)
        for arm in arms:
            if arm == "candidate":
                network = _load_adapter(network, str(adapter), print).merge_and_unload(safe_merge=True)
                check_model(network, torch)
            rows = decode.batched(network.eval(), inputs, seeds, tokenizer, arm, SAMPLING, BATCH, "cuda:0")
            decode.validate(rows, inputs, arm, seeds)
            with (args.out / f"{arm}.jsonl").open("x", encoding="utf-8") as stream:
                for row in rows:
                    print(json.dumps(row, ensure_ascii=False), file=stream)
            summary[arm] = summarize(cases, rows, seeds)
        with (args.out / "summary.json").open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, sort_keys=True)
        meta.seek(0)
        json.dump(dict(settings, status="complete"), meta, indent=2)
        meta.truncate()
    print(json.dumps({arm: report["all"] for arm, report in summary.items()}, sort_keys=True))


def main(argv=None):
    args = arguments(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if args.base_dir and args.benchmark and not args.adapter_repo:
        os.environ["HF_HUB_OFFLINE"] = "1"
    with TemporaryDirectory(dir=args.out) as tmp:
        run(args, Path(tmp))


if __name__ == "__main__":
    main()
