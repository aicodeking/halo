"""Render a stock Inkling-2-Mini run from the Halo 1.3.0 checkout root.

Keep sft_inkling2_mini_continuation.yaml beside this script. With PyYAML:
  python competition/panda_mini/train_mini.py --profile r4 --data-dir data/r4 --out runs/r4

Use prepare_mini.py --with-enrichment for r4 (400 rows, 3 epochs, 8e-5)
or --with-briefs for r5 and r6 (560 rows, 2 epochs, 8e-5 and 4e-5 respectively).
Run the printed command on four H200 GPUs, or add --launch on the first call.
Retain adapter_config.json and adapter_model.safetensors from
OUT/checkpoints/checkpoint-150 (r4) or OUT/checkpoints/checkpoint-140 (r5/r6).
"""
import argparse
from hashlib import sha256
from pathlib import Path
import shlex
import subprocess
from typing import NamedTuple

import yaml


RECIPE = Path(__file__).resolve().with_name("sft_inkling2_mini_continuation.yaml")
RECIPE_SHA = "4028189f7a56e2ff3c9183d00919f0d414261598282d04078c0a7179adfb1ced"


class Profile(NamedTuple):
    manifest: str
    sft: str
    epochs: float
    learning_rate: float


# Mirror prepare_mini.py's pins without importing its data builder.
R4 = Profile(
    "583dd2c5220092b10c3217c8d2462c27575bcf20cfc542acb7c0e8c26f33b511",
    "14c44ca18e220af16c76751a62b5a6d1f371b8f360d960347cae17f526f06682",
    3.0, 8e-5,
)
R5 = Profile(
    "4429e74aad42fefc8db56d2e621d0aab6aa73e6fd923b893a975f2fba24935a6",
    "259ea1083a70a9594af7fbf111b9ac5c6cf5f60734bda1dbf7b23d2d6dcaea50",
    2.0, 8e-5,
)
PROFILES = {"r4": R4, "r5": R5, "r6": R5._replace(learning_rate=4e-5)}


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}")
    return raw


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, choices=PROFILES)
    parser.add_argument("--data-dir", required=True, type=Path, help="prepare_mini.py output")
    parser.add_argument("--out", required=True, type=Path, help="New run directory")
    parser.add_argument("--launch", action="store_true", help="Also execute the printed command")
    args = parser.parse_args(argv)
    profile = PROFILES[args.profile]
    try:
        data = args.data_dir.resolve()
        checked(data / "manifest.json", profile.manifest)
        checked(data / "sft.jsonl", profile.sft)
        config = yaml.safe_load(checked(RECIPE, RECIPE_SHA))
        if args.out.exists() or args.out.is_symlink():
            parser.error("--out must be a new directory")
        out = args.out.resolve()
        config.update(
            model_name_or_path="thinkingmachines/Inkling-2-Mini",
            model_revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
            bf16=True, seed=42, data_seed=42, max_steps=-1,
            num_train_epochs=profile.epochs, learning_rate=profile.learning_rate,
            dataset=str(data / "sft.jsonl"), output_dir=str(out / "checkpoints"),
        )
        out.mkdir(parents=True)
        recipe = out / "sft.yaml"
        with recipe.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    command = ["torchrun", "--standalone", "--nproc_per_node=4", "--max_restarts=0",
               "scripts/training/sft.py", str(recipe)]
    print(shlex.join(command), flush=True)
    if args.launch:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
