# R4 checkpoint-150 paired evaluation

The [benchmark](https://huggingface.co/datasets/aicodeking2/panda-1-mini-halo-data) test split contains 14 prompts each for conversation, editing and writing. One H200 job ran stock Inkling-2-Mini (`base`) then [R4](https://huggingface.co/aicodeking2/panda-1-mini-halo) (`candidate`) on all 42 prompts with generation seeds 42, 43 and 44. R4 was trained directly on stock. The earlier [Mini adapter](https://huggingface.co/aicodeking2/panda-1-mini) (`parent`, revision `aa1297862620a6d2adc42c655743966eb9edc4cb`) ran separately on the same BF16 base and matched inputs, one job per seed.

[train.json](train.json) records the loss at each of the 150 optimizer steps, the final and maximum step counts, the container image and package versions. `train_log_sha256` identifies the original training log and `sft_yaml_sha256` identifies the original run YAML. The [portable recipe](../r4.yaml) changes only the dataset and checkpoint paths to resolve from the Halo root, so its bytes differ from the original YAML.

## Mechanical checks

`summary.json` preserves the paired run summary byte for byte. In `settings.json`, both local model paths are null and the benchmark path is reduced to `benchmark.jsonl`. All other settings are unchanged.

`audit.jsonl` lists 126 stock rows followed by 126 R4 rows in generation order. Match rows by ID and seed. Each retains prediction metadata, adds the prompt kind and [audit fields](../score.py), and replaces the answer with SHA256 of its exact UTF-8 bytes. To check [clean_rate](../mini_eval.py), count rows with parse status `ok` or `ok_after_thinking`, empty flags and empty issues, then divide by all expected rows. Flags or invalid parses count as failures. Issues record missing or forbidden terms and word-count violations.

Neither paired arm had failures. Stock passed 87/126 (27, 30, 30 by seed) and R4 passed 88/126 (28, 32, 28). These checks can miss changes in meaning and penalize valid paraphrases.

## Blind AI review

`review.json` contains [replayed counts](../judgments.py) from R4's perspective against each opponent. Across 19 GPT-6.3-Astra Codex sessions, each shuffled pair received one judgment. For each axis, `seeds` counts individual pairs and `per_seed` separates runs. For `prompts`, more wins than losses gives a win, fewer gives a loss and equal counts give a tie unless all three votes were neither.

Against stock, R4 recorded 43 wins, 60 losses, 10 ties and 13 neither votes overall. By prompt that became 11 wins, 23 losses, 7 ties and 1 neither. R4 won more prompts on prose (23 to 15) and lost more on fidelity (9 to 26). Against the earlier adapter it won 39 prompts with 0 losses, 1 tie and 2 neither.

The same AI model authored the synthetic benchmark and synthetic training examples, so judgments may share their biases. Repeated seeds reuse prompts. These results establish neither human preference nor general superiority.

## Verification

Run `shasum -a 256 summary.json audit.jsonl` here to check the shared files. The first three digests identify private originals, including settings before redaction. Answer text and individual review records are withheld, so independent rescoring and full review replay require the originals.

| File | SHA256 |
| --- | --- |
| base.jsonl | `8f803b5e309a989c08d9d67660856707e025b024e28ee1b93ce85cdbddaa7972` |
| candidate.jsonl | `ea42dc41b2c096e92e2a3d9f59bfa1eb8de07e8902c8d1c6d1ef1f6535849198` |
| settings.json | `aad7deea29f6c3c04f251ee08170e7ee104e1b9049fe9874a24649ddfc22ee7c` |
| summary.json | `aef2a8e53beb7526edbf6de66fc8a8a585083b25b012cd3daba925ead59287ce` |
| audit.jsonl | `5956e71f33b7b88d88f3de9571ddafb96a36f31c186c4e290f7d231a4813c2e9` |
