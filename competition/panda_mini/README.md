# Panda-1 Mini

White Circle Halo Competition · `ft-inkling`

[Adapter](https://huggingface.co/aicodeking2/panda-1-mini-halo) · [Dataset](https://huggingface.co/datasets/aicodeking2/panda-1-mini-halo-data) · [Code](https://github.com/aicodeking/halo/tree/work/competition/panda_mini) · [Project writeup](https://huggingface.co/spaces/aicodeking2/panda-1-mini-halo)

R4 is a standalone LoRA trained directly on `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. It needs no earlier adapter. The author’s run records attribute the synthetic examples and benchmark to OpenAI gpt-6.3-astra via Codex. The 400 training rows combine 340 synthetic examples with 60 examples curated with AI assistance from `OpenAssistant/oasst1`. See the dataset’s `OASST_NOTICE.md` for attribution and license terms.

## Set up the checkout

Start with a clean Halo checkout at `e4048dd7cbbfbc71dacf58281fa0f9063675af9f` inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Place this entire code directory at `competition/panda_mini`, including its nested builder package. Run all commands from the Halo root. Use the image’s Python environment and Halo 1.3.0. No additional installs or Modal account are needed.

Place a local copy of the dataset repository at `../dataset` with the source files and `benchmark.jsonl` directly inside it. Put the adapter repository’s `adapter_config.json` and `adapter_model.safetensors` in `../model`. Keep the original bytes. The scripts verify the content hashes and need access to the pinned base model through the Hugging Face cache or Hub for training. For offline evaluation, put the pinned stock snapshot in `../base`. Every `--out` directory must be new.

## Build the R4 training data

```bash
python competition/panda_mini/prepare_mini.py --source-dir ../dataset \
  --with-enrichment --out ../rebuilt-r4
```

The default build contains 320 rows. Enrichment adds 80. The builder checks the source files, uses the benchmark for overlap checks and verifies the resulting files. Compare its printed SHA-256 values with these R4 pins.

| File | SHA-256 |
| --- | --- |
| `manifest.json` | `583dd2c5220092b10c3217c8d2462c27575bcf20cfc542acb7c0e8c26f33b511` |
| `train.jsonl` | `a065904c84e32031bf40c3cd1f9e1d816aeb4adb2d59d858918bbcc62d1d78e6` |
| `sft.jsonl` | `14c44ca18e220af16c76751a62b5a6d1f371b8f360d960347cae17f526f06682` |

## Render and train

Use the launcher. Running `sft_inkling2_mini_continuation.yaml` directly would select a scratch parent path and a learning rate of `1e-5`. The R4 profile sets the pinned stock model, BF16, training and data seeds of 42, three epochs and a learning rate of `8e-5`.

This dry run checks the template, manifest and SFT file, writes `../runs/r4-preview/sft.yaml` and prints the four-process command. Leave the printed command unexecuted if using the launch step below.

```bash
python competition/panda_mini/train_mini.py --profile r4 \
  --data-dir ../rebuilt-r4 --out ../runs/r4-preview
```

To train, expose four H200 GPUs on one host and launch once.

```bash
python competition/panda_mini/train_mini.py --profile r4 \
  --data-dir ../rebuilt-r4 --out ../runs/r4 --launch
```

[r4.yaml](r4.yaml) preserves the recorded R4 settings except for two paths relative to the Halo root. It reads `../rebuilt-r4/sft.jsonl` and writes to `../runs/r4/checkpoints`. See [the training record](results/train.json) for all 150 losses and package versions.

As an alternative to `--launch`, run this equivalent command from the Halo root. Choose only one launch method.

```bash
torchrun --standalone --nproc_per_node=4 --max_restarts=0 scripts/training/sft.py competition/panda_mini/r4.yaml
```

Each optimizer step covers eight examples across four GPUs with two accumulation steps. Three passes yield 150 steps. Retain `adapter_config.json` and `adapter_model.safetensors` from `../runs/r4/checkpoints/checkpoint-150`. A new training run may produce different bytes. Keep its files separate from the frozen adapter used below.

## Reproduce the paired evaluation

This step can run independently of training. Expose exactly one H200 to the evaluator. The four SHA-256 pins below identify the frozen weights, adapter configuration, benchmark and tokenized inputs. Stop on a mismatch.

```bash
CUDA_VISIBLE_DEVICES=0 python competition/panda_mini/mini_eval.py --model both --split test --seeds 42,43,44 \
  --base-dir ../base --adapter-dir ../model \
  --adapter-sha256 86d1daa95813e1152b0b255c895c714980bc5adf236eb2c400163079e7283fc3 \
  --adapter-config-sha256 33b9a66fa282ff7acc0a54caaeef3c93e32056b9f063bb2b51537bfcd4866523 \
  --benchmark ../dataset/benchmark.jsonl \
  --benchmark-sha256 48256861a1387f58b25ee8e13c54249c946f0643704db5564aa61cb682182557 \
  --inputs-sha256 d76ddf522da67e331ab75af7b967ab193c85d0da563ce8ef492f2022075d6feb \
  --out ../runs/paired
```

The evaluator runs the stock model first and then merges R4 in memory. Both conditions use the same 42 test prompts and three seeds, BF16, eager attention, left padding, batches of eight, an 8,192-token context and reasoning effort set to `none`. Sampling uses temperature 0.7, top-p 0.95, top-k 0 and up to 1,536 new tokens.

Check that `../runs/paired/settings.json` reports status `complete`. In `../runs/paired/summary.json`, read `all.clean_rate` under each model. It divides the number of responses with no flags or issues by all 126 expected responses per model. Blank, truncated, failed or unparseable responses and detected planning text count against the rate. Checks also cover required terms, forbidden terms and word ranges where specified.

The recorded run had zero failures in either condition. The base had 87 clean responses out of 126 (69.05%) and R4 had 88 out of 126 (69.84%). Inspect the task and `by_seed` breakdowns for variation. The three samples per prompt repeat the same tasks. These mechanical checks can miss factual errors and penalize valid paraphrases. A one-response difference cannot establish a general writing preference. Sampled outputs can vary across runs.

The code directory’s `results/` contains the paired summary, redacted settings, a per-output audit and blind review aggregates. The separate [earlier Mini adapter](https://huggingface.co/aicodeking2/panda-1-mini/tree/aa1297862620a6d2adc42c655743966eb9edc4cb) comparison used the same BF16 base and prompts in one job per seed. It had 33 clean responses out of 126 and zero generation failures. The command above covers stock and R4 only.

## Blind AI review

Across all 42 prompts, reviewers preferred stock to R4 on overall quality and fidelity more often than they preferred R4. R4 won more often on prose alone.

| R4 against stock | Wins | Losses | Ties | Neither |
| --- | ---: | ---: | ---: | ---: |
| Overall | 11 | 23 | 7 | 1 |
| Prose | 23 | 15 | 4 | 0 |
| Fidelity | 9 | 26 | 6 | 1 |
| Conversation, overall | 5 | 5 | 3 | 1 |
| Editing, overall | 4 | 7 | 3 | 0 |
| Writing, overall | 2 | 11 | 1 | 0 |

Each prompt counts once per comparison and criterion. Across its three seeds, more wins than losses gives R4 a win and more losses gives it a loss. Equal counts give a tie unless all three judgments were “neither.” Against the earlier adapter, R4 recorded 39 wins, 0 losses, 1 tie and 2 neither overall by prompt.

Before grouping by prompt, the overall counts in win/loss/tie/neither order were **43/60/10/13** against stock and **92/5/2/27** against the earlier adapter. Each of the 252 shuffled pairs received one blind AI judgment across 19 separate GPT-6.3-Astra sessions in Codex. There were no human raters. The same model wrote the synthetic training examples and benchmark, so those choices and the judgments may share biases. Repeated seeds cover the same prompts. These results cannot establish general superiority, factual accuracy or human authorship.
