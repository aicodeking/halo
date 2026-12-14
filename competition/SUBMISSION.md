# Panda-1 Mini R4 · White Circle Halo Competition

[Report](https://huggingface.co/spaces/aicodeking2/panda-1-mini-halo) · [Adapter](https://huggingface.co/aicodeking2/panda-1-mini-halo) · [Dataset](https://huggingface.co/datasets/aicodeking2/panda-1-mini-halo-data)

Team lead: @aicodeking · Public fork branch: [work](https://github.com/aicodeking/halo/tree/work)

`ft-inkling` · `thinkingmachines/Inkling-2-Mini` · Best-use track: Modal

## What changed and why

We used Halo SFT to train a standalone rank-16 LoRA on stock Inkling for clearer prose that preserves requested details. We combined 340 synthetic examples with 60 AI-selected OASST1 conversations. Across 20 Modal jobs, we used multiple GPUs for training (about 520 seconds on 4 H200s for R4) and kept both evaluation runs on the same GPU.

## Result

Stock passed **87/126** and R4 **88/126**. The fraction passing all applicable flag, term and length checks is `all.clean_rate` (higher is better). Only conversation gained an answer. Seed 44 fell from 30 to 28.

| Clean answers, stock → R4 | All | Conversation | Editing | Writing |
|---|---:|---:|---:|---:|
| Pooled | 87→88 | 26→27 | 34→34 | 27→27 |
| Seed 42 | 27→28 | 8→9 | 11→12 | 8→7 |
| Seed 43 | 30→32 | 9→10 | 12→11 | 9→11 |
| Seed 44 | 30→28 | 9→8 | 11→11 | 10→9 |

Stock ran first. Each seed repeated 42 held-out prompts, 14 per task, with BF16, batch 8, an 8192-token context, up to 1536 new tokens, temperature 0.7, top-p 0.95 and top-k 0.

Blind AI review gave R4 **23/15/4/0** for prose, **9/26/6/1** for fidelity and **11/23/7/1** overall against stock (wins/losses/ties/neither by prompt). Separately, [earlier Mini](https://huggingface.co/aicodeking2/panda-1-mini/tree/aa1297862620a6d2adc42c655743966eb9edc4cb) passed 33/126. R4 scored 39/0/1/2 overall against it.

## How to reproduce

Run from the Halo root in the 1.3.0 image on 1 H200. The launcher downloads pinned public files and prints a temporary results path outside the checkout. With cached inputs the paired run took about 27.14 minutes. We did not time a cold start.

<details>
<summary>Paired evaluation command</summary>

```bash
HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 WANDB_MODE=disabled python -IB -c '
import hashlib, os, sys, tempfile
from pathlib import Path
from huggingface_hub import hf_hub_download

os.umask(0o077)
tmp = Path(tempfile.gettempdir()).resolve()
root = Path(tempfile.mkdtemp(prefix="mini-eval-", dir="/tmp" if tmp.is_relative_to(Path.cwd()) else tmp))
os.chdir(root)
code = root / "evaluation"
code.mkdir()
pins = {
    "mini_eval.py": "15bc6f3afe5f368a08bd878c93b955c678f5f34de14ca69cbc6e325395e559f7",
    "decode.py": "9b72cd5fdf454c49ebe8380afafa42890da70858b02643b4445fcc320357dcbf",
    "score.py": "e37f6e4d451eb3c639ef54d3ef36f462bc5adbbccc4f34280e4270bd9d622b20",
}
for name, pin in pins.items():
    path = hf_hub_download("aicodeking2/panda-1-mini-halo", "evaluation/" + name,
                           revision="5f64360a001f58928f6c3c0a220bc5add0d5436a", token=False)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError("SHA256 mismatch for " + name)
    (code / name).write_bytes(data)

sys.path.insert(0, str(code))
import mini_eval
print("Results:", root / "results", flush=True)
mini_eval.main([*sys.argv[1:], "--out", str(root / "results")])
' --model both --split test --seeds 42,43,44 \
  --adapter-repo aicodeking2/panda-1-mini-halo --adapter-revision 5f64360a001f58928f6c3c0a220bc5add0d5436a \
  --adapter-sha256 86d1daa95813e1152b0b255c895c714980bc5adf236eb2c400163079e7283fc3 \
  --adapter-config-sha256 33b9a66fa282ff7acc0a54caaeef3c93e32056b9f063bb2b51537bfcd4866523 \
  --benchmark-repo aicodeking2/panda-1-mini-halo-data --benchmark-revision 05157b24e556131081e9c6ea53321abc51349d0a \
  --benchmark-sha256 48256861a1387f58b25ee8e13c54249c946f0643704db5564aa61cb682182557 \
  --inputs-sha256 d76ddf522da67e331ab75af7b967ab193c85d0da563ce8ef492f2022075d6feb
```

</details>

## What it builds on

[Halo 1.3.0](https://github.com/whitecircle/halo/tree/e4048dd7cbbfbc71dacf58281fa0f9063675af9f) · [Thinking Machines Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [PEFT 0.22.0](https://github.com/huggingface/peft) · [OpenAssistant OASST1](https://huggingface.co/datasets/OpenAssistant/oasst1/tree/fdf72ae0827c1cda404aff25b6603abec9e3399b) (Apache 2.0)

## Limits

PandaCode orchestrated Codex with OpenAI `gpt-6.3-astra` for synthetic examples, benchmark writing and 252 pair judgments across 19 blind AI sessions. Biases may overlap. No humans rated answers. Checks miss errors, and repeated prompts cannot establish general superiority.

## Acknowledgment

- Rules read and accepted by: @aicodeking, 2026-12-13
