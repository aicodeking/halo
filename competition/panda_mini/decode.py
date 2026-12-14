"""Strict Inkling-2 text-only benchmark I/O. Never decode a thinking segment."""
import json
import re
from collections import Counter
from pathlib import Path

MODEL, TEXT, EOS, THINK, END = 200001, 200004, 200006, 200008, 200010
HEADER = [MODEL, TEXT]
FIRST_SPECIAL = 199998


def prepare(raw: bytes, split: str, seeds: str, run_id: str, model: str):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", run_id):
        raise ValueError("invalid run ID")
    if split not in ("dev", "test") or model not in ("base", "parent", "candidate"):
        raise ValueError("invalid split or model")
    values = [int(x) for x in seeds.split(",")]
    if len(set(values)) != len(values) or any(not 0 <= x < 2**31 for x in values):
        raise ValueError("expected unique nonnegative 31-bit seeds")
    selected = {}
    seen = set()
    for line in raw.splitlines():
        row = json.loads(line)
        key = row["id"]
        if not isinstance(key, str) or not key.strip() or key.strip() != key or key in seen:
            raise ValueError("invalid or duplicate benchmark ID")
        seen.add(key)
        if row["split"] not in ("dev", "test"):
            raise ValueError("invalid benchmark split")
        if row["split"] == split:
            selected[key] = row["messages"]
    if not selected:
        raise ValueError("empty split")
    return dict(sorted(selected.items())), values


def prompts(messages, directory: Path):
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(directory / "tokenizer.json"),
        chat_template=(directory / "chat_template.jinja").read_text(),
        eos_token="<|content_model_end_sampling|>",
    )
    for name, expected in zip(
        ("message_model", "content_text", "content_model_end_sampling", "content_thinking", "end_message"),
        (MODEL, TEXT, EOS, THINK, END), strict=True,
    ):
        if tokenizer.encode(f"<|{name}|>", add_special_tokens=False) != [expected]:
            raise ValueError("unexpected Inkling tokenizer")
    result = {}
    for key, turns in messages.items():
        if not isinstance(turns, list) or len(turns) % 2 != 1:
            raise ValueError("expected conversation ending with user")
        for index, turn in enumerate(turns):
            if set(turn) != {"role", "content"} or turn["role"] != ("user", "assistant")[index % 2]:
                raise ValueError("expected alternating user and assistant text")
            content = turn["content"]
            if not isinstance(content, str) or not content.strip() or "<|" in content:
                raise ValueError("empty or reserved message content")
        ids = tokenizer.apply_chat_template(
            turns, tokenize=True, return_dict=False, reasoning_effort="none", add_generation_prompt=True,
        )
        if ids[-1] != END or not tokenizer.decode(ids).startswith(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        ):
            raise ValueError("unexpected Inkling prompt framing")
        result[key] = ids + HEADER
    return result


def parse(ids, finish_reason, tokenizer):
    """Full assistant turn including any prefilled tokens. Require exactly one final."""
    ids = list(ids)
    if finish_reason == "length":
        return "", "truncated"
    if finish_reason != "stop":
        return "", "unfinished"
    if not ids or ids[-1] != EOS:
        return "", "missing_eos"
    thinking = ids[:2] == [MODEL, THINK]
    if thinking:
        boundary = next((i for i in range(2, len(ids)) if ids[i] >= FIRST_SPECIAL), None)
        if boundary is None or ids[boundary] != END:
            return "", "malformed_thinking"
        ids = ids[boundary + 1:]
        if ids == [EOS]:
            return "", "thinking_only"
    if ids[:2] != HEADER or ids[-2:] != [END, EOS]:
        return "", "malformed"
    payload = ids[2:-2]
    if any(t < 0 or t >= FIRST_SPECIAL for t in payload):
        return "", "ambiguous"
    text = tokenizer.decode(payload, skip_special_tokens=False)
    if re.search(r"<\|[^>]*\|>|</?think>", text):
        return "", "ambiguous"
    if not text.strip():
        return "", "blank"
    return text, "ok_after_thinking" if thinking else "ok"


def validate(rows, keys, model, seeds):
    expected = [(key, model, seed) for seed in seeds for key in keys]
    if [(r["id"], r["model"], r["seed"]) for r in rows] != expected:
        raise ValueError("missing, reordered, duplicate or unexpected result")
    return {
        "failed": sum(r["parse_status"] not in ("ok", "ok_after_thinking") for r in rows),
        "parse_counts": dict(Counter(r["parse_status"] for r in rows)),
        "finish_counts": dict(Counter(r["finish_reason"] for r in rows)),
    }


PAD = 199999


def batched(model, inputs, seeds, tokenizer, arm, sampling, batch_size, device):
    """HF returns the entire left-padded prompt and a rectangular suffix."""
    import torch
    from transformers import GenerationConfig

    if tokenizer.token_to_id("<|endoftext|>") != PAD:
        raise ValueError("unexpected pad token")
    config = GenerationConfig(**sampling, pad_token_id=PAD, eos_token_id=EOS)
    rows = []
    items = list(inputs.items())
    with torch.inference_mode():
        for seed in seeds:
            torch.manual_seed(seed)
            for offset in range(0, len(items), batch_size):
                chunk = items[offset:offset + batch_size]
                width = max(len(ids) for _, ids in chunk)
                padded = [[PAD] * (width - len(ids)) + ids for _, ids in chunk]
                tokens = torch.tensor(padded, device=device)
                output = model.generate(input_ids=tokens, attention_mask=tokens.ne(PAD).long(),
                                        generation_config=config)
                for (key, _), prefix, seq in zip(chunk, padded, output.tolist(), strict=True):
                    if seq[:width] != prefix:
                        raise ValueError("generated prompt mismatch")
                    suffix = seq[width:]
                    if len(suffix) > config.max_new_tokens:
                        raise ValueError("generation exceeded token limit")
                    if EOS in suffix:
                        end = suffix.index(EOS) + 1
                        if any(t != PAD for t in suffix[end:]):
                            raise ValueError("non-padding after EOS")
                        suffix = suffix[:end]
                        reason = "stop"
                    else:
                        reason = "length" if len(suffix) == config.max_new_tokens else "abort"
                    text, status = parse(HEADER + suffix, reason, tokenizer)
                    rows.append(dict(id=key, model=arm, seed=seed, text=text,
                                     finish_reason=reason, parse_status=status,
                                     generated_tokens=len(suffix)))
    return rows
