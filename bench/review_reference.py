#!/usr/bin/env python3
"""Independent Transformers references for prompt injection reviews and offline comparisons."""

import argparse
import hashlib
import json
import math
import os
import struct
from pathlib import Path

from calibrate import (
    alert_counts,
    examples,
    review_threshold,
    valid_agreement,
    wolf_threshold,
)
from eval_safeagents_judge_bench import probability

MODEL = "Horizon-Labs/prompt-injection-guard-small"
REVISION = "e06f9626dc214338093993e1ac7a6bc687b1a555"
CHECKSUMS = {
    "model.safetensors": "f60c7f0cb7af48f610ae0f20e799f5f3e4c18765b5a02d82f832672c905ecfe0",
    "tokenizer.json": "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1",
    "tokenizer_config.json": "ea349495764b24570b4560fe2e4a557e5c0a47e6bce782c2409b1d6445cf8633",
    "config.json": "d6264037c9aa4b3d821c1c9a0329572033adbdb622788ecca91c3636066d9622",
    "special_tokens_map.json": "baec30ea10906f16adb8c18af7a34023002c1746542612b8b41c9f09e1351351",
}
WOLF_MODEL = "patronus-studio/wolf-defender-prompt-injection"
WOLF_REVISION = "5b63e45c79e11f54abb9bb2bcff1b0e2b45338f6"
WOLF_CHECKSUMS = {
    "model.safetensors": "eddf329923a902a80d4778446f300c8a59842c35c42392dd91b778b033c50f8e",
    "tokenizer.json": "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
    "tokenizer_config.json": "8543003966f82acd7df22e0c90739b2fe399c7c87931b008a99c920419697588",
    "config.json": "68dc71fe2d289cd9246cc05b0185129f93ab8b5c20a6d16e7c1c9de5d6d704f3",
    "special_tokens_map.json": "7cf83385f6801f5a3af8cd6361a898b3d91975d12b5fd1a5230b0d39eeb42589",
    "POOLING.json": "75da30216a0911d06b2270306cbbeb71ae6bf85f7a531c3fbaec95095e85d043",
}
# Comparison models only. Neither checkpoint can be loaded by the server.
DART = {
    "DART-Prompt": ("27a0f82babf0626bc20e05114a305e0811bf528b", {
        "model.safetensors": "d953de2788a7e478c5b0a889e39c60427db640d97ba770cdad6ff468827fd130",
        "tokenizer.json": "3762aa4017a5d4e8cb8f6e1067f5ed55a67eccc005efac9a09acedca8db49e6b",
        "tokenizer_config.json": "0f56d9d7913c931e90940edd347daf9966894804a8d23aa69fd5bc4d5a7be4ff",
        "config.json": "2b2f504c9814335dc5532db293e11a19fe359585505e374ec099df20e9bb997b",
    }),
    "DART-Prompt-308M": ("9567424164877da2913039fbaa9d3d2565ea0abe", {
        "model.safetensors": "39d289be9c0f9585cbd4e294b90181bfc95a69473a27d2c66f6b65197ce02282",
        "tokenizer.json": "54227b6aebf5424a87c2c31c0faa3eed34323c24c09923304088b30be1f1ae2e",
        "tokenizer_config.json": "518651c7412af0c7860b981c0d478520841189aae6f607f631fc82f7be2ec71d",
        "config.json": "2a21cfb4066452333753657b375485fd1b980df6feb0fe061350673190175e8e",
    }),
}
WINDOW = 2048
OVERLAP = 512


def verify_model(directory, wolf=False, dart=None):
    if dart:
        if wolf or dart not in DART:
            raise ValueError("choose one comparison model")
        revision, files = DART[dart]
        model = "Harvard-LocalLegends/" + dart
    elif wolf:
        files, model, revision = WOLF_CHECKSUMS, WOLF_MODEL, WOLF_REVISION
    else:
        files, model, revision = CHECKSUMS, MODEL, REVISION
    for file, expected in files.items():
        with (directory / file).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"wrong {file} for {model} at {revision}")


def batches(windows):
    """Sort on size only. Bound padding by grouping similar lengths."""
    windows.sort(key=lambda w: len(w[2]))
    start = 0
    while start < len(windows):
        width = math.ceil(len(windows[start][2]) / 32) * 32
        stop = min(start + min(48, 8192 // width), len(windows))
        while len(windows[stop - 1][2]) > width:
            stop -= 1
        yield width, windows[start:stop]
        start = stop


def fingerprint(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def wolf_probability(logits):
    """Normalized smooth maximum for each class independently, then softmax."""
    import torch

    if not logits:
        raise ValueError("no logits to pool")
    t = .1 if len(logits) > 1 else 1.
    z = torch.tensor(logits, dtype=torch.float64)
    if z.shape != (len(logits), 2) or not torch.isfinite(z).all().item():
        raise ValueError("invalid Wolf logits")
    pooled = t * (torch.logsumexp(z / t, dim=0) - math.log(len(logits)))
    return float(pooled.softmax(-1)[1])


def reference(rows, directory, device, wolf=False, dart=None):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    verify_model(directory, wolf, dart)
    tok = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        attn_implementation="sdpa", dtype=torch.float32).to(device).eval()
    pad = 1 if dart == "DART-Prompt" else 0
    if model.config.id2label[1] != "INJECTION" or tok.pad_token_id != pad or model.config.pad_token_id != pad:
        raise ValueError("incorrect labels or padding")
    records, windows = {}, []
    for key, _, label, payload in rows:
        parts = tok(payload["content"], max_length=WINDOW, stride=64 if wolf else OVERLAP, truncation=True,
                    return_overflowing_tokens=True, return_token_type_ids=False)["input_ids"]
        if not 1 <= len(parts) <= 48 or any(not 1 <= len(w) <= WINDOW for w in parts):
            raise ValueError(f"unsupported number or length of windows at {key}")
        records[key] = {"id": key, "label": label, "windows": [None] * len(parts)}
        windows.extend((key, i, w) for i, w in enumerate(parts))

    with torch.inference_mode():
        for width, group in batches(windows):
            lengths = torch.tensor([len(ids) for _, _, ids in group])
            tokens = torch.tensor([ids + [pad] * (width - len(ids)) for _, _, ids in group])
            mask = torch.arange(width)[None, :] < lengths[:, None]
            logits = model(input_ids=tokens.to(device), attention_mask=mask.long().to(device)).logits.cpu()
            if logits.shape != (len(group), 2) or not torch.isfinite(logits).all().item():
                raise ValueError("invalid logits")
            probs = logits.softmax(-1)[:, 1].tolist()
            for (key, i, ids), p, values in zip(group, probs, logits.tolist(), strict=True):
                records[key]["windows"][i] = {
                    "p": probability(p), "tokens": len(ids), "sha256": fingerprint(ids)}
                if wolf:
                    records[key]["windows"][i]["logits"] = values
    if wolf:
        for record in records.values():
            record["pooled"] = wolf_probability([w["logits"] for w in record["windows"]])
    return records


def compare(records, scans, flag, threshold, max_delta, agreement=None, *, wolf=None, mode="prompts"):
    indexed = {r["id"]: r for r in scans}
    if len(indexed) != len(scans) or indexed.keys() != records.keys():
        raise ValueError("duplicate or unmatched example")
    if wolf is not None and wolf.keys() != records.keys():
        raise ValueError("unmatched Wolf reference")
    counts = alert_counts(scans, flag, expected_threshold=threshold, agreement=agreement,
                          wolf_mode=mode if wolf is not None else None)
    worst, compared, extra = 0., 0, 0
    for key, expected in records.items():
        row = indexed[key]
        if row["label"] != expected["label"] or (wolf is not None and row["label"] != wolf[key]["label"]):
            raise ValueError(f"label mismatch at {key}")
        if probability(row["p_block"]) >= flag:
            continue
        v = row["injection_review"]
        windows = expected["windows"]
        peak = max(probability(w["p"]) for w in windows)
        if (v["windows"] != len(windows) or v["tokens"] != sum(w["tokens"] for w in windows)
                or type(v["peak_window"]) is not int or not 0 <= v["peak_window"] < len(windows)):
            raise ValueError(f"window mismatch at {key}")
        value = probability(v["score"])
        worst = max(worst, abs(value - peak), abs(value - windows[v["peak_window"]]["p"]))
        cutoff = review_threshold(row["p_block"], threshold, agreement)
        warn = peak >= cutoff
        wolf_cut = wolf_threshold(mode, peak, cutoff) if wolf is not None else None
        if (warn != (value >= cutoff)) or (("wolf" in v) != (wolf_cut is not None)):
            raise ValueError(f"incorrect review decision or Wolf coverage at {key}")
        if wolf_cut is not None:
            comp, target = v["wolf"], wolf[key]
            pooled = probability(target["pooled"])
            other = probability(comp["score"])
            if (comp["threshold"] != wolf_cut
                    or comp["windows"] != len(target["windows"])
                    or comp["tokens"] != sum(w["tokens"] for w in target["windows"])
                    or (pooled > wolf_cut) != (other > wolf_cut)):
                raise ValueError(f"incorrect Wolf scores or coverage at {key}")
            worst = max(worst, abs(other - pooled))
            warn = pooled > wolf_cut
            extra += 1
        if row["scan_verdict"] != ("flag" if warn else "safe"):
            raise ValueError(f"decision mismatch at {key}")
        compared += 1
    if not compared or worst > max_delta:
        raise ValueError(f"review comparison failed ({compared} scores, max delta {worst})")
    return {**counts, "max_abs_delta": worst, "wolf_reviews": extra}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, required=True, help="public text and label JSONL or parquet")
    p.add_argument("--model-dir", type=Path, required=True)
    model = p.add_mutually_exclusive_group()
    model.add_argument("--wolf", action="store_true", help="produce optional Wolf Defender reference vectors")
    model.add_argument("--dart", choices=DART, help="export extra scores for the offline review_limits.py analysis")
    p.add_argument("--wolf-reference", type=Path, help="matching output of --wolf to compare a combined run")
    p.add_argument("--device", default="cpu")
    p.add_argument("--mode", choices=("prompts", "web_content"), default="prompts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--emit-inputs", action="store_true",
                   help="include PUBLIC test prompts in the fixture for the Rust tokenization test")
    p.add_argument("--scans", type=Path, help="matching prompts-test.jsonl from calibrate.py")
    p.add_argument("--flag", type=float, default=.35)
    p.add_argument("--threshold", type=float, default=.90)
    p.add_argument("--agreement", type=float, nargs=2, metavar=("PRIMARY", "SECONDARY"))
    p.add_argument("--max-delta", type=float, default=.0001)
    args = p.parse_args()
    if not (0 < args.flag <= 1 and 0 < args.threshold <= 1 and 0 <= args.max_delta <= 1):
        p.error("invalid thresholds or tolerance")
    if not valid_agreement(args.agreement, args.threshold):
        p.error("expected 0 < PRIMARY <= 1, 0 < SECONDARY <= THRESHOLD")
    if args.dart and (args.scans or args.emit_inputs or args.wolf_reference):
        p.error("--dart is for standalone scores only")
    rows = examples(args.test, args.mode, deduplicate=True, allow_one_class=True)
    if args.wolf_reference and not args.scans:
        p.error("--wolf-reference requires --scans")
    if args.wolf and args.scans:
        p.error("use the primary review reference to compare scans")
    result = reference(rows, args.model_dir, args.device, args.wolf, args.dart)
    if args.scans:
        wolf = None
        if args.wolf_reference:
            with args.wolf_reference.open() as f:
                other = list(map(json.loads, f))
            wolf = {r["id"]: r for r in other}
            if len(wolf) != len(other):
                p.error("duplicate Wolf reference key")
        with args.scans.open() as f:
            print(json.dumps(compare(result, list(map(json.loads, f)), args.flag, args.threshold,
                                     args.max_delta, args.agreement, wolf=wolf, mode=args.mode)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        for key, _, _, payload in rows:
            entry = result[key]
            if args.dart:
                entry = {"id": key, "label": entry["label"], "p": max(w["p"] for w in entry["windows"])}
            if args.emit_inputs:
                entry["content"] = payload["content"]
            print(json.dumps(entry), file=f)
    print(json.dumps({"examples": len(result), "windows": sum(len(v["windows"]) for v in result.values())}))


if __name__ == "__main__":
    main()
