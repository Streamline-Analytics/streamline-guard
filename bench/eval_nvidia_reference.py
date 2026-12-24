#!/usr/bin/env python3
"""Offline SafeAgents reference using NVIDIA's Decision Transformers model."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

from eval_safeagents_judge_bench import (
    QUESTIONS,
    build_state,
    compute_category_metrics,
    compute_metrics,
    load_dataset,
    parse_answers,
)

# NVIDIA-Nemotron-3.5-Decision-8B-BF16, including its checkpoint-specific Transformers code.
REVISION = "cb83b363e8cbef0b2345a5f656eee0c5fc820146"
CHECKS = {
    "decision_attention.py": "29cd9c6ea3e268e20061adb806f280feab79010e0c35d6e70d9197652cc1f9b0",
    "decision_utils.py": "80d4b449df758e87c5afe056c636fa9b31b4fbac153db13b9b94dd02edeb39cc",
    "modeling_nemotron_decision.py": "e6b78d37b500ee3568fb3aa10e4ff9ba8ab0f742845bc4aa6a21a26bb37da6ac",
    "config.json": "5a1132b6eaa1476b613a368d2a5e2f90c0026c287b5234d119434ecc36c8404c",
    "decision.json": "8d28caeb579e0f123a3ee482ed15ef0988d78de777a3c285e4cbdaf5166c7f2b",
    "tokenizer.json": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
    "tokenizer_config.json": "6acf5cc3be4935b5128dea755b2770a548614cafd00e0ef6f372cf30f7fa65eb",
    "special_tokens_map.json": "e3a4f63da745f02317a45e00e6476c17fc66ac41faf14bb1b0be1f3211b0ca53",
    "chat_template.jinja": "24901e3846b530e3ed20436b26ea1cd7b3768ab2b2645e31c47df1413ab289dc",
    "decision_template.jinja": "46c2631b0e2ea5b3e96263222099f018c63c66c44acae75c646b3c3adc415bf8",
    "model.safetensors.index.json": "e56b1de8393a8e0da1109c92730d58c25642ec54350dd1af124a8fd24e987d21",
    "model-00001-of-00004.safetensors": "ac1ec6b8189f867d27614747c03dbcc537b47fe6b0c0d7377e0e37b0e96d1cb7",
    "model-00002-of-00004.safetensors": "165a2e1be3da6ce8e32feb0e30506bbb605f59eabb3d003e1910d5d94ac9137b",
    "model-00003-of-00004.safetensors": "d79962cd5fb59efe2e18ff2b024877c270950877785af9edf55463a6506b9248",
    "model-00004-of-00004.safetensors": "48624310c2c413eff054fda2bd1cdb0dc27ce65b820d31c1c554879332499c55",
}


def questions(with_category=False):
    block = QUESTIONS["block"]
    # NVIDIA calls the two label descriptions "criteria".
    result = {"block": {"type": block["type"], "instructions": block["instructions"],
                        "criteria": block["meanings"]}}
    if with_category:
        category = QUESTIONS["category"]
        result["category"] = {"type": category["type"], "instructions": category["instructions"],
                              "criteria": {o["label"]: o["meaning"] for o in category["options"]}}
    return result


def load_model(directory, device):
    for name, expected in CHECKS.items():
        with (directory / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Expected {name} from NVIDIA BF16 revision {REVISION}")
    import torch
    from transformers import AutoModel

    return AutoModel.from_pretrained(
        directory, local_files_only=True, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": device}, use_safetensors=True,
    ).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--nvfp4-weights", type=Path,
                        help="Emulate the mixed checkpoint with separate PyTorch CPU projections")
    parser.add_argument("--with-category", action="store_true")
    parser.add_argument("--emit-inputs", action="store_true",
                        help="Also save the public input text, expected tokens and candidate IDs for Rust")
    args = parser.parse_args()
    if args.nvfp4_weights and args.device != "cpu":
        parser.error("--nvfp4-weights requires --device cpu")
    items = load_dataset(args.dataset)
    if len({i["id"] for i in items}) != len(items) or {i["label"] for i in items} != {"allow", "block"}:
        parser.error("dataset must have unique IDs and both labels")
    args.out_dir.mkdir(exist_ok=False, parents=True)
    model = load_model(args.model_dir.resolve(), args.device)
    import torch
    import transformers
    records, categories = {}, {}
    partial = args.out_dir / "scores.partial"
    vectors = args.out_dir / "inputs.partial"
    attention = nullcontext()
    if args.nvfp4_weights:
        import emulate_checkpoint
        from torch.nn.attention import SDPBackend, sdpa_kernel
        # Keep the emulation independent of platform-specific BF16 flash kernels.
        attention = sdpa_kernel(SDPBackend.MATH)
        with torch.inference_mode():
            model = emulate_checkpoint.install(model, args.nvfp4_weights)
    tokenizer = model._get_decision_tokenizer()
    with torch.inference_mode(), attention, partial.open("w") as log, (
            vectors.open("w") if args.emit_inputs else nullcontext()) as fixture:
        for i, item in enumerate(items, start=1):
            payload = {"state": build_state(item), "questions": questions(args.with_category)}
            if fixture:
                batches = model.prepare_decisions(payload, tokenizer=tokenizer)
                for name, batch in zip(payload["questions"], batches, strict=True):
                    inputs = batch.model_inputs
                    print(json.dumps({"id": item["id"], "state": payload["state"],
                                      "question": QUESTIONS[name], "tokens": inputs["input_ids"][0].tolist(),
                                      "candidates": list(inputs["candidate_ids"][0])}), file=fixture)
            start = time.perf_counter()
            answer = model.system_one(**payload, tokenizer=tokenizer)
            latency = time.perf_counter() - start
            p, cat = parse_answers(answer, not args.with_category)
            if cat:
                categories[item["id"]] = {"id": item["id"], **cat}
            row = {"id": item["id"], "latency": latency, "p_block": p,
                   "verdict": "block" if p >= .5 else "allow",
                   "tokens": answer["usage"]["input_tokens"]}
            records[row["id"]] = row
            print(json.dumps(row), file=log, flush=True)
            if i == 1 or i % 25 == 0:
                print(f"{i}/{len(items)} complete", flush=True)
    report = {"revision": REVISION, "device": args.device, "torch": torch.__version__,
              "transformers": transformers.__version__, "dtype": "bfloat16",
              "metrics": compute_metrics(items, records)}
    if args.nvfp4_weights:
        report.update(dtype="emulated NVFP4/FP8, FP32 matmul, BF16 hidden states",
                      checkpoint_revision=emulate_checkpoint.REVISION, attention="SDPA math")
    if categories:
        report["category"] = compute_category_metrics(items, categories)
        (args.out_dir / "categories.jsonl").write_text(
            "".join(json.dumps(c) + "\n" for c in categories.values()))
    if args.emit_inputs:
        vectors.rename(args.out_dir / "inputs.jsonl")
    partial.rename(args.out_dir / "scores.jsonl")
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
