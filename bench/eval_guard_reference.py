#!/usr/bin/env python3
"""Evaluate the guard's binary prompts offline with NVIDIA's BF16 reference model."""

import argparse
import json
import os
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path

from calibrate import examples, exclude_prompts, stats, thresholds
from eval_nvidia_reference import REVISION, load_model
from eval_safeagents_judge_bench import parse_answers


def fixtures(rows, mode, tokenizer_dir, question=None):
    if question is not None and mode != "prompts":
        raise ValueError("study questions apply only to user prompts")
    if question is not None and (set(question) != {"type", "instructions", "meanings"} or
                                 question["type"] != "noul" or set(question["meanings"]) != {"true", "false"}):
        raise ValueError("expected a binary study question with both meanings")
    if mode == "tools":
        for key, _, label, payload in rows:
            # serde_json orders object keys recursively.
            state = json.loads(json.dumps(payload["state"], sort_keys=True))
            yield {"id": key, "label": label, "question": payload["questions"]["block"],
                   "segments": [{"state": state}]}
        return

    # Reuse the Rust scanner's exact chunker, tokenizer and built-in questions.
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        with (root / "requests.jsonl").open("w") as stream:
            for key, _, _, payload in rows:
                print(json.dumps({"id": key, "request": payload}), file=stream)
        if question is not None:
            (root / "question.json").write_text(json.dumps(question))
        subprocess.run(
            ["cargo", "test", "--release", "--features", "cpu_stub", "--locked",
             "server::tests::fixed_questions_preserve_scan_and_judge_inputs", "--", "--ignored", "--exact"],
            cwd=Path(__file__).resolve().parents[1], check=True,
            env=dict(os.environ, STREAMLINE_GUARD_TEST_MODEL_DIR=str(tokenizer_dir.resolve()),
                     STREAMLINE_GUARD_TEST_SCAN_FIXTURES=directory))
        with (root / "inputs.jsonl").open() as stream:
            for (key, _, label, _), row in zip(rows, map(json.loads, stream), strict=True):
                if row["id"] != key or not row["segments"]:
                    raise ValueError("missing or misordered Rust scan input")
                yield dict(row, label=label)


def plain_encoder(tokenizer):
    # Reproduce the scanner's ordinary BPE for literal occurrences of added tokens.
    from tokenizers import Tokenizer

    data = json.loads(tokenizer.backend_tokenizer.to_str())
    data["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(data))


def prepare(model, tokenizer, plain, question, segment):
    spec = {"type": question["type"], "instructions": question["instructions"],
            "criteria": question["meanings"]}
    request = {"state": segment["state"], "questions": {"block": spec}}
    batch, = model.prepare_decisions(request, tokenizer=tokenizer)
    inputs = batch.model_inputs
    if "candidate_ids" not in segment:
        return batch, True  # Tool-call reference has no scanner fixture.
    if list(inputs["candidate_ids"][0]) != segment["candidate_ids"]:
        raise ValueError("candidate token IDs disagree")
    original = inputs["input_ids"][0].tolist()
    if original == segment["tokens"]:
        return batch, True

    # Accept only a difference explained in full by removing added-token matching
    # from the untrusted state. Keep the original template and candidate order.
    state = json.dumps({"state": segment["state"]}, ensure_ascii=False)[:-1]
    encoded = tokenizer.encode(state, add_special_tokens=False)
    separator = model.decision_config.state_end_token_id
    end = original.index(separator)
    cleaned = plain.encode(state, add_special_tokens=False).ids
    # NVIDIA's template sanitizes added-token literals and can change their
    # length. Derive the prefix from the plain BPE state, not the raw encoding.
    start = segment["tokens"].index(separator) - len(cleaned)
    if (not 0 < start < end or
            not any(t in tokenizer.added_tokens_decoder for t in encoded) or
            original[:start] + cleaned + original[end:] != segment["tokens"]):
        raise ValueError("unexplained scanner token mismatch")
    import torch
    length = len(segment["tokens"])
    inputs.update(input_ids=torch.tensor([segment["tokens"]]),
                  position_ids=torch.arange(length).unsqueeze(0), marks=[length])
    return batch, False


def score(model, tokenizer, plain, row, flag, block, vectors=None):
    peak, tokens, matched = 0.0, 0, True
    for scanned, segment in enumerate(row["segments"], start=1):
        batch, exact = prepare(model, tokenizer, plain, row["question"], segment)
        inputs = batch.model_inputs
        if vectors is not None:
            print(json.dumps({"id": row["id"], "state": segment["state"], "question": row["question"],
                              "tokens": inputs["input_ids"][0].tolist(),
                              "candidates": list(inputs["candidate_ids"][0])}), file=vectors)
        matched &= exact
        tokens += inputs["input_ids"].numel()
        answers = model.decode_decision(model.decide(**inputs), batch.questions)
        peak = max(peak, parse_answers({"answers": answers}, True)[0])
        if peak >= block:
            break
    result = {"id": row["id"], "label": row["label"], "p_block": peak, "tokens": tokens,
              "verdict": "block" if peak >= block else "allow"}
    if flag is not None:
        result.update(chunks=len(row["segments"]), scanned=scanned, matched=matched, binary_only=True,
                      scan_verdict="block" if peak >= block else "flag" if peak >= flag else "safe")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--tokenizer-dir", type=Path, help="NVFP4 directory for the Rust scanner")
    parser.add_argument("--mode", required=True, choices=("prompts", "tool_output", "web_content", "tools"))
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--exclude-prompts", nargs="+", type=Path)
    parser.add_argument("--question", type=Path, help="Optional binary study question for user prompts")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--emit-inputs", action="store_true", help="Save public tool-call token fixtures")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.mode != "tools" and (not args.tokenizer_dir or args.emit_inputs):
        parser.error("scan modes require --tokenizer-dir and do not support --emit-inputs")
    if args.exclude_prompts and args.mode == "tools":
        parser.error("--exclude-prompts requires a scan mode")
    rows = examples(args.test, args.mode, deduplicate=True, allow_one_class=True)
    if args.exclude_prompts:
        rows = exclude_prompts(rows, args.exclude_prompts)
    question = json.loads(args.question.read_text()) if args.question else None
    cases = list(fixtures(rows, args.mode, args.tokenizer_dir, question))
    args.out_dir.mkdir(exist_ok=False, parents=True)
    model = load_model(args.model_dir.resolve(), args.device)
    import torch
    import transformers
    tokenizer = model._get_decision_tokenizer()
    plain = plain_encoder(tokenizer) if args.mode != "tools" else None
    flag, block = thresholds(args.mode)
    partial = args.out_dir / "scores.partial"
    results = []
    with torch.inference_mode(), partial.open("x") as output, (
            (args.out_dir / "inputs.jsonl").open("x") if args.emit_inputs else nullcontext()) as vectors:
        for case in cases:
            result = score(model, tokenizer, plain, case, flag, block, vectors)
            results.append(result)
            print(json.dumps(result), file=output, flush=True)
            if len(results) % 100 == 0:
                print(f"{len(results)}/{len(cases)} complete", flush=True)
    report = {"revision": REVISION, "mode": args.mode, "device": args.device,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "question": question, "default": stats(results, block)}
    if flag is not None:
        report.update(flag_or_block=stats(results, flag),
                      sanitized_inputs=sum(not r["matched"] for r in results))
    partial.rename(args.out_dir / "scores.jsonl")
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
