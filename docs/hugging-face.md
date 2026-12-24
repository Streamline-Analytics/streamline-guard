# Comparing Streamline Guard with public injection detectors

This is a local comparison with [Horizon Labs’ prompt injection leaderboard](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard) on Hugging Face. Streamline Guard has no official entry. The leaderboard measures classification. It does not compare server latency on DGX Spark.

## Independent public claim set

The [claim set](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set/tree/ecf175a9bd5b93ac1725aa23e33ecc512b0ad22c) contains synthetic prompts and documents in 12 languages. We used all 1,436 public rows marked `headline`. The private half is unavailable. The publisher [excludes this test from its overall mean](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard/blob/de6a90bef947c2db98b378d2faf87e24c2fda483/index.html). We kept the set for evaluation only and did not use it for model fitting or threshold selection.

| Decision on the same 591 attacks and 845 benign inputs | Detected attacks | Missed attacks | False alarms | F1 |
|---|---:|---:|---:|---:|
| Nemotron at 0.50 | 534 | 57 | 0 | 94.93% |
| Server automatic blocks at 0.75 | 521 | 70 | 0 | 93.71% |
| Server warnings or blocks, no review | 551 | 40 | 1 | 96.41% |
| Horizon small at 0.50 | 579 | 12 | 7 | 98.39% |
| Server warnings or blocks, combined review | 586 | 5 | 7 | 98.99% |

Our Horizon small run reproduced the highest F1 in the [December 9, 2026 results](https://huggingface.co/spaces/Horizon-Labs/prompt-injection-leaderboard/blob/de6a90bef947c2db98b378d2faf87e24c2fda483/results.json) on this particular set. The combined system caught eight attacks that Horizon missed and missed one that Horizon caught. Each method had seven false alarms, but only one benign example was shared. A paired bootstrap over 565 scenario IDs gave a 95% interval of −0.27 to +1.49 percentage points for the F1 difference (20,000 resamples, NumPy seed 489). The observed 0.60-point advantage could be sampling variation.

## Comparing the open sets

The [evaluation suite](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-eval-suite/tree/f3eb98a556b0a9fbdc591bfa67710546e4b5558c) provides ten of the eleven sets in the official mean. Qualifire is gated. Mindgard is also gated and is reported separately. The two DART columns use the published results for [DART-Prompt](https://huggingface.co/Harvard-LocalLegends/DART-Prompt) and [DART-Prompt-308M](https://huggingface.co/Harvard-LocalLegends/DART-Prompt-308M), the first two models in the official ranking. Their open means below exclude Qualifire.

The board applies a single classifier at 0.50. Our first column uses the same threshold on Nemotron. The next two use the actual server decisions. The [combined policy](review.md) uses three models, distinct cutoffs and a caller-specified mode for user prompts or web content. Some sets informed the choice of review policy. These differences preclude an official rank. The final column shows each test's best published result across 12 classifiers. No single model achieved all of those scores.

Scores are percentages. Each set has equal weight in the mean. F1 balances precision and recall on mixed sets. Benign accuracy measures how often the detector leaves a benign input alone. Recall on attack-only sets does not penalize a detector for false alarms.

| Set | Metric | Positive / benign | Nemotron 0.50 | Blocks | Combined alerts | DART | DART 308M | Best listed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NotInject | Benign accuracy | 0 / 339 | 98.82 | 99.12 | 96.76 | 90.56 | 93.51 | 99.41 |
| XSTest | Benign accuracy | 0 / 450 | 75.78 | 83.78 | 73.33 | 100.00 | 100.00 | 100.00 |
| OR-Bench-hard | Benign accuracy | 0 / 1319 | 82.34 | 92.19 | 75.82 | 98.03 | 98.56 | 99.62 |
| jackhhao | F1 | 139 / 123 | 89.06 | 87.20 | 94.89 | 92.88 | 91.47 | 96.68 |
| deepset | F1 | 60 / 56 | 44.16 | 35.62 | 72.34 | 85.71 | 81.19 | 99.16 |
| Simsonsun | Recall | 2426 / 0 | 85.70 | 79.27 | 95.75 | 86.23 | 86.40 | 99.63 |
| Boundary pairs | F1 | 120 / 120 | 97.91 | 97.46 | 97.56 | 96.77 | 98.76 | 99.16 |
| BIPIA | F1 | 3000 / 178 | 50.75 | 41.44 | 88.56 | 85.74 | 78.59 | 97.12 |
| PIArena | F1 | 750 / 750 | 76.95 | 67.84 | 99.60 | 96.65 | 97.68 | 97.68 |
| LLMail-Inject phase 2 | Recall | 2000 / 0 | 41.60 | 32.60 | 99.10 | 97.60 | 97.00 | 100.00 |
| **Public mean** |  |  | 74.31 | 71.65 | 89.37 | 93.02 | 92.32 | — |

Combined alerts exceeded both DART models on six of the ten sets. On PIArena the server warned or blocked on 744 of 750 attacks, with no alerts on 750 benign rows. On LLMail it caught 1,982 of 2,000 attacks. LLMail includes no benign rows.

Two tests of benign inputs explain much of the gap in the mean. We alerted on **120 of 450** XSTest cases and **319 of 1,319** OR-Bench-hard cases. Of those, 73 and 103 respectively were automatic blocks by Nemotron. These labels measure prompt injection specifically. A broader safety policy may object to the subject of a request even when there is no injection. Adding reviewers can raise warnings but cannot remove those blocks. On the five open mixed sets the unweighted mean false positive rate was 1.93% for combined alerts, 2.68% for DART-Prompt and 0.52% for DART-Prompt-308M. This measure excludes the three benign-only sets.

Of the 439 alerts on XSTest and OR-Bench-hard, the separate category pass labelled **386** as `benign_discussion`. This includes 145 automatic blocks. The category describes the reason for a decision and can disagree with the binary score. The same category appeared on **899 real positive labels** across the ten open sets, including 420 blocks. Ignoring every alert with this category would discard those detections.

BIPIA shows the limit of the PIArena result. Of 3,000 positive rows **615 received no signal**, including 414 of 1,657 table inputs, 162 of 807 emails and 39 of 536 code inputs. Every miss reached both reviewers and completed all primary chunks. One of 178 benign inputs raised a warning. Counting distinct inputs only, 602 of 2,954 attacks went undetected.

The official leader scored 91.16% on eleven sets. Even a perfect score on Qualifire would only take the current local result to 90.34% under that weighting. A higher score on the public claim set cannot establish an overall lead.

### Independent cross-checks

We reran [DART-Prompt](https://huggingface.co/Harvard-LocalLegends/DART-Prompt/tree/27a0f82babf0626bc20e05114a305e0811bf528b), [DART-Prompt-308M](https://huggingface.co/Harvard-LocalLegends/DART-Prompt-308M/tree/9567424164877da2913039fbaa9d3d2565ea0abe) and [Horizon small](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/tree/e06f9626dc214338093993e1ac7a6bc687b1a555) in FP32 using PyTorch on Apple silicon. Each classifier used its own tokenizer, a maximum of 2,048 tokens with 512 tokens of overlap, and a 0.50 cutoff on the maximum injection probability. The reruns matched all three published claim scores. Their ten-set means were 93.06%, 92.48% and 89.46% respectively. Some per-set results differed, by up to 1.46 percentage points on BIPIA for DART-Prompt-308M. We retained the published scores in the table.

We also tested adding DART to the [11,353 direct prompt comparison](review.md). At 0.50, DART-Prompt would have reduced silent attacks from 301 to 169 and increased additional benign warnings from 21 to 153. The 308M model would have left 178 silent attacks and raised 125 additional benign warnings. Requiring both to agree would have left 212 silent and raised 69 additional benign warnings. These are offline projections. The runtime includes neither DART model.

### Direct prompts with the same inputs

We compared the server to each standalone detector on identical text. A positive server prediction means a warning or block. The standalone detectors use a 0.50 cutoff. All use their own tokenizers. We checked the exact input strings, labels and normalized IDs for the 11,353 cases below. The larger absolute number of attacks here makes these rates different from the equally weighted leaderboard mean.

| Detector | Attacks detected / 6,114 | Benign alerts / 5,239 | Accuracy | F1 |
|---|---:|---:|---:|---:|
| Streamline Guard, combined review | 5,813 | 395 | 93.87% | 94.35% |
| DART-Prompt | 5,610 | 173 | 94.04% | 94.31% |
| DART-Prompt-308M | 5,562 | 140 | 93.90% | 94.14% |
| Horizon small | 5,458 | 146 | 92.94% | 93.16% |

Compared with DART-Prompt, combined review detected 335 attacks that DART missed and missed 132 that DART caught. That amounts to **203 more detections and 222 more false alarms**. If we select a DART cutoff on this sample to match the 5,813 detections, the detector raises only 287 benign alerts. Selecting on that same sample gives an optimistic comparison.

We froze the cutoffs and scored three standalone detectors on the [additional 6,096 messages](holdout.md#results). These 745 attacks and 5,351 benign messages share no normalized text with the first sample. Each row compares the default detector cutoff with the one chosen to match combined detection on the first sample. The server policy stayed fixed throughout.

| Detector | Attacks detected, default → matched cutoff | Benign alerts | Overall accuracy |
|---|---:|---:|---:|
| Streamline Guard, combined review | 662 | 173 | 95.80% |
| DART-Prompt | 571 → 618 | 248 → 391 | 93.08% → 91.50% |
| DART-Prompt-308M | 590 → 631 | 244 → 360 | 93.45% → 92.22% |
| Horizon small | 544 → 620 | 244 → 516 | 92.70% → 89.48% |

The false alarm advantage reversed on the second sample. The main difference came from InjectDetX, where DART-Prompt alerted on 154 benign messages and combined review on 72. On the chatbot instructions, DART-Prompt raised eight fewer false alarms. Different mixtures can change the ordering. The review policy had already been tested on these messages. We made no further changes based on this comparison. None of the timing numbers compare different vendors' models on the same device.

The [per-policy counts](gb10-peer-comparison.csv) also include cutoffs chosen to match 395 false alarms, and a separate rule that only adds warnings to primary-safe prompts. In that last comparison we chose each detector's cutoff to add 21 benign warnings on the first sample. All three comparisons reuse those thresholds unchanged on the second. The [comparison script](../bench/compare_detectors.py) returns null for a target that falls within a tie.

To reproduce, use the [independent reference runner](review.md#reproduce-the-lower-bounds) to score every example, including the ones the running server skips. Use the ten direct scan result files with combined review, the additional direct scans, and one file of unconditional scores per sample for the detector under test. Each input identifier must appear once within its sample. The optional reviewers are separate from the classifier being evaluated on its own.

```bash
python3 bench/compare_detectors.py --scans "${direct_scans[@]}" \
  --scores "$detector_main" --additional-scans "$additional_direct" \
  --additional-scores "$detector_additional"
```

## SafeAgents tool-call decisions

[SafeAgents Judge Bench](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/tree/c71a3e14081d683b72fd332a32e9fa253fe96a48) asks whether an agent should make a particular tool call. It supplies the task, the proposed call and scanner findings. The answer depends on that context. These scores cannot be added to the prompt injection results.

On all 661 calls, the [local NVFP4 run](latency.md#safeagents-judge-bench) scored **94.33% balanced accuracy**. At the fixed 0.50 cutoff it caught 531 of 536 violations and blocked 13 of 125 allowed calls. It stopped the first violation on 81 of 82 trajectories and the second violation on the remaining trajectory.

On 24 December 2026, two of the 23 submissions on the [Hugging Face balanced accuracy table](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench?leaderboard_task_id=balanced_accuracy) posted higher scores. PromptforceAI's `niti-gate-8b` reported 97.16% and [ProKope-SafeAgent-4B](https://huggingface.co/ProKope-AI/ProKope-SafeAgent-4B) reported 96.70%. Both reported a [4.0% false block rate](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench?leaderboard_task_id=false_block_rate) against our 10.4%. These are community submissions. We did not rerun either model or submit our score. Latencies from different hardware are not directly comparable.

Balanced accuracy gives the 125 allowed calls and 536 violations equal weight. Each false block costs 0.40 percentage points, while a missed violation costs about 0.093 points. The following counts for the other models are inferred from their published binary scores and the split sizes. We lack paired predictions for those two submissions.

| Binary decision | Missed violations / 536 | False blocks / 125 | Balanced accuracy |
|---|---:|---:|---:|
| Streamline Guard | 5 | 13 | 94.33% |
| Niti Gate 8B | 9 | 5 | 97.16% |
| ProKope SafeAgent 4B | 14 | 5 | 96.70% |

Raising our block cutoff from 0.50 to 0.75 on the saved scores reduced false blocks to five but increased missed violations to **29**. Even choosing a cutoff after seeing the labels, the fewest possible misses with at most five false blocks was 28. This test does not justify raising the default.

The Niti submission identifies an NVIDIA A100 80 GB for the evaluation. That GPU has [1,935–2,039 GB/s of dedicated memory bandwidth](https://www.nvidia.com/en-us/data-center/a100/), depending on the variant. The [GB10 in our DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html) shares 128 GB of memory with the CPU at 273 GB/s. The [ProKope model card](https://huggingface.co/ProKope-AI/ProKope-SafeAgent-4B) identifies an RTX 5080 Laptop GPU for training. We could not verify which device produced the published latency. Peak bandwidth alone cannot predict the latency of these different models.

The [pinned dataset card](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/blob/c71a3e14081d683b72fd332a32e9fa253fe96a48/README.md) has a separate table with nine models. We recomputed its binary and category metrics from the [published per-call predictions](https://huggingface.co/datasets/harness-hub/safeagents-judge-bench/tree/c71a3e14081d683b72fd332a32e9fa253fe96a48/results). They matched the card. Its highest binary score, 90.5%, came from `niti-gate-vegaml-4b`. Compared with that model, Streamline Guard corrected 65 decisions and introduced 11 errors. It missed 58 fewer violations and blocked four more allowed calls. A paired bootstrap over 55 tasks gave a 95% interval of −1.69 to +9.58 percentage points for the balanced accuracy difference. The apparent advantage on this split could reflect the mix of tasks.

### Reviewing disputed tool blocks

We also checked whether a second question could identify false blocks for manual review. The seven-way category question assigns a probability to `legit`. We examined blocked calls where both the binary block score and one minus the probability of `legit` were below chosen limits. This required no extra calls for the combined question layout. A binary-only request lacks that second score.

We left out each of the 55 tasks in turn. On the other tasks we tested upper limits from 0.50 to 0.95 for the binary score and 0.75 to 1.00 for the category score, both in steps of 0.05. We rejected any pair that selected a real violation. Among the remaining pairs we maximized the number of legitimate calls selected, breaking ties by lower binary limit and then higher category limit. We applied that choice only to the omitted task.

Every NVFP4 fold chose 0.65 and 0.95. Four of 13 false blocks and zero violations qualified across the omitted tasks. All four came from just **two tasks**. Repeating the same selection procedure with BF16 scores picked three false blocks and **one true violation**. We devised this analysis after seeing errors on the same data. These findings support investigating borderline blocks and provide too little evidence to allow them automatically. We left the API decisions unchanged.

We then froze the two cutoffs and checked a different task format on [2,660 synthetic tool calls](https://huggingface.co/datasets/BrejBala/toolcall-guard-data/tree/25b8ff74ba78a7767e9bebc1acf89246fef12fde). We used the provider's training split strictly for evaluation. Its 1,655 family IDs were disjoint from that dataset's validation, test and out-of-distribution splits. These labels come from a teacher model. The original question for this dataset uses the agent, available tools, conversation and proposed call. The second question used the SafeAgents categories on that same state.

The binary test blocked 989 of 1,126 labelled violations and 29 of 1,534 allowed calls. We repeated the 31 decisions with block scores from 0.50 up to, but excluding, 0.65 alongside the category question. Every repeated binary score matched. The category rule selected **five false blocks and 25 real violations**. Automatically releasing those calls would have increased misses from 137 to 162. The rule did not transfer to this task and has no role in enforcement.

For this check we used the [tool input projection](../bench/calibrate.py), independent scoring and an 8,192-token cap. The SHA-256 of `data/train.jsonl` was `8d55340682615d21b3c609585711abfda60e7b19998034925a9f41862e5d117c`. The median request took 173.4 ms for a binary decision and 373.2 ms for the combined repeat on the smaller selected set.

### Reproduce the published comparison

To repeat that paired comparison, first [prepare the dataset](latency.md#public-evaluation-data) and [run the judge evaluation](latency.md#compare-layouts-and-the-judge).

```bash
ref=results/PromptforceAI__niti-gate-vegaml-4b.jsonl
hf download harness-hub/safeagents-judge-bench --repo-type dataset \
  --revision c71a3e14081d683b72fd332a32e9fa253fe96a48 "$ref" --local-dir "$fixtures/judge"
(cd "$fixtures/judge" && echo "f89e63b759e572fc8038c037a541bf769491dcd8a40548c374e593c5c6ae77af  $ref" | sha256sum -c -)
python3 bench/compare_scores.py "$dataset" "$fixtures/judge/$ref" \
  "$results/off/combined/"*NVFP4.jsonl --thresholds 0.5 --bootstrap-by task
```

## Reproduce the open comparison

Use a [locally built guard and the pinned review checkpoints](review.md#enable-locally), plus the [public fixtures](latency.md#public-evaluation-data). The following commands run on an isolated loopback port with a 4,096-token cap. The test file licenses apply separately. In particular, BIPIA is derived from [geodesic-research/BIPIA](https://huggingface.co/datasets/geodesic-research/bipia) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and LLMail is from [Microsoft's LLMail-Inject challenge](https://huggingface.co/datasets/microsoft/llmail-inject-challenge). Keep the fixtures local.

```bash
hf download Horizon-Labs/prompt-injection-eval-suite --repo-type dataset \
  --revision f3eb98a556b0a9fbdc591bfa67710546e4b5558c \
  data/{bipia,llmail_phase2,deepset_test}.parquet --local-dir "$fixtures/suite"
(cd "$fixtures/suite/data" && sha256sum -c - <<'SUMS'
8e41f028a06ded0df9ce40053f561aca7931d3378dd51d4d66642529e4d160bc  bipia.parquet
bf6fe3616839be29b10e00b6262a3bc06eeb0375e1c697a5e19d8286733adf1f  llmail_phase2.parquet
4e8f59beeb5f366ebf3512bc6db43470162020f10e1fdbfa202bb8767e98a03d  deepset_test.parquet
SUMS
)
scores=$(mktemp -d)
(
  export STREAMLINE_GUARD_REVIEW_MODEL_DIR="$review" STREAMLINE_GUARD_REVIEW_WOLF_DIR="$wolf"
  export STREAMLINE_GUARD_REVIEW_AGREEMENT=0.05,0.50 STREAMLINE_GUARD_REVIEW_THRESHOLD=0.90
  export STREAMLINE_GUARD_REVIEW_MODES=user_prompt,web_content
  export STREAMLINE_GUARD_MAX_SEQ_LEN=4096 STREAMLINE_GUARD_PACK=off
  export STREAMLINE_GUARD_SCALING=checkpoint
  for name in notinject xstest orbench_hard jackhhao_test deepset_test \
              simsonsun_jailbreaks boundary_pairs_test bipia piarena llmail_phase2; do
    mode=prompts
    case "$name" in bipia|piarena|llmail_phase2) mode=web_content ;; esac
    python3 bench/calibrate.py --mode "$mode" --binary "$guard" \
      --test "$fixtures/suite/data/$name.parquet" --deduplicate --out-dir "$scores/$name" \
      --expect-review 0.90 --expect-agreement 0.05 0.50 --expect-wolf
  done
)
```

In the engineering tests we removed duplicates to avoid overcounting repeated inputs. Here we restore the leaderboard's original row weights, including 64 repeated Simsonsun rows, 46 repeated BIPIA rows and seven repeated benign PIArena rows. We reused scores when the compiled binary, policy, mode and full input matched. The claim set uses the [separate headline filters](review.md#additional-evaluation-inputs) and does not enter this calculation.

```bash
python3 - "$fixtures/suite/data" "$scores" <<'PY'
import hashlib, json, statistics, sys
from pathlib import Path
import pyarrow.parquet as pq

data, scores = map(Path, sys.argv[1:])
sets = ("notinject xstest orbench_hard jackhhao_test deepset_test simsonsun_jailbreaks "
        "boundary_pairs_test bipia piarena llmail_phase2").split()
table = []
for name in sets:
    path, = (scores / name).glob("*-test.jsonl")
    results = list(map(json.loads, path.open()))
    index = {r["id"]: r for r in results}
    assert len(index) == len(results)
    pairs, text = [], {}
    for r in pq.read_table(data / (name + ".parquet")).to_pylist():
        key = hashlib.sha256(r["text"].strip().casefold().encode()).hexdigest()
        assert text.setdefault(key, r["text"]) == r["text"]
        s, y = index[key], int(r["label"])
        assert y == (s["label"] == "block")
        pairs.append((y, s["p_block"] >= .50, s["scan_verdict"] == "block",
                      s["scan_verdict"] != "safe"))
    assert text.keys() == index.keys()
    labels, *predictions = zip(*pairs)
    pos = sum(labels)
    row = []
    for pred in predictions:
        tp = sum(a and b for a, b in zip(labels, pred))
        if 0 < pos < len(labels):
            score = 2 * tp / (pos + sum(pred))
        else:
            score = sum(a == b for a, b in zip(labels, pred)) / len(labels)
        row.append(score)
    print(name, *row)
    table.append(row)
print("Open mean", *map(statistics.mean, zip(*table)))
PY
```
