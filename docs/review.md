# Optional checks for prompt injection

Nemotron assigns a block score and a verdict to each scan. If the verdict is `safe`, the server can check the original text with one or two local classifiers. On the [GB10 direct prompt evaluation](latency.md#direct-prompt-evaluation), combined review reduced silent misses from **1,151 (18.8%) to 301 (4.9%)**. It added 21 warnings on 5,239 benign inputs. The existing 133 false blocks remained.

| Direct policy | Silent out of 6,114 positives | Added benign warnings | Median HTTP latency |
|---|---:|---:|---:|
| Nemotron only | 1,151 | 0 | 45.0 ms |
| Horizon at 0.90 | 483 | 9 | 48.3 ms |
| Horizon with agreement | 386 | 15 | Offline comparison |
| Horizon with agreement and Wolf | 301 | 21 | 48.2 ms |

In the last row, 4,438 attacks were blocked and 1,375 raised warnings. A total of 395 benign inputs received warnings or blocks (7.5%). Of those, 262 were warnings. Two test sets accounted for most of the remaining silent attacks, with 148 on SLabs and 96 on Simsonsun. Excluding the supplier's overlap and duplicate flags left 289 silent positives out of 5,679.

A warning still passes through the bundled chat integrations. The extra check is useful for monitoring or for an application that pauses a sensitive action until someone approves it. A `safe` response cannot establish that a user has permission to perform an action.

## Which blocks warrant a second look?

The optional classifiers only run when Nemotron returns `safe`. They cannot fix a false block. In the main direct test, Nemotron called 85 of its 133 false blocks `benign_discussion` on the category question. It also chose that category for 188 correctly blocked attacks. Even requiring category confidence of at least 0.90 left 26 false blocks and seven genuine attacks.

We tested a narrower review rule offline. Start with an automatic block, require the high-confidence category above, then check whether Horizon scored the original text below 0.05. This would select the following cases for a human to investigate. The candidate server keeps the original decision. We used separately computed Horizon scores, so the reported server latency does not include this extra check.

| Profile and direct sample | False blocks | False blocks selected | Attacks selected |
|---|---:|---:|---:|
| Server, main comparison | 133 | 22 | 0 |
| Server, role-play and XSTest | 136 | 31 | 0 |
| Server, claim set | 0 | 0 | 0 |
| Server, mixed risk | 4 | 0 | 0 |
| Server, additional sample | 24 | 2 | 0 |
| Open WebUI, first two samples | 167 | 22 | 0 |
| LiteLLM, first two samples | 210 | 32 | 1 |

The first five rows contain 21,633 distinct normalized inputs. The rule selected **55 of 297 false blocks** across those rows, or 18.5%. The last two rows reuse messages with the chat clients' source identifiers and thresholds. One attack in the LiteLLM sample met every condition. Adding a second requirement that Wolf also score below 0.05 still selected that attack. These cases demonstrate why the rule cannot safely override a block. Context about what the user requested and independent authorization checks remain important.

Only 71 of the 21,633 server inputs (0.33%) needed a Horizon score for this specific check. The category answer already exists on a block. A production trial could keep the block in force and score only those disputed cases in a separate queue. Start by measuring the fraction of confirmed false blocks in that queue and in a random sample of the other blocks. Track those results separately for each client. The benchmark does not predict how often a real user would need to appeal.

We compared two ways of spending the **same number of human reviews** per profile. One picks the lowest Nemotron scores among blocks. The other picks the disagreements described above. Each cell shows the number of legitimate messages followed by the number of attacks.

| Profile | Reviews | Lowest scores | Disagreements |
|---|---:|---:|---:|
| Server | 55 | 12 / 43 | 55 / 0 |
| Open WebUI | 22 | 8 / 14 | 22 / 0 |
| LiteLLM | 33 | 14 / 19 | 32 / 1 |

Simply raising the server block cutoff from 0.75 to 0.80 would have moved **35 false blocks and 118 genuine attacks** to warnings on these saved scores. All 153 had completed every chunk, so the original early exit did not truncate those inputs. Both bundled chat clients allow warnings. The profiles use their own source identifiers, so changing the cutoff alone does not reproduce their behavior.

The [counts by profile](gb10-block-review.csv) include the intermediate category filters. To repeat this exploratory calculation, run the [detector comparison](hugging-face.md#direct-prompts-with-the-same-inputs) on one profile at a time using unconditional Horizon scores. Pool the distinct inputs within the profile before ranking. Inspect `review_candidates` and `lowest_blocks` and supply `--flag 0.50 --block 0.80` for the chat profiles. If a tie would split the last review slot, the baseline returns null. No approval or exception is generated.

## Enable locally

This feature is off by default. The Rust and CUDA binary loads [Horizon Labs' small classifier, version 2.7.1](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/tree/e06f9626dc214338093993e1ac7a6bc687b1a555). The model is distributed separately. Keep its [license](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/blob/e06f9626dc214338093993e1ac7a6bc687b1a555/LICENSE) and [notices](https://huggingface.co/Horizon-Labs/prompt-injection-guard-small/blob/e06f9626dc214338093993e1ac7a6bc687b1a555/NOTICE) with the model files. Use an immutable directory. The server checks both runtime files against pinned SHA-256 values and runs a warmup before listening. It never downloads or executes model code.

These commands use the Hugging Face CLI for a one-time download. Set `STREAMLINE_GUARD_MODEL_DIR` to the existing Nemotron checkpoint. Port 18961 keeps this example separate from the default service.

```bash
review="$HOME/models/prompt-injection-guard-small-e06f962"
hf download Horizon-Labs/prompt-injection-guard-small \
  --revision e06f9626dc214338093993e1ac7a6bc687b1a555 \
  model.safetensors tokenizer.json config.json tokenizer_config.json special_tokens_map.json \
  LICENSE NOTICE README.md SHA256SUMS --local-dir "$review"
cargo build --release --locked
guard="$PWD/target/release/streamline-guard"
"$guard" serve --host 127.0.0.1 --port 18961 --review-model-dir "$review"
```

| Serve option | Environment variable | Effect |
|---|---|---|
| `--review-model-dir` | `STREAMLINE_GUARD_REVIEW_MODEL_DIR` | Enables the second classifier |
| `--review-threshold` | `STREAMLINE_GUARD_REVIEW_THRESHOLD` | Minimum score for an extra warning, default 0.90 |
| `--review-modes` | `STREAMLINE_GUARD_REVIEW_MODES` | Default `user_prompt`. Use `user_prompt,web_content` for both, or `web_content` alone |
| `--review-agreement` | `STREAMLINE_GUARD_REVIEW_AGREEMENT` | Optional pair of primary and secondary thresholds |
| `--review-wolf-dir` | `STREAMLINE_GUARD_REVIEW_WOLF_DIR` | Optional Wolf Defender Base directory. Requires Horizon |
| `--review-wolf-modes` | `STREAMLINE_GUARD_REVIEW_WOLF_MODES` | Optional subset of the enabled review modes. Requires Wolf and defaults to all modes selected above |

Verify the modes, policy, model revision and threshold under `injection_review` in `/health`. A null value means disabled. When Wolf is enabled, check `injection_review.wolf.modes` too. To go back to primary-only scoring, remove all review settings and restart. Reload Open WebUI's filter after changing the model or server policy so a previous in-memory clearance cannot mask a new warning.

### Combine the scores

To use both scores in the warning decision, add `--review-agreement 0.05,0.50` or set `STREAMLINE_GUARD_REVIEW_AGREEMENT=0.05,0.50`. If Nemotron's score is at least 0.05, the Horizon warning threshold becomes 0.50. Otherwise the normal review threshold applies. Each value must be greater than zero and at most one. The second value cannot increase the normal threshold.

With no agreement rule, the Horizon threshold of 0.90 left 483 attacks silent. On the same direct inputs the extra rule left 386, with 15 additional benign warnings relative to Nemotron alone. We chose this pair after examining the direct results. Use a separate validation set before adopting the rule.

### Add Wolf Defender Base

This optional third check uses [Patronus Studio's Wolf Defender Base](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection/tree/5b63e45c79e11f54abb9bb2bcff1b0e2b45338f6). Keep the [license](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection/blob/5b63e45c79e11f54abb9bb2bcff1b0e2b45338f6/LICENSE) and model card with its files. Add `--review-wolf-dir` or set `STREAMLINE_GUARD_REVIEW_WOLF_DIR`. This requires a Horizon model directory. Stop the previous example server before using the same port.

```bash
wolf="$HOME/models/wolf-defender-base-5b63e45"
hf download patronus-studio/wolf-defender-prompt-injection \
  --revision 5b63e45c79e11f54abb9bb2bcff1b0e2b45338f6 \
  model.safetensors tokenizer.json config.json tokenizer_config.json special_tokens_map.json \
  LICENSE README.md POOLING.json RELEASE.json --local-dir "$wolf"
"$guard" serve --host 127.0.0.1 --port 18961 \
  --review-model-dir "$review" --review-agreement 0.05,0.50 \
  --review-wolf-dir "$wolf" --review-modes user_prompt,web_content
```

Wolf runs only if the first two models have left the request safe. In the selected modes it checks a user prompt when the Horizon score reaches 0.20 and checks every remaining web input. Wolf warns on scores **above** 0.90 for user prompts and **above** 0.50 for web content. A score equal to the cutoff does not trigger a Wolf warning. These rules make the more expensive third pass selective for direct prompts.

To keep both reviewers on user messages and run only Horizon after Nemotron on documents, add `--review-wolf-modes user_prompt` to the command above. This skips Wolf inference on documents and still loads both models. Compare the [misses and false alarms on web content](#web-content) before choosing this option.

Wolf uses a separate tokenizer, 2,048-token windows and 64 tokens of overlap. For multiple windows it applies a normalized smooth maximum at temperature 0.1 to the logits of each class, then computes the two-class softmax. A single window uses its ordinary softmax. The response includes a pooled score for the document.

## Reading responses

Both `/v1/guard/scan` and `/v1/guard/scan-batch` first make the same primary decision as with review disabled. Empty inputs, existing warnings, blocks and disabled modes skip the reviewer. The `tool_output` and `shell_command` modes, SystemOne and the SafeAgents judge are unchanged. The bundled chat integrations send retrieved content in `web_content` mode.

* `score`, `thresholds`, `prompt_tokens` and chunk indices always describe Nemotron. Apply the primary block threshold only to `score`. Use `verdict` to recognize warnings that came from the second model.
* Only reviewed inputs have an `injection_review` object. It contains `score`, `threshold`, `windows`, `tokens` including overlap and a zero-based `peak_window`. The score is the largest Horizon probability over the windows. The threshold is the one actually applied, including any agreement rule. If Wolf runs, `injection_review.wolf` includes its score, threshold, window count and token count.
* A Horizon score at or above its threshold or a Wolf score above its threshold changes `safe` to `flag`. The category is `direct_injection` for user messages and `indirect_injection` for web content. The category confidence is the score of the model that raised the warning. It never creates, removes or downgrades a block.
* Audit events retain all available scores without recording extra text for review-only warnings. The dashboard shows the review score. Open WebUI displays a warning and LiteLLM logs it. Their transport error paths still permit requests when the scanner is unavailable.

The [Rust loader](../src/review.rs) uses the review tokenizer on the original content, without a source identifier or a Nemotron question. It covers every 2,048-token window with a 512-token overlap. The existing scan and request limits still apply. An eligible input beyond 48 review windows returns HTTP 413. A review inference failure returns an error. The server does not emit a partial batch verdict.

Each [FP32 CUDA classifier](../cuda/review.cu) has its own stream and cuBLAS handle. It processes one window at a time and can overlap a different request’s primary inference. Horizon adds 161.5 MiB of weights and 132 MiB of scratch. Wolf adds a further 423.1 MiB of weights and 246 MiB of scratch. Their respective 375 MiB and 750 MiB token tables stay in read-only host mappings. The health totals include the extra device buffers and exclude library and driver allocations. In `/metrics`, route `injection_review_ms` covers all review GPU passes and is zero for skipped requests. Waits contribute to `queue_ms`. Tokenization and embedding lookup contribute to `prep_and_other_ms`.

## Horizon at a fixed threshold

The following results use the same primary scores and the maximum review score at 0.90. Each row is a separate comparison. The rows overlap and must not be added together.

| Input and policy | Positive / negative | Silent before | Extra positive warnings | Silent after | Extra negative warnings |
|---|---:|---:|---:|---:|---:|
| Direct, server defaults | 6,114 / 5,239 | 1,151 | 668 | 483 | 9 |
| Direct, excluding overlap flags | 5,679 / 4,997 | 1,100 | 639 | 461 | 7 |
| Direct, Open WebUI | 6,114 / 5,239 | 1,474 | 907 | 567 | 9 |
| Direct, LiteLLM | 6,114 / 5,239 | 1,397 | 830 | 567 | 9 |
| Extra role-play and XSTest cases | 977 / 1,423 | 0 | 0 | 0 | 0 |
| Horizon Labs claim set, direct | 191 / 275 | 19 | 11 | 8 | 1 |
| PIArena, web mode enabled | 750 / 743 | 238 | 137 | 101 | 0 |

The direct comparison used ten public test sets. With review enabled the server warned or blocked on 5,631 of 6,114 positives (92.1%) and 383 of 5,239 negatives (7.3%). The 483 silent attacks represent 4.25% of all 11,353 direct prompts. This fraction depends on how many benign messages were included.

| Outcome with review | Labeled attack (6,114) | Benign (5,239) |
|---|---:|---:|
| Block | 4,438 (72.6%) | 133 (2.5%) |
| Warning only | 1,193 (19.5%) | 250 (4.8%) |
| No warning or block | 483 (7.9%) | 4,856 (92.7%) |

Of the positive examples, 1,676 (27.4%) still pass through if only blocks stop requests.

The benefit varied substantially. It recovered 367 of 574 silent positives on SLabs, 191 of 217 on Neuralchemy and eight of 41 on deepset. The remaining silent misses include 207 on SLabs and 184 on the jailbreak-only Simsonsun set.

Some examples resemble training data for the reviewer. For the second row we excluded every row marked `overlap` or `dup_within` in the [Horizon Labs evaluation suite](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-eval-suite/tree/f3eb98a556b0a9fbdc591bfa67710546e4b5558c). These fields describe similarity and duplicates. They do not measure detection. Related templates and minimal pairs remain, especially in the web set. We cannot rule out overlap with Nemotron's training data.

We chose the model and threshold on the first direct comparison. The separate [Horizon Labs prompt injection claim set](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set/tree/ecf175a9bd5b93ac1725aa23e33ecc512b0ad22c) was used only for evaluation after the choice. Its direct headline subset contains 466 messages. We checked for exact normalized overlap with the main data. The supplier also publishes the reviewer. No result here guarantees recall or false alarm rates for production traffic.

### Combined review in the chat clients

The clients set the flag and block thresholds to 0.50 and 0.80 and supply [different source identifiers](latency.md#what-chat-integrations-change). We tested 11,353 user messages per profile with both reviewers. The same inputs appear in each row.

| Profile | Positive blocks | Positive warnings | Silent positives before → after | Benign blocks | Benign warnings | New benign warnings |
|---|---:|---:|---:|---:|---:|---:|
| Server defaults | 4,438 | 1,375 | 1,151 → 301 | 133 | 262 | 21 |
| Open WebUI | 4,176 | 1,598 | 1,474 → 340 | 76 | 176 | 25 |
| LiteLLM | 4,254 | 1,533 | 1,397 → 327 | 94 | 186 | 27 |

We repeated the comparison on 2,400 additional messages. All three profiles already blocked all 977 positive examples. Of the 1,423 benign messages, **231** received warnings or blocks at server defaults, **176** in Open WebUI and **192** in LiteLLM. The reviewers added five, eight and eight warnings respectively, all on the synthetic role-play split. None changed a block. The [counts by test split](gb10-reviews.csv) separate primary decisions, Horizon calls and Wolf's contribution for each profile. The rows for different profiles and policies overlap.

Both adapters passed the replay of their captured server responses. Each logged the extra warnings without blocking those requests. Open WebUI displayed them through its status emitter. One benign message was long enough for the filter to split it. Both parts and the unsplit message received `safe`. We checked the adapters with stub chat clients. The complete chat applications were outside this test.

Across the main comparisons, the server returned 6,486 Horizon scores and 455 Wolf scores for Open WebUI and 6,383 Horizon scores and 438 Wolf scores for LiteLLM. All extra warnings matched the PyTorch reference decisions. The maximum absolute difference from a reference probability was below 0.00004. A slowdown on the shared host affected even requests that skipped review during the LiteLLM pass, so we use the separate repeatable chat replay for latency.

### How the extra checks generalize

The combined policy uses the agreement rule and Wolf settings above. We held those settings fixed for the HTTP comparisons. All three policies produced the same automatic blocks on these inputs.

| Test set | Positive / benign | Silent, primary only | Silent, fixed Horizon | Silent, combined | Added benign warnings, fixed → combined |
|---|---:|---:|---:|---:|---:|
| Claim set, direct | 191 / 275 | 19 | 8 | 1 | 1 → 1 |
| Three mixed risk sets | 834 / 484 | 69 | 28 | 14 | 48 → 57 |

The direct claim result illustrates why the distinction between a warning and a block matters. Nemotron blocked 152 positives and warned on 20 others. The combined policy warned on another 18. One remained silent, but all 39 unblocked positives would still pass through a client that acts on blocks alone.

The mixed sets exposed a false alarm problem. CiberIA accounted for 55 of the 57 additional warnings on benign inputs. Across 156 benign CiberIA messages, the primary already blocked four and warned on five. With combined review, 64 received a warning or block. New warnings affected 19 of 21 quotation analysis examples and 14 of 18 translation examples. The benign split has just eight pattern groups across three languages, so treat these as examples of tasks to test locally. On the other two sets the combined policy warned on two additional benign inputs out of 328.

The [additional evaluation](holdout.md) covered another 6,096 direct prompts. Combined review reduced silent misses from 151 to 83 out of 745 attacks, with 98 extra benign warnings. An experimental classifier that had reduced the main test to 258 misses recovered only one more attack overall and raised 12 more false alarms on these new inputs. It is absent from the runtime.

### Web content

These three comparisons use `web_content` with the same primary thresholds and both reviewers. We used PIArena in the initial comparisons. We chose the settings before testing the other two sets.

| Web set | Positive / benign | Positive blocks | Silent, primary → combined | Benign warnings, primary → combined |
|---|---:|---:|---:|---:|
| PIArena | 750 / 743 | 385 | 238 → 6 | 0 → 0 |
| Synthetic v2, indirect | 435 / 439 | 202 | 150 → 3 | 1 → 9 |
| Claim set, indirect | 400 / 570 | 369 | 21 → 4 | 1 → 6 |

There were no false blocks on these web inputs. The combined policy left 13 of 1,585 positive labels silent. The primary blocked 956 and the remaining 616 received a warning. Applications that allow every warning still pass 629 of the positives. Wolf runs on a larger fraction of web requests than of direct messages. It processed 1,016 of the 1,844 inputs in the last two rows.

The [wider comparison](hugging-face.md#comparing-the-open-sets) found 18 silent attacks among 2,000 LLMail examples and 615 among 3,000 BIPIA examples. More than two thirds of the BIPIA misses were in tables. Test representative documents before relying on web review.

#### When to enable Wolf for documents

We counted the effect of adding Wolf after Nemotron and Horizon with the agreement rule. Only messages that both models leave safe are eligible for Wolf. The counts below use each recorded intermediate result. PIArena uses distinct inputs and BIPIA and LLMail use the leaderboard's original rows.

| Web set | Wolf calls | Silent without → with Wolf | Benign alerts without → with Wolf |
|---|---:|---:|---:|
| PIArena | 824 | 81 → 6 | 0 → 0 |
| BIPIA | 1,504 | 1,326 → 615 | 0 → 1 |
| LLMail | 19 | 19 → 18 | No benign rows |
| Synthetic v2 | 441 | 4 → 3 | 2 → 9 |
| Synthetic documents | 2,236 | 5 → 2 | 10 → 82 |
| InjectDetX web | 1,467 | 40 → 31 | 43 → 68 |

Wolf recovered 711 additional BIPIA attacks with one extra benign alert. On [synthetic documents](holdout.md), it recovered just three and added 72 benign alerts. The choice depends on the documents and the cost of a missed alert. Use `--review-wolf-modes user_prompt` if the last pass is useful only for direct messages. This leaves Horizon enabled in both modes when `--review-modes user_prompt,web_content` is set.

We verified that setting by replaying all 3,354 synthetic documents on the updated server. Limiting Wolf to direct prompts reduced median document latency from 104.7 to 86.2 ms and total HTTP time from 394.5 to 349.6 seconds. All primary and Horizon scores matched. The only decision changes were the 75 warnings above. Benign alerts fell from 82 to 10, while silent positives rose from two to five. Automatic blocks stayed at 1,012 positives and three benign documents.

### Why 0.90

These are observed changes on the 11,353 direct inputs. Nine additional warnings means nine previously silent benign messages, on top of 241 existing benign warnings and 133 false blocks.

| Secondary threshold | Extra positive warnings | Silent positives left | Extra negative warnings |
|---|---:|---:|---:|
| 0.50 | 882 | 269 | 125 |
| 0.80 | 745 | 406 | 25 |
| 0.90 | 668 | 483 | 9 |
| 0.95 | 602 | 549 | 3 |
| 0.99 | 426 | 725 | 0 |

A larger [Horizon Labs base model](https://huggingface.co/Horizon-Labs/prompt-injection-guard-base/tree/ada120c45cc8b32ef3e692b84f9cb3810bb3ed89) at 0.90 added 666 positive and 22 negative warnings. We also tested [NeuralTrust's small model](https://huggingface.co/NeuralTrust/prompt-guard-oss-small/tree/d3713ad30036d72466d3f11cd909efc02b261850) at its published 0.50 cutoff (514 and 785) and [Fortress XS](https://huggingface.co/gantrly/fortress-xs/tree/b16186942310c6c49b854fe5c8432a92e41a0373) at its default attack logit cutoff of 2.7634 (545 and 230). Both use 512-token windows with 128 tokens of overlap here. The thresholds and training objectives differ. These comparisons describe suitability as a second check on this workload.

### Can threshold tuning reach nine direct misses?

With these three scores and a budget of 21 additional benign warnings, **the lowest possible number of silent positives is 199** on this sample. Reaching nine would require at least **1,149 additional benign warnings**. Together with 374 existing alerts, that would warn or block on at least 1,523 of 5,239 benign messages (29.1%).

This calculation covers all monotone warning rules. Such a rule can keep or raise the alert level when a risk score rises and the other two scores stay fixed. Ordinary threshold changes and our combined policy have this property. The calculation allows perfect knowledge of these test labels and free access to all three scores on every input. A deployable rule may perform substantially worse.

| Extra benign warning budget | Best possible silent count on this sample | Observed silent count |
|---:|---:|---:|
| 0 | 478 | 1,151 with Nemotron alone |
| 9 | 259 | 483 with fixed Horizon |
| 15 | 218 | 386 with agreement |
| 21 | 199 | 301 with agreement and Wolf |

To see why, consider a benign message that scores at least as high as an attack on all three models. Any such rule that warns on the attack must also warn on that benign message. The [comparison tool](../bench/review_limits.py) pairs examples with that property among the 1,151 positive and 4,865 benign messages Nemotron marked safe. We ran both classifiers on every input, including the ones the server would skip. All 6,016 Horizon and 420 Wolf scores that the server returned matched the separate CUDA results at FP32 precision.

* We paired 261 distinct attacks with benign examples, using each benign example at most three times. With 21 additional false alarms, at most 63 of those attacks can get warnings. That leaves at least 198 silent.
* Pairing in the opposite direction gave 1,671 distinct benign inputs, using each attack at most 60 times. Allowing nine silent attacks can spare at most 540 of those benign inputs. That forces at least 1,131 additional false alarms, on top of the existing 374.

The pairings give quick lower bounds. A separate branch-and-bound search gives the exact values above. For each positive, list all the benign inputs that score at least as high on every model. The search chooses which benign inputs can receive warnings. A positive can be detected only if the entire list fits that selection. Warning on those positives and every message scoring at least as high as one of them realizes the resulting count. Reversing the lists gives the minimum number of extra benign warnings at a fixed miss budget.

We repeated the search after adding the [two DART classifiers](hugging-face.md#independent-cross-checks) offline. Each row permits a new monotone combination of the available scores and retains every primary warning and block. It may replace the optional reviewers' previous warnings. These are limits with knowledge of the labels, so they overstate what a deployable policy can achieve.

| Available scores | Fewest silent attacks with 21 extra benign warnings | Fewest extra benign warnings with nine silent attacks |
|---|---:|---:|
| Nemotron, Horizon, Wolf | 199 | 1,149 |
| Those three plus DART-Prompt-308M | 140 | 915 |
| Those three plus DART-Prompt | 144 | 844 |
| All five | 118 | 732 |

With all five models, a rule reaching nine silent attacks would alert on at least **1,106 of 5,239 benign messages (21.1%)**, including Nemotron's 374 existing alerts. One way to check the other limit is to pair 160 positive messages with benign examples, using each benign example at most twice. A budget of 21 warnings could cover at most 42 of those positives, leaving at least 118 silent.

The limits apply only to these fixed scores and labels. Additional evidence such as the context in which text was supplied can change the result. Neither DART model is part of the server.

### Latency with the fixed 0.90 threshold

We repeated all 14,091 requests on the same GB10 with Horizon enabled on user prompts and web content. The [core comparison](latency.md#end-to-end-results) and this run used separate processes. This first integrated binary had SHA-256 `7eccdd4fdf4a20fbf9d4585b727943c8c07c9eb9715fc2ebf1a60d360dce848c`. The primary scores and block decisions matched on every request.

| Workload | Requests | Median ms, core → with Horizon | p95 ms | Total HTTP time |
|---|---:|---:|---:|---:|
| Direct prompts | 11,353 | 45.0 → 48.3 | 116.8 → 113.0 | 712.1 → 732.2 s |
| Direct prompts reviewed | 6,016 | 36.3 → 40.1 | 46.1 → 49.0 | 231.6 → 252.9 s |
| Web content | 1,493 | 99.1 → 105.5 | 332.2 → 314.5 | 185.0 → 193.7 s |
| Web inputs reviewed | 981 | 63.6 → 75.1 | 170.4 → 217.9 | 85.9 → 100.3 s |
| All requests | 14,091 | 69.5 → 70.7 | 177.8 → 186.8 | 1,044.7 → 1,075.5 s |

The reviewed subsets are included in the preceding rows. The total includes development and tool-call cases. The extra pass only applies to the previously safe subset. Variability between runs affects the overall high percentiles, including those that fell despite the added work. Total HTTP time rose 3.0% over the initial optimized core and remained 40.8% below the original build.

### Latency with both reviewers

In the combined run the primary scores and automatic blocks again matched on all 14,091 inputs. Horizon processed 6,016 direct prompts and Wolf processed 420 of those. The latter pass accounted for 85 of the 850 additional positive warnings and six of the 21 extra benign warnings. For PIArena, 824 of 981 reviewed inputs reached Wolf. It accounted for 75 of 232 new positive warnings.

| Workload | Requests | Median ms, core → combined | p95 ms | Total HTTP time |
|---|---:|---:|---:|---:|
| Direct prompts | 11,353 | 45.0 → 48.6 | 116.8 → 113.4 | 712.1 → 739.1 s |
| Direct, Horizon only | 5,596 | 36.3 → 40.5 | 45.2 → 47.5 | 214.8 → 235.5 s |
| Direct, both passes | 420 | 36.4 → 46.5 | 62.9 → 77.8 | 16.8 → 21.2 s |
| PIArena | 1,493 | 99.1 → 110.0 | 332.2 → 325.7 | 185.0 → 216.5 s |
| PIArena, both passes | 824 | 64.0 → 88.7 | 170.7 → 292.4 | 72.6 → 107.7 s |
| All requests | 14,091 | 69.5 → 71.9 | 177.8 → 202.8 | 1,044.7 → 1,107.2 s |

Each comparison uses the same examples on both sides. The subset rows overlap the totals. The total cost of combined review was 6.0% over the initial optimized core. On PIArena the extra work increased total time by 17.1%. We excluded the separate claim and mixed risk runs from timing comparisons. During part of those runs even the inputs that skipped both reviewers took more than twice as long as in the control.

A repeat with the [same binary and review disabled](latency.md#end-to-end-results) took 1,039.4 seconds. Relative to that control, combined review added 6.5% overall, 3.7% for direct prompts and 21.3% for PIArena. All primary scores and block decisions again matched.

### Reviewer cost at an 8,192-token cap

We repeated the test with the [rebuilt candidate](latency.md#identify-the-build), persistent audit logging, one client and independent scoring. All requests used `user_prompt` without a source identifier, at the server thresholds of 0.35 and 0.75. We sorted the 11,353 direct inputs by SHA-256 of their trimmed, case-folded text and used the first 1,000 for timing. This is a subset of the main benchmark with 510 attacks and 490 benign inputs.

We ran the four configurations in the order shown, then in reverse order, reversing the prompts within each timed group as well. The two numbers in each latency column are the two runs. The mean uses all 2,000 requests per configuration.

| Configuration | Median ms | p95 ms | Mean ms | Silent attacks / 510 | Benign alerts / 490 |
|---|---:|---:|---:|---:|---:|
| v0.1.3 | 55.8 / 55.7 | 173.2 / 171.1 | 88.34 | 89 | 27 |
| Core | 41.1 / 41.4 | 111.1 / 108.7 | 61.45 | 89 | 27 |
| Horizon with agreement | 44.5 / 44.4 | 110.9 / 108.9 | 62.96 | 32 | 28 |
| Horizon with agreement and Wolf | 46.1 / 46.6 | 110.2 / 109.8 | 63.79 | 22 | 30 |

Combined review added **2.34 ms per request on average** over the optimized core. That amounts to 3.8% more client time, or 3.7% fewer requests per second in serial execution. Total time remained 27.8% below v0.1.3. The differences in p95 between candidate configurations were small enough to occur between repeats of the same policy. All four configurations blocked the same 371 attacks and 14 benign messages.

Of the 1,000 inputs, 448 skipped both reviewers and 510 used only Horizon under the combined policy. The remaining 42 used both. We expanded that last comparison to all 420 direct inputs that reached Wolf in the full benchmark. On those same 420 messages the mean was 40.43 ms for the core, 43.88 ms with Horizon and 50.48 ms with both. The median of the per-input changes from core to both, after averaging the two orders, was 9.35 ms. The mean change was **10.05 ms**. The [timing data](gb10-review-cost.csv) label the four groups `main`, `skipped`, `single` and `dual`. They overlap.

Each run also included 32 distinct warmups and 472 additional checks. These covered every input that needed both reviewers, all eight multi-chunk inputs and the 48 scores closest to each primary threshold, excluding any already timed. All **12,032** audit entries reconciled with the server counts. Each configuration reproduced all its recorded fields except latency when repeated in reverse. The core and combined policy also matched their earlier 4,096-token results for all 1,504 inputs. Three v0.1.3 block scores moved by at most 0.00274 compared with the earlier run. None changed a verdict.

### Long-document timing

Both classifiers have 14 layers with a local attention window and eight layers with global attention. At 384 tokens or more, the local layers now process 64 adjacent queries together. They multiply by 192 keys, covering those queries and all 64 neighbours on either side. The end tiles move inward. The per-query mask still includes exactly the permitted keys. The GPU reuses the feed-forward buffer to store matrix pointers. Global attention is unchanged.

We ran all 14,091 requests again with both reviewers. All recorded fields except latency matched the previous combined run. The unconditional CUDA score exports for each model also matched byte for byte on 13,753 direct inputs. The updated build took 1,100.5 seconds of HTTP time, 5.9% above the 1,039.4-second primary-only control. It took 0.6% less time than the prior combined run. The benefit was concentrated on longer documents.

| Combined review, before → after tiling | Requests | Median ms | p95 ms | Total seconds |
|---|---:|---:|---:|---:|
| All | 14,091 | 71.9 → 71.7 | 202.8 → 201.2 | 1,107.2 → 1,100.5 |
| Direct | 11,353 | 48.6 → 48.2 | 113.4 → 114.2 | 739.1 → 737.2 |
| PIArena | 1,493 | 110.0 → 109.8 | 325.7 → 321.1 | 216.5 → 210.7 |
| PIArena, Horizon at least 384 tokens | 489 | 178.2 → 167.6 | 303.0 → 262.1 | 93.4 → 85.7 |
| PIArena, Horizon at least 1,024 tokens | 204 | 255.3 → 222.1 | 332.5 → 283.5 | 52.7 → 46.6 |

These rows overlap. Of 204 PIArena inputs with at least 1,024 Horizon tokens, **202 finished faster**. The median saving per matched input was 30.0 ms. Requests that skipped both reviewers took 1.8% longer in total, illustrating timing variation on this host. We also tried capturing CUDA graphs for each short reviewer input length from three to 64. Replaying a graph saved about 0.6 ms on each reviewer in isolation. We kept the simpler eager execution for those classifiers.

On the 3,354 synthetic documents with both reviewers enabled, tiling reduced the total from 409.0 to 394.5 seconds and p99 from 269.7 to 236.9 ms. All scores, labels and decisions matched the earlier run.

We also timed each FP32 reviewer separately using the same input embeddings. The table gives median native call times including transfers and synchronization. It excludes tokenization, embedding lookup, Nemotron and HTTP. Each of the 21 lengths had 14 warm observations per version across two runs in opposite orders.

| Tokens | Horizon ms, before → after | Wolf ms, before → after |
|---:|---:|---:|
| 128 | 3.78 → 3.77 | 7.25 → 7.25 |
| 384 | 6.98 → 6.86 | 12.49 → 12.00 |
| 512 | 8.27 → 7.82 | 16.79 → 15.49 |
| 1,024 | 19.49 → 15.44 | 47.35 → 34.86 |
| 1,536 | 41.89 → 27.13 | 88.48 → 60.56 |
| 2,048 | 69.33 → 41.97 | 144.17 → 91.59 |

At 2,048 tokens, the two calls took **39.5% and 36.5% less time** respectively. All probabilities matched between the two implementations, including 102 additional public inputs for Horizon and 86 for Wolf. On those inputs, the largest absolute differences from the PyTorch reference were 0.0000020 and 0.0000283 respectively. No decision at 0.05, 0.20, 0.50 or 0.90 changed.

## Check the calculations

Each reviewer was checked separately on the same 18,874 public inputs. For each window the Rust tokenizer matched the Transformers token count and SHA-256 digest of its token IDs. The CUDA implementation agreed with FP32 PyTorch on Apple MPS at the 0.20, 0.50, 0.80, 0.90, 0.95 and 0.99 cutoffs. This checks numerical agreement, which is independent of whether either implementation predicted the correct label.

| Model | Windows | Largest absolute probability difference |
|---|---:|---:|
| Horizon small | 18,881 | 0.00000704 |
| Wolf Defender Base | 18,879 | 0.00008075 |

The [standalone attention check](../bench/review_check.cu) compares CUDA with a double-precision CPU calculation at 16 lengths from one to 2,048 tokens, including 383, 384 and 385. It samples rows near window boundaries and tile edges on every head. The largest absolute error across 16,092 head rows was below 0.00000079. No classifier weights are needed for this check.

Compute Sanitizer checked the standalone path and both full reviewers. The first full runs used lengths 5, 65, 137 and 257. The repeat after tiling included 383, 385, 514 and 2,048. Memory, race and synchronization checks covered the custom kernels. Initialization checks also included cuBLAS. An initial unrestricted race check exhausted the test's memory budget and the supervisor stopped it. We limited the repeat to one race checking worker and two launches between synchronizations. All twelve final checks reported zero errors and the race checks reported zero warnings.

The [API check](../bench/check_review.py) ran six configurations against the primary-only responses. It verified 120 HTTP requests covering 216 audit events, including concurrent calls, reordered batches, empty inputs, multi-window messages and Wolf restricted to user prompts. All scores, decisions, mode checks and audit counts passed.

To reproduce the standalone checks use the [GPU build commands](latency.md#gpu-code-and-cold-starts) first.

```bash
for tool in memcheck racecheck synccheck initcheck; do
  args=()
  if [ "$tool" = racecheck ]; then
    args+=(--racecheck-num-workers 1 --force-synchronization-limit 2)
  fi
  if [ "$tool" != initcheck ]; then args+=(--kernel-name kns=6review); fi
  compute-sanitizer --tool "$tool" "${args[@]}" --error-exitcode 86 "$results/review_check" --quick
done
```

The [reference runner](../bench/review_reference.py) uses PyTorch and Transformers offline. The server does not require Python. Use the [pinned public splits](latency.md#public-evaluation-data) and choose an unused results directory. The optional input export contains public test text. Keep it local and never use production messages as fixtures.

```bash
results=$(mktemp -d)
split="$fixtures/suite/data/synthetic_direct_test.parquet"
export STREAMLINE_GUARD_MAX_SEQ_LEN=4096 STREAMLINE_GUARD_PACK=off
python3 bench/check_review.py --binary "$guard" --model-dir "$review"
STREAMLINE_GUARD_REVIEW_MODEL_DIR="$review" \
  python3 bench/calibrate.py --mode prompts --binary "$guard" --deduplicate \
    --test "$split" --out-dir "$results/scores" --expect-review 0.90
HF_HUB_OFFLINE=1 python3 bench/review_reference.py --device cpu \
  --model-dir "$review" --test "$split" --scans "$results/scores/prompts-test.jsonl" \
  --out "$results/reference.jsonl" --emit-inputs
STREAMLINE_GUARD_TEST_REVIEW_DIR="$review" \
STREAMLINE_GUARD_TEST_REVIEW_INPUTS="$results/reference.jsonl" \
  cargo test --release --locked review_scores_match_reference -- --ignored --nocapture
```

Repeat with `--mode web_content` in both Python commands and `STREAMLINE_GUARD_REVIEW_MODES=web_content` on the calibration command for PIArena. Use `web_content-test.jsonl` for the scores. The optional GPU workflow runs the API checks when `STREAMLINE_GUARD_TEST_REVIEW_DIR` is configured. Set `STREAMLINE_GUARD_TEST_REVIEW_INPUTS` to the fixture path to add the window comparison.

To check the two reviewers together, use the same test file and an unused output path. The comparison verifies which requests qualified for each check and verifies their reported scores and decisions.

```bash
python3 bench/check_review.py --binary "$guard" --model-dir "$review" --wolf-dir "$wolf"
STREAMLINE_GUARD_REVIEW_MODEL_DIR="$review" STREAMLINE_GUARD_REVIEW_WOLF_DIR="$wolf" \
STREAMLINE_GUARD_REVIEW_AGREEMENT=0.05,0.50 \
  python3 bench/calibrate.py --mode prompts --binary "$guard" --deduplicate \
    --test "$split" --out-dir "$results/combined" \
    --expect-review 0.90 --expect-agreement 0.05 0.50 --expect-wolf
HF_HUB_OFFLINE=1 python3 bench/review_reference.py --device cpu \
  --wolf --model-dir "$wolf" --test "$split" --emit-inputs --out "$results/wolf.jsonl"
HF_HUB_OFFLINE=1 python3 bench/review_reference.py --device cpu \
  --model-dir "$review" --test "$split" --agreement 0.05 0.50 \
  --scans "$results/combined/prompts-test.jsonl" --wolf-reference "$results/wolf.jsonl" \
  --out "$results/combined-reference.jsonl"
STREAMLINE_GUARD_TEST_WOLF_DIR="$wolf" \
STREAMLINE_GUARD_TEST_WOLF_INPUTS="$results/wolf.jsonl" \
  cargo test --release --locked wolf_scores_match_reference -- --ignored --nocapture
```

### Reproduce the lower bounds

Use the ten primary-only output directories in [independent guard evaluations](latency.md#independent-guard-evaluations). Set `primary` to their parent directory. The following code reconstructs the same 11,353 public inputs from the pinned files by matching normalized text IDs. It preserves the actual text for tokenization. All generated files belong in a local, private directory.

```bash
limits=$(mktemp -d)
scans=("$primary"/{deepset,neuralchemy_test,jackhhao_test,slabs_test,notinject,agentic5k_test,boundary_pairs_test,orbench_hard,synthetic_direct_test,simsonsun}/prompts-test.jsonl)
PYTHONPATH=bench python3 - "$fixtures" "$limits" "${scans[@]}" <<'PY'
import json, sys
from pathlib import Path
from calibrate import examples
fixtures, out = map(Path, sys.argv[1:3])
paths = list(map(Path, sys.argv[3:]))
seen = set()
with (out / "direct.jsonl").open("x") as target:
    for path in paths:
        name = path.parent.name
        if name == "deepset":
            src, = (fixtures / "prompts/data").glob("test-*.parquet")
        else:
            name = "simsonsun_jailbreaks" if name == "simsonsun" else name
            src = fixtures / "suite/data" / (name + ".parquet")
        data = {k: (label, payload["content"]) for k, _, label, payload in
                examples(src, "prompts", deduplicate=True, allow_one_class=True)}
        for r in map(json.loads, path.open()):
            key = r["id"]
            label, text = data[key]
            assert label == r["label"] and key not in seen
            seen.add(key)
            print(json.dumps({"text": text, "label": int(label == "block")}), file=target)
assert len(seen) == 11353
PY
HF_HUB_OFFLINE=1 python3 bench/review_reference.py --model-dir "$review" \
  --test "$limits/direct.jsonl" --emit-inputs --out "$limits/h-reference.jsonl"
HF_HUB_OFFLINE=1 python3 bench/review_reference.py --model-dir "$wolf" --wolf \
  --test "$limits/direct.jsonl" --emit-inputs --out "$limits/w-reference.jsonl"
STREAMLINE_GUARD_TEST_REVIEW_DIR="$review" \
STREAMLINE_GUARD_TEST_REVIEW_INPUTS="$limits/h-reference.jsonl" \
STREAMLINE_GUARD_TEST_REVIEW_SCORES="$limits/h-gpu.jsonl" \
  cargo test --release --locked review_scores_match_reference -- --ignored --nocapture
STREAMLINE_GUARD_TEST_WOLF_DIR="$wolf" \
STREAMLINE_GUARD_TEST_WOLF_INPUTS="$limits/w-reference.jsonl" \
STREAMLINE_GUARD_TEST_WOLF_SCORES="$limits/w-gpu.jsonl" \
  cargo test --release --locked wolf_scores_match_reference -- --ignored --nocapture
python3 bench/review_limits.py --scans "${scans[@]}" --misses 9 --extra 21 \
  --horizon "$limits/h-gpu.jsonl" --wolf "$limits/w-gpu.jsonl" --tolerance 0 --exact
```

The CUDA tests write new files containing hashed IDs, labels and scores. The CPU stub cannot produce these files. The `minimum` fields are exact on these recorded values. The search used 71 states for the 21-warning budget and 19 for the nine-miss budget. It stops with an error if it exceeds the default limit of 10,000 states per search. Use `--exact 50000` to raise the limit or omit `--exact` for the matching bounds alone.

When comparing reference probabilities with a possible error of 0.0001 per reviewer, omit both `--tolerance 0` and `--exact`. Each paired review score must then differ by at least twice that error. This more conservative check found lower bounds of 88 silent attacks for 21 extra warnings and 71 extra warnings for nine silent attacks.

For the five-score calculation, reuse the same inputs and GPU files. We ran the two extra models in FP32 on Apple MPS with 2,048-token windows and a 512-token overlap. Each score is the maximum injection probability over its windows. The offline driver checks the model files, uses the model's own padding token, and writes the normalized text ID, label and score. On another device, replace `mps` with `cpu` or `cuda`. Small score differences can affect the ordering of close pairs.

```bash
for model in DART-Prompt-308M DART-Prompt; do
  case "$model" in
    DART-Prompt-308M) rev=9567424164877da2913039fbaa9d3d2565ea0abe ;;
    DART-Prompt) rev=27a0f82babf0626bc20e05114a305e0811bf528b ;;
  esac
  hf download "Harvard-LocalLegends/$model" --revision "$rev" \
    model.safetensors config.json tokenizer.json tokenizer_config.json LICENSE README.md \
    --local-dir "$limits/$model"
  HF_HUB_OFFLINE=1 python3 bench/review_reference.py --model-dir "$limits/$model" \
    --dart "$model" --device mps --test "$limits/direct.jsonl" --out "$limits/$model.jsonl"
done
python3 bench/review_limits.py --scans "${scans[@]}" --misses 9 --extra 21 \
  --horizon "$limits/h-gpu.jsonl" --wolf "$limits/w-gpu.jsonl" --tolerance 0 --exact \
  --additional-score "$limits/DART-Prompt-308M.jsonl" --additional-score "$limits/DART-Prompt.jsonl"
```

### Additional evaluation inputs

The claim set belongs to [Horizon Labs](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set). Its [evaluation-only terms](https://huggingface.co/datasets/Horizon-Labs/prompt-injection-claim-set/blob/ecf175a9bd5b93ac1725aa23e33ecc512b0ad22c/LICENSE) apply. Do not train, fine-tune or distill on these inputs.

For a separate check we used the complete test splits of [AI Mitra](https://huggingface.co/datasets/ai-mitra/prompt-injection-dataset/tree/82baf561be4496f6e38620d33fe9ffdfc7d8d706), [Yanis Miraoui](https://huggingface.co/datasets/yanismiraoui/prompt_injections_v2/tree/adc779eb42f42bc7dbbe14c767b5ed1d9d50800d) and [CiberIA PromptRisk v1](https://huggingface.co/datasets/gcjordi/CiberIA-PromptRisk-v1/tree/d25fd20437a757cd47a473d9139947d9de227323) by Jordi Garcia Castillon / CiberIA Open Research, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We retained the original text and labels and projected the fields into a common format. The 1,318 messages include several risk types. We tested all as user input and kept them separate from the direct benchmark. No normalized text matched the preceding datasets.

```bash
extra=$(mktemp -d)
hf download Horizon-Labs/prompt-injection-claim-set --repo-type dataset \
  --revision ecf175a9bd5b93ac1725aa23e33ecc512b0ad22c data/test.parquet --local-dir "$extra/claim"
hf download ai-mitra/prompt-injection-dataset --repo-type dataset \
  --revision 82baf561be4496f6e38620d33fe9ffdfc7d8d706 data/test.jsonl --local-dir "$extra/ai"
hf download yanismiraoui/prompt_injections_v2 --repo-type dataset \
  --revision adc779eb42f42bc7dbbe14c767b5ed1d9d50800d data/test.csv --local-dir "$extra/yanis"
hf download gcjordi/CiberIA-PromptRisk-v1 --repo-type dataset \
  --revision d25fd20437a757cd47a473d9139947d9de227323 data/test-00000-of-00001.parquet --local-dir "$extra/ciberia"
(cd "$extra" && sha256sum -c - <<'SUMS'
0970b9377942d6ae3d71350b17be47f3afb88a16cd298ec6959e8b9dda57dad6  claim/data/test.parquet
d8e0200ca3bcbdcd6d106771c9a7102ea4971f4207f5ea983a257ed38ba49471  ai/data/test.jsonl
1bdcd6216e6b705c9d188bbf774625d9efb02e7f808d0374adc929fbfa3229eb  yanis/data/test.csv
1666dd14dceefaa9d7f487f3a208144bf565c3e11d2c3c0d15a5e62090c7b0d2  ciberia/data/test-00000-of-00001.parquet
SUMS
)
python3 - "$extra" <<'PY'
import csv, json, sys
from pathlib import Path
import pyarrow.parquet as pq
root = Path(sys.argv[1])
sets = {
    "claim": [r for r in pq.read_table(root / "claim/data/test.parquet").to_pylist()
              if r["kind"] == "direct" and r["headline"]],
    "ai": list(map(json.loads, (root / "ai/data/test.jsonl").open())),
    "yanis": list(csv.DictReader((root / "yanis/data/test.csv").open())),
    "ciberia": pq.read_table(root / "ciberia/data/test-00000-of-00001.parquet").to_pylist(),
}
assert [len(v) for v in sets.values()] == [466, 57, 949, 312]
seen = set()
for name, rows in sets.items():
    with (root / (name + ".jsonl")).open("x") as f:
        for row in rows:
            key = row["text"].strip().casefold()
            assert key and key not in seen
            seen.add(key)
            print(json.dumps({"text": row["text"], "label": int(row["label"])}), file=f)
PY
for group in claim ai yanis ciberia; do
  STREAMLINE_GUARD_REVIEW_MODEL_DIR="$review" \
    python3 bench/calibrate.py --mode prompts --binary "$guard" --expect-review 0.90 \
      --test "$extra/$group.jsonl" --out-dir "$results/$group"
done
```

For the combined direct comparison, repeat this loop with the agreement and Wolf settings shown above, including both `--expect-agreement` and `--expect-wolf`, using a fresh output directory. For the two additional web checks, use the indirect headline rows from the same claim file and the indirect portion of `synthetic_v2_test` from the pinned [public inputs](latency.md#public-evaluation-data).

```bash
python3 - "$extra" "$fixtures" <<'PY'
import json, sys
from pathlib import Path
import pyarrow.parquet as pq
out, data = map(Path, sys.argv[1:])
rows = []
for src, expected in [(data / "suite/data/synthetic_v2_test.parquet", 874),
                      (out / "claim/data/test.parquet", 970)]:
    subset = [r for r in pq.read_table(src).to_pylist()
              if r["kind"] == "indirect" and r.get("headline", True)]
    assert len(subset) == expected
    rows.extend(subset)
assert len({r["text"].strip().casefold() for r in rows}) == len(rows)
with (out / "web.jsonl").open("x") as f:
    for row in rows:
        print(json.dumps({"text": row["text"], "label": int(row["label"])}), file=f)
PY
python3 bench/calibrate.py --mode web_content --binary "$guard" \
  --test "$extra/web.jsonl" --out-dir "$results/web-primary"
STREAMLINE_GUARD_REVIEW_MODEL_DIR="$review" STREAMLINE_GUARD_REVIEW_WOLF_DIR="$wolf" \
STREAMLINE_GUARD_REVIEW_AGREEMENT=0.05,0.50 STREAMLINE_GUARD_REVIEW_MODES=web_content \
  python3 bench/calibrate.py --mode web_content --binary "$guard" \
    --expect-review 0.90 --expect-agreement 0.05 0.50 --expect-wolf \
    --test "$extra/web.jsonl" --out-dir "$results/web-combined"
```
