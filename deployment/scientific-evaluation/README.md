# AxonAI-v1-27B scientific benchmarks

**17 December 2026 update.** AxonAI and Codex each scored **2/2** on the same
[two selected GPQA Diamond questions](#gpqa-diamond-pilot). The
[195-question frontier comparison](TODO.md#frontier-comparison-with-gpt-63-astra-extra-high)
has not started. The November results below retain their original 256-token limit.

The FP16 comparison with Qwen3.8-27B covered **6,199 questions and 12,398 returned responses**.
On PubMedQA, the primary test of biomedical evidence interpretation, AxonAI answered
five more questions correctly. The difference was statistically inconclusive.
On MedMCQA validation, AxonAI delivered **456 more correct answers** under the same
256-token limit. It also produced 757 more answers in the required format, so the
accuracy gap alone cannot establish a difference in medical knowledge.

## Accuracy

The [scorer](fp16-worker/public_suite.py) divides correct answers by all eligible
questions. A response without a valid `FINAL` answer counts as incorrect. Both
models returned a response for every eligible question. Differences use the
unrounded counts and show AxonAI minus Qwen in percentage points (pp).

| Benchmark | AxonAI-v1-27B | Qwen3.8-27B | Difference (pp) | Paired 95% interval (pp) |
|---|---:|---:|---:|---:|
| PubMedQA test (primary) | 370/500 (74.00%) | 365/500 (73.00%) | +1.00 | −1.60 to +3.60 |
| MedMCQA validation | 2,738/4,183 (65.46%) | 2,282/4,183 (54.55%) | +10.90 | +9.51 to +12.26 |
| GSM8K test | 1,178/1,319 (89.31%) | 636/1,319 (48.22%) | +41.09 | +38.44 to +43.82 |
| GPQA Diamond (197 of 198) | 14/197 (7.11%) | 0/197 (0.00%) | +7.11 | +3.55 to +10.66 |

**PubMedQA** was the only primary comparison. The exact two-sided McNemar test
gave **p = 0.542384** from 24 questions only AxonAI got right and 19 only Qwen
got right. Macro-F1 was 0.6038 for AxonAI and 0.6114 for Qwen. These data
establish neither superiority nor equivalence. The other three comparisons are
descriptive.

## Answer format and output limits

The parser required exactly one final answer line. A response can reach the
generation limit and also fail to parse. Count those failures only once.

| Benchmark | AxonAI parsed | Qwen parsed | AxonAI reached limit | Qwen reached limit |
|---|---:|---:|---:|---:|
| PubMedQA | 487 | 499 | 0 | 1 |
| MedMCQA | 3,691 | 2,934 | 378 | 1,252 |
| GSM8K | 1,217 | 644 | 100 | 678 |
| GPQA Diamond | 20 | 0 | 177 | 197 |

- **MedMCQA** covers Indian postgraduate medical exam questions. The parser
  accepted 88.24% of AxonAI responses and 70.14% of Qwen responses. Among each
  model's accepted answers, accuracy was 74.18% and 77.78%, respectively.
  Those subsets contain different questions and cannot support a paired comparison.
- **GSM8K** measures arithmetic reasoning. Qwen reached the limit on 51.40%
  of questions and AxonAI on 7.58%. The scores reflect both solving the problem
  and finishing the answer within the budget.
- **GPQA Diamond** yielded only 20 parseable AxonAI answers and none for Qwen.
  Qwen's 0% records the absence of valid final answers. This run cannot establish
  which model has stronger graduate-level scientific reasoning.

## What ran

The [local comparison](public-benchmarks.md#l40s-local-execution-adaptation-27-november-2026)
launched on 27 November 2026. The [worker](fp16-worker/README.md#l40s-fp16-public-suite-execution)
loaded one FP16 checkpoint at a time on the same two NVIDIA L40S GPUs. Both
models received identical tokenized prompts, with a neutral system instruction,
greedy decoding, thinking disabled, seed 42, batch size one, at most 2,048 input
tokens and 256 generated tokens.

The original three suites covered 6,002 questions. The [GPQA extension](public-extensions/README.md)
added 197 eligible questions. One 2,803-token question exceeded the input limit
and was excluded for both models before inference. The [benchmark plan](public-benchmarks.md#benchmark-roster-and-scoring)
lists the dataset revisions and scoring rules. Screening for training overlap
was incomplete, so these public splits cannot be described as independent holdouts.

The results apply to the two FP16 checkpoints. The proposed hosted models,
the [BF16 release candidate](../public-release/hub/bf16/README.md) and the
[separate 80-pair BF16 pilot](v1/README.md) were outside this comparison.
The [earlier 12-prompt review](v1/stage0.md) measured reviewer preferences.

## Paired counts and verification

| Benchmark | Only AxonAI correct | Only Qwen correct | Both correct | Both incorrect |
|---|---:|---:|---:|---:|
| PubMedQA | 24 | 19 | 346 | 111 |
| MedMCQA | 683 | 227 | 2,055 | 1,218 |
| GSM8K | 548 | 6 | 630 | 135 |
| GPQA Diamond | 14 | 0 | 0 | 183 |

On **17 December 2026**, a local verifier reconciled six files from the run
backup. It checked the results and completion records for the original phase,
the GPQA extension and the [combined report](public-extensions/gpqa.py).
The reported SHA-256 of `combined-results.json` was
`2d25fff1c00be6847d33109ad3ce97eca8b40d9338ad004b97df65cd68d099e9`.

The review reproduced the accuracy differences and primary p-value from the
paired counts above. The intervals come from the original paired bootstrap
(10,000 resamples, seed 42). The review used aggregate output only. It did
not rescore individual answers or independently authenticate the run. The
private reports, answer keys, examples and responses remain outside Git.

## GPQA Diamond pilot

On 17 December 2026, both systems answered the same two questions correctly.
We selected the first two eligible questions in the frozen order with original
rendered inputs of at most 1,500 tokens. Both received the same question text
and option order. For each system, an offline scorer verified the original
report, roster and ordered prompts, then checked the two predictions directly
against the private answer key.

| System | Returned | Parsed | Correct | Generation settings |
|---|---:|---:|---:|---|
| AxonAI-v1-27B FP16 | 2/2 | 2/2 | 2/2 | Production system prompt, 4,096-token limit, sequential |
| Codex, GPT-6.3 Astra Extra High requested | 2/2 | 2/2 | 2/2 | One fresh session per question, parallel, no matching token cap |

The [AxonAI service](../v100-inference/README.md#private-api) ran on two 32 GB
V100 GPUs. Both answers ended naturally, averaging 3,030 generated tokens.
The two requests took 11 minutes 19 seconds in total.

Codex requested `gpt-6.3-astra` with `xhigh` reasoning. Each session received one
question without earlier chat history, answer keys or the other system's
predictions. The roughly 31-second collection window included setup. We have
the requested configuration but no API receipt confirming the served model,
token usage or reasoning budget.

The pilot demonstrates that AxonAI can complete long, correctly formatted
answers on these two questions. The sample and different instructions,
budgets and concurrency prevent conclusions about overall accuracy, model
equivalence or relative speed. Qwen did not participate in this pilot.
The original GPQA scores remain **14/197 for AxonAI and 0/197 for Qwen**.

## Answer-only timing check

On three **synthetic questions** unrelated to GPQA, the same AxonAI service
returned three valid single-letter answers and got two correct. Each request
generated two tokens under a 32-token ceiling. The requests took 3.361 seconds
in total, excluding pauses. The service reported ready afterward.

This check measured the cost of requesting only a letter. It does not show
whether that instruction preserves accuracy on difficult questions. These
three cases are excluded from all benchmark scores. The [follow-up checklist](TODO.md)
keeps the short format separate from the longer reasoning comparison.
