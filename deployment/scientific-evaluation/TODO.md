# Scientific evaluation follow-up

**17 December 2026.** The [two-question pilot](README.md#gpqa-diamond-pilot)
is complete for both AxonAI and Codex. No full 4,096-token run has started or been scheduled.
The [November comparison](README.md#accuracy) remains frozen.

## Frontier comparison with GPT-6.3 Astra Extra High

**Pending.** Run AxonAI-v1-27B FP16 and GPT-6.3 Astra Extra High on the same
**195 non-pilot questions**, once per system (390 responses). Of the original
198 questions, one exceeded the input budget and two were used in the pilot.
Keep both pilot results separate. The remaining questions were already in
the November comparison, so they cannot serve as an unseen test set.

- [x] Score both sets of pilot predictions directly against the private answer key.
  Both systems returned two valid answers and got both right.
- [x] Check the [single-letter format](README.md#answer-only-timing-check)
  on three synthetic questions. Keep this separate from GPQA scoring.
- [ ] Verify the original report and roster hashes locally. Remove the two
  pilot questions by matching the frozen selection. Check the count, order
  and digest of the remaining prompts. Send only the rendered prompts for
  inference. Keep labels and the mapping to the original choices local.
- [ ] Confirm [GPQA usage conditions](https://huggingface.co/datasets/Idavidrein/gpqa),
  provider data handling, account access and a spending limit before sending
  any further questions to a hosted model. Verify the model ID and rate at launch.
- [ ] Use the original neutral system instruction, identical question and option
  text, the same final-line rule, independent requests and no tools. Arrange
  an isolated GPU pair for the neutral AxonAI worker. Keep the live service up.
- [ ] Qualify AxonAI with 2,048 input and 4,096 output tokens. On synthetic
  fixtures, verify the [Astra API](https://developers.openai.com/api/docs/models/gpt-6.3-astra)
  accepts `gpt-6.3-astra`, `xhigh` effort and `max_output_tokens=4096`.
  The [API budget includes hidden reasoning](https://developers.openai.com/api/docs/guides/reasoning).
  A shared numeric ceiling does not equalize compute. Log returned model ID,
  token usage, cap hits and finish reasons. Retain refusals and invalid answers.
- [ ] Freeze settings before collection. Use one request at a time per system.
  Store attempt records privately and never reroll completed answers. Report
  interruptions separately and withhold a complete result if pairs are missing.
- [ ] Score locally with the same [parser](fp16-worker/public_suite.py). Count
  invalid final answers as incorrect. Report accuracy, parse and cap rates,
  both-correct, both-wrong and each system's unique wins. Estimate the
  AxonAI minus Astra difference in percentage points with a
  [paired 95% score interval](https://www.site.uottawa.ca/~nat/Courses/csi5388/Tango.paired.pdf).
  Check whether questions are independent and report any clustering in
  aggregate. An interval containing zero does not establish equivalence.

The AxonAI portion alone would take about **18 h 23 min** at pilot speed.
The neutral worker, different input lengths and output budgets could change
that estimate. API runtime, qualification and scoring are additional unknowns.
The pilot's parallel Codex collection time cannot predict API throughput.

## Separate local GPQA options

| Goal | Work remaining | Estimated time on one V100 pair |
|---|---|---:|
| Extend the AxonAI production pilot | 195 questions with the same service settings, if all inputs fit | 18 h 23 min |
| Compare AxonAI with Qwen under matched conditions | Fresh runs of all 197 eligible questions per model, 394 responses | 37 h 9 min |

The estimates use 679 seconds for two pilot responses and assume sequential
generation at the same average rate for both models. The pilot selected short
inputs and measured only AxonAI. If every response took the [recorded 492.595 seconds for 4,096 tokens](../v100-inference/README.md#production-streaming-verification-on-2026-11-27),
394 responses would take about 54 hours. Allow additional time for qualification,
model loading, interruptions and scoring.

## Local checks completed

- [x] Verify the original combined report and GPQA roster hashes against the
  [November evidence](README.md#paired-counts-and-verification). Confirm that
  197 of 198 questions fit the original 2,048-token input budget.
- [x] Check both FP16 checkpoints on CPU. The 851 tensors per model, device
  placement plan and synthetic prompt token IDs passed the preflight checks.
- [x] Score the two production pilot responses offline and verify service
  readiness after both requests.

## Before collecting local results

- [ ] If continuing with a local run, choose one of the two options above.
  For an AxonAI versus Qwen comparison, start both models from scratch.
- [ ] Recheck the private roster and freeze the prompts, option order, input
  lengths, exclusions and scoring rules before inference. A longer production
  system prompt can change which questions fit. Preserve the original roster.
- [ ] Prepare a new private run directory and review the longer-output runner.
  The checked-in [worker](fp16-worker/worker.py) and [controller](fp16-worker/benchmark_run.py)
  still use 256 tokens. Test 4,096-token generation, interruption recovery and
  duplicate prevention with synthetic fixtures in Docker Compose.

## Collect and verify local results

- [ ] For a production continuation, yield to interactive users, record any
  interrupted requests and preserve progress across restarts. Verify that the
  two pilot prompts and model settings still match before counting them.
- [ ] For a matched comparison, reserve an isolated GPU pair or arrange a
  maintenance window. Qualify both models at 2,048 input and 4,096 output
  tokens on the same pair. Use the same neutral prompt, greedy decoding,
  thinking disabled, seed 42 and a fresh cache for both models. Check that
  rendered token IDs match and alternate which model runs first across blocks.
- [ ] Run the selected collection in tmux. Keep a durable attempt ledger and
  resume only untouched slots. For the matched run, score both the 256-token
  prefix and full response from each generation to measure the effect of the
  longer budget under the same conditions.
- [ ] Score locally against the private answer key. Reconcile eligible, returned,
  parsed, correct, capped and interrupted counts. For paired results, report
  wins, losses, ties and a paired confidence interval. Publish aggregates
  separately from November and keep examples, keys and raw responses private.

## Publication

- [ ] Keep [PubMedQA](README.md#accuracy) inconclusive in the report. The
  GPQA pilot does not address the uncertainty in the five-answer difference.
  If pursuing a stronger claim, plan an adequately powered comparison on
  independent biomedical questions before collecting further responses.
- [ ] Document gaps in [training overlap screening](public-benchmarks.md#benchmark-roster-and-scoring)
  and discuss [answer format and truncation](README.md#answer-format-and-output-limits)
  alongside accuracy. Review the verified results and scope of claims before
  announcing a publication date.
- [ ] Keep published reference scores separate from results collected under
  this protocol. Limit conclusions to the evaluated tasks and settings.
