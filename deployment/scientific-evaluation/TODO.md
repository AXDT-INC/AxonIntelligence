# Scientific evaluation follow-up

**Paused on 17 December 2026.** The [two-question pilot](README.md#gpqa-diamond-pilot)
is complete. No full 4,096-token run has started or been scheduled. The
[November comparison](README.md#accuracy) is complete and its records stay frozen.

## Choose the next GPQA Diamond run

| Goal | Work remaining | Estimated time on one V100 pair |
|---|---|---:|
| Extend the AxonAI production pilot | 195 questions with the same service settings, if all inputs fit | 18 h 23 min |
| Compare AxonAI with Qwen under matched conditions | Fresh runs of all 197 eligible questions per model, 394 responses | 37 h 9 min |

The estimates use 679 seconds for two pilot responses and assume sequential
generation at the same average rate for both models. The pilot selected short
inputs and measured only AxonAI. If every response took the [recorded 492.595 seconds for 4,096 tokens](../v100-inference/README.md#production-streaming-verification-on-2026-11-27),
394 responses would take about 54 hours. Allow additional time for qualification,
model loading, interruptions and scoring.

## Completed checks

- [x] Verify the original combined report and GPQA roster hashes against the
  [November evidence](README.md#paired-counts-and-verification). Confirm that
  197 of 198 questions fit the original 2,048-token input budget.
- [x] Check both FP16 checkpoints on CPU. The 851 tensors per model, device
  placement plan and synthetic prompt token IDs passed the preflight checks.
- [x] Score the two production pilot responses offline and verify service
  readiness after both requests.

## Before collecting

- [ ] Choose one of the runs above. For a claim about the models' relative
  performance, use the matched comparison. Keep the production pilot separate.
- [ ] Recheck the private roster and freeze the prompts, option order, input
  lengths, exclusions and scoring rules before inference. A longer production
  system prompt can change which questions fit. Preserve the original roster.
- [ ] Prepare a new private run directory and review the longer-output runner.
  The checked-in [worker](fp16-worker/worker.py) and [controller](fp16-worker/benchmark_run.py)
  still use 256 tokens. Test 4,096-token generation, interruption recovery and
  duplicate prevention with synthetic fixtures in Docker Compose.

## Collect and verify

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

## Publication and optional comparisons

- [ ] Keep [PubMedQA](README.md#accuracy) inconclusive in the report. The
  GPQA pilot does not address the uncertainty in the five-answer difference.
  If pursuing a stronger claim, plan an adequately powered comparison on
  independent biomedical questions before collecting further responses.
- [ ] Document gaps in [training overlap screening](public-benchmarks.md#benchmark-roster-and-scoring)
  and discuss [answer format and truncation](README.md#answer-format-and-output-limits)
  alongside accuracy. Review the verified results and scope of claims before
  announcing a publication date.
- [ ] For an optional frontier comparison, confirm permission for provider
  processing and agree on a budget before sending any prompts.
  Use independent requests, record model and reasoning settings, and disclose
  any differences in token budgets. Keep published reference scores separate
  from results collected under this protocol.
