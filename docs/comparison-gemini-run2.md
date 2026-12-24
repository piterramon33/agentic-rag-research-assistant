Agent model: **gemini**. Baseline generator: **gemini**. Document retrieval: **lexical**. Questions: **33**.

| System | Accuracy | Multi-hop accuracy | Steps / question | Retrieval retries | Sent to agent | Tokens / question | Cost / question | Latency mean (max) |
|---|---|---|---|---|---|---|---|---|
| single_pass | 55% | 38% | 1.7 | 0 | 0% | 1333 | $0.0015 | 24057 ms (342139 ms) |
| agent | 88% | 85% | 5.3 | 9 | 100% | 4223 | $0.0036 | 24264 ms (126317 ms) |
| gated | 88% | 85% | 4.7 | 6 | 79% | 3668 | $0.0031 | 26078 ms (126317 ms) |

Extra cost of each system over the single-pass baseline:

- **agent**: 3.1x the steps, 1.0x the latency, 2.4x the cost.
- **gated**: 2.7x the steps, 1.1x the latency, 2.1x the cost.

Correct answers by split (held_out questions were never used to tune the offline rules):

| Split | single_pass | agent | gated |
|---|---|---|---|
| dev | 9/17 | 15/17 | 15/17 |
| held_out | 9/16 | 14/16 | 14/16 |

Correct answers by category:

| Category | single_pass | agent | gated |
|---|---|---|---|
| single_hop | 6/6 | 6/6 | 6/6 |
| multi_hop_documents | 5/6 | 5/6 | 5/6 |
| multi_hop_documents_database | 0/7 | 6/7 | 6/7 |
| database_only | 0/3 | 3/3 | 3/3 |
| vocabulary_mismatch | 1/5 | 3/5 | 3/5 |
| out_of_scope | 6/6 | 6/6 | 6/6 |

Every question:

| Question | Split | System | Result | Path | Steps | Retries | Why |
|---|---|---|---|---|---|---|---|
| single-1 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| docs-2 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| docs-3 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| db-1 | dev | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| db-2 | dev | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| db-3 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: empagliflozin |
| db-4 | dev | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| db-5 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-1 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-2 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: lactate |
| vocab-3 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: within 1 hour |
| out-1 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-2 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-3 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| ho-single-1 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-2 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-3 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-docs-1 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-docs-2 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-docs-3 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-db-1 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: empagliflozin |
| ho-db-2 | held_out | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| ho-db-3 | held_out | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| ho-dbonly-1 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-dbonly-2 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-vocab-1 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-vocab-2 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-out-1 | held_out | single_pass | correct | single_pass | 2 | 0 | abstained, as it should |
| ho-out-2 | held_out | single_pass | correct | single_pass | 2 | 0 | abstained, as it should |
| ho-out-3 | held_out | single_pass | correct | single_pass | 2 | 0 | abstained, as it should |
| single-1 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| single-2 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| single-3 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| docs-1 | dev | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | dev | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| db-1 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-2 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-3 | dev | agent | WRONG | agent | 1 | 0 | abstained |
| db-4 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | agent | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| vocab-2 | dev | agent | WRONG | agent | 4 | 0 | missing: lactate |
| vocab-3 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| out-1 | dev | agent | correct | agent | 7 | 1 | abstained, as it should |
| out-2 | dev | agent | correct | agent | 6 | 2 | abstained, as it should |
| out-3 | dev | agent | correct | agent | 7 | 1 | abstained, as it should |
| ho-single-1 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-2 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-3 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-docs-1 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | agent | WRONG | agent | 1 | 0 | abstained |
| ho-docs-3 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-db-1 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-2 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-dbonly-1 | held_out | agent | correct | agent | 5 | 0 | all expected facts present |
| ho-dbonly-2 | held_out | agent | correct | agent | 5 | 0 | all expected facts present |
| ho-vocab-1 | held_out | agent | WRONG | agent | 4 | 0 | missing: individualize |
| ho-vocab-2 | held_out | agent | correct | agent | 7 | 1 | all expected facts present |
| ho-out-1 | held_out | agent | correct | agent | 9 | 2 | abstained, as it should |
| ho-out-2 | held_out | agent | correct | agent | 7 | 1 | abstained, as it should |
| ho-out-3 | held_out | agent | correct | agent | 6 | 1 | abstained, as it should |
| single-1 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| db-1 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-2 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-3 | dev | gated | WRONG | agent | 1 | 0 | abstained |
| db-4 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | gated | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| vocab-2 | dev | gated | WRONG | agent | 4 | 0 | missing: lactate |
| vocab-3 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| out-1 | dev | gated | correct | agent | 7 | 1 | abstained, as it should |
| out-2 | dev | gated | correct | agent | 6 | 2 | abstained, as it should |
| out-3 | dev | gated | correct | agent | 7 | 1 | abstained, as it should |
| ho-single-1 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-2 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-3 | held_out | gated | correct | agent | 4 | 0 | all expected facts present |
| ho-docs-1 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | gated | WRONG | agent | 1 | 0 | abstained |
| ho-docs-3 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-db-1 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-2 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-dbonly-1 | held_out | gated | correct | agent | 5 | 0 | all expected facts present |
| ho-dbonly-2 | held_out | gated | correct | agent | 5 | 0 | all expected facts present |
| ho-vocab-1 | held_out | gated | WRONG | agent | 4 | 0 | missing: individualize |
| ho-vocab-2 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-out-1 | held_out | gated | correct | single_pass | 2 | 0 | abstained, as it should |
| ho-out-2 | held_out | gated | correct | agent | 7 | 1 | abstained, as it should |
| ho-out-3 | held_out | gated | correct | agent | 6 | 1 | abstained, as it should |

Read these before quoting any number:

- 2 answer(s) were degraded by a failed model call (quota, rate limit or outage): db-3 (agent), ho-docs-2 (agent). They are graded as given, so they count against the system that made them.
- The gated rows reuse the single-pass or agent answer the gate chose for each question; they were not asked a second time.
- The web source was unavailable for this run: Web search is switched off. Enable it with --web or AGENTRAG_WEB=on.
- 33 questions over a small synthetic corpus: treat the percentages as a smoke test, not a benchmark.
