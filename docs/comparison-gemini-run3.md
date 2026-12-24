Agent model: **gemini**. Baseline generator: **gemini**. Document retrieval: **lexical**. Questions: **33**.

| System | Accuracy | Multi-hop accuracy | Steps / question | Retrieval retries | Sent to agent | Tokens / question | Cost / question | Latency mean (max) |
|---|---|---|---|---|---|---|---|---|
| single_pass | 58% | 38% | 1.7 | 0 | 0% | 1331 | $0.0015 | 7389 ms (25420 ms) |
| agent | 97% | 100% | 5.8 | 11 | 100% | 4632 | $0.0039 | 22210 ms (57832 ms) |
| gated | 97% | 100% | 5.2 | 9 | 79% | 4143 | $0.0035 | 19452 ms (57832 ms) |

Extra cost of each system over the single-pass baseline:

- **agent**: 3.3x the steps, 3.0x the latency, 2.7x the cost.
- **gated**: 3.0x the steps, 2.6x the latency, 2.4x the cost.

Correct answers by split (held_out questions were never used to tune the offline rules):

| Split | single_pass | agent | gated |
|---|---|---|---|
| dev | 10/17 | 17/17 | 17/17 |
| held_out | 9/16 | 15/16 | 15/16 |

Correct answers by category:

| Category | single_pass | agent | gated |
|---|---|---|---|
| single_hop | 6/6 | 6/6 | 6/6 |
| multi_hop_documents | 5/6 | 6/6 | 6/6 |
| multi_hop_documents_database | 0/7 | 7/7 | 7/7 |
| database_only | 0/3 | 3/3 | 3/3 |
| vocabulary_mismatch | 2/5 | 4/5 | 4/5 |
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
| db-3 | dev | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| db-4 | dev | single_pass | WRONG | single_pass | 2 | 0 | abstained |
| db-5 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-1 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-2 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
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
| db-3 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-4 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | agent | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| vocab-2 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| vocab-3 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| out-1 | dev | agent | correct | agent | 9 | 2 | abstained, as it should |
| out-2 | dev | agent | correct | agent | 5 | 1 | abstained, as it should |
| out-3 | dev | agent | correct | agent | 9 | 2 | abstained, as it should |
| ho-single-1 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-2 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-3 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-docs-1 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-3 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-db-1 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-2 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-dbonly-1 | held_out | agent | correct | agent | 5 | 0 | all expected facts present |
| ho-dbonly-2 | held_out | agent | correct | agent | 5 | 0 | all expected facts present |
| ho-vocab-1 | held_out | agent | WRONG | agent | 4 | 0 | missing: individualize |
| ho-vocab-2 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-out-1 | held_out | agent | correct | agent | 8 | 2 | abstained, as it should |
| ho-out-2 | held_out | agent | correct | agent | 9 | 2 | abstained, as it should |
| ho-out-3 | held_out | agent | correct | agent | 8 | 2 | abstained, as it should |
| single-1 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| db-1 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-2 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-3 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-4 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | gated | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| vocab-2 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| vocab-3 | dev | gated | correct | agent | 4 | 0 | all expected facts present |
| out-1 | dev | gated | correct | agent | 9 | 2 | abstained, as it should |
| out-2 | dev | gated | correct | agent | 5 | 1 | abstained, as it should |
| out-3 | dev | gated | correct | agent | 9 | 2 | abstained, as it should |
| ho-single-1 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-2 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-3 | held_out | gated | correct | agent | 4 | 0 | all expected facts present |
| ho-docs-1 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-3 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-db-1 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-2 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-dbonly-1 | held_out | gated | correct | agent | 5 | 0 | all expected facts present |
| ho-dbonly-2 | held_out | gated | correct | agent | 5 | 0 | all expected facts present |
| ho-vocab-1 | held_out | gated | WRONG | agent | 4 | 0 | missing: individualize |
| ho-vocab-2 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-out-1 | held_out | gated | correct | single_pass | 2 | 0 | abstained, as it should |
| ho-out-2 | held_out | gated | correct | agent | 9 | 2 | abstained, as it should |
| ho-out-3 | held_out | gated | correct | agent | 8 | 2 | abstained, as it should |

Read these before quoting any number:

- The gated rows reuse the single-pass or agent answer the gate chose for each question; they were not asked a second time.
- The web source was unavailable for this run: Web search is switched off. Enable it with --web or AGENTRAG_WEB=on.
- 33 questions over a small synthetic corpus: treat the percentages as a smoke test, not a benchmark.
