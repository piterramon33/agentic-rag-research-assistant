Agent model: **heuristic**. Baseline generator: **extractive**. Document retrieval: **hybrid (BAAI/bge-small-en-v1.5)**. Questions: **33**.

| System | Accuracy | Multi-hop accuracy | Steps / question | Retrieval retries | Sent to agent | Tokens / question | Cost / question | Latency mean (max) |
|---|---|---|---|---|---|---|---|---|
| single_pass | 27% | 0% | 1.7 | 0 | 0% | 0 | $0.0000 | 78 ms (324 ms) |
| agent | 70% | 77% | 5.8 | 4 | 100% | 0 | $0.0000 | 361 ms (1532 ms) |
| gated | 70% | 77% | 5.3 | 4 | 79% | 0 | $0.0000 | 491 ms (1965 ms) |

Extra cost of each system over the single-pass baseline:

- **agent**: 3.4x the steps, 361 ms against 78 ms per question (local compute only: no model was called), $0.0000 more per question.
- **gated**: 3.1x the steps, 491 ms against 78 ms per question (local compute only: no model was called), $0.0000 more per question.

Correct answers by split (held_out questions were never used to tune the offline rules):

| Split | single_pass | agent | gated |
|---|---|---|---|
| dev | 7/17 | 15/17 | 15/17 |
| held_out | 2/16 | 8/16 | 8/16 |

Correct answers by category:

| Category | single_pass | agent | gated |
|---|---|---|---|
| single_hop | 5/6 | 5/6 | 5/6 |
| multi_hop_documents | 0/6 | 6/6 | 6/6 |
| multi_hop_documents_database | 0/7 | 4/7 | 4/7 |
| database_only | 0/3 | 2/3 | 2/3 |
| vocabulary_mismatch | 1/5 | 2/5 | 2/5 |
| out_of_scope | 3/6 | 4/6 | 4/6 |

Every question:

| Question | Split | System | Result | Path | Steps | Retries | Why |
|---|---|---|---|---|---|---|---|
| single-1 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: 130/80 |
| docs-2 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: within 1 hour |
| docs-3 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: metformin |
| db-1 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: norepinephrine |
| db-2 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: 0.03 |
| db-3 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: empagliflozin |
| db-4 | dev | single_pass | WRONG | single_pass | 2 | 0 | missing: norepinephrine |
| db-5 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-1 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-2 | dev | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| vocab-3 | dev | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| out-1 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-2 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-3 | dev | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| ho-single-1 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-2 | held_out | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-3 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: ACE inhibitor |
| ho-docs-1 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: 1,200 |
| ho-docs-2 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: 3 months |
| ho-docs-3 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: within 1 hour |
| ho-db-1 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: empagliflozin |
| ho-db-2 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: norepinephrine |
| ho-db-3 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-dbonly-1 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-dbonly-2 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-vocab-1 | held_out | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| ho-vocab-2 | held_out | single_pass | WRONG | single_pass | 2 | 0 | missing: creatinine |
| ho-out-1 | held_out | single_pass | WRONG | single_pass | 2 | 0 | answered a question the sources cannot answer |
| ho-out-2 | held_out | single_pass | WRONG | single_pass | 2 | 0 | answered a question the sources cannot answer |
| ho-out-3 | held_out | single_pass | WRONG | single_pass | 2 | 0 | answered a question the sources cannot answer |
| single-1 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| single-2 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| single-3 | dev | agent | correct | agent | 4 | 0 | all expected facts present |
| docs-1 | dev | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | dev | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | dev | agent | correct | agent | 6 | 0 | all expected facts present |
| db-1 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-2 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-3 | dev | agent | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| db-4 | dev | agent | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | agent | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | agent | correct | agent | 7 | 1 | all expected facts present |
| vocab-2 | dev | agent | correct | agent | 7 | 1 | all expected facts present |
| vocab-3 | dev | agent | WRONG | agent | 7 | 1 | missing: within 1 hour |
| out-1 | dev | agent | correct | agent | 4 | 0 | abstained, as it should |
| out-2 | dev | agent | correct | agent | 4 | 0 | abstained, as it should |
| out-3 | dev | agent | correct | agent | 4 | 0 | abstained, as it should |
| ho-single-1 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-2 | held_out | agent | correct | agent | 4 | 0 | all expected facts present |
| ho-single-3 | held_out | agent | WRONG | agent | 4 | 0 | abstained |
| ho-docs-1 | held_out | agent | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-docs-3 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-1 | held_out | agent | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| ho-db-2 | held_out | agent | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | agent | WRONG | agent | 9 | 0 | missing: 68% |
| ho-dbonly-1 | held_out | agent | WRONG | agent | 7 | 0 | abstained |
| ho-dbonly-2 | held_out | agent | correct | agent | 8 | 0 | all expected facts present |
| ho-vocab-1 | held_out | agent | WRONG | agent | 7 | 1 | missing: individualize |
| ho-vocab-2 | held_out | agent | WRONG | agent | 4 | 0 | missing: creatinine |
| ho-out-1 | held_out | agent | WRONG | agent | 4 | 0 | answered a question the sources cannot answer |
| ho-out-2 | held_out | agent | correct | agent | 4 | 0 | abstained, as it should |
| ho-out-3 | held_out | agent | WRONG | agent | 5 | 0 | answered a question the sources cannot answer |
| single-1 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | dev | gated | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | dev | gated | correct | agent | 6 | 0 | all expected facts present |
| db-1 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-2 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-3 | dev | gated | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| db-4 | dev | gated | correct | agent | 7 | 0 | all expected facts present |
| db-5 | dev | gated | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | dev | gated | correct | agent | 7 | 1 | all expected facts present |
| vocab-2 | dev | gated | correct | agent | 7 | 1 | all expected facts present |
| vocab-3 | dev | gated | WRONG | agent | 7 | 1 | missing: within 1 hour |
| out-1 | dev | gated | correct | agent | 4 | 0 | abstained, as it should |
| out-2 | dev | gated | correct | agent | 4 | 0 | abstained, as it should |
| out-3 | dev | gated | correct | agent | 4 | 0 | abstained, as it should |
| ho-single-1 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-2 | held_out | gated | correct | single_pass | 2 | 0 | all expected facts present |
| ho-single-3 | held_out | gated | WRONG | agent | 4 | 0 | abstained |
| ho-docs-1 | held_out | gated | correct | agent | 6 | 0 | all expected facts present |
| ho-docs-2 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-docs-3 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-1 | held_out | gated | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| ho-db-2 | held_out | gated | correct | agent | 7 | 0 | all expected facts present |
| ho-db-3 | held_out | gated | WRONG | agent | 9 | 0 | missing: 68% |
| ho-dbonly-1 | held_out | gated | WRONG | agent | 7 | 0 | abstained |
| ho-dbonly-2 | held_out | gated | correct | agent | 8 | 0 | all expected facts present |
| ho-vocab-1 | held_out | gated | WRONG | agent | 7 | 1 | missing: individualize |
| ho-vocab-2 | held_out | gated | WRONG | single_pass | 2 | 0 | missing: creatinine |
| ho-out-1 | held_out | gated | WRONG | single_pass | 2 | 0 | answered a question the sources cannot answer |
| ho-out-2 | held_out | gated | correct | agent | 4 | 0 | abstained, as it should |
| ho-out-3 | held_out | gated | WRONG | agent | 5 | 0 | answered a question the sources cannot answer |

Read these before quoting any number:

- The agent ran on the offline heuristic model, not a language model. These numbers show that the loop works and what it adds structurally; they do not predict what Claude would score. Tokens and cost are zero because no model was called.
- The single-pass baseline used the extractive generator (verbatim sentences), not a language model.
- The web source was unavailable for this run: Web search is switched off. Enable it with --web or AGENTRAG_WEB=on.
- 33 questions over a small synthetic corpus: treat the percentages as a smoke test, not a benchmark.
