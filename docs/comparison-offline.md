Agent model: **heuristic**. Baseline generator: **extractive**. Questions: **17**.

| System | Accuracy | Multi-hop accuracy | Steps / question | Retrieval retries | Sent to agent | Tokens / question | Cost / question | Latency mean (max) |
|---|---|---|---|---|---|---|---|---|
| single_pass | 41% | 0% | 1.7 | 0 | 0% | 0 | $0.0000 | 1 ms (3 ms) |
| agent | 88% | 86% | 5.6 | 3 | 100% | 0 | $0.0000 | 11 ms (20 ms) |
| gated | 88% | 86% | 5.2 | 3 | 82% | 0 | $0.0000 | 13 ms (45 ms) |

Extra cost of each system over the single-pass baseline:

- **agent**: 3.3x the steps, 11 ms against 1 ms per question (local compute only: no model was called), $0.0000 more per question.
- **gated**: 3.1x the steps, 13 ms against 1 ms per question (local compute only: no model was called), $0.0000 more per question.

Correct answers by category:

| Category | single_pass | agent | gated |
|---|---|---|---|
| single_hop | 3/3 | 3/3 | 3/3 |
| multi_hop_documents | 0/3 | 3/3 | 3/3 |
| multi_hop_documents_database | 0/4 | 3/4 | 3/4 |
| database_only | 0/1 | 1/1 | 1/1 |
| vocabulary_mismatch | 1/3 | 2/3 | 2/3 |
| out_of_scope | 3/3 | 3/3 | 3/3 |

Every question:

| Question | System | Result | Path | Steps | Retries | Why |
|---|---|---|---|---|---|---|
| single-1 | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | single_pass | WRONG | single_pass | 2 | 0 | missing: 130/80 |
| docs-2 | single_pass | WRONG | single_pass | 2 | 0 | missing: within 1 hour |
| docs-3 | single_pass | WRONG | single_pass | 2 | 0 | missing: metformin |
| db-1 | single_pass | WRONG | single_pass | 2 | 0 | missing: norepinephrine |
| db-2 | single_pass | WRONG | single_pass | 2 | 0 | missing: 0.03 |
| db-3 | single_pass | WRONG | single_pass | 2 | 0 | missing: empagliflozin |
| db-4 | single_pass | WRONG | single_pass | 2 | 0 | missing: norepinephrine |
| db-5 | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-1 | single_pass | WRONG | single_pass | 1 | 0 | abstained |
| vocab-2 | single_pass | correct | single_pass | 2 | 0 | all expected facts present |
| vocab-3 | single_pass | WRONG | single_pass | 2 | 0 | missing: within 1 hour |
| out-1 | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-2 | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| out-3 | single_pass | correct | single_pass | 1 | 0 | abstained, as it should |
| single-1 | agent | correct | agent | 4 | 0 | all expected facts present |
| single-2 | agent | correct | agent | 4 | 0 | all expected facts present |
| single-3 | agent | correct | agent | 4 | 0 | all expected facts present |
| docs-1 | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | agent | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | agent | correct | agent | 6 | 0 | all expected facts present |
| db-1 | agent | correct | agent | 7 | 0 | all expected facts present |
| db-2 | agent | correct | agent | 7 | 0 | all expected facts present |
| db-3 | agent | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| db-4 | agent | correct | agent | 7 | 0 | all expected facts present |
| db-5 | agent | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | agent | correct | agent | 7 | 1 | all expected facts present |
| vocab-2 | agent | correct | agent | 7 | 1 | all expected facts present |
| vocab-3 | agent | WRONG | agent | 7 | 1 | missing: within 1 hour |
| out-1 | agent | correct | agent | 4 | 0 | abstained, as it should |
| out-2 | agent | correct | agent | 3 | 0 | abstained, as it should |
| out-3 | agent | correct | agent | 4 | 0 | abstained, as it should |
| single-1 | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-2 | gated | correct | single_pass | 2 | 0 | all expected facts present |
| single-3 | gated | correct | single_pass | 2 | 0 | all expected facts present |
| docs-1 | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-2 | gated | correct | agent | 6 | 0 | all expected facts present |
| docs-3 | gated | correct | agent | 6 | 0 | all expected facts present |
| db-1 | gated | correct | agent | 7 | 0 | all expected facts present |
| db-2 | gated | correct | agent | 7 | 0 | all expected facts present |
| db-3 | gated | WRONG | agent | 7 | 0 | should not mention: semaglutide |
| db-4 | gated | correct | agent | 7 | 0 | all expected facts present |
| db-5 | gated | correct | agent | 5 | 0 | all expected facts present |
| vocab-1 | gated | correct | agent | 7 | 1 | all expected facts present |
| vocab-2 | gated | correct | agent | 7 | 1 | all expected facts present |
| vocab-3 | gated | WRONG | agent | 7 | 1 | missing: within 1 hour |
| out-1 | gated | correct | agent | 4 | 0 | abstained, as it should |
| out-2 | gated | correct | agent | 3 | 0 | abstained, as it should |
| out-3 | gated | correct | agent | 4 | 0 | abstained, as it should |

Read these before quoting any number:

- The agent ran on the offline heuristic model, not a language model. These numbers show that the loop works and what it adds structurally; they do not predict what Claude would score. Tokens and cost are zero because no model was called.
- The single-pass baseline used the extractive generator (verbatim sentences), not a language model.
- The web source was unavailable for this run: Web search is switched off. Enable it with --web or AGENTRAG_WEB=on.
- 17 questions over a small synthetic corpus: treat the percentages as a smoke test, not a benchmark.
