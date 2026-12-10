# DFG-P01 — Initial DFG Pruning Strategy Comparison

## 1. Record status
- **Experiment ID:** `DFG-P01`
- **Status:** Historical result recorded; provenance and sample-level analysis incomplete
- **Representation:** Data Flow Graph (DFG)
- **Test set:** 92 samples (46 positive, 46 negative)
- **Date run:** Unknown from supplied result
- **Git commit used:** Unknown
- **Dataset version / split ID:** Unknown
- **Model configuration:** Unknown; recover if available

> This preserves the aggregate result as supplied. Missing historical metadata is intentionally not inferred.

## 2. Objective
Compare the unpruned identity baseline, forward/backward slicing, and neighborhood pruning from one to six hops on the DFG representation.

## 3. Reported results

| Pruning strategy | Positive | Negative | Test | TP | TN | FP | FN | Precision | Recall | FPR | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity | 46 | 46 | 92 | 29 | 21 | 25 | 17 | 53.70% | 63.04% | 54.35% | 58.00% |
| Backward Slice | 46 | 46 | 92 | 41 | 8 | 38 | 5 | 51.90% | 89.13% | 82.61% | 65.60% |
| Forward Slice | 46 | 46 | 92 | 38 | 11 | 35 | 8 | 52.05% | 82.61% | 76.09% | 63.87% |
| Neighborhood (1-hop) | 46 | 46 | 92 | 14 | 35 | 11 | 32 | 56.00% | 30.43% | 23.91% | 39.44% |
| Neighborhood (2-hop) | 46 | 46 | 92 | 26 | 24 | 22 | 20 | 54.17% | 56.52% | 47.83% | 55.32% |
| Neighborhood (3-hop) | 46 | 46 | 92 | 18 | 32 | 14 | 28 | 56.25% | 39.13% | 30.43% | 46.15% |
| Neighborhood (4-hop) | 46 | 46 | 92 | 21 | 25 | 21 | 25 | 50.00% | 45.65% | 45.65% | 47.73% |
| Neighborhood (5-hop) | 46 | 46 | 92 | 16 | 33 | 13 | 30 | 55.17% | 34.78% | 28.26% | 42.67% |
| Neighborhood (6-hop) | 46 | 46 | 92 | 35 | 13 | 33 | 11 | 51.47% | 76.09% | 71.74% | 61.40% |

## 4. Initial observations
These are descriptive observations, not causal explanations.

1. **Backward slicing has the highest reported F1 (65.60%) and recall (89.13%).** It produces 41 TP and 5 FN, but also 38 FP and 8 TN.
2. **One-hop neighborhood pruning has the lowest reported FPR (23.91%).** It produces 35 TN and 11 FP, but recall is 30.43% with 32 FN.
3. **Neighborhood results are non-monotonic across hop counts.** Six-hop F1 is 61.40%, compared with 39.44%, 55.32%, 46.15%, 47.73%, and 42.67% for one through five hops.
4. **Prediction balance varies substantially.** Backward slicing predicts 79 samples positive, while one-hop pruning predicts 25 positive.
5. Identity accuracy is `(29 + 21) / 92 = 54.35%`; backward-slice accuracy is `(41 + 8) / 92 = 53.26%`. Higher F1 does not mean higher accuracy in this run.

## 5. Hypotheses to investigate (not established findings)
- Backward slicing may retain evidence associated with positive predictions while also retaining or emphasizing patterns that produce false positives.
- One-hop neighborhoods may omit dependencies needed to identify some vulnerable cases.
- The six-hop result may reflect differences in retained graph structure, model sensitivity, or experimental variability.
- Similar aggregate scores may conceal different sample-level error patterns.

The aggregate table alone cannot establish these causes.

## 6. Anomaly register

| ID | Observation | Evidence available | Investigation needed | Status |
|---|---|---|---|---|
| A01 | Six-hop F1 is substantially higher than three-, four-, and five-hop F1 | Aggregate metrics | Compare retained graphs and per-sample prediction changes; check run configuration | Open |
| A02 | Backward slicing has very high recall and FPR | Confusion matrix | Inspect newly detected positives and newly introduced false positives | Open |
| A03 | One-hop pruning has low FPR but very low recall | Confusion matrix | Inspect false negatives and identify missing graph information | Open |
| A04 | Strategies predict very different numbers of samples as positive | Derived from confusion matrices | Compare scores, predictions, and retained graphs for identical sample IDs | Open |

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.
- [ ] Recover model configuration, dataset version, split, random seed, and code commit if available.
- [ ] Record retained node and edge counts for each strategy.
- [ ] Inspect FP/FN cases, especially samples whose predictions change between strategies.
- [ ] Inspect six-hop, one-hop, and backward-slice graphs for representative cases.
- [ ] Verify that all metrics use the same test IDs and comparable model-training conditions.
- [ ] Add a dated analysis update after inspecting case-level evidence.

## 8. Interpretation updates
Append dated updates here rather than silently replacing the initial observations. Separate direct observations from hypotheses and conclusions supported by case-level evidence.
