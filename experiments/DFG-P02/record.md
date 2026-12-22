# DFG-P02 — DFG Pruning With Bounded Block Comparison

## 1. Record status
- **Experiment ID:** `DFG-P02`
- **Status:** Historical result recorded; provenance and sample-level analysis incomplete
- **Representation:** Data Flow Graph (DFG)
- **Test set:** 92 samples (46 positive, 46 negative)
- **Date run:** Unknown from supplied result
- **Git commit used:** Unknown
- **Dataset version / split ID:** Unknown
- **Model configuration:** Unknown; recover if available

> This preserves the aggregate result as supplied. Missing historical metadata is intentionally not inferred.

## 2. Objective
Running With Bounded Block Seed Nodes

## 3. Reported results


================================================================================================================================================================
PRUNING STRATEGY COMPARISON
================================================================================================================================================================
Pruning Strategy             Positive    Negative      Test      TP      TN      FP      FN     Precision      Recall         FPR          F1
----------------------------------------------------------------------------------------------------------------------------------------------------------------
Identity                           46          46        92      26      25      21      20        55.32%      56.52%      45.65%      55.91%
Backward Slice                     46          46        92      34      15      31      12        52.31%      73.91%      67.39%      61.26%
Forward Slice                      46          46        92      38      11      35       8        52.05%      82.61%      76.09%      63.87%
Neighborhood (1-hop)               46          46        92      10      39       7      36        58.82%      21.74%      15.22%      31.75%
Neighborhood (2-hop)               46          46        92      27      21      25      19        51.92%      58.70%      54.35%      55.10%
Neighborhood (3-hop)               46          46        92      24      26      20      22        54.55%      52.17%      43.48%      53.33%
Neighborhood (4-hop)               46          46        92      32      18      28      14        53.33%      69.57%      60.87%      60.38%
Neighborhood (5-hop)               46          46        92      20      29      17      26        54.05%      43.48%      36.96%      48.19%
Neighborhood (6-hop)               46          46        92      33      15      31      13        51.56%      71.74%      67.39%      60.00%


## 4. Initial observations


## 5. Hypotheses to investigate (not established findings)

## 6. Anomaly register

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.


## 8. Interpretation updates

