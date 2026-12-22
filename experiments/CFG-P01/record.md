# CFG-P01 — DFG Pruning With Interval Block Comparison

## 1. Record status
- **Experiment ID:** `CFG-P01`
- **Status:** Historical result recorded; provenance and sample-level analysis incomplete
- **Representation:** Control Flow Graph (CFG)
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
Identity                           46          46        92      30      22      24      16        55.56%      65.22%      52.17%      60.00%
Backward Slice                     46          46        92      36      13      33      10        52.17%      78.26%      71.74%      62.61%
Forward Slice                      46          46        92      37      12      34       9        52.11%      80.43%      73.91%      63.25%
Neighborhood (1-hop)               46          46        92      27      23      23      19        54.00%      58.70%      50.00%      56.25%
Neighborhood (2-hop)               46          46        92      34      14      32      12        51.52%      73.91%      69.57%      60.71%
Neighborhood (3-hop)               46          46        92      29      19      27      17        51.79%      63.04%      58.70%      56.86%
Neighborhood (4-hop)               46          46        92      20      27      19      26        51.28%      43.48%      41.30%      47.06%
Neighborhood (5-hop)               46          46        92      27      26      20      19        57.45%      58.70%      43.48%      58.06%
Neighborhood (6-hop)               46          46        92      38       7      39       8        49.35%      82.61%      84.78%      61.79%



## 4. Initial observations


## 5. Hypotheses to investigate (not established findings)

## 6. Anomaly register

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.


## 8. Interpretation updates

