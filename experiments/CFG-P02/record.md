# CFG-P02 — CFG Pruning With Interval Block Comparison

## 1. Record status
- **Experiment ID:** `CFG-P02`
- **Status:** Historical result recorded; provenance and sample-level analysis incomplete
- **Representation:** Control Flow Graph (CFG)
- **Test set:** 92 samples (46 positive, 46 negative)
- **Date run:** 2026.12.24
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
Identity                           46          46        92      30      17      29      16        50.85%      65.22%      63.04%      57.14%
Backward Slice                     46          46        92      40      13      33       6        54.79%      86.96%      71.74%      67.23%
Forward Slice                      46          46        92      37      12      34       9        52.11%      80.43%      73.91%      63.25%
Neighborhood (1-hop)               46          46        92      27      23      23      19        54.00%      58.70%      50.00%      56.25%
Neighborhood (2-hop)               46          46        92      34      14      32      12        51.52%      73.91%      69.57%      60.71%
Neighborhood (3-hop)               46          46        92      30      17      29      16        50.85%      65.22%      63.04%      57.14%
Neighborhood (4-hop)               46          46        92      20      27      19      26        51.28%      43.48%      41.30%      47.06%
Neighborhood (5-hop)               46          46        92      46       0      46       0        50.00%     100.00%     100.00%      66.67%
Neighborhood (6-hop)               46          46        92      31      21      25      15        55.36%      67.39%      54.35%      60.78%



## 4. Initial observations


## 5. Hypotheses to investigate (not established findings)

## 6. Anomaly register

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.


## 8. Interpretation updates

