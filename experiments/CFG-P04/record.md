# CFG-P04 — CFG Pruning With Asymetric Pruning

## 1. Record status
- **Experiment ID:** `CFG-P04`
- **Status:** Historical result recorded; provenance and sample-level analysis incomplete
- **Representation:** Control Flow Graph (CFG)
- **Test set:** 92 samples (46 positive, 46 negative)
- **Date run:** 2026.12.28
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
Unpruned                           46          46        92      25      22      24      21        51.02%      54.35%      52.17%      52.63%
Backward Slice                     46          46        92      40       8      38       6        51.28%      86.96%      82.61%      64.52%
Forward Slice                      46          46        92      37      12      34       9        52.11%      80.43%      73.91%      63.25%
Neighborhood (1-hop)               46          46        92      36      11      35      10        50.70%      78.26%      76.09%      61.54%
Neighborhood (2-hop)               46          46        92      37       9      37       9        50.00%      80.43%      80.43%      61.67%
Neighborhood (3-hop)               46          46        92      32      18      28      14        53.33%      69.57%      60.87%      60.38%
Neighborhood (4-hop)               46          46        92      38       7      39       8        49.35%      82.61%      84.78%      61.79%
Neighborhood (5-hop)               46          46        92      44       2      44       2        50.00%      95.65%      95.65%      65.67%
Neighborhood (6-hop)               46          46        92      37      13      33       9        52.86%      80.43%      71.74%      63.79%
Forward (2-hop)                    46          46        92      38      13      33       8        53.52%      82.61%      71.74%      64.96%
Backward (2-hop)                   46          46        92      36      10      36      10        50.00%      78.26%      78.26%      61.02%
Forward + B1                       46          46        92      32      15      31      14        50.79%      69.57%      67.39%      58.72%
Forward + B2                       46          46        92      38       9      37       8        50.67%      82.61%      80.43%      62.81%
Backward + F1                      46          46        92      38      12      34       8        52.78%      82.61%      73.91%      64.41%
Backward + F2                      46          46        92      40      12      34       6        54.05%      86.96%      73.91%      66.67%
Neighborhood (1,1)                 46          46        92      36      11      35      10        50.70%      78.26%      76.09%      61.54%
Neighborhood (1,2)                 46          46        92      36      10      36      10        50.00%      78.26%      78.26%      61.02%
Neighborhood (2,1)                 46          46        92      32      17      29      14        52.46%      69.57%      63.04%      59.81%
Neighborhood (1,3)                 46          46        92      32      16      30      14        51.61%      69.57%      65.22%      59.26%
Neighborhood (3,1)                 46          46        92      33      15      31      13        51.56%      71.74%      67.39%      60.00%
Neighborhood (2,3)                 46          46        92      30      21      25      16        54.55%      65.22%      54.35%      59.41%
Neighborhood (3,2)                 46          46        92      35       9      37      11        48.61%      76.09%      80.43%      59.32%



## 4. Initial observations


## 5. Hypotheses to investigate (not established findings)

## 6. Anomaly register

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.


## 8. Interpretation updates

