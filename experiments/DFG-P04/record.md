# DFG-P04 — DFG Pruning With Interval Block Comparison

## 1. Record status
- **Experiment ID:** `DFG-P04`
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

Identity                           60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Backward Slice                     60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Forward Slice                      60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Neighborhood (1-hop)               60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Neighborhood (2-hop)               60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Neighborhood (3-hop)               60          60       120      34      30      30      26        53.12%      56.67%      50.00%      54.84% 

Neighborhood (4-hop)               60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Neighborhood (5-hop)               60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 

Neighborhood (6-hop)               60          60       120      18      43      17      42        51.43%      30.00%      28.33%      37.89% 



## 4. Initial observations


## 5. Hypotheses to investigate (not established findings)

## 6. Anomaly register

## 7. Next actions
- [ ] Recover sample-level predictions for every strategy.


## 8. Interpretation updates

