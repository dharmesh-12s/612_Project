# Results summary

MAE / RMSE / CRPS in trips per station-hour; mean ± std over seeds.

## Main comparison

| Model                                |   Seeds |    Params | Val MAE (2024)   | Test MAE (2025)   | Test RMSE     | Test CRPS     | Test 10-90% coverage   | Skill vs seas. week (val)   | Skill vs seas. week (test)   | Train hours / run   |
|:-------------------------------------|--------:|----------:|:-----------------|:------------------|:--------------|:--------------|:-----------------------|:----------------------------|:-----------------------------|:--------------------|
| Seasonal naive (previous day)        |       1 |         0 | 0.779            | 0.788             | 1.702         | -             | -                      | -2.9%                       | -2.5%                        | -                   |
| Seasonal naive (previous week)       |       1 |         0 | 0.758            | 0.769             | 1.661         | -             | -                      | +0.0%                       | +0.0%                        | -                   |
| DLinear                              |       3 |     8,112 | 0.633 ± 0.002    | 0.643 ± 0.002     | 1.355 ± 0.003 | -             | -                      | +16.4%                      | +16.4%                       | 0.01                |
| LSTM                                 |       3 |   207,920 | 0.607 ± 0.002    | 0.620 ± 0.002     | 1.410 ± 0.006 | -             | -                      | +19.9%                      | +19.3%                       | 0.75                |
| PatchTST                             |       3 |   466,840 | 0.573 ± 0.000    | 0.581 ± 0.000     | 1.273 ± 0.001 | -             | -                      | +24.4%                      | +24.4%                       | 0.94                |
| iTransformer                         |       3 |   422,168 | 0.572 ± 0.000    | 0.581 ± 0.001     | 1.264 ± 0.003 | -             | -                      | +24.5%                      | +24.4%                       | 0.10                |
| Ours 1: plain encoder, hourly tokens |       3 | 1,430,576 | 0.587 ± 0.010    | 0.597 ± 0.010     | 1.303 ± 0.017 | -             | -                      | +22.5%                      | +22.3%                       | 1.86                |
| Ours 2: + RevIN, patching, Pre-LN    |       3 |   493,108 | 0.571 ± 0.000    | 0.580 ± 0.000     | 1.263 ± 0.001 | -             | -                      | +24.6%                      | +24.5%                       | 0.35                |
| Ours 3: + time & station embeddings  |       3 |   591,796 | 0.571 ± 0.000    | 0.582 ± 0.000     | 1.267 ± 0.003 | -             | -                      | +24.7%                      | +24.2%                       | 0.42                |
| Ours 4: + spatial attention          |       3 |   989,260 | 0.569 ± 0.000    | 0.579 ± 0.000     | 1.259 ± 0.002 | -             | -                      | +24.9%                      | +24.6%                       | 3.07                |
| Ours 5: + quantile head (full model) |       3 | 1,185,964 | 0.569 ± 0.002    | 0.580 ± 0.002     | 1.254 ± 0.007 | 0.378 ± 0.001 | 0.709 ± 0.026          | +24.9%                      | +24.6%                       | 2.87                |

## Ablation ladder (ours)

| Step                                 | Val MAE       | Test MAE      | Change vs previous step (test)   | Relative change   |
|:-------------------------------------|:--------------|:--------------|:---------------------------------|:------------------|
| Ours 1: plain encoder, hourly tokens | 0.587 ± 0.010 | 0.597 ± 0.010 | -                                | -                 |
| Ours 2: + RevIN, patching, Pre-LN    | 0.571 ± 0.000 | 0.580 ± 0.000 | -0.0171                          | -2.87%            |
| Ours 3: + time & station embeddings  | 0.571 ± 0.000 | 0.582 ± 0.000 | +0.0020                          | +0.35%            |
| Ours 4: + spatial attention          | 0.569 ± 0.000 | 0.579 ± 0.000 | -0.0028                          | -0.48%            |
| Ours 5: + quantile head (full model) | 0.569 ± 0.002 | 0.580 ± 0.002 | +0.0004                          | +0.06%            |

## Test MAE by horizon

|                                      |    h=1 |    h=6 |   h=12 |   h=24 |
|:-------------------------------------|-------:|-------:|-------:|-------:|
| Seasonal naive (previous day)        | 0.7882 | 0.7881 | 0.7881 | 0.788  |
| Seasonal naive (previous week)       | 0.7684 | 0.7683 | 0.7685 | 0.7687 |
| DLinear                              | 0.6292 | 0.6417 | 0.6444 | 0.647  |
| LSTM                                 | 0.5917 | 0.6163 | 0.6241 | 0.6307 |
| PatchTST                             | 0.5703 | 0.5802 | 0.5823 | 0.5853 |
| iTransformer                         | 0.5605 | 0.5787 | 0.5829 | 0.5863 |
| Ours 1: plain encoder, hourly tokens | 0.5774 | 0.5944 | 0.6004 | 0.6011 |
| Ours 2: + RevIN, patching, Pre-LN    | 0.5614 | 0.5771 | 0.5827 | 0.5871 |
| Ours 3: + time & station embeddings  | 0.5679 | 0.5801 | 0.5846 | 0.5885 |
| Ours 4: + spatial attention          | 0.5623 | 0.5778 | 0.582  | 0.5854 |
| Ours 5: + quantile head (full model) | 0.563  | 0.5774 | 0.5828 | 0.5862 |

## Test MAE, busy vs quiet stations

|                                      |   All stations |   Busy stations |   Quiet stations |
|:-------------------------------------|---------------:|----------------:|-----------------:|
| Seasonal naive (previous day)        |         0.7881 |          1.3011 |           0.2785 |
| Seasonal naive (previous week)       |         0.7685 |          1.2652 |           0.2752 |
| DLinear                              |         0.6426 |          1.0469 |           0.241  |
| LSTM                                 |         0.6204 |          1.0458 |           0.1979 |
| PatchTST                             |         0.5812 |          0.9698 |           0.1951 |
| iTransformer                         |         0.5807 |          0.9648 |           0.1991 |
| Ours 1: plain encoder, hourly tokens |         0.5973 |          1      |           0.1972 |
| Ours 2: + RevIN, patching, Pre-LN    |         0.5801 |          0.9659 |           0.197  |
| Ours 3: + time & station embeddings  |         0.5821 |          0.966  |           0.2009 |
| Ours 4: + spatial attention          |         0.5794 |          0.9619 |           0.1994 |
| Ours 5: + quantile head (full model) |         0.5797 |          0.962  |           0.2    |

## Full model (step 5), test, by station group

| group   |   ('MAE', 'mean') |   ('MAE', 'std') |   ('CRPS', 'mean') |   ('CRPS', 'std') |   ('coverage_10_90', 'mean') |   ('coverage_10_90', 'std') |
|:--------|------------------:|-----------------:|-------------------:|------------------:|-----------------------------:|----------------------------:|
| all     |            0.5797 |           0.0021 |             0.3775 |            0.0015 |                       0.7091 |                      0.0257 |
| busy    |            0.962  |           0.0037 |             0.6115 |            0.0024 |                       0.7819 |                      0.0039 |
| quiet   |            0.2    |           0.0007 |             0.1451 |            0.0006 |                       0.6367 |                      0.0508 |
