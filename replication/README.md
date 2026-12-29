# Replication of the results in Section 4

Place this folder in the root of the CRIS-DSSM repository, next to `data/` and `config.py`.

    pip install numpy scipy pandas numba jax
    cd replication
    python evaluate.py .. results/main --neural            # Tables 4 to 8, about 4 minutes on 2 cores
    python evaluate.py .. results/split_60_40 --split 0.6  # robustness, Section 4.8
    python evaluate.py .. results/window_20 --window 20    # robustness, Section 4.8

Versions used: Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, numba 0.68.1, jax 0.12.2

| Manuscript | File in results/main |
|---|---|
| Section 4.1, Table 2 (evaluation sample) | info.json |
| Table 4 | parameters.csv (all 79 coins) |
| Tables 5 and 8 | scores.csv |
| Table 6 | events.csv |
| Table 7 | calibration.csv |
| Section 4.8, ten coins with the most news | dm_top10.csv |
| All forecasts and realized targets | forecasts.csv.gz |

Seeds: the networks use seeds 0 to 4. All other computations are deterministic.
The column `identity` in scores.csv is RMSE^2 / (1 - R^2) and must be constant within a horizon.

## FinBERT scores instead of the archive polarity

    pip install torch transformers
    python score_finbert.py .. finbert_scores.csv
    python evaluate.py .. results/finbert --scores finbert_scores.csv --neural

`train.py` in the repository root was not used for these results. It has since been corrected to use the same
definitions, and for the first forecast origin it gives the same parameter estimates as `results/main/parameters.csv`.
