# Credit Risk Scorecard: Predicting Credit Card Default

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rayanebekhti-png/credit-risk-scorecard/blob/main/credit_risk_scorecard.ipynb)

An end-to-end, regulator-style credit scorecard built in Python: data audit, EDA, optimal binning with Weight of Evidence, a points-based logistic scorecard, validation, benchmarking, cut-off optimisation, risk grades, stability monitoring, adverse-action reason codes and a fairness audit. The full report, with all 24 figures, is in `credit_risk_scorecard.ipynb`.

**Data:** *Default of Credit Card Clients*, UCI Machine Learning Repository (30,000 accounts, Taiwan, 2005). Yeh & Lien (2009), *Expert Systems with Applications* 36(2). Check the licence on the dataset page. The notebook downloads the data automatically; the raw file is not stored in this repo.

## Run it
- **Colab (easiest):** click the badge, then Runtime > Run all. It installs what it needs and downloads the data.
- **Local:** `pip install -r requirements.txt`, then run the notebook in Jupyter or VS Code.

## What the report covers
| Section | Content |
|---|---|
| Data audit | Quality checks, undocumented codes, target balance |
| EDA | Default rates by segment, repayment dynamics, distributions, correlations |
| Features | Utilisation, repayment ratios, delinquency counts and trends |
| Binning and WoE | Monotonic optimal bins, Information Value ranking, WoE charts |
| Selection | IV filter, correlation filter, backward elimination on the logit |
| Scorecard | Points per bin (PDO scaling), coefficients with confidence intervals, VIF |
| Validation | AUC, Gini, KS, ROC, 5-fold cross-validation |
| Benchmark | Gradient boosting challenger on the same variables |
| Calibration | Predicted vs observed PD, check that odds double every PDO points |
| Rank ordering | Deciles, lift, cumulative gains, six risk grades (train vs test) |
| Stability | PSI of the score, CSI of each variable |
| Strategy | Approval vs risk trade-off, profit-maximising cut-off, sensitivity to the loss assumption |
| Explainability | Reason codes for individual applicants |
| Fairness | Approval and error rates by sex, age, education, marital status (not used as inputs) |

## Results
Test-set results (stratified 70/30 split, 30,000 accounts, 22.1% default rate):

| Metric | Value |
|---|---|
| Test AUC / Gini / KS | 0.761 / 0.522 / 0.411 |
| 5-fold CV AUC | 0.766 +/- 0.012 |
| Gradient boosting challenger, test AUC | 0.779 |
| Brier score | 0.1411 |
| Score PSI (train vs test) | 0.0007 |
| Profit-maximising cut-off | 536 points: 59.3% approved, 10.9% default rate among approved |

- Cross-validated AUC is in line with the test AUC, so there is no sign of overfitting.
- The interpretable scorecard gives up about 0.018 AUC against gradient boosting on the same variables.
- At the profit-maximising cut-off the default rate among approved accounts is 10.9%, against 22.1% for the whole portfolio. This depends on the assumed loss-to-gain ratio of 5:1; the notebook includes a sensitivity table.
- The PSI is near zero because the split is random; it is a baseline for monitoring, not evidence of stability over time.

![Summary dashboard](figures/24_summary_dashboard.png)

## Design choices
- **Protected attributes are not model inputs** (sex, age, education, marital status) and are audited afterwards.
- **No leakage:** binning, selection and scaling are learned on the training set only; cross-validation re-bins inside every fold.
- **Interpretability first:** every decision is a sum of points per bin, and a gradient-boosting challenger quantifies what that costs in accuracy.
- **Economics are an assumption:** the cut-off analysis uses a configurable loss-to-gain ratio, with a sensitivity table.

## Limitations
One six-month window (no out-of-time test), accepted accounts only (no reject inference), single-month default label, fairness checks are screening heuristics rather than a legal test.
