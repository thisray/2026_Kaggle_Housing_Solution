# Methodology

Team thisray, Kaggle submission 56967631 (Private RMSE 7.634), Predicting Housing Affordability in the U.S.

Code: https://github.com/thisray/2026_Kaggle_Housing_Solution

## 1. Overview

The test set has one July row for each of 8,534 ZIP codes: 6,830 Seen ZIPs that appear in the May and June training data, and 1,704 New ZIPs that do not. The score is 0.2 × RMSE(Seen) + 0.8 × RMSE(New).

- Seen ZIPs: the June label with a global probit calibration.
- New ZIPs: a stacked ensemble of TabPFN 3.5, Ridge + LightGBM and NVIDIA Kumo Tabular, plus a residual correction from frozen random TARTE embeddings of fastText vectors.

## 2. Training data and validation

July labels are not available, so every New-ZIP model is trained on the July features of the 6,830 Seen ZIPs with their June labels.

Validation uses 5 folds of whole ZIPs: the sorted ZIP list is permuted with `RandomState(2026)` and assigned round robin. Out-of-fold (OOF) predictions are used to fit the stacking weights and the residual head. Final models are fit on all 6,830 ZIPs.

## 3. Features

All features are built from the official columns: Zip, State, City, Metro, Month and the 12 numeric columns.

**Raw (17 columns).** Zip, State, City, Metro and Month as categoricals (missing values become `__MISSING__`) and the 12 numeric columns.

**Target-encoded (TECF).** The numeric columns, ZIP as a number, 12 × rent / income, income − 40 × rent, log(rent / income), children per adult, household size − adults − children, log sample size, owner % × residence length and a missing-rent flag, plus smoothed target encodings (alpha 20) and support counts for State, State|Metro, State|City and the 2- and 3-digit ZIP prefixes. For fit rows the encodings are cross-fitted on 5 inner whole-ZIP folds (seed 2027).

**Context and ratios (52 columns).** The raw columns; 7 household ratios (adults, children, other members and generations per person, senior % − young-adult %, income per person, annual rent / income per person); and 28 group-context columns: for State|City, State|Metro, 3-digit ZIP and State, the group size and the leave-self-out deviation of log income, log rent, owner %, adults per household member, residence length and senior %. The context uses all official July rows (Seen and New) and no labels.

**Mixed-joint features (LightGBM).**

- A sparse Ridge model (alpha 5) on standardized numeric features and one-hot State, State|Metro, State|City and 2-, 3- and 4-digit ZIP prefixes, with a centered log-income slope for the first three. Its target is Φ⁻¹(clip((y + 0.5) / 101, 0.005, 0.995)). It gives two columns: the prediction and a latent price index (the prediction without its global log-income term).
- Hierarchical encodings on raw and probit scales for State, State|Metro, State|City, 3- and 4-digit ZIP prefixes, City|zip3 and Metro|zip3: smoothed means (alpha 3), support counts, within-group log-income slopes, income-adjusted means and income deltas.
- For fit rows, both are cross-fitted on 5 inner whole-ZIP folds (seed 710).

**TARTE tokens.** Each row is a sequence of a readout token, one token per non-missing categorical value (the fastText vector of the lowercased value) and one token per non-missing numeric value (the Yeo-Johnson-transformed value, fit on Seen rows, times the fastText vector of the column name). The column-name vector is the edge feature. Month is written as "July".

## 4. Models

| Name in code | Model | Features | Seed / estimators |
| --- | --- | --- | --- |
| `raw2026`, `raw2027`, `raw2028` | TabPFN 3.5 | Raw | 2026 / 16, 2027 / 8, 2028 / 8; averaged |
| `tecf2026` | TabPFN 3.5 | TECF | 2026 / 4 |
| `ctx2026`, `ctx2027`, `ctx2028` | TabPFN 3.5 | Context and ratios | 2026, 2027, 2028 / 8 each; averaged |
| `gbdt` | LightGBM | Row features + mixed-joint | 1 |
| `kumo` | NVIDIA Kumo Tabular large | Context and ratios, ZIP as integer | 2026 / 16 |
| `tarte` | Frozen random TARTE encoder + RidgeCV | TARTE tokens | 2026 |

- **TabPFN 3.5:** checkpoint `tabpfn-v3.5-20260909`, float32, full training context.
- **LightGBM:** 1,200 rounds, learning rate 0.03, 31 leaves, at least 20 rows per leaf, feature and bagging fraction 0.8, L2 3.
- **Kumo Tabular:** float32. The point prediction is the mean of the 999 output quantiles, clipped to [0, 100]. Fit on all 6,830 Seen ZIPs.
- **TARTE:** 300-dimensional input, 768 hidden units, 3 layers, 24 heads, random weights, not trained. The standardized readout feeds RidgeCV (alphas 0.1 to 10,000), which predicts the residual June label − teacher, with teacher = 0.5 × clip(C11 stack OOF, 0, 100) + 0.5 × context TabPFN OOF.

## 5. Blend

| Stage | Seen ZIPs | New ZIPs |
| --- | --- | --- |
| C11 | clip(June label − 1.0, 0, 100) | NNLS stack with free intercept of the raw TabPFN average, `tecf2026` and `gbdt` (weights 0.793, 0.144, 0.080; intercept −0.627), clipped to [0, 100] |
| C13 | 100 × Φ(Φ⁻¹(June label / 100) − a), with a = 0.034438 so that the mean equals the C11 Seen mean | Same as C11 |
| C14 | Same as C13 | 0.5 × C13 + 0.5 × context TabPFN average |
| C16 | Same as C13 | 0.75 × C14 + 0.25 × Kumo |
| C17 (submitted) | Same as C13 | clip(C16 + 0.25 × TARTE correction, 0, 100) |

## 6. Data and pretrained models

Only the official competition files were used. The pretrained models below are publicly available and were not fine-tuned.

| Model | Source | License |
| --- | --- | --- |
| TabPFN 3.5 | [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5) | TabPFN 3.5 License v1.0 |
| NVIDIA Kumo Tabular large | [nvidia/Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular) | OpenMDW-1.1 |
| fastText English vectors `cc.en.300` | [fasttext.cc](https://fasttext.cc/docs/en/crawl-vectors.html) | CC BY-SA 3.0 |
