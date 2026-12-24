# Changelog

This file summarizes the project's milestones. The detailed, honest
narrative for each step — including negative results and known
limitations — lives in `README.md`; this file is a navigational index into
that history, not a replacement for it.

## v9 — Statistical validation, tests, CI (2026-12)

- Added bootstrap 95% confidence intervals (patient-level resampling),
  DeLong's test (via the `MLstatkit` package, with a hand-written fallback
  implementation of DeLong et al. 1988 when it is unavailable), and
  Holm-Bonferroni correction to `scripts/classify.py`, covering all six
  ablation AUC comparisons plus the L1-vs-L2 feature-selection comparison.
- Re-ran the full pipeline on a freshly downloaded copy of the SPIDER
  dataset (including `images.zip`, previously not re-verified since v6) to
  confirm the numbers: only 1 of 7 Holm-corrected comparisons remained
  significant, and it was a significant *decrease* in AUC, not an
  improvement — documented honestly in the README rather than only
  reporting the comparisons that looked favorable.
- Fixed an unrelated environment-compatibility break in the L1 sweep
  (newer scikit-learn versions replaced `LogisticRegression`'s
  `penalty`/`C` parameters with `alpha`/`l1_ratio`).
- Added a `tests/` suite (unit tests for the statistics helpers in
  `scripts/classify.py` and the geometry/signal/texture feature functions in
  `scripts/extract_features.py`) and a GitHub Actions CI workflow.
- Added `LICENSE` (MIT).
- Added a JOSS submission draft (`paper/paper.md`, `paper/paper.bib`),
  covering the geometric-feature pipeline, the statistical-testing
  methodology, and the confounded disc-height measurement story described
  above. Submission itself is blocked on JOSS's six-months-of-public-history
  requirement (this repository only went public on 2026-12-20), not on the
  paper's content.
- Published a tagged release and enabled Zenodo archival, making the
  repository public
  ([10.5281/zenodo.25454522](https://doi.org/10.5281/zenodo.25454522)).
- Added `reports/results_explainer.html`, an interactive chart article
  covering this project's own version history (AUC evolution v1-v9,
  the v5 level-feature jump, the v9 DeLong's-test/Holm-Bonferroni
  significance results, and the Pfirrmann-vs-signal-ratio relationship),
  in the same style as the `spine_screw_practice` sister project's own
  explainer article. A follow-up commit fixed a missing
  `<meta charset="utf-8">` tag that was causing Traditional Chinese text
  to render as mojibake in some viewing contexts.

## v8 — GLCM texture features

Added gray-level co-occurrence matrix (contrast/homogeneity/energy/
correlation) texture features computed from the disc's sagittal
bounding box, as a complement to the v6 signal-intensity statistics. See
README section "v8：GLCM texture 特徵".

## v7 — L1-penalized logistic regression for feature selection

Swept the L1 regularization strength to see which of the (at the time) 17
features were truly redundant versus merely diluted by collinearity. See
README section "v7：L1 懲罰 logistic regression 做特徵選擇".

## v6 — Disc T2 signal-intensity features

Added MRI-signal-based features (disc-to-CSF signal ratio/difference,
coefficient of variation), downloading `images.zip` for the first time to
use the raw MRI intensities rather than only mask geometry. See README
section "v6：椎間盤 T2 訊號強度特徵（真正用到 MRI 影像）".

## v5 — 14-feature geometry set (current baseline)

Added explicit IVD-level features (`ivd_label`, `is_l5s1`), continuous
canal-encroachment depth, and focal-vs-diffuse bulge fraction features on
top of the v4 tilt-corrected geometry, reaching the logistic-regression
AUC (0.852) that later versions are compared against. See README section
"v5 Logistic Regression 結果（14 個特徵，目前方法）".

## v4 and earlier — Tilt-corrected disc thickness, real-data validation

Replaced the raw Z-extent disc-height measurement (biased upward at
tilted disc levels) with a PCA-based true-thickness estimate measured
perpendicular to the disc's own plane, after finding the earlier measure
produced outliers tied to vertebral level rather than genuine pathology.
See README section "驗證結果（誠實記錄，含失敗與侷限）" for the full account,
including the rule-based baseline's poor performance and the v4 result
regression that v5 later addressed.
