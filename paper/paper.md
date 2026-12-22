---
title: 'disc-herniation-practice: A Geometric-Feature Pipeline and Statistically Corrected Ablation Methodology for Lumbar Disc Herniation Classification on MRI Segmentation Masks'
tags:
  - Python
  - medical imaging
  - magnetic resonance imaging
  - lumbar spine
  - disc herniation
  - image segmentation
  - feature engineering
  - statistical validation
authors:
  - name: 'Ryan Pan'
    affiliation: 1
affiliations:
  - index: 1
    name: Independent Researcher
date: 22 December 2026
bibliography: paper.bib
---

# Summary

`disc-herniation-practice` is a small, dependency-light Python pipeline that
takes the public SPIDER lumbar-spine MRI segmentation masks
[@vanderGraaf2024] and turns them into a per-disc-level binary herniation
classifier, together with the statistical-testing layer needed to tell
whether any given feature addition actually helps. `scripts/extract_features.py`
separates each vertebra's body from its posterior elements with a
connected-component analysis (rather than a fixed geometric split, which is
fooled by the spinous process and lamina), estimates true disc thickness and
tilt angle with a PCA fit of each disc's point cloud (rather than a naive
bounding box along the image axis, which is biased wherever a disc plane is
not perpendicular to that axis), and derives posterior-bulge, canal-encroachment,
asymmetry, T2-signal-intensity, and GLCM texture features from the masks
and, optionally, the underlying MRI volumes. `scripts/classify.py` evaluates
a rule-based threshold baseline, a logistic regression model, and a random
forest control, all under patient-grouped cross-validation (`GroupKFold`) so
that no patient's disc levels are split across train and test folds. A
companion statistical layer computes patient-level bootstrap confidence
intervals for AUC, a paired DeLong's test [@DeLong1988] for any two
correlated ROC curves, and Holm-Bonferroni correction [@Holm1979] across
the full family of ablation comparisons, so that an apparent AUC change
between feature sets is reported as significant or not, rather than left as
an unqualified point estimate. A separate `external_validation/` module
re-runs the same thickness/tilt-angle geometry on an independent,
differently-scanned dataset [@Khalil2022] that has no herniation labels, to
check whether the geometric measurement itself generalizes across scanners
and hospitals, since no second public dataset combining disc segmentation
masks with herniation labels could be found to support a true cross-dataset
classification check.

# Statement of need

Small, severely imbalanced medical-imaging classification tasks (here, 66
positive disc levels out of 1361, 4.85%) are easy to over-interpret, and two
failure modes motivated this software directly. First, a geometric feature
built from a biased measurement can become spuriously predictive through a
confounding variable without that being obvious from the feature's
definition alone. This software documents a concrete case: an early disc-height
feature, measured naively along the scan's head-foot axis, was systematically
inflated at the L5/S1 level because that disc's anatomical plane is far more
tilted than the others (a PCA-estimated 58.4° vs. 78-86° at every other
level); L5/S1 also happens to be the level where herniation is most common
in this cohort, so the biased height feature carried real predictive signal
purely as an accidental proxy for "is this L5/S1," not because it measured
anything about herniation. Correcting the bias with a proper tilt-adjusted
thickness measurement removed this proxy signal and *lowered* AUC
(0.723 to 0.705) even though the feature became more anatomically correct,
illustrating that an AUC improvement is not, by itself, evidence that a
measurement is right. Second, once several feature groups (signal intensity,
GLCM texture, explicit level encoding) are each tried and compared by eye
against a single point-estimate AUC, the number of implicit comparisons
grows quickly, and some will look like improvements by chance alone; this
software's `classify.py` addresses that by testing every ablation pair with
DeLong's test and correcting the entire family with Holm-Bonferroni before
calling anything "significant." Across the seven comparisons run for this
project's own feature additions, only one survived correction, and it was a
*decrease*, not an improvement — a result that a naive, uncorrected
reading of the point estimates would have missed entirely. The intended
audience is researchers and engineers building or evaluating geometric or
hybrid classical/deep feature pipelines on small, patient-correlated medical
imaging cohorts, and instructors or self-learners who want a transparent,
non-black-box, statistically disciplined worked example of exactly these two
traps and their fixes.

# State of the field

SPIDER [@vanderGraaf2024] is a recent (2024) public lumbar-spine MRI
segmentation benchmark; at the time this software was built, no other
public dataset could be found that combines disc-level segmentation masks
with a disc herniation ground-truth label, which is why no true
cross-dataset classification benchmark exists for this specific task and
this software instead validates the *geometric measurement* (not the
classifier) against an independent dataset [@Khalil2022]. Published work on
MRI-based disc herniation detection is dominated by end-to-end deep-learning
models trained directly on image volumes, which can outperform hand-built
geometric features but are not transparent about which part of their
prediction comes from image content versus from easily-available clinical
priors such as disc level, and by proprietary clinical decision-support
tools that are not independently inspectable or benchmarkable. Standard
statistical tools used here — DeLong's test for correlated ROC curves
[@DeLong1988], Holm-Bonferroni correction for multiple comparisons
[@Holm1979], patient-level (rather than row-level) bootstrap resampling, and
scikit-learn's [@Pedregosa2011] `GroupKFold` — are each individually
well established, but combining all of them into a small, reproducible,
single-command pipeline that a learner can run end to end against public
data, with the resulting significance calls reported honestly including the
non-significant and negative ones, is not something the author could find
packaged together elsewhere for this task. GLCM texture features are
computed with scikit-image [@vanderWalt2014], and the Pfirrmann disc
degeneration grade [@Pfirrmann2001], already present in SPIDER's released
radiological gradings, is used throughout as an independent clinical
cross-check for whether a new feature measures what it is intended to
measure.

# Software design

The pipeline has two stages plus a cross-dataset plausibility module.
`scripts/extract_features.py` first separates each vertebra's body from its
posterior elements per sagittal slice with `scipy.ndimage.label`
(8-connectivity) and a majority vote against the spinal-canal mask's
transverse centre, then computes, per disc level: a PCA-corrected true
thickness and the complementary tilt angle of the disc plane
(`disc_height_mm`, `disc_tilt_angle_deg`); posterior bulge relative to the
estimated body border, both as a maximum/mean and as a normalized fraction
of vertebral antero-posterior depth (`max_bulge_mm`, `mean_bulge_mm`,
`bulge_normalized`); canal encroachment both as a binary fraction of slices
and as a continuous margin in millimetres (`canal_encroach_frac`,
`max_canal_encroach_mm`, `mean_canal_encroach_mm`); left-right asymmetry
(`asymmetry_mm`); and, when the MRI volume itself is available, T2
signal-intensity features normalized against the cerebrospinal fluid in the
spinal canal as an in-scan reference (`disc_signal_ratio_to_csf`,
`disc_signal_diff_from_csf`, `disc_signal_cv`) and four-angle-averaged GLCM
texture features (contrast, homogeneity, energy, correlation) computed with
scikit-image [@vanderWalt2014]. A geometric-validity check
(`is_sagittal_multislice`) screens out image series that are, despite being
labelled sagittal, axial reformats with incompatible geometry; this check
alone, applied to 20 of 218 patients, accounts for the single largest AUC
gain found in this project (0.674 to 0.723), larger than any subsequent
algorithmic refinement. `scripts/classify.py` evaluates a rule-based
threshold baseline, a standardized-feature logistic regression with
class-balanced weights, and a random-forest control, all under
patient-grouped five-fold cross-validation, plus an L1-penalized logistic
regression sweep for feature selection. The statistical layer
(`bootstrap_auc_ci`, `delong_p_value`, `holm_bonferroni`) computes
patient-level bootstrap percentile confidence intervals (resampling whole
patients, not individual disc rows, since multiple levels from one patient
are correlated), a paired DeLong test between any two correlated AUCs
(preferring the `MLstatkit` package and falling back to a hand-written
implementation of the closed-form DeLong et al. [-@DeLong1988] formula when
it is unavailable), and Holm-Bonferroni correction across an entire family
of comparisons at once. `external_validation/scripts/download_tum_labels.py`
and `plausibility_check.py` re-apply the same PCA-based thickness/tilt-angle
geometry, adapted for a non-identity direction matrix and a different
labelling scheme, to the independent Khalil et al. [-@Khalil2022] dataset,
to check that the geometric method itself, not the classifier, produces
anatomically plausible and internally consistent numbers outside of SPIDER.

# Research impact statement

This software has not yet been cited in, or used by, external published
work; it is a newly released, solo-developed project and this statement
makes no claim to the contrary. Its near-term significance rests on
concrete, checkable artifacts. The full pipeline, from the public SPIDER
masks through a Holm-Bonferroni-corrected statistical comparison of seven
feature-ablation pairs, is reproducible end to end with documented commands
on public data. The central methodological finding — that a biased
disc-height measurement was spuriously predictive through a confounding
anatomical-level variable, and that correcting the bias lowered rather than
raised AUC — is preserved with the exact before/after correlation
coefficients (0.137 before tilt correction, 0.041 after) rather than
smoothed over. Of the seven corrected ablation comparisons reported, six are
honestly reported as not statistically significant after correction,
including every comparison involving the T2 signal-intensity and GLCM
texture feature additions; the one comparison that remained significant
after correction was a decrease in AUC, not an improvement. Separately, the
geometric thickness/tilt-angle measurement method was re-run, unmodified in
its core logic, on an independent 34-patient, multi-scanner dataset with no
herniation labels, and reproduced the same anatomical pattern found in
SPIDER (disc thickness increasing from L1/2 to L4/5; tilt angles of 78-86°
at every level present, consistent with SPIDER's finding that only the
absent-here L5/S1 level is an outlier at 58.4°), with only 1 of 217
measured levels exceeding the implausible-outlier threshold used for
SPIDER. Each tagged release is automatically archived by Zenodo with its own
DOI (e.g. [10.5281/zenodo.25454522](https://doi.org/10.5281/zenodo.25454522)),
giving the software a stable, citable record independent of this paper's own
review outcome. These are offered as evidence of a reproducible, honestly
self-auditing methodology, not as evidence of clinical adoption or
diagnostic readiness, which this software explicitly does not claim: its
best configuration reaches AUC 0.852 and a positive predictive value of only
0.151, and part of that AUC is attributable to an easily available clinical
prior (disc level) rather than to image-derived signal alone, as the
ablation experiments in the software's documentation make explicit.

# AI usage disclosure

This software's implementation, its documentation, the statistical-testing
code described above, and this paper were developed with substantial
assistance from Claude (Anthropic), used through the Claude Code agent
across multiple development sessions. All AI-assisted code was executed
against the real SPIDER dataset and the real external validation dataset
rather than accepted on inspection alone, and the headline numerical claims
in this paper (the AUC values, the DeLong's-test p-values and
Holm-Bonferroni-adjusted p-values, the bootstrap confidence intervals, and
the external-dataset thickness/tilt-angle statistics) were produced by
rerunning the pipeline end to end during the preparation of this submission,
not copied from an earlier, unverified run. The confounded disc-height
measurement described in the Statement of need was itself caught during
iterative development, by noticing that an anatomically more correct
feature produced a lower AUC and tracing that drop to its actual cause
rather than reverting the fix. The author takes full responsibility for the
correctness of the released code and of the results reported here.

# Acknowledgements

We thank the creators and maintainers of the SPIDER dataset and challenge
and of the independent multi-scanner lumbar-spine segmentation dataset used
for external geometric validation, for making their data openly available
for exactly this kind of independent, reproducible methodology work.

# References
