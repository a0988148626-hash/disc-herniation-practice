"""Evaluate a rule-based threshold and a logistic regression classifier for
binary disc herniation detection, using the geometric features produced by
extract_features.py. Cross-validation is grouped by patient (GroupKFold) so
that discs from the same patient never appear in both train and test folds.

Usage:
    python classify.py <features_csv> <output_report_txt>
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, accuracy_score,
)

# v5：在 v4 既有 8 個幾何特徵之外，新增三類特徵：
#   - max_canal_encroach_mm / mean_canal_encroach_mm：脊椎管壓迫深度（連續值），
#     取代 canal_encroach_frac 原本「有沒有壓迫」的二元判定，見 extract_features.py。
#   - frac_bulge_gt2mm / frac_bulge_gt4mm：局部突出比例，區分「局部突出」與
#     「瀰漫膨出」兩種不同形態。
#   - ivd_label / is_l5s1：椎間盤層級（顯式特徵）。v4 的傾斜角校正移除了
#     disc_height_mm 原本透過「層級代理」繞進來的假訊號（見 README），但層級本身
#     跟突出的關聯（L5/S1 突出比例 27.3% vs 其他層級 13.9%）可能是真實的解剖學
#     關聯，不是測量偏誤——與其讓模型透過有偏誤的量測間接學到它，不如直接把層級
#     當作一個誠實的特徵餵給模型。is_l5s1 另外用二元旗標凸顯「L5/S1 風險明顯較高、
#     其他層級彼此接近」這個非線性模式，而不是假設風險隨層級數字線性變化。
FEATURE_COLS = [
    "disc_height_mm",
    "max_bulge_mm",
    "mean_bulge_mm",
    "bulge_normalized",
    "asymmetry_mm",
    "ap_depth_mm",
    "canal_encroach_frac",
    "mean_disc_ap_extent_mm",
    "max_canal_encroach_mm",
    "mean_canal_encroach_mm",
    "frac_bulge_gt2mm",
    "frac_bulge_gt4mm",
    "ivd_label",
    "is_l5s1",
]


def sens_spec(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    return sens, spec, ppv, (tn, fp, fn, tp)


def main(features_csv, report_txt):
    df = pd.read_csv(features_csv)
    df["is_l5s1"] = (df["ivd_label"] == 1).astype(int)
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    y = df["disc_herniation"].to_numpy()
    groups = df["patient"].to_numpy()
    X = df[FEATURE_COLS].to_numpy()

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("=== Dataset ===")
    log(f"Total disc-level rows usable for classification: {len(df)}")
    log(f"Positive (herniation=1): {int(y.sum())}  Negative: {int((1 - y).sum())}")
    log(f"Prevalence: {y.mean():.3%}")
    log("")

    # --- Rule-based baseline: flag as herniated if canal encroachment OR
    # bulge_normalized exceeds an empirically chosen threshold.
    log("=== Rule-based threshold baseline ===")
    rule_pred = ((df["canal_encroach_frac"] > 0) | (df["bulge_normalized"] > 1.0)).astype(int).to_numpy()
    sens, spec, ppv, cm = sens_spec(y, rule_pred)
    acc = accuracy_score(y, rule_pred)
    log("Rule: canal_encroach_frac > 0  OR  bulge_normalized > 1.0")
    log(f"Accuracy={acc:.3f}  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}")
    log(f"Confusion (tn,fp,fn,tp) = {cm}")
    log("")

    # --- Shared GroupKFold cross-validation driver for both models below.
    # Scaling only matters for logistic regression (distance/coefficient-based);
    # RandomForest is scale-invariant so it is run on the raw feature values.
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)

    def cross_validate(make_clf, needs_scaling):
        all_y_true, all_y_pred, all_y_prob = [], [], []
        fold_aucs = []
        for tr_idx, te_idx in gkf.split(X, y, groups):
            X_tr, X_te = X[tr_idx], X[te_idx]
            if needs_scaling:
                scaler = StandardScaler().fit(X_tr)
                X_tr, X_te = scaler.transform(X_tr), scaler.transform(X_te)
            clf = make_clf()
            clf.fit(X_tr, y[tr_idx])
            prob = clf.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            all_y_true.append(y[te_idx])
            all_y_pred.append(pred)
            all_y_prob.append(prob)
            if len(np.unique(y[te_idx])) > 1:
                fold_aucs.append(roc_auc_score(y[te_idx], prob))
        return (
            np.concatenate(all_y_true),
            np.concatenate(all_y_pred),
            np.concatenate(all_y_prob),
            fold_aucs,
        )

    # --- Logistic regression, 5-fold GroupKFold cross-validation ---
    log("=== Logistic regression (5-fold GroupKFold by patient) ===")
    y_true, y_pred, y_prob, fold_aucs = cross_validate(
        lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), needs_scaling=True
    )
    sens, spec, ppv, cm = sens_spec(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    log(f"Pooled across {n_splits} folds, class_weight='balanced', threshold=0.5")
    log(f"Accuracy={acc:.3f}  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}  AUC={auc:.3f}")
    log(f"Per-fold AUC: {[round(a, 3) for a in fold_aucs]}")
    log(f"Confusion (tn,fp,fn,tp) = {cm}")
    log("")

    # Fit on full data once more just to report feature coefficients
    # (for interpretability only - not used for the CV metrics above).
    scaler_full = StandardScaler().fit(X)
    clf_full = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf_full.fit(scaler_full.transform(X), y)
    log("=== Feature coefficients (fit on all data, standardized features) ===")
    for name, coef in sorted(zip(FEATURE_COLS, clf_full.coef_[0]), key=lambda t: -abs(t[1])):
        log(f"  {name:28s} {coef:+.3f}")
    log("")

    # --- RandomForest, same GroupKFold split, for comparison (README 延伸
    # 建議#4：嘗試更合適的模型；樹模型可以捕捉特徵間的非線性交互作用，且不需要
    # 標準化／不受共線特徵互相抵銷係數的影響，跟上面 logistic regression 的線性
    # 假設是互補的對照，不是用來取代它)。
    log("=== RandomForest (5-fold GroupKFold by patient, same splits) ===")
    y_true, y_pred, y_prob, fold_aucs = cross_validate(
        lambda: RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=5,
            class_weight="balanced", random_state=0,
        ),
        needs_scaling=False,
    )
    sens, spec, ppv, cm = sens_spec(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    log("n_estimators=300, max_depth=4, min_samples_leaf=5, class_weight='balanced', threshold=0.5")
    log(f"Accuracy={acc:.3f}  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}  AUC={auc:.3f}")
    log(f"Per-fold AUC: {[round(a, 3) for a in fold_aucs]}")
    log(f"Confusion (tn,fp,fn,tp) = {cm}")
    log("")

    rf_full = RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=5,
        class_weight="balanced", random_state=0,
    )
    rf_full.fit(X, y)
    log("=== Feature importances (fit on all data) ===")
    for name, imp in sorted(zip(FEATURE_COLS, rf_full.feature_importances_), key=lambda t: -t[1]):
        log(f"  {name:28s} {imp:.3f}")

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
