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
GEOMETRY_FEATURE_COLS = [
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

# v6：椎間盤訊號強度特徵（需要原始 MRI 影像，見 extract_features.py 的
# compute_signal_features／README「椎間盤訊號強度特徵」一節）。T2 訊號下降／
# 不均勻是退化椎間盤的經典影像依據，跟純幾何特徵是互補、不是取代關係，所以
# 用獨立的清單，方便做消融實驗（有/沒有這組特徵分開跑一次）而不是直接混進
# GEOMETRY_FEATURE_COLS。
SIGNAL_FEATURE_COLS = [
    "disc_signal_ratio_to_csf",
    "disc_signal_diff_from_csf",
    "disc_signal_cv",
]

FEATURE_COLS = GEOMETRY_FEATURE_COLS + SIGNAL_FEATURE_COLS


def sens_spec(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    ppv = tp / (tp + fp) if (tp + fp) else float("nan")
    return sens, spec, ppv, (tn, fp, fn, tp)


def clinical_metrics_line(sens, spec, cm):
    """v6：把 sensitivity／specificity 換算成臨床上實際會用來判斷「這個工具有沒有
    篩檢價值」的指標，不是只看 AUC（見 README「換成臨床語言」一節）：
        NPV（陰性預測值）：預測「沒有突出」時，真的沒有突出的機率——篩檢工具真正
            有用的地方通常是「排除」，NPV 高代表可以放心排除,不用每個人都做進一步
            影像判讀。
        LR+／LR-（似然比）：跟醫師熟悉的 pre-test/post-test probability 換算方式
            直接對應，比單一 AUC 數字更容易判斷「這個陽性/陰性結果到底有多大意義」。
    sens=0 或 1、spec=0 或 1 時 LR 會變成 0 或無限大，這裡不特別處理成 NaN，照實
    呈現（代表樣本極端的邊界狀況，掩蓋掉反而不誠實）。
    """
    tn, fp, fn, tp = cm
    npv = tn / (tn + fn) if (tn + fn) else float("nan")
    lr_pos = sens / (1 - spec) if spec < 1 else float("inf")
    lr_neg = (1 - sens) / spec if spec > 0 else float("inf")
    return f"NPV={npv:.3f}  LR+={lr_pos:.2f}  LR-={lr_neg:.2f}"


def main(features_csv, report_txt):
    df = pd.read_csv(features_csv)
    df["is_l5s1"] = (df["ivd_label"] == 1).astype(int)
    df = df.dropna(subset=FEATURE_COLS).reset_index(drop=True)
    y = df["disc_herniation"].to_numpy()
    groups = df["patient"].to_numpy()
    X = df[FEATURE_COLS].to_numpy()
    X_geom = df[GEOMETRY_FEATURE_COLS].to_numpy()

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

    def cross_validate(X_this, make_clf, needs_scaling):
        all_y_true, all_y_pred, all_y_prob = [], [], []
        fold_aucs = []
        for tr_idx, te_idx in gkf.split(X_this, y, groups):
            X_tr, X_te = X_this[tr_idx], X_this[te_idx]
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

    def run_lr_rf(X_this, feature_cols, tag):
        log(f"=== Logistic regression（{tag}，5-fold GroupKFold by patient） ===")
        y_true, y_pred, y_prob, fold_aucs = cross_validate(
            X_this, lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), needs_scaling=True
        )
        sens, spec, ppv, cm = sens_spec(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        auc_lr = roc_auc_score(y_true, y_prob)
        log(f"Pooled across {n_splits} folds, class_weight='balanced', threshold=0.5")
        log(f"Accuracy={acc:.3f}  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}  AUC={auc_lr:.3f}")
        log(clinical_metrics_line(sens, spec, cm))
        log(f"Per-fold AUC: {[round(a, 3) for a in fold_aucs]}")
        log(f"Confusion (tn,fp,fn,tp) = {cm}")
        log("")

        scaler_full = StandardScaler().fit(X_this)
        clf_full = LogisticRegression(max_iter=2000, class_weight="balanced")
        clf_full.fit(scaler_full.transform(X_this), y)
        log(f"=== Feature coefficients（{tag}，fit on all data, standardized features） ===")
        for name, coef in sorted(zip(feature_cols, clf_full.coef_[0]), key=lambda t: -abs(t[1])):
            log(f"  {name:28s} {coef:+.3f}")
        log("")

        log(f"=== RandomForest（{tag}，5-fold GroupKFold by patient, same splits） ===")
        y_true, y_pred, y_prob, fold_aucs = cross_validate(
            X_this,
            lambda: RandomForestClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=0,
            ),
            needs_scaling=False,
        )
        sens, spec, ppv, cm = sens_spec(y_true, y_pred)
        acc = accuracy_score(y_true, y_pred)
        auc_rf = roc_auc_score(y_true, y_prob)
        log("n_estimators=300, max_depth=4, min_samples_leaf=5, class_weight='balanced', threshold=0.5")
        log(f"Accuracy={acc:.3f}  Sensitivity={sens:.3f}  Specificity={spec:.3f}  PPV={ppv:.3f}  AUC={auc_rf:.3f}")
        log(clinical_metrics_line(sens, spec, cm))
        log(f"Per-fold AUC: {[round(a, 3) for a in fold_aucs]}")
        log(f"Confusion (tn,fp,fn,tp) = {cm}")
        log("")

        rf_full = RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=5,
            class_weight="balanced", random_state=0,
        )
        rf_full.fit(X_this, y)
        log(f"=== Feature importances（{tag}，fit on all data） ===")
        for name, imp in sorted(zip(feature_cols, rf_full.feature_importances_), key=lambda t: -t[1]):
            log(f"  {name:28s} {imp:.3f}")
        log("")
        return auc_lr, auc_rf

    # --- 消融實驗：先跑「只用幾何特徵」（跟 v5 完全一樣的特徵集，當 baseline），
    # 再跑「幾何＋訊號強度特徵」（v6），兩者用完全相同的 train/test 切分（同一個
    # GroupKFold 物件、同一批資料列），才能把 AUC 的差異乾淨地歸因到新特徵，而不是
    # 偶然的切分差異。
    log("########## 消融 baseline：只用幾何特徵（跟 v5 相同特徵集） ##########")
    log("")
    auc_lr_geom, auc_rf_geom = run_lr_rf(X_geom, GEOMETRY_FEATURE_COLS, "僅幾何特徵，消融 baseline")

    log("########## v6：幾何＋訊號強度特徵 ##########")
    log("")
    auc_lr_full, auc_rf_full = run_lr_rf(X, FEATURE_COLS, "幾何＋訊號強度特徵，v6")

    log("=== 消融結論：加入訊號強度特徵前後的 AUC 變化 ===")
    log(f"Logistic Regression：{auc_lr_geom:.3f} → {auc_lr_full:.3f}（Δ{auc_lr_full - auc_lr_geom:+.3f}）")
    log(f"RandomForest        ：{auc_rf_geom:.3f} → {auc_rf_full:.3f}（Δ{auc_rf_full - auc_rf_geom:+.3f}）")

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
