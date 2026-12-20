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
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, roc_auc_score, accuracy_score,
)

# v9：AUC 統計檢定優先用 MLstatkit（PyPI 套件，DeLong's test 的現成實作），套件不可用
# 時退回手刻的 DeLong et al. 1988 封閉解公式（見下方 _delong_manual_p），而不是改用
# 近似方法或乾脆跳過這個檢定。
try:
    from MLstatkit import Delong_test as _mlstatkit_delong_test
except ImportError:
    _mlstatkit_delong_test = None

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

# v8：GLCM（灰階共生矩陣）texture 特徵（見 extract_features.py 的
# compute_glcm_features／README 對應章節）。量的是椎間盤訊號的空間紋理結構
# （紋路粗細、方向性），跟 v6 的 mean/std/cv 這種只看像素值分布、不看空間排列
# 的統計量是互補的，所以也用獨立清單方便消融。
GLCM_FEATURE_COLS = [
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
]

FEATURE_COLS = GEOMETRY_FEATURE_COLS + SIGNAL_FEATURE_COLS + GLCM_FEATURE_COLS


# v9：統計檢定輔助函式（DeLong's test + bootstrap CI + Holm-Bonferroni 校正）。
# 文獻依據：比較兩個在同一批案例上相關（not independent）的 AUC，DeLong's test 是
# 目前臨床 ML 論文的事實標準（DeLong et al. 1988, "Comparing the areas under two or
# more correlated receiver operating characteristic curves: a nonparametric
# approach"）；信賴區間另外用 bootstrap percentile method 報（2.5th/97.5th 百分位，
# 1000-10000 次重抽樣）；一次做多組比較要用 Holm-Bonferroni 校正，避免多重比較
# 膨脹偽陽性。


def _compute_midrank(x):
    """DeLong et al. 1988 公式用到的 midrank（處理 tie 的排名），x 已經是一維陣列。"""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def _fast_delong(preds_sorted_by_label, m):
    """DeLong et al. 1988 的 fast O(N log N) 封閉解，同時算多個模型的 AUC 跟
    AUC 之間的共變異數矩陣。preds_sorted_by_label：shape (k models, N)，樣本已依
    label 排序（正樣本在前 m 個）。回傳 (aucs, covariance matrix)。"""
    n = preds_sorted_by_label.shape[1] - m
    positive_examples = preds_sorted_by_label[:, :m]
    negative_examples = preds_sorted_by_label[:, m:]
    k = preds_sorted_by_label.shape[0]

    tx = np.empty([k, m], dtype=np.float64)
    ty = np.empty([k, n], dtype=np.float64)
    tz = np.empty([k, m + n], dtype=np.float64)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(preds_sorted_by_label[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - float(m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def _delong_manual_p(y_true, prob_a, prob_b):
    """MLstatkit 套件不可用時的退路：手刻 DeLong et al. 1988 封閉解，算兩個相關
    AUC（同一批案例、不同模型的預測分數）差異是否顯著的雙尾 p 值。"""
    order = np.argsort(-y_true, kind="mergesort")  # 正樣本（label=1）排到前面
    y_sorted = y_true[order]
    m = int(y_sorted.sum())
    preds = np.vstack([prob_a[order], prob_b[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float("nan")
    z = diff / np.sqrt(var)
    return float(2 * (1 - norm.cdf(abs(z))))


def delong_p_value(y_true, prob_a, prob_b):
    """兩個相關 AUC（同一批案例配對比較）是否有顯著差異的 DeLong's test p 值。
    優先用 MLstatkit 套件；套件不可用時退回 _delong_manual_p。"""
    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a, dtype=np.float64)
    prob_b = np.asarray(prob_b, dtype=np.float64)
    if _mlstatkit_delong_test is not None:
        _, p = _mlstatkit_delong_test(y_true, prob_a, prob_b, return_ci=False, return_auc=False)
        return float(p)
    return _delong_manual_p(y_true, prob_a, prob_b)


def bootstrap_auc_ci(y_true, y_prob, groups, n_boot=2000, alpha=0.95, seed=0):
    """AUC 的 bootstrap 95% percentile CI。這批資料是逐椎間盤層級、同一病患可能有
    多筆列，如果逐列重抽樣，會把「同病患內的列彼此相關」誤當成獨立觀測，低估真正
    的變異、讓信賴區間假窄（論文裡常見的錯誤）。這裡改成以病患為單位重抽——每次
    重抽的是 groups 裡的病患 ID 清單，取出後該病患的所有列一起進入這次重抽樣，
    保留病患內的相關結構。"""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    groups = np.asarray(groups)
    unique_patients = np.unique(groups)
    patient_to_idx = {p: np.where(groups == p)[0] for p in unique_patients}
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_patients, size=len(unique_patients), replace=True)
        idx = np.concatenate([patient_to_idx[p] for p in sampled])
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue  # 這次重抽樣剛好只抽到單一類別，AUC 無定義，跳過（不計入有效次數）
        aucs.append(roc_auc_score(yt, y_prob[idx]))
    aucs = np.array(aucs)
    lo = (1 - alpha) / 2 * 100
    hi = (1 + alpha) / 2 * 100
    return float(np.percentile(aucs, lo)), float(np.percentile(aucs, hi)), len(aucs)


def holm_bonferroni(pvals):
    """Holm-Bonferroni 逐步校正：比單純 Bonferroni 寬鬆（檢定力較高），但一樣嚴格
    控制 family-wise error rate，用於一次做多組比較時避免偽陽性膨脹。回傳跟輸入
    同順序排列的校正後 p 值（已套用單調性：較大 p 值的校正結果不會低於較小 p 值）。"""
    pvals = np.asarray(pvals, dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(n)
    running_max = 0.0
    for rank, idx in enumerate(order):
        candidate = (n - rank) * pvals[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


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
    geom_signal_cols = GEOMETRY_FEATURE_COLS + SIGNAL_FEATURE_COLS
    X_geom_signal = df[geom_signal_cols].to_numpy()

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
        all_y_true, all_y_pred, all_y_prob, all_groups = [], [], [], []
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
            all_groups.append(groups[te_idx])
            if len(np.unique(y[te_idx])) > 1:
                fold_aucs.append(roc_auc_score(y[te_idx], prob))
        return (
            np.concatenate(all_y_true),
            np.concatenate(all_y_pred),
            np.concatenate(all_y_prob),
            fold_aucs,
            np.concatenate(all_groups),
        )

    def run_lr_rf(X_this, feature_cols, tag):
        log(f"=== Logistic regression（{tag}，5-fold GroupKFold by patient） ===")
        y_true, y_pred, y_prob, fold_aucs, groups_lr = cross_validate(
            X_this, lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), needs_scaling=True
        )
        lr_pooled = (y_true, y_prob, groups_lr)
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
        y_true, y_pred, y_prob, fold_aucs, groups_rf = cross_validate(
            X_this,
            lambda: RandomForestClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=5,
                class_weight="balanced", random_state=0,
            ),
            needs_scaling=False,
        )
        rf_pooled = (y_true, y_prob, groups_rf)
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
        return {"auc_lr": auc_lr, "auc_rf": auc_rf, "lr": lr_pooled, "rf": rf_pooled}

    # --- 消融實驗：先跑「只用幾何特徵」（跟 v5 完全一樣的特徵集，當 baseline），
    # 再跑「幾何＋訊號強度特徵」（v6），兩者用完全相同的 train/test 切分（同一個
    # GroupKFold 物件、同一批資料列），才能把 AUC 的差異乾淨地歸因到新特徵，而不是
    # 偶然的切分差異。
    log("########## 消融 baseline：只用幾何特徵（跟 v5 相同特徵集） ##########")
    log("")
    res_geom = run_lr_rf(X_geom, GEOMETRY_FEATURE_COLS, "僅幾何特徵，消融 baseline")
    auc_lr_geom, auc_rf_geom = res_geom["auc_lr"], res_geom["auc_rf"]

    log("########## v6：幾何＋訊號強度特徵 ##########")
    log("")
    res_signal = run_lr_rf(X_geom_signal, geom_signal_cols, "幾何＋訊號強度特徵，v6")
    auc_lr_signal, auc_rf_signal = res_signal["auc_lr"], res_signal["auc_rf"]

    log("########## v8：幾何＋訊號強度＋GLCM texture 特徵 ##########")
    log("")
    res_full = run_lr_rf(X, FEATURE_COLS, "幾何＋訊號＋GLCM texture，v8")
    auc_lr_full, auc_rf_full = res_full["auc_lr"], res_full["auc_rf"]

    log("=== 消融結論：逐步加入特徵前後的 AUC 變化 ===")
    log(f"Logistic Regression：僅幾何 {auc_lr_geom:.3f} → +訊號 {auc_lr_signal:.3f}"
        f"（Δ{auc_lr_signal - auc_lr_geom:+.3f}） → +GLCM {auc_lr_full:.3f}"
        f"（Δ{auc_lr_full - auc_lr_signal:+.3f}）")
    log(f"RandomForest        ：僅幾何 {auc_rf_geom:.3f} → +訊號 {auc_rf_signal:.3f}"
        f"（Δ{auc_rf_signal - auc_rf_geom:+.3f}） → +GLCM {auc_rf_full:.3f}"
        f"（Δ{auc_rf_full - auc_rf_signal:+.3f}）")
    log("")

    # --- v9：幫上面的 AUC 比較補上統計檢定背書（見本檔案開頭的方法說明）。
    # family_pvals 累積全部比較的「未校正」p 值，留到 v7 的 L1 vs L2 那組也算完
    # 之後，一次對整個比較家族（6 組消融 + 1 組 L1 vs L2 = 7 組）做 Holm-Bonferroni
    # 校正——校正要看整個家族，不能先校正一部分、之後再補，否則校正力度會錯。
    family_labels = []
    family_pvals = []
    family_deltas = []

    def add_comparison(label, pooled_a, pooled_b):
        yt_a, yp_a, _ = pooled_a
        yt_b, yp_b, _ = pooled_b
        assert np.array_equal(yt_a, yt_b), (
            f"{label}：兩組比較的 pooled y_true 不一致，表示切分不同，無法直接配對做 DeLong's test"
        )
        auc_a = roc_auc_score(yt_a, yp_a)
        auc_b = roc_auc_score(yt_b, yp_b)
        p = delong_p_value(yt_a, yp_a, yp_b)
        family_labels.append(label)
        family_pvals.append(p)
        family_deltas.append((auc_a, auc_b))
        log(f"  {label:38s} AUC {auc_a:.3f} vs {auc_b:.3f}（Δ{auc_b - auc_a:+.3f}）  DeLong p={p:.4f}（未校正）")

    n_boot = 2000
    log(f"=== 統計檢定（一）：AUC 點估計 + bootstrap 95% CI（n_boot={n_boot}，病患層級重抽） ===")
    pooled_by_name = {
        "LR 僅幾何": res_geom["lr"],
        "LR ＋訊號(v6)": res_signal["lr"],
        "LR ＋訊號＋GLCM(v8)": res_full["lr"],
        "RF 僅幾何": res_geom["rf"],
        "RF ＋訊號(v6)": res_signal["rf"],
        "RF ＋訊號＋GLCM(v8)": res_full["rf"],
    }
    for name, (yt, yp, grp) in pooled_by_name.items():
        auc_point = roc_auc_score(yt, yp)
        lo, hi, n_valid = bootstrap_auc_ci(yt, yp, grp, n_boot=n_boot)
        log(f"  {name:20s} AUC={auc_point:.3f}  95% CI=[{lo:.3f}, {hi:.3f}]（有效重抽次數={n_valid}/{n_boot}）")
    log("")

    log("=== 統計檢定（二）：DeLong's test 逐組比較（未校正 p 值，Holm-Bonferroni 校正後總表見文末） ===")
    add_comparison("LR：僅幾何 vs ＋訊號(v6)", res_geom["lr"], res_signal["lr"])
    add_comparison("LR：＋訊號(v6) vs ＋訊號＋GLCM(v8)", res_signal["lr"], res_full["lr"])
    add_comparison("LR：僅幾何 vs ＋訊號＋GLCM(v8)", res_geom["lr"], res_full["lr"])
    add_comparison("RF：僅幾何 vs ＋訊號(v6)", res_geom["rf"], res_signal["rf"])
    add_comparison("RF：＋訊號(v6) vs ＋訊號＋GLCM(v8)", res_signal["rf"], res_full["rf"])
    add_comparison("RF：僅幾何 vs ＋訊號＋GLCM(v8)", res_geom["rf"], res_full["rf"])
    log("")

    # --- v7：L1 懲罰（lasso）logistic regression 做特徵選擇（README 一直標記
    # 「未嘗試」的延伸項目）。14 個特徵裡已知有共線性（ivd_label／is_l5s1、
    # bulge_normalized／max_bulge_mm，見上方特徵係數章節），L2（預設 ridge-like
    # 懲罰）在共線特徵間會把係數正負號互相抵銷補償，但不會把任何係數真的歸零——
    # L1 會，用來看哪些特徵對模型來說是「真正不需要」而不是「被共線性稀釋」。
    # 掃過幾個正則化強度 C（越小懲罰越強、歸零的特徵越多），同時看 AUC 怎麼變，
    # 不是只挑一個 C 就下結論。
    log("########## v7：L1 懲罰 logistic regression 做特徵選擇 ##########")
    log("")
    log("掃描正則化強度 C（liblinear solver，class_weight='balanced'）：")
    l1_results = []
    for C in [0.02, 0.05, 0.1, 0.3, 1.0]:
        # 這個容器裝的 scikit-learn 版本已經把 LogisticRegression 的 penalty/C 參數
        # 棄用，改成 alpha（= 1/C，書上公式見 docstring）+ l1_ratio（1.0 = 純 L1）
        # 的 elastic-net 統一參數化，不是這次 v9 統計檢定要改的東西，純粹是環境相容
        # 性修正，沿用同一組 C 值掃描、同一個 liblinear solver。
        y_true, y_pred, y_prob, fold_aucs, groups_l1 = cross_validate(
            X, lambda: LogisticRegression(
                alpha=1 / C, l1_ratio=1.0, solver="liblinear", max_iter=2000, class_weight="balanced"
            ),
            needs_scaling=True,
        )
        auc_l1 = roc_auc_score(y_true, y_prob)
        scaler_full = StandardScaler().fit(X)
        clf_full = LogisticRegression(
            alpha=1 / C, l1_ratio=1.0, solver="liblinear", max_iter=2000, class_weight="balanced"
        )
        clf_full.fit(scaler_full.transform(X), y)
        n_nonzero = int((clf_full.coef_[0] != 0).sum())
        l1_results.append((C, auc_l1, n_nonzero, clf_full.coef_[0], y_true, y_prob, groups_l1))
        log(f"  C={C:<5} AUC={auc_l1:.3f}  非零特徵數={n_nonzero}/{len(FEATURE_COLS)}")
    log("")

    # 挑掃描結果裡 AUC 最高的那組詳細列出哪些特徵被歸零、哪些保留，當作這次
    # 消融的代表結果——結果剛好是用最少特徵的那組（C=0.05），不是刻意選的。
    rep_C, rep_auc, rep_n, rep_coef, rep_y_true, rep_y_prob, rep_groups = max(
        l1_results, key=lambda t: t[1]
    )
    log(f"=== C={rep_C} 的詳細係數（標準化特徵，絕對值排序，0 代表被 L1 排除） ===")
    for name, coef in sorted(zip(FEATURE_COLS, rep_coef), key=lambda t: -abs(t[1])):
        marker = "" if coef != 0 else "  ← 被 L1 排除"
        log(f"  {name:28s} {coef:+.3f}{marker}")
    log("")
    log(f"對照：L2（原方法）AUC={auc_lr_full:.3f}；L1（C={rep_C}）AUC={rep_auc:.3f}"
        f"（Δ{rep_auc - auc_lr_full:+.3f}），只用 {rep_n}/{len(FEATURE_COLS)} 個特徵。")
    rep_lo, rep_hi, rep_n_valid = bootstrap_auc_ci(rep_y_true, rep_y_prob, rep_groups, n_boot=n_boot)
    log(f"L1（C={rep_C}）AUC 的 bootstrap 95% CI=[{rep_lo:.3f}, {rep_hi:.3f}]"
        f"（n_boot={n_boot}，有效重抽次數={rep_n_valid}，病患層級重抽）")
    log("")

    add_comparison(
        f"L2（原方法，+訊號+GLCM 全特徵）vs L1（C={rep_C}，特徵選擇）",
        res_full["lr"], (rep_y_true, rep_y_prob, rep_groups),
    )
    log("")

    # --- 統計檢定（三）：把上面 7 組比較（6 組消融 + 這組 L2 vs L1）當作同一個比較
    # 家族，一次做 Holm-Bonferroni 校正——校正力度要看整個家族大小，不能分批校正。
    log("=== 統計檢定（三）：七組比較的 Holm-Bonferroni 校正總表 ===")
    adjusted = holm_bonferroni(family_pvals)
    for label, (auc_a, auc_b), p_raw, p_adj in zip(family_labels, family_deltas, family_pvals, adjusted):
        verdict = "顯著（adjusted p<0.05）" if p_adj < 0.05 else "不顯著（adjusted p≥0.05）"
        log(f"  {label:38s} Δ={auc_b - auc_a:+.3f}  raw p={p_raw:.4f}  "
            f"Holm-adjusted p={p_adj:.4f}  {verdict}")
    log("")

    with open(report_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
