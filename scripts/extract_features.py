"""Extract simple geometric features for each intervertebral disc (IVD) level
from SPIDER segmentation masks, to be used for a lightweight (non-deep-learning)
disc herniation screening method.

Mask label convention (per SPIDER dataset documentation):
    0         = background
    1-25      = vertebrae, numbered from the bottom (L5 = 1, L4 = 2, ...)
    100       = spinal canal
    101-125   = partially visible vertebrae
    201-225   = intervertebral discs, numbered from the bottom (L5/S1 = 201, ...)

Array axes after SimpleITK GetArrayFromImage(): arr[z, y, x]
    z: superior(+) <-> inferior(-)   (craniocaudal)
    y: posterior(+) <-> anterior(-)  (anteroposterior)
    x: left(+) <-> right(-)          (left-right / sagittal slice index)
(This follows the standard DICOM/ITK LPS convention for an identity direction
matrix, which is what every file in this dataset uses.)

Vertebral body vs. posterior-element separation
-------------------------------------------------
Each sagittal slice (fixed x, 2D plane over z,y) is a real anatomical image
plane. Within such a slice, the vertebral body and the posterior elements
(pedicle/lamina/spinous process) are usually two SEPARATE connected
components of the "vertebra" label, because the spinal canal sits between
them. We run 2D connected-component labeling (8-connectivity) per sagittal
slice and classify each component as "body" (anterior) or "posterior
element" by majority vote of its pixels against the spinal canal's local
y-position at the matching z rows. Known failure mode: on slices that pass
through the pedicle, body and posterior elements are physically fused into
one component; our majority-vote still assigns the whole fused blob to one
class, which can bias the body's posterior border slightly more posterior
than the true cortical margin on those particular slices (documented as a
limitation in the README, not hidden).

Usage:
    python extract_features.py <masks_dir> <overview_csv> <gradings_csv> <output_csv> [images_dir]

images_dir 是可選的第 5 個參數（v6 新增）：給定時會額外計算椎間盤訊號強度特徵
（見 compute_signal_features），省略時完全不受影響，維持 v1-v5 只用遮罩幾何的行為。
"""
import sys
import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


VERTEBRA_LABELS = set(range(1, 26)) | set(range(101, 126))
DISC_LABEL_BASE = 200
CC_STRUCTURE = np.ones((3, 3))  # 8-connectivity for 2D connected components


MAX_SAGITTAL_SLICE_COUNT = 200  # see is_sagittal_multislice() docstring


def is_sagittal_multislice(path: Path) -> bool:
    """Check that this .mha file actually has the geometry this pipeline
    assumes: a 2D multi-slice sagittal stack, i.e. few (sparse) slices along
    the left-right axis (ITK size[0]) and a much larger in-plane extent.

    Discovered during development: not every file in this dataset is such a
    stack. Some "_t1"/"_t2" files are actually axial reformats with a square
    512x512 in-plane FOV and only ~17-25 slices along the superior-inferior
    axis instead (e.g. patient 161's t2 series: ITK size (512, 512, 19)), and
    every "_t2_SPACE"/"_t1_SPACE" file is a near-isotropic 3D acquisition
    with size[0]=512 as well. Running the sagittal-slice-by-slice geometric
    logic on these produces meaningless results (this is what caused the
    disc_height_mm outlier such as patient 161 level 1's ~60mm "height" -
    not simple noise, but a genuine orientation mismatch that a median
    instead of max/min over z does NOT fix). Across the whole dataset,
    ITK size[0] is cleanly bimodal (<=144 for real sagittal stacks, 512 for
    these atypical files), so a threshold of 200 separates them with no
    ambiguous cases.
    """
    img = sitk.ReadImage(str(path))
    return img.GetSize()[0] < MAX_SAGITTAL_SLICE_COUNT


def pick_file_for_patient(masks_dir: Path, patient_id: str):
    """Prefer t2, then t1, then t2_SPACE, skipping any candidate whose
    geometry is not a standard sagittal multi-slice stack (see
    is_sagittal_multislice). A patient with no sequence passing this check
    is reported as excluded rather than silently processed with
    geometrically-invalid assumptions."""
    for suffix in ("t2", "t1", "t2_SPACE", "t1_SPACE"):
        candidate = masks_dir / f"{patient_id}_{suffix}.mha"
        if candidate.exists() and is_sagittal_multislice(candidate):
            return candidate, suffix
    return None, None


def load_mask_array(path: Path):
    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img)  # (z, y, x)
    sx, sy, sz = img.GetSpacing()  # spacing in (x, y, z) order
    return arr, (sz, sy, sx)  # return spacing matching array axis order (z,y,x)


def _classify_components_as_body(labeled, n_components, canal_slice2d):
    """labeled: 2D int array (z,y) of connected-component ids (0 = background).
    canal_slice2d: 2D boolean array (z,y) for the spinal canal in the same slice.
    Returns the set of component ids classified as vertebral BODY (anterior to
    the canal), using a per-component majority vote against the canal's local
    y-position at each component pixel's own z row."""
    n_z = labeled.shape[0]
    canal_y_per_z = np.full(n_z, np.nan)
    for z in range(n_z):
        ys = np.where(canal_slice2d[z])[0]
        if ys.size:
            canal_y_per_z[z] = ys.mean()
    valid_canal = ~np.isnan(canal_y_per_z)
    canal_overall_mean = canal_y_per_z[valid_canal].mean() if valid_canal.any() else None

    body_components = set()
    comp_mean_y = {}
    for comp_id in range(1, n_components + 1):
        zz, yy = np.where(labeled == comp_id)
        comp_mean_y[comp_id] = yy.mean()
        local_canal = canal_y_per_z[zz]
        has_local = ~np.isnan(local_canal)
        # Require at least 3 pixels AND 30% local canal coverage before
        # trusting the local (per-z) canal reference; below that, fall back
        # to the slice-wide canal mean instead (next branch). Thresholds are
        # a hand-picked heuristic, not tuned against ground truth.
        if has_local.sum() >= max(3, int(0.3 * len(zz))):
            is_body = (yy[has_local] < local_canal[has_local]).mean() >= 0.5
        elif canal_overall_mean is not None:
            is_body = yy.mean() < canal_overall_mean
        else:
            is_body = True  # no canal reference anywhere in this slice
        if is_body:
            body_components.add(comp_id)

    if not body_components and comp_mean_y:
        # Degenerate case (e.g. canal mask entirely absent in this slice):
        # fall back to the single most-anterior component.
        body_components = {min(comp_mean_y, key=comp_mean_y.get)}
    return body_components


def compute_vertebral_body_border_maps(arr):
    """Compute, once per volume, 2D maps (z, x) of the vertebral BODY's
    posterior-most and anterior-most y index, using per-sagittal-slice (fixed
    x) connected-component analysis to separate body from posterior elements.
    Returns (body_post_y, body_ant_y), both shape (n_z, n_x), np.nan where
    no vertebral body voxel could be classified."""
    n_z, n_y, n_x = arr.shape
    vert_mask = np.isin(arr, list(VERTEBRA_LABELS))
    canal_mask = arr == 100

    body_post_y = np.full((n_z, n_x), np.nan)
    body_ant_y = np.full((n_z, n_x), np.nan)

    for x in range(n_x):
        vert_slice2d = vert_mask[:, :, x]  # (z, y)
        if not vert_slice2d.any():
            continue
        canal_slice2d = canal_mask[:, :, x]
        labeled, n_components = ndimage.label(vert_slice2d, structure=CC_STRUCTURE)
        if n_components == 0:
            continue
        body_components = _classify_components_as_body(labeled, n_components, canal_slice2d)
        body_mask2d = np.isin(labeled, list(body_components))
        for z in range(n_z):
            ys = np.where(body_mask2d[z])[0]
            if ys.size:
                body_post_y[z, x] = ys.max()
                body_ant_y[z, x] = ys.min()

    return body_post_y, body_ant_y


def compute_disc_height_mm_raw_zextent(disc_mask, sz):
    """Disc height (v3, kept only for comparison): median, across sagittal
    (x) columns, of each column's LOCAL z-extent (vertical S-I bounding
    box), using only the largest contiguous run of z within that column.
    This is systematically biased upward at tilted disc levels (see
    compute_disc_true_thickness_mm / README "L5/S1 離群值" discussion):
    a disc plane tilted by angle theta from horizontal has its vertical
    (S-I) extent stretched by roughly 1/cos(theta) relative to its true
    perpendicular thickness."""
    n_x = disc_mask.shape[2]
    heights_vox = []
    for x in range(n_x):
        zs = np.where(disc_mask[:, :, x].any(axis=1))[0]
        if zs.size == 0:
            continue
        gaps = np.where(np.diff(zs) > 1)[0]
        runs = np.split(zs, gaps + 1)
        longest = max(runs, key=len)
        heights_vox.append(longest.max() - longest.min() + 1)
    if not heights_vox:
        return np.nan
    return float(np.median(heights_vox)) * sz


def compute_disc_true_thickness_mm(disc_mask, sy, sz, min_points=6):
    """Disc height (v4): tilt-corrected true thickness.

    A lumbar disc is a thin slab; in a sagittal (z,y) cross-section it shows
    up as an elongated blob whose long axis runs roughly along the disc's
    own plane (tilted by the local lumbosacral/segmental angle, not
    necessarily horizontal) and whose SHORT axis is the disc's true
    thickness, measured perpendicular to its own plane rather than along the
    image's vertical (S-I) axis.

    For each sagittal (x) slice, fit PCA (via eigendecomposition of the
    covariance matrix) to the disc mask's point cloud, in physical mm
    (voxel indices scaled by spacing - the two in-plane axes have different
    voxel spacing, so this step matters). The minor eigenvector gives the
    thickness direction; projecting the points onto it and taking the
    max-min range gives the true thickness for that slice, and the major
    eigenvector's angle relative to the z (S-I) axis gives the local tilt
    angle. Returns (median true thickness in mm, median tilt angle in
    degrees) across the slices with enough points for a stable fit.
    """
    n_x = disc_mask.shape[2]
    thickness_vals = []
    tilt_angles_deg = []
    for x in range(n_x):
        zz, yy = np.where(disc_mask[:, :, x])
        if zz.size < min_points:
            continue
        pts = np.stack([zz * sz, yy * sy], axis=1)  # physical mm: (z_mm, y_mm)
        pts = pts - pts.mean(axis=0)
        cov = np.cov(pts.T)
        eigvals, eigvecs = np.linalg.eigh(cov)  # ascending eigenvalues
        minor_axis = eigvecs[:, 0]
        major_axis = eigvecs[:, 1]
        proj_minor = pts @ minor_axis
        thickness_vals.append(proj_minor.max() - proj_minor.min())
        # Angle between the major axis and the z (S-I) axis: ~90 deg when the
        # disc plane is close to horizontal/untilted (major axis mostly in y),
        # smaller as the plane tilts toward vertical (major axis gains a z
        # component) - this is the convention used throughout the README
        # ("smaller angle = more tilted").
        tilt_angles_deg.append(np.degrees(np.arctan2(abs(major_axis[1]), abs(major_axis[0]))))
    if not thickness_vals:
        return np.nan, np.nan
    return float(np.median(thickness_vals)), float(np.median(tilt_angles_deg))


def compute_signal_features(image_arr, disc_mask, canal_mask):
    """v6：椎間盤訊號強度特徵（需要原始 MRI 影像，見 README「椎間盤訊號強度特徵」
    一節）。T2 訊號強度下降／不均勻是退化椎間盤最經典的影像判讀依據之一（跟
    Pfirrmann 分級直接相關），純遮罩幾何完全沒有用到這個資訊。

    不同病人用的序列不同（t2 優先，部分退回 t1／t2_SPACE，見 pick_file_for_patient），
    T1 跟 T2 的訊號對比機轉不同、不同掃描器的灰階尺度也不直接可比，所以不能直接拿
    disc 內的原始灰階值跨病人比較。改用脊椎管（腦脊髓液，CSF，T2 上訊號極高且
    相對穩定）當同一次掃描內的參考值做正規化，這是放射科評估 T2 訊號常用的做法。
    `sequence_used` 已經是既有欄位，可以用來做 t2-only 的敏感度分析，誠實面對這個
    跨序列可比性的限制（見 README）。

    回傳 None 時代表這個切片範圍內脊椎管或椎間盤訊號值太少，無法計算（而不是
    靜默回傳 NaN 混在其他正常數值裡）。"""
    disc_vals = image_arr[disc_mask].astype(np.float64)
    canal_vals = image_arr[canal_mask].astype(np.float64)
    if disc_vals.size < 5 or canal_vals.size < 5:
        return None

    csf_signal = float(np.median(canal_vals))
    disc_mean_signal = float(disc_vals.mean())
    disc_std_signal = float(disc_vals.std())

    return {
        "disc_mean_signal": disc_mean_signal,
        "disc_signal_std": disc_std_signal,
        "disc_signal_cv": disc_std_signal / disc_mean_signal if disc_mean_signal else np.nan,
        "csf_reference_signal": csf_signal,
        "disc_signal_ratio_to_csf": disc_mean_signal / csf_signal if csf_signal else np.nan,
        # 差值（disc - CSF）：檢查過這批影像的灰階值 min/max 在不同病人間呈現一致的
        # -1000/3096 這組邊界（疑似資料集匯出流程誤套用了 CT 式的 rescale slope/
        # intercept 到 MRI 上，不是真正的物理訊號強度，見 README），如果真的是常數
        # 偏移，差值不受影響，比值會被扭曲——兩個都算，差值當作對偏移更穩健的對照。
        "disc_signal_diff_from_csf": disc_mean_signal - csf_signal,
    }


def compute_glcm_features(image_arr, disc_mask, n_levels=16):
    """v8：GLCM（灰階共生矩陣）texture 特徵，比 v6 的平均/標準差/變異係數更細緻地
    描述椎間盤訊號的空間紋理模式（例如纖維環撕裂、髓核不均勻退化在影像上常呈現
    的「紋路變粗、方向性變化」，單看像素值分布的 mean/std/cv 量不到這種空間結構）。

    對每個有椎間盤的矢狀切片（固定 x，(z,y) 平面，見模組開頭「真實解剖影像平面」
    說明）裁出椎間盤的 bounding box，量到 `skimage.feature.graycomatrix`／
    `graycoprops`。已知的簡化（誠實記錄，不是假裝像素級精確）：
    - bounding box 是矩形，會包含少量椎間盤周圍組織，不是逐像素遮罩——
      skimage 的 graycomatrix 不支援任意形狀遮罩，沒有更乾淨的做法。
    - 灰階量化用每個 bounding box 自己的 min-max 正規化到 n_levels 階，不是
      跨病人共用一個固定強度尺度——跟 compute_signal_features 處理 CSF 正規化
      是同一個理由：這批影像的灰階值本身就有已知的尺度不一致問題（見 README
      「v6：椎間盤 T2 訊號強度特徵」一節的 -1000/3096 觀察），逐 ROI 正規化後
      比較的是相對紋理型態，不是絕對訊號強度。
    - 4 個角度（0°/45°/90°/135°，distance=1）分別算完取平均，近似旋轉不變性，
      不特別區分左右或頭尾方向的紋理差異（這個簡化資料集的椎間盤本身也沒有
      理由預期有方向性）。

    回傳 None 時代表沒有任何切片的 bounding box 夠大（至少 4x4 像素）可以算
    GLCM，不是靜默回傳 0 或 NaN 混在正常數值裡。"""
    from skimage.feature import graycomatrix, graycoprops

    n_x = disc_mask.shape[2]
    props = {"contrast": [], "homogeneity": [], "energy": [], "correlation": []}
    for x in range(n_x):
        slice_mask = disc_mask[:, :, x]
        if not slice_mask.any():
            continue
        zs, ys = np.where(slice_mask)
        z0, z1, y0, y1 = zs.min(), zs.max() + 1, ys.min(), ys.max() + 1
        if (z1 - z0) < 4 or (y1 - y0) < 4:
            continue
        patch = image_arr[z0:z1, y0:y1, x].astype(np.float64)
        p_min, p_max = patch.min(), patch.max()
        if p_max <= p_min:
            continue
        quantized = np.clip(
            ((patch - p_min) / (p_max - p_min) * (n_levels - 1)).round(), 0, n_levels - 1
        ).astype(np.uint8)

        glcm = graycomatrix(
            quantized, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=n_levels, symmetric=True, normed=True,
        )
        for prop in props:
            props[prop].append(float(graycoprops(glcm, prop).mean()))

    if not props["contrast"]:
        return None
    return {f"glcm_{k}": float(np.mean(v)) for k, v in props.items()}


def extract_disc_features(arr, spacing_zyx, disc_label, body_post_y, body_ant_y, image_arr=None):
    """arr: (z,y,x) label volume. spacing_zyx: (sz, sy, sx) mm/voxel.
    body_post_y / body_ant_y: precomputed (n_z, n_x) vertebral body border
    maps from compute_vertebral_body_border_maps(). image_arr: 同幾何的原始
    MRI 灰階影像（v6 新增，見 compute_signal_features），省略時不計算訊號特徵
    （保留舊版只用遮罩幾何的行為，向後相容）。Returns a dict of features,
    or None if the disc is not present in this volume."""
    sz, sy, sx = spacing_zyx
    disc_mask = arr == disc_label
    canal_mask = arr == 100

    z_idxs = np.where(disc_mask.any(axis=(1, 2)))[0]
    if z_idxs.size == 0:
        return None

    disc_height_mm_raw_zextent = compute_disc_height_mm_raw_zextent(disc_mask, sz)
    disc_height_mm, disc_tilt_angle_deg = compute_disc_true_thickness_mm(disc_mask, sy, sz)

    bulge_mm_per_xz = []
    canal_encroach_count = 0
    canal_eval_count = 0
    canal_margin_mm_per_xz = []  # 每個有脊椎管參考的欄位：disc 後緣 - 脊椎管前緣（mm，可為負）
    disc_y_extent_per_xz = []
    depths = []

    for z in z_idxs:
        disc_ys_by_x = disc_mask[z]
        canal_slice = canal_mask[z]
        body_post_row = body_post_y[z]
        body_ant_row = body_ant_y[z]
        valid_depth = ~np.isnan(body_post_row) & ~np.isnan(body_ant_row)
        if valid_depth.any():
            depths.append(((body_post_row[valid_depth] - body_ant_row[valid_depth]) * sy).mean())
        for x in range(arr.shape[2]):
            ys = np.where(disc_ys_by_x[:, x])[0]
            if ys.size == 0:
                continue
            disc_post_y = ys.max()
            disc_ant_y = ys.min()
            disc_y_extent_per_xz.append((disc_post_y - disc_ant_y) * sy)
            ref = body_post_row[x]
            if not np.isnan(ref):
                bulge_mm_per_xz.append((disc_post_y - ref) * sy)
            canal_ys = np.where(canal_slice[:, x])[0]
            if canal_ys.size:
                canal_eval_count += 1
                canal_anterior_y = canal_ys.min()
                margin_mm = (disc_post_y - canal_anterior_y) * sy
                canal_margin_mm_per_xz.append(margin_mm)
                if margin_mm >= 0:
                    canal_encroach_count += 1

    if not bulge_mm_per_xz:
        return None

    bulge_arr = np.array(bulge_mm_per_xz)
    n = len(bulge_arr)
    left_half = bulge_arr[: n // 2]
    right_half = bulge_arr[n // 2:]
    asymmetry_mm = abs(
        (left_half.max() if left_half.size else 0)
        - (right_half.max() if right_half.size else 0)
    )

    ap_depth_mm = float(np.mean(depths)) if depths else np.nan
    max_bulge_mm = float(bulge_arr.max())
    mean_bulge_mm = float(bulge_arr.mean())
    canal_encroach_frac = (
        canal_encroach_count / canal_eval_count if canal_eval_count else np.nan
    )

    # 脊椎管壓迫深度（連續值，取代 canal_encroach_frac 只看「有沒有壓迫」）：
    # disc 後緣 - 脊椎管前緣，margin > 0 代表已經壓到脊椎管，margin < 0 代表還有安全
    # 距離（最大值趨近 0 代表雖然沒壓到、但已經很靠近）。取每個有效欄位裡的最大值／
    # 平均值，比 canal_encroach_frac 的二元判定（touch or not）更能反映壓迫的嚴重程度。
    max_canal_encroach_mm = (
        float(max(canal_margin_mm_per_xz)) if canal_margin_mm_per_xz else np.nan
    )
    mean_canal_encroach_mm = (
        float(np.mean(canal_margin_mm_per_xz)) if canal_margin_mm_per_xz else np.nan
    )

    # 局部突出比例：有多少比例的 (x,z) 欄位突出量超過門檻。真正的 herniation
    # （focal protrusion/extrusion）通常集中在少數欄位、局部突出明顯；單純退化造成的
    # 瀰漫膨出（diffuse bulging）則是大範圍、低幅度地超出邊界。max_bulge_mm／
    # mean_bulge_mm 本身無法區分「少數欄位突出很多」跟「大範圍都稍微突出」這兩種
    # 不同的形態，這兩個比例特徵補上這個區別。
    frac_bulge_gt2mm = float((bulge_arr > 2.0).mean())
    frac_bulge_gt4mm = float((bulge_arr > 4.0).mean())

    signal_feats = {}
    glcm_feats = {}
    if image_arr is not None:
        result = compute_signal_features(image_arr, disc_mask, canal_mask)
        signal_feats = result if result is not None else {
            "disc_mean_signal": np.nan, "disc_signal_std": np.nan,
            "disc_signal_cv": np.nan, "csf_reference_signal": np.nan,
            "disc_signal_ratio_to_csf": np.nan, "disc_signal_diff_from_csf": np.nan,
        }
        glcm_result = compute_glcm_features(image_arr, disc_mask)
        glcm_feats = glcm_result if glcm_result is not None else {
            "glcm_contrast": np.nan, "glcm_homogeneity": np.nan,
            "glcm_energy": np.nan, "glcm_correlation": np.nan,
        }

    return {
        **signal_feats,
        **glcm_feats,
        "disc_height_mm": disc_height_mm,
        "disc_height_mm_raw_zextent": disc_height_mm_raw_zextent,
        "disc_tilt_angle_deg": disc_tilt_angle_deg,
        "max_bulge_mm": max_bulge_mm,
        "mean_bulge_mm": mean_bulge_mm,
        "bulge_normalized": (max_bulge_mm / ap_depth_mm) if ap_depth_mm else np.nan,
        "asymmetry_mm": float(asymmetry_mm),
        "ap_depth_mm": ap_depth_mm,
        "canal_encroach_frac": canal_encroach_frac,
        "max_canal_encroach_mm": max_canal_encroach_mm,
        "mean_canal_encroach_mm": mean_canal_encroach_mm,
        "frac_bulge_gt2mm": frac_bulge_gt2mm,
        "frac_bulge_gt4mm": frac_bulge_gt4mm,
        "mean_disc_ap_extent_mm": float(np.mean(disc_y_extent_per_xz)),
        "n_xz_slices_with_disc": n,
    }


def main(masks_dir, overview_csv, gradings_csv, output_csv, images_dir=None):
    masks_dir = Path(masks_dir)
    images_dir = Path(images_dir) if images_dir else None

    with open(gradings_csv, encoding="utf-8") as f:
        gradings = list(csv.DictReader(f))

    rows_out = []
    missing_patients = []
    missing_disc_in_mask = []

    cache_patient = {}
    for g in gradings:
        patient = g["Patient"]
        ivd_label = int(g["IVD label"])
        if ivd_label <= 0:
            continue  # data artifact rows (see data exploration notes)

        if patient not in cache_patient:
            mask_path, seq_used = pick_file_for_patient(masks_dir, patient)
            if mask_path is None:
                cache_patient[patient] = None
                continue
            arr, spacing_zyx = load_mask_array(mask_path)
            body_post_y, body_ant_y = compute_vertebral_body_border_maps(arr)
            image_arr = None
            if images_dir is not None:
                image_path = images_dir / f"{patient}_{seq_used}.mha"
                if image_path.exists():
                    img_arr_raw, _ = load_mask_array(image_path)
                    if img_arr_raw.shape == arr.shape:
                        image_arr = img_arr_raw
            cache_patient[patient] = (arr, spacing_zyx, seq_used, body_post_y, body_ant_y, image_arr)

        entry = cache_patient[patient]
        if entry is None:
            missing_patients.append(patient)
            continue
        arr, spacing_zyx, seq_used, body_post_y, body_ant_y, image_arr = entry

        disc_label = DISC_LABEL_BASE + ivd_label
        feats = extract_disc_features(arr, spacing_zyx, disc_label, body_post_y, body_ant_y, image_arr=image_arr)
        if feats is None:
            missing_disc_in_mask.append((patient, ivd_label))
            continue

        row = {
            "patient": patient,
            "ivd_label": ivd_label,
            "sequence_used": seq_used,
            "disc_herniation": int(g["Disc herniation"]),
            "disc_bulging": int(g["Disc bulging"]),
            "disc_narrowing": int(g["Disc narrowing"]),
            "pfirrmann_grade": g["Pfirrman grade"],
            "modic": g["Modic"],
        }
        row.update(feats)
        rows_out.append(row)

    fieldnames = list(rows_out[0].keys()) if rows_out else []
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    print(f"Wrote {len(rows_out)} disc-level feature rows to {output_csv}")
    print(f"Patients with no usable (sagittal multi-slice) mask file: {len(set(missing_patients))}")
    if missing_patients:
        print("  excluded patient ids:", sorted(set(missing_patients), key=int))
    print(f"Disc levels absent from the chosen mask volume: {len(missing_disc_in_mask)}")
    if missing_disc_in_mask[:10]:
        print("  sample:", missing_disc_in_mask[:10])


if __name__ == "__main__":
    main(*sys.argv[1:6])
