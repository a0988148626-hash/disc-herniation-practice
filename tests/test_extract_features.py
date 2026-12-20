import numpy as np
import pytest

from scripts.extract_features import (
    compute_disc_true_thickness_mm,
    compute_glcm_features,
    compute_signal_features,
)


def test_compute_disc_true_thickness_mm_horizontal_disc():
    # 水平、扁平的椎間盤：z 方向只跨 2 層、y 方向跨 16 層 -> 厚度（minor axis）
    # 應該很薄，傾斜角（跟 Z 軸的夾角）應該接近 90 度（主軸幾乎是水平的 Y 方向）。
    mask = np.zeros((20, 20, 3), dtype=bool)
    mask[9:11, 2:18, :] = True  # 每個 x 切片都一樣
    thickness_mm, tilt_deg = compute_disc_true_thickness_mm(mask, sy=1.0, sz=1.0)
    assert thickness_mm < 3.0
    assert 80.0 <= tilt_deg <= 100.0


def test_compute_disc_true_thickness_mm_vertical_disc():
    # 垂直的椎間盤（跟水平那組相反）：z 方向跨 16 層、y 方向只跨 2 層 -> 傾斜角應該
    # 接近 0 度（主軸幾乎是垂直的 Z 方向）。
    mask = np.zeros((20, 20, 3), dtype=bool)
    mask[2:18, 9:11, :] = True
    thickness_mm, tilt_deg = compute_disc_true_thickness_mm(mask, sy=1.0, sz=1.0)
    assert thickness_mm < 3.0
    assert tilt_deg <= 10.0


def test_compute_signal_features_known_constant_values():
    image_arr = np.zeros((10, 10, 10), dtype=np.float64)
    disc_mask = np.zeros_like(image_arr, dtype=bool)
    canal_mask = np.zeros_like(image_arr, dtype=bool)

    disc_mask[0:2, 0:3, 0] = True  # 6 個體素
    canal_mask[5:7, 5:8, 0] = True  # 6 個體素
    image_arr[disc_mask] = 200.0
    image_arr[canal_mask] = 100.0

    feats = compute_signal_features(image_arr, disc_mask, canal_mask)
    assert feats is not None
    assert feats["disc_mean_signal"] == pytest.approx(200.0)
    assert feats["disc_signal_std"] == pytest.approx(0.0)
    assert feats["csf_reference_signal"] == pytest.approx(100.0)
    assert feats["disc_signal_ratio_to_csf"] == pytest.approx(2.0)
    assert feats["disc_signal_diff_from_csf"] == pytest.approx(100.0)


def test_compute_signal_features_returns_none_when_too_few_voxels():
    image_arr = np.zeros((10, 10, 10), dtype=np.float64)
    disc_mask = np.zeros_like(image_arr, dtype=bool)
    canal_mask = np.zeros_like(image_arr, dtype=bool)
    disc_mask[0, 0, 0] = True  # 只有 1 個體素，小於函式要求的門檻（5）
    canal_mask[5, 5, 0] = True
    assert compute_signal_features(image_arr, disc_mask, canal_mask) is None


def test_compute_glcm_features_returns_expected_keys_for_large_region():
    rng = np.random.default_rng(0)
    image_arr = rng.integers(0, 256, size=(10, 10, 5)).astype(np.float64)
    disc_mask = np.zeros((10, 10, 5), dtype=bool)
    disc_mask[2:8, 2:8, 2] = True  # 單一 x 切片、6x6 的區域，足夠大

    feats = compute_glcm_features(image_arr, disc_mask)
    assert feats is not None
    for key in ("glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"):
        assert key in feats
        assert np.isfinite(feats[key])


def test_compute_glcm_features_returns_none_when_region_too_small():
    image_arr = np.zeros((10, 10, 5), dtype=np.float64)
    disc_mask = np.zeros((10, 10, 5), dtype=bool)
    disc_mask[0:2, 0:2, 2] = True  # 2x2，小於函式要求的 4x4 門檻
    assert compute_glcm_features(image_arr, disc_mask) is None
