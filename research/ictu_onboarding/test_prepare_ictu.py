"""Unit tests for ICTU real-data onboarding validator and pseudonymizer."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import pytest

from prepare_ictu_dataset import validate_and_prepare

SECRET = b"test-only-hmac-key-minimum-32-bytes!!"


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mssv": "DTC000000001",
                "hoc_ky": "2025-2026_HK1",
                "nganh": "CNTT",
                "khoa_hoc": "K23",
                "ngay_trich_xuat": "2026-01-20",
                "gpa_hk_truoc": 2.45,
                "gpa_tich_luy": 2.60,
                "thay_doi_gpa": -0.15,
                "tc_dang_ky": 18,
                "tc_dat": 15,
                "tc_truot": 3,
                "tc_no_cuoi_ky": 6,
                "so_lan_hoc_lai": 1,
                "diem_mon_nen_tang_tb": 2.3,
                "ty_le_vang": 0.12,
                "canh_bao_ky_truoc": 0,
                "canh_bao_ky_ke_tiep": 0,
                "ngay_cong_bo_nhan": "2026-06-25",
            },
            {
                "mssv": "DTC000000002",
                "hoc_ky": "2025-2026_HK1",
                "nganh": "ATTT",
                "khoa_hoc": "K23",
                "ngay_trich_xuat": "2026-01-20",
                "gpa_hk_truoc": 0.85,
                "gpa_tich_luy": 1.25,
                "thay_doi_gpa": -0.60,
                "tc_dang_ky": 18,
                "tc_dat": 6,
                "tc_truot": 12,
                "tc_no_cuoi_ky": 27,
                "so_lan_hoc_lai": 3,
                "diem_mon_nen_tang_tb": 1.0,
                "ty_le_vang": 0.35,
                "canh_bao_ky_truoc": 1,
                "canh_bao_ky_ke_tiep": 1,
                "ngay_cong_bo_nhan": "2026-06-25",
            },
        ]
    )


def test_pseudonymizes_and_validates():
    clean, manifest = validate_and_prepare(_sample_df(), secret_key=SECRET)
    assert "mssv" not in clean.columns
    assert clean["id_thay_the"].str.startswith("ICTU-SV-").all()
    assert manifest["rows"] == 2
    assert manifest["label_summary"]["positives"] == 1


def test_rejects_direct_pii_by_default_and_drops_when_allowed():
    df = _sample_df().assign(ho_ten="Nguyen Van A", cccd="001200000000")
    with pytest.raises(ValueError, match="định danh trực tiếp"):
        validate_and_prepare(df, secret_key=SECRET, allow_drop_pii=False)
    clean, manifest = validate_and_prepare(df, secret_key=SECRET, allow_drop_pii=True)
    assert "ho_ten" not in clean.columns and "cccd" not in clean.columns
    assert set(manifest["dropped_pii_columns"]) == {"ho_ten", "cccd"}


def test_rejects_temporal_leakage():
    df = _sample_df()
    df.loc[0, "ngay_cong_bo_nhan"] = "2026-01-10"
    with pytest.raises(ValueError, match="rò rỉ thời gian"):
        validate_and_prepare(df, secret_key=SECRET)


def test_rejects_future_columns():
    df = _sample_df().assign(gpa_hk2=1.5)
    with pytest.raises(ValueError, match="rò rỉ dữ liệu kỳ mục tiêu"):
        validate_and_prepare(df, secret_key=SECRET)


def test_rejects_invalid_ranges():
    df = _sample_df()
    df.loc[0, "gpa_hk_truoc"] = 4.5
    with pytest.raises(ValueError, match="thang 0–4"):
        validate_and_prepare(df, secret_key=SECRET)


class TestPrepareIctuDataset(unittest.TestCase):
    def test_all_onboarding_checks(self):
        test_pseudonymizes_and_validates()
        test_rejects_direct_pii_by_default_and_drops_when_allowed()
        test_rejects_temporal_leakage()
        test_rejects_future_columns()
        test_rejects_invalid_ranges()


if __name__ == "__main__":
    unittest.main()
