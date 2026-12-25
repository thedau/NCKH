"""ICTU real-data onboarding validator and pseudonymizer (schema per Table 2.4).

Prepares approved institutional CSV exports for model training while enforcing:
- Law 91/2025/QH15 & Decree 356/2025/ND-CP data minimization (drops direct PII),
- Keyed HMAC-SHA256 pseudonymization of student IDs (never writes raw MSSV),
- Strict temporal cutoff checks to prevent HK2/future data leakage,
- Range, uniqueness, and missingness audits saved to a JSON manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

DIRECT_PII_COLUMNS = {
    "ho_ten",
    "ho_va_ten",
    "ten",
    "cccd",
    "cmnd",
    "so_cmnd",
    "so_cccd",
    "ngay_sinh",
    "so_dien_thoai",
    "dien_thoai",
    "sdt",
    "email",
    "dia_chi",
}

FORBIDDEN_FUTURE_PATTERNS = (
    r".*_hk2$",
    r".*_ky_sau$",
    r"^diem_cuoi_ky_muc_tieu$",
    r"^gpa_ky_muc_tieu$",
)

REQUIRED_FEATURE_COLUMNS = [
    "hoc_ky",
    "nganh",
    "khoa_hoc",
    "ngay_trich_xuat",
    "gpa_hk_truoc",
    "gpa_tich_luy",
    "thay_doi_gpa",
    "tc_dang_ky",
    "tc_dat",
    "tc_truot",
    "tc_no_cuoi_ky",
    "so_lan_hoc_lai",
    "canh_bao_ky_truoc",
]

OPTIONAL_FEATURE_COLUMNS = [
    "diem_mon_nen_tang_tb",
    "ty_le_vang",
    "so_lan_dang_nhap_lms",
]

LABEL_COLUMNS = ["canh_bao_ky_ke_tiep", "ngay_cong_bo_nhan"]


def pseudonymize_id(raw_id: str, secret_key: bytes) -> str:
    digest = hmac.new(secret_key, raw_id.strip().encode("utf-8"), hashlib.sha256).hexdigest()
    return f"ICTU-SV-{digest[:16].upper()}"


def validate_and_prepare(
    df: pd.DataFrame,
    secret_key: bytes | None = None,
    id_column: str = "mssv",
    require_labels: bool = True,
    allow_drop_pii: bool = False,
) -> tuple[pd.DataFrame, dict]:
    if df.empty:
        raise ValueError("Tệp đầu vào rỗng.")
    if not df.columns.is_unique:
        raise ValueError("Tiêu đề CSV có cột trùng tên.")

    cols_lower = {c.lower(): c for c in df.columns}
    found_pii = [cols_lower[k] for k in DIRECT_PII_COLUMNS if k in cols_lower]
    if found_pii and not allow_drop_pii:
        raise ValueError(
            f"Phát hiện cột định danh trực tiếp ({', '.join(found_pii)}). "
            "Cần loại bỏ trước khi nhập hoặc bật --drop-pii."
        )

    work = df.drop(columns=found_pii) if found_pii else df.copy()

    # Check forbidden future feature columns
    future_cols = [
        c for c in work.columns
        if c not in LABEL_COLUMNS
        and any(re.match(pat, c.lower()) for pat in FORBIDDEN_FUTURE_PATTERNS)
    ]
    if future_cols:
        raise ValueError(f"Phát hiện cột có dấu hiệu rò rỉ dữ liệu kỳ mục tiêu: {', '.join(future_cols)}")

    # Handle student identifier pseudonymization
    if "id_thay_the" in work.columns:
        if id_column in work.columns and id_column != "id_thay_the":
            work = work.drop(columns=[id_column])
    else:
        if id_column not in work.columns:
            raise ValueError(f"Thiếu cột định danh '{id_column}' hoặc 'id_thay_the'.")
        if not secret_key or len(secret_key) < 16:
            raise ValueError("Cần khóa HMAC bí mật tối thiểu 16 byte để ẩn danh hóa mã sinh viên.")
        raw_ids = work[id_column].astype("string")
        if raw_ids.isna().any() or (raw_ids.str.strip() == "").any():
            raise ValueError(f"Cột '{id_column}' có giá trị trống.")
        work.insert(0, "id_thay_the", [pseudonymize_id(v, secret_key) for v in raw_ids])
        work = work.drop(columns=[id_column])

    required = ["id_thay_the", *REQUIRED_FEATURE_COLUMNS]
    if require_labels:
        required.extend(LABEL_COLUMNS)
    missing = [c for c in required if c not in work.columns]
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc theo Bảng 2.4: {', '.join(missing)}")

    # Uniqueness per (student, semester)
    if work.duplicated(subset=["id_thay_the", "hoc_ky"]).any():
        raise ValueError("Trùng lặp cặp (id_thay_the, hoc_ky).")

    # Range checks
    numeric_cols = [
        "gpa_hk_truoc",
        "gpa_tich_luy",
        "thay_doi_gpa",
        "tc_dang_ky",
        "tc_dat",
        "tc_truot",
        "tc_no_cuoi_ky",
        "so_lan_hoc_lai",
        "canh_bao_ky_truoc",
    ]
    for col in numeric_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")
        if not np.isfinite(work[col].to_numpy()).all():
            raise ValueError(f"Cột số '{col}' có giá trị thiếu hoặc không hợp lệ.")

    for col in ("gpa_hk_truoc", "gpa_tich_luy"):
        if not work[col].between(0.0, 4.0).all():
            raise ValueError(f"Cột '{col}' phải nằm trong thang 0–4.")
    if not work["thay_doi_gpa"].between(-4.0, 4.0).all():
        raise ValueError("Cột 'thay_doi_gpa' phải nằm trong [-4, 4].")
    for col in ("tc_dang_ky", "tc_dat", "tc_truot", "tc_no_cuoi_ky", "so_lan_hoc_lai"):
        if (work[col] < 0).any():
            raise ValueError(f"Cột '{col}' không được âm.")
    if (work["tc_truot"] > work["tc_dang_ky"]).any():
        raise ValueError("Số tín chỉ trượt trong kỳ không thể lớn hơn tín chỉ đăng ký.")
    if not work["canh_bao_ky_truoc"].isin([0, 1]).all():
        raise ValueError("Cột 'canh_bao_ky_truoc' chỉ nhận 0 hoặc 1.")

    if "ty_le_vang" in work.columns:
        v = pd.to_numeric(work["ty_le_vang"], errors="coerce")
        valid = v.dropna()
        if not valid.between(0.0, 1.0).all():
            raise ValueError("Cột 'ty_le_vang' phải nằm trong [0, 1].")
        work["ty_le_vang"] = v

    # Temporal integrity check
    extract_dt = pd.to_datetime(work["ngay_trich_xuat"], errors="coerce")
    if extract_dt.isna().any():
        raise ValueError("Cột 'ngay_trich_xuat' phải có định dạng ngày hợp lệ (YYYY-MM-DD).")

    label_summary = None
    if require_labels:
        work["canh_bao_ky_ke_tiep"] = pd.to_numeric(work["canh_bao_ky_ke_tiep"], errors="coerce")
        if not work["canh_bao_ky_ke_tiep"].isin([0, 1]).all():
            raise ValueError("Nhãn 'canh_bao_ky_ke_tiep' chỉ nhận 0 hoặc 1.")
        work["canh_bao_ky_ke_tiep"] = work["canh_bao_ky_ke_tiep"].astype(int)
        release_dt = pd.to_datetime(work["ngay_cong_bo_nhan"], errors="coerce")
        if release_dt.isna().any():
            raise ValueError("Cột 'ngay_cong_bo_nhan' phải có định dạng ngày hợp lệ (YYYY-MM-DD).")
        if (release_dt <= extract_dt).any():
            raise ValueError(
                "Phát hiện rò rỉ thời gian: ngay_cong_bo_nhan <= ngay_trich_xuat. "
                "Ngày công bố nhãn kỳ kế tiếp phải sau mốc trích xuất đặc trưng."
            )
        label_summary = {
            "positives": int(work["canh_bao_ky_ke_tiep"].sum()),
            "positive_rate": float(work["canh_bao_ky_ke_tiep"].mean()),
        }

    keep_cols = ["id_thay_the", *REQUIRED_FEATURE_COLUMNS]
    keep_cols += [c for c in OPTIONAL_FEATURE_COLUMNS if c in work.columns]
    if require_labels:
        keep_cols += LABEL_COLUMNS
    clean = work[keep_cols].copy()

    manifest = {
        "rows": int(len(clean)),
        "unique_students": int(clean["id_thay_the"].nunique()),
        "semesters": sorted(clean["hoc_ky"].astype(str).unique().tolist()),
        "dropped_pii_columns": found_pii,
        "columns": keep_cols,
        "missing_counts": {c: int(clean[c].isna().sum()) for c in keep_cols},
        "label_summary": label_summary,
        "is_real_ictu_placeholder_check": "Chỉ chạy trên dữ liệu đã được đơn vị quản lý đào tạo phê duyệt.",
    }
    return clean, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & pseudonymize approved ICTU academic CSV.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, help="Path to local HMAC secret key (>=16 bytes), kept outside output dir.")
    parser.add_argument("--id-col", default="mssv")
    parser.add_argument("--drop-pii", action="store_true")
    parser.add_argument("--inference-only", action="store_true")
    args = parser.parse_args()

    secret = args.key_file.read_bytes().strip() if args.key_file else None
    df = pd.read_csv(args.input)
    clean, manifest = validate_and_prepare(
        df,
        secret_key=secret,
        id_column=args.id_col,
        require_labels=not args.inference_only,
        allow_drop_pii=args.drop_pii,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output, index=False, encoding="utf-8-sig")
    manifest["output_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"OK: {manifest['rows']} rows, {manifest['unique_students']} unique students -> {args.output}")


if __name__ == "__main__":
    main()
