"""Shared validated inference and exact explanations for the frozen HK1 model."""
from pathlib import Path
import csv
import hashlib
import io
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oulad"))
from bootstrap import reference_path
import joblib
import numpy as np
import pandas as pd

DATA = HERE.parents[1] / "outputs/GIA_LAP_DU_BAO_HK2_30000"
RELEASE = HERE.parents[1] / "outputs/tong_ket_HK1_HK2_30000"
ID = "ma_mo_phong"
NAMES = {
    "gpa_hk1":"GPA HK1", "gpa_tich_luy_hk1":"GPA tích lũy cuối HK1",
    "thay_doi_gpa_hk1":"Thay đổi GPA so với kỳ trước", "tc_dang_ky_hk1":"Tín chỉ đăng ký HK1",
    "tc_truot_hk1":"Tín chỉ trượt HK1", "ty_le_tc_truot_hk1":"Tỷ lệ tín chỉ trượt HK1",
    "tc_no_cuoi_hk1":"Tín chỉ còn nợ cuối HK1", "tc_tich_luy_hk1":"Tín chỉ đã tích lũy",
    "canh_bao_hk1_mo_phong":"Đã bị cảnh báo HK1"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model():
    manifest = json.loads((RELEASE/"protocol.json").read_text(encoding="utf-8"))
    path = DATA/"logistic_mo_phong.joblib"
    if digest(path) != manifest["model_sha256"]:
        raise ValueError("Tệp mô hình khác phiên bản đã kiểm tra.")
    return joblib.load(path)


def read_csv(raw):
    content = raw.decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(content)), [])
    if not header or len(set(header)) != len(header):
        raise ValueError("Kiểm tra lại tiêu đề CSV và các cột trùng tên.")
    return pd.read_csv(io.StringIO(content))


def validate(frame, bundle):
    required = [ID,"is_synthetic",*bundle["features"]]
    missing = [key for key in required if key not in frame]
    if missing or frame.empty or not frame.columns.is_unique:
        raise ValueError("CSV cần có dữ liệu và tiêu đề riêng cho từng cột. Cột thiếu: "+", ".join(missing))
    ids = frame[ID].astype("string")
    if ids.isna().any() or ids.duplicated().any() or not ids.str.fullmatch(r"SYN-HK-[A-Za-z0-9-]+").all():
        raise ValueError("Dùng mã SYN-HK- riêng cho từng hồ sơ mô phỏng.")
    if not frame.is_synthetic.astype(str).str.lower().isin(["true","1"]).all():
        raise ValueError("Cột is_synthetic phải bằng True cho mọi hồ sơ.")
    x = frame[bundle["features"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Dữ liệu đầu vào có ô trống hoặc giá trị không phải số hữu hạn.")
    for name in ["gpa_hk1","gpa_tich_luy_hk1"]:
        if not x[name].between(0,4).all():
            raise ValueError(NAMES[name]+" phải thuộc thang 0–4.")
    if not (x.gpa_hk1-x.thay_doi_gpa_hk1).between(-1e-8,4+1e-8).all():
        raise ValueError("Chênh lệch GPA không phù hợp với thang điểm của kỳ trước.")
    credits = x[[key for key in x if key.startswith("tc_")]]
    if (credits.lt(0) | credits.mod(3).ne(0)).any().any() or not x.tc_dang_ky_hk1.between(12,21).all():
        raise ValueError("Bộ mô phỏng dùng học phần 3 tín chỉ và 12–21 tín chỉ đăng ký mỗi kỳ.")
    if (x.tc_truot_hk1>x.tc_dang_ky_hk1).any() or (x.tc_truot_hk1>x.tc_no_cuoi_hk1).any() or not np.allclose(
            x.ty_le_tc_truot_hk1,x.tc_truot_hk1/x.tc_dang_ky_hk1,rtol=0,atol=.0001):
        raise ValueError("Kiểm tra tín chỉ trượt, tổng nợ và tỷ lệ trượt tính theo tín chỉ đăng ký.")
    expected = (2*x.tc_truot_hk1>x.tc_dang_ky_hk1)|(x.tc_no_cuoi_hk1>24)|(x.gpa_hk1<1)
    if not (x.canh_bao_hk1_mo_phong==expected.astype(int)).all():
        raise ValueError("Trạng thái cảnh báo HK1 chưa khớp ba điều kiện mô phỏng.")
    return x


def predict(frame,bundle):
    x = validate(frame,bundle)
    scores = bundle["estimator"].predict_proba(x)[:,1]
    return pd.DataFrame({ID:frame[ID].values,"is_synthetic":True,"diem_nguy_co":scores,
                         "nguong":bundle["threshold"],"du_bao_hk2":(scores>=bundle["threshold"]).astype(int)})


def contributions(frame,bundle):
    x = validate(frame,bundle)
    scaler, classifier = bundle["estimator"].steps[0][1], bundle["estimator"].steps[1][1]
    terms = scaler.transform(x)*classifier.coef_[0]
    assert np.allclose(terms.sum(axis=1)+classifier.intercept_[0],bundle["estimator"].decision_function(x))
    return pd.DataFrame(terms,columns=x.columns,index=x.index)
