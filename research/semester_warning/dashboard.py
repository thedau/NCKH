from semester_demo import DATA, RELEASE, NAMES, ID, contributions, load_model, predict, read_csv
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Dự báo học kỳ 2",layout="wide")
st.title("Dự báo cảnh báo học tập học kỳ 2")
bundle=st.cache_resource(load_model)()
st.caption(f"{bundle['primary_rows']:,} sinh viên mô phỏng từ Y1 đến Y4 · Logistic Regression · Dự báo sau khi chốt kết quả HK1".replace(",","."))
features = bundle["features"]
st.subheader(f"{len(features)} đặc trưng HK1 dùng để dự báo HK2")
groups = [
    ("Điểm học tập", {"gpa_hk1", "gpa_tich_luy_hk1", "thay_doi_gpa_hk1"}),
    ("Tín chỉ trong kỳ", {"tc_dang_ky_hk1", "tc_truot_hk1", "ty_le_tc_truot_hk1"}),
    ("Tình trạng cuối kỳ", {"tc_no_cuoi_hk1", "tc_tich_luy_hk1", "canh_bao_hk1_mo_phong"}),
]
for heading, keys in groups:
    labels = [NAMES[key] for key in features if key in keys]
    st.markdown(f"**{heading}**  \n" + " · ".join(labels))
page=st.sidebar.radio(
    "Nội dung",
    ["Kết quả thực nghiệm","Giải thích một hồ sơ","Dự báo từ CSV","Tạo hồ sơ / Dataset thử nghiệm"],
)


@st.cache_data
def cohort(year):
    if year=="Y5":
        return pd.read_csv(RELEASE/"Y5_mo_phong.csv"),pd.read_csv(RELEASE/"Y5_doi_chieu.csv")
    records=pd.read_csv(DATA/"HK1_du_bao_HK2.csv")
    audit=pd.read_csv(DATA/"HK2_doi_chieu_nhan.csv")
    return records[records.nam_mo_phong==year],audit[audit.nam_mo_phong==year]


def percent(number):
    return f"{100*number:.2f}%".replace(".",",")


def csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8-sig")


def load_two_tier():
    tier_path=RELEASE/"canh_bao_2_tang.json"
    if not tier_path.exists():
        return None
    cfg=json.loads(tier_path.read_text(encoding="utf-8"))
    return float(cfg.get("t_yellow",cfg.get("t_vang"))),float(cfg.get("t_red",cfg.get("t_do")))


def tier_label(score,tiers):
    if tiers is None:
        return "—"
    t_v,t_d=tiers
    if score>=t_d:
        return "🔴 Đỏ (Gặp trực tiếp)"
    if score>=t_v:
        return "🟡 Vàng (Nhắc nhở)"
    return "🟢 Xanh (Theo dõi)"


def random_student_profile(mode="random",rng=None):
    rng=rng or np.random.default_rng()
    if mode=="random":
        mode=str(rng.choice(["xanh","vang","do"],p=[0.55,0.28,0.17]))
    if mode=="xanh":
        gpa_hk1=round(float(rng.uniform(2.35,3.85)),2)
        gpa_prev=round(float(np.clip(gpa_hk1+rng.normal(0,0.35),1.8,3.95)),2)
        gpa_tl=round(float(np.clip((gpa_hk1+gpa_prev)/2+rng.normal(0,0.15),2.0,3.9)),2)
        tc_dk=int(rng.choice([15,18,21]))
        tc_truot=int(rng.choice([0,0,0,3]))
        tc_no=tc_truot+int(rng.choice([0,0,3,6]))
        tc_tl=int(rng.choice(range(36,99,3)))
    elif mode=="vang":
        gpa_hk1=round(float(rng.uniform(1.35,2.25)),2)
        gpa_prev=round(float(np.clip(gpa_hk1+rng.uniform(0.05,0.75),1.2,3.4)),2)
        gpa_tl=round(float(np.clip((gpa_hk1+gpa_prev)/2+rng.normal(0,0.18),1.2,2.7)),2)
        tc_dk=int(rng.choice([12,15,18,21]))
        tc_truot=int(min(tc_dk,int(rng.choice([3,6,9]))))
        tc_no=tc_truot+int(rng.choice([3,6,9,12]))
        tc_tl=int(rng.choice(range(24,69,3)))
    else:
        gpa_hk1=round(float(rng.uniform(0.30,1.35)),2)
        gpa_prev=round(float(np.clip(gpa_hk1+rng.uniform(0.20,1.20),0.6,2.8)),2)
        gpa_tl=round(float(np.clip(gpa_hk1+rng.uniform(0.0,0.6),0.5,2.0)),2)
        tc_dk=int(rng.choice([12,15,18,21]))
        tc_truot=int(min(tc_dk,int(rng.choice([6,9,12,15]))))
        tc_no=max(tc_truot,int(rng.choice([15,18,21,24,27,30,33])))
        tc_tl=int(rng.choice(range(12,48,3)))
    return {
        "gpa_hk1":gpa_hk1,
        "gpa_ky_truoc":gpa_prev,
        "gpa_tich_luy_hk1":gpa_tl,
        "tc_dang_ky_hk1":tc_dk,
        "tc_truot_hk1":tc_truot,
        "tc_no_cuoi_hk1":tc_no,
        "tc_tich_luy_hk1":tc_tl,
    }


def make_valid_record(idx,raw):
    gpa_hk1=round(float(np.clip(raw["gpa_hk1"],0.0,4.0)),3)
    gpa_prev=round(float(np.clip(raw["gpa_ky_truoc"],0.0,4.0)),3)
    gpa_tl=round(float(np.clip(raw["gpa_tich_luy_hk1"],0.0,4.0)),3)
    tc_dk=int(np.clip(round(float(raw["tc_dang_ky_hk1"])/3)*3,12,21))
    tc_truot=int(np.clip(round(float(raw["tc_truot_hk1"])/3)*3,0,tc_dk))
    tc_no=int(max(tc_truot,round(float(raw["tc_no_cuoi_hk1"])/3)*3))
    tc_tl=int(max(0,round(float(raw["tc_tich_luy_hk1"])/3)*3))
    cb_hk1=int((2*tc_truot>tc_dk) or (tc_no>24) or (gpa_hk1<1.0))
    return {
        ID:f"SYN-HK-DEMO-{idx:03d}",
        "is_synthetic":True,
        "gpa_hk1":gpa_hk1,
        "gpa_ky_truoc":gpa_prev,
        "gpa_tich_luy_hk1":gpa_tl,
        "thay_doi_gpa_hk1":round(gpa_hk1-gpa_prev,3),
        "tc_dang_ky_hk1":tc_dk,
        "tc_truot_hk1":tc_truot,
        "ty_le_tc_truot_hk1":round(tc_truot/tc_dk,6),
        "tc_no_cuoi_hk1":tc_no,
        "tc_tich_luy_hk1":tc_tl,
        "canh_bao_hk1_mo_phong":cb_hk1,
    }


def generate_demo_dataset(count,balanced=True):
    rng=np.random.default_rng()
    modes=["xanh","vang","do"]
    rows=[]
    for i in range(1,count+1):
        mode=modes[(i-1)%3] if balanced else "random"
        rows.append(make_valid_record(i,random_student_profile(mode,rng)))
    return pd.DataFrame(rows)


if page in ("Kết quả thực nghiệm","Giải thích một hồ sơ"):
    year=st.sidebar.selectbox("Nhóm kiểm tra",["Y4","Y5"],format_func=lambda y:{"Y4":"Y4 · Kiểm tra ban đầu","Y5":"Y5 · Lần mô phỏng mới"}[y])
if page=="Kết quả thực nghiệm":
    table=pd.read_csv(RELEASE/"so_sanh.csv").query("nam==@year")
    row=table[table.mo_hinh=="Logistic HK1"].iloc[0]
    total=int(row.tp+row.tn+row.fp+row.fn)
    st.subheader(f"Kết quả trên {total:,} hồ sơ · {year}".replace(",","."))
    for col,label,value in zip(st.columns(4),["Accuracy","Phát hiện ca cảnh báo","Cảnh báo nhầm","Bỏ sót"],
                               [percent(row.accuracy),f"{row.tp:.0f} / {row.tp+row.fn:.0f}",int(row.fp),int(row.fn)]):
        col.metric(label,value)
    st.write(f"Trong các hồ sơ được mô hình cảnh báo, {percent(row.precision)} có nhãn cảnh báo ở cuối HK2. Ngưỡng sử dụng là {bundle['threshold']:.6f}.")
    descriptions = {
        "gpa_hk1": "Điểm trung bình các học phần trong HK1, theo thang 4.",
        "gpa_tich_luy_hk1": "Điểm trung bình các học phần đến hết HK1. Khi học lại, mô phỏng dùng điểm mới.",
        "thay_doi_gpa_hk1": "GPA HK1 trừ GPA của kỳ liền trước. Giá trị dương nghĩa là điểm tăng.",
        "tc_dang_ky_hk1": "Tổng tín chỉ đăng ký riêng trong HK1, gồm cả học phần học lại.",
        "tc_truot_hk1": "Tổng tín chỉ của các học phần trượt trong HK1.",
        "ty_le_tc_truot_hk1": "Tín chỉ trượt HK1 chia cho tín chỉ đăng ký HK1. Ví dụ 6/18 ≈ 0,333.",
        "tc_no_cuoi_hk1": "Tổng tín chỉ còn nợ từ các kỳ đến hết HK1. Học lại đạt thì xóa nợ học phần đó.",
        "tc_tich_luy_hk1": "Tổng tín chỉ các học phần đã đạt đến hết HK1, mỗi học phần tính một lần.",
        "canh_bao_hk1_mo_phong": "1 nếu có cảnh báo trong HK1 theo điều kiện mô phỏng, 0 nếu không.",
    }
    feature_table = pd.DataFrame({
        "Đặc trưng": [NAMES[key] for key in features],
        "Ý nghĩa và cách tính": [descriptions[key] for key in features],
        "Cột trong CSV": features,
    })
    with st.expander("Cách tính từng đặc trưng và tên cột CSV"):
        st.dataframe(feature_table, hide_index=True, width="stretch", height="content")
    st.subheader("So sánh trên cùng nhóm")
    comparison=table[["mo_hinh","accuracy","recall","precision","f1","fp","fn"]].copy()
    for key in ["accuracy","recall","precision","f1"]:
        comparison[key]=comparison[key].map(percent)
    comparison.columns=["Phương án","Accuracy","Recall","Precision","F1","Cảnh báo nhầm","Bỏ sót"]
    st.dataframe(comparison,hide_index=True,width="stretch")
    with st.expander("Cách đặt nhãn và đánh giá"):
        st.write("Nhãn HK2 bằng 1 nếu trượt trên 50% tín chỉ đăng ký trong kỳ, nợ trên 24 tín chỉ hoặc GPA kỳ dưới 1,0. Mô hình học từ 9 biến đã có cuối HK1. Y1–Y2 dùng huấn luyện, Y3 chọn ngưỡng tối đa F1. Y5 dùng cùng cơ chế mô phỏng với một lần lấy mẫu mới. Các nhóm tách người học.")
        st.write("Điểm và tín chỉ sinh theo giả định mỗi học phần có 3 tín chỉ. Kết quả đo khả năng dự báo trong mô phỏng; việc ứng dụng tại trường cần kiểm chứng riêng.")
    st.download_button("Tải bảng kết quả",csv_bytes(table),f"ket_qua_mo_phong_{year}.csv","text/csv")
    st.download_button("Tải bộ dữ liệu chính 30.000 sinh viên",(DATA/"HK1_du_bao_HK2.csv").read_bytes(),"HK1_du_bao_HK2_30000.csv","text/csv")
    tiers_eval=load_two_tier()
    if tiers_eval is not None:
        t_v,t_d=tiers_eval
        grp_eval,_=cohort(year)
        preds_eval=predict(grp_eval,bundle)
        sc=preds_eval.diem_nguy_co.to_numpy()
        yt=grp_eval.canh_bao_hk2_mo_phong.to_numpy()
        with st.expander("Cảnh báo 2 tầng (Xanh / Vàng / Đỏ) trên cùng mô hình đã đóng băng"):
            st.caption(f"Ngưỡng chọn cố định trên Y3 (không thay mô hình gốc): Vàng ≥ {t_v:.4f} (ưu tiên Recall ≥ 85%), Đỏ ≥ {t_d:.4f} (ưu tiên Precision ≥ 75%).")
            tier_rows=[]
            for name,mask,act in [("Xanh",(sc<t_v),"Theo dõi bình thường"),("Vàng",(sc>=t_v)&(sc<t_d),"Nhắc nhở tự động / tài liệu hỗ trợ"),("Đỏ",(sc>=t_d),"Cố vấn học tập liên hệ trực tiếp")]:
                cnt=int(mask.sum());pos=int(yt[mask].sum())
                tier_rows.append({"Tầng":name,"Số hồ sơ":cnt,"Tỷ lệ nhóm":percent(cnt/len(yt)),"Ca cảnh báo thật":pos,"Mật độ nguy cơ thật":percent(pos/cnt) if cnt else "—","Hành động gợi ý":act})
            st.dataframe(pd.DataFrame(tier_rows),hide_index=True,width="stretch")
            rec_vd=int(yt[sc>=t_v].sum())/int(yt.sum())
            st.write(f"Recall gộp (Vàng + Đỏ): **{percent(rec_vd)}** · Số ca bỏ sót ở tầng Xanh: **{int(yt[sc<t_v].sum())}**.")
elif page=="Giải thích một hồ sơ":
    group,audit=cohort(year)
    predictions=predict(group,bundle).set_index(ID)
    cases=group.set_index(ID)
    kind=st.selectbox("Ca minh họa",["Tất cả","Phát hiện đúng","Cảnh báo nhầm","Bỏ sót","Đúng nhóm không cảnh báo"])
    labels={"Phát hiện đúng":(1,1),"Cảnh báo nhầm":(1,0),"Bỏ sót":(0,1),"Đúng nhóm không cảnh báo":(0,0)}
    if kind in labels:
        pred,truth=labels[kind]
        cases=cases[(predictions.du_bao_hk2==pred)&(cases.canh_bao_hk2_mo_phong==truth)]
    sid=st.selectbox("Mã hồ sơ mô phỏng",cases.index)
    sample=group[group[ID]==sid]
    result=predictions.loc[sid]
    a,b,c=st.columns(3)
    a.metric("Điểm nguy cơ",percent(result.diem_nguy_co))
    b.metric("Ngưỡng cảnh báo",percent(result.nguong))
    c.metric("Dự báo HK2","Cảnh báo" if result.du_bao_hk2 else "Dưới ngưỡng")
    tiers_case=load_two_tier()
    if tiers_case is not None:
        t_v,t_d=tiers_case
        if result.diem_nguy_co>=t_d:
            st.error(f"Phân tầng hỗ trợ: **Mức Đỏ** (điểm ≥ {t_d:.4f}) — Ưu tiên cố vấn gặp trực tiếp.")
        elif result.diem_nguy_co>=t_v:
            st.warning(f"Phân tầng hỗ trợ: **Mức Vàng** ({t_v:.4f} ≤ điểm < {t_d:.4f}) — Gửi nhắc nhở và tài liệu ôn tập.")
        else:
            st.success(f"Phân tầng hỗ trợ: **Mức Xanh** (điểm < {t_v:.4f}) — Theo dõi bình thường.")
    st.subheader("Các yếu tố trong dự báo")
    weights=contributions(sample,bundle).iloc[0].sort_values(key=abs,ascending=False)
    st.caption("Mỗi đóng góp bằng hệ số nhân với giá trị đã chuẩn hóa so với tập train. Dấu dương làm tăng điểm nguy cơ, dấu âm làm giảm. Đơn vị là log-odds, không phải điểm phần trăm.")
    st.dataframe(pd.DataFrame({"Đặc trưng":weights.index.map(NAMES),"Giá trị HK1":sample.iloc[0][weights.index].to_numpy(dtype=float),
                               "Đóng góp":weights.round(4).to_numpy()}),hide_index=True,width="stretch")
    with st.expander("Đối chiếu khi kết thúc HK2"):
        truth=audit[audit[ID]==sid].iloc[0]
        st.write(f"GPA HK2 {truth.gpa_hk2:.3f} · Trượt {truth.tc_truot_hk2}/{truth.tc_dang_ky_hk2} tín chỉ · Nợ cuối kỳ {truth.tc_no_cuoi_hk2} tín chỉ.")
        st.write("Kết quả mô phỏng: "+("có cảnh báo" if truth.canh_bao_hk2_mo_phong else "không cảnh báo"))
elif page=="Dự báo từ CSV":
    st.subheader("Dự báo cho danh sách hồ sơ mô phỏng")
    sample=(RELEASE/"mau_nhap_HK1.csv").read_bytes()
    st.download_button("Tải mẫu CSV đầu vào",sample,"mau_nhap_HK1.csv","text/csv")
    uploaded=st.file_uploader("Chọn CSV UTF-8 hoặc xem dự báo trên mẫu 12 hồ sơ",type="csv")
    try:
        frame=read_csv(uploaded.getvalue() if uploaded else sample)
        output=predict(frame,bundle)
        tiers_csv=load_two_tier()
        if tiers_csv is not None:
            output=output.assign(tang_canh_bao=output["diem_nguy_co"].map(lambda s:tier_label(float(s),tiers_csv)))
            c_all,c_g,c_y,c_r=st.columns(4)
            c_all.metric("Tổng hồ sơ",len(output))
            c_g.metric("🟢 Tầng Xanh",int(output["tang_canh_bao"].str.startswith("🟢").sum()))
            c_y.metric("🟡 Tầng Vàng",int(output["tang_canh_bao"].str.startswith("🟡").sum()))
            c_r.metric("🔴 Tầng Đỏ",int(output["tang_canh_bao"].str.startswith("🔴").sum()))
        st.write(f"{len(output)} hồ sơ · {int(output.du_bao_hk2.sum())} hồ sơ đạt ngưỡng đơn F1 ({bundle['threshold']:.4f}).")
        st.dataframe(output,hide_index=True,width="stretch")
        st.download_button("Tải kết quả dự báo",csv_bytes(output),"du_bao_HK2_mo_phong.csv","text/csv")
    except (UnicodeError,ValueError,pd.errors.ParserError) as exc:
        st.error(str(exc))
else:
    st.subheader("Tạo hồ sơ tùy chỉnh & sinh bộ dữ liệu thử nghiệm trực tiếp")
    st.caption("Mọi hồ sơ tại đây mang mã SYN-HK-DEMO-* (dữ liệu mô phỏng thử nghiệm tương tác), chạy trực tiếp trên mô hình Logistic Regression và cặp ngưỡng 2 tầng đã đóng băng.")
    tiers=load_two_tier()

    if "demo_single" not in st.session_state:
        st.session_state["demo_single"]=random_student_profile("vang")
    if "demo_dataset" not in st.session_state:
        st.session_state["demo_dataset"]=generate_demo_dataset(6,balanced=True)

    def apply_single_preset(mode):
        prof=random_student_profile(mode)
        st.session_state["demo_single"]=prof
        for k,v in prof.items():
            st.session_state[f"w_{k}"]=v

    st.markdown("### 1. Thử nhanh 1 hồ sơ sinh viên (kéo thanh trượt hoặc bấm Random)")
    b1,b2,b3,b4=st.columns(4)
    b1.button("🎲 Random 1 hồ sơ",on_click=apply_single_preset,args=("random",),width="stretch")
    b2.button("🟢 Mẫu an toàn (Xanh)",on_click=apply_single_preset,args=("xanh",),width="stretch")
    b3.button("🟡 Mẫu cận ngưỡng (Vàng)",on_click=apply_single_preset,args=("vang",),width="stretch")
    b4.button("🔴 Mẫu nguy cơ cao (Đỏ)",on_click=apply_single_preset,args=("do",),width="stretch")

    cur=st.session_state["demo_single"]
    for k,v in cur.items():
        if f"w_{k}" not in st.session_state:
            st.session_state[f"w_{k}"]=v

    c1,c2,c3=st.columns(3)
    with c1:
        gpa_hk1=st.slider("GPA HK1 (thang 4)",0.0,4.0,step=0.05,key="w_gpa_hk1")
        gpa_prev=st.slider("GPA kỳ liền trước (để tính thay đổi GPA)",0.0,4.0,step=0.05,key="w_gpa_ky_truoc")
        gpa_tl=st.slider("GPA tích lũy cuối HK1",0.0,4.0,step=0.05,key="w_gpa_tich_luy_hk1")
    with c2:
        tc_dk=st.select_slider("Tín chỉ đăng ký HK1 (học phần 3 TC)",options=[12,15,18,21],key="w_tc_dang_ky_hk1")
        if st.session_state["w_tc_truot_hk1"]>tc_dk:
            st.session_state["w_tc_truot_hk1"]=tc_dk
        tc_truot=st.select_slider("Tín chỉ trượt HK1",options=list(range(0,tc_dk+1,3)),key="w_tc_truot_hk1")
        st.info(f"Tỷ lệ trượt tự động tính: **{tc_truot/tc_dk*100:.1f}%** · Thay đổi GPA: **{gpa_hk1-gpa_prev:+.2f}**".replace(".",","))
    with c3:
        min_no=tc_truot
        if st.session_state["w_tc_no_cuoi_hk1"]<min_no:
            st.session_state["w_tc_no_cuoi_hk1"]=min_no
        tc_no=st.number_input("Tổng tín chỉ còn nợ cuối HK1 (bước 3)",min_value=min_no,max_value=90,step=3,key="w_tc_no_cuoi_hk1")
        tc_tl=st.number_input("Tổng tín chỉ đã tích lũy (bước 3)",min_value=0,max_value=150,step=3,key="w_tc_tich_luy_hk1")
        cb_auto=int((2*tc_truot>tc_dk) or (tc_no>24) or (gpa_hk1<1.0))
        st.info(f"Trạng thái cảnh báo HK1 (tự tính theo 3 điều kiện): **{'Có cảnh báo (1)' if cb_auto else 'Không cảnh báo (0)'}**")

    single_raw={
        "gpa_hk1":gpa_hk1,"gpa_ky_truoc":gpa_prev,"gpa_tich_luy_hk1":gpa_tl,
        "tc_dang_ky_hk1":tc_dk,"tc_truot_hk1":tc_truot,"tc_no_cuoi_hk1":tc_no,"tc_tich_luy_hk1":tc_tl,
    }
    single_rec=make_valid_record(1,single_raw)
    single_df=pd.DataFrame([single_rec])[[ID,"is_synthetic",*features]]
    single_pred=predict(single_df,bundle).iloc[0]
    score=float(single_pred.diem_nguy_co)

    m1,m2,m3,m4=st.columns(4)
    m1.metric("Điểm nguy cơ HK2",percent(score))
    m2.metric("Ngưỡng đơn F1",percent(float(single_pred.nguong)))
    m3.metric("Dự báo nhị phân","Cảnh báo" if single_pred.du_bao_hk2 else "Dưới ngưỡng")
    m4.metric("Phân tầng 2 mức",tier_label(score,tiers))

    if tiers is not None:
        t_v,t_d=tiers
        if score>=t_d:
            st.error(f"**Mức Đỏ** (điểm ≥ {t_d:.4f}) — Ưu tiên cố vấn học tập liên hệ và gặp trực tiếp.")
        elif score>=t_v:
            st.warning(f"**Mức Vàng** ({t_v:.4f} ≤ điểm < {t_d:.4f}) — Gửi nhắc nhở tự động và tài liệu ôn tập.")
        else:
            st.success(f"**Mức Xanh** (điểm < {t_v:.4f}) — Theo dõi tiến độ bình thường.")

    if st.button("➕ Thêm hồ sơ đang chỉnh vào Dataset thử nghiệm bên dưới"):
        cur_ds=st.session_state["demo_dataset"]
        next_idx=len(cur_ds)+1
        new_row=pd.DataFrame([make_valid_record(next_idx,single_raw)])
        st.session_state["demo_dataset"]=pd.concat([cur_ds,new_row],ignore_index=True)
        st.success(f"Đã thêm hồ sơ {new_row.iloc[0][ID]} vào bảng dataset bên dưới.")

    with st.expander("Xem giải thích đóng góp 9 đặc trưng của hồ sơ này (log-odds)",expanded=True):
        w_single=contributions(single_df,bundle).iloc[0].sort_values(key=abs,ascending=False)
        st.dataframe(
            pd.DataFrame({
                "Đặc trưng":w_single.index.map(NAMES),
                "Giá trị HK1":single_df.iloc[0][w_single.index].to_numpy(dtype=float).round(3),
                "Đóng góp (log-odds)":w_single.round(4).to_numpy(),
            }),
            hide_index=True,
            width="stretch",
        )

    st.divider()
    st.markdown("### 2. Tạo & chỉnh sửa bộ Dataset thử nghiệm (nhiều sinh viên + nút Random)")
    d1,d2,d3,d4=st.columns([1.1,1.3,1.2,1.0])
    n_gen=d1.number_input("Số hồ sơ muốn sinh",min_value=3,max_value=100,value=10,step=1)
    gen_mode=d2.selectbox("Kiểu phân bổ khi Random",["Pha trộn đều Xanh / Vàng / Đỏ","Ngẫu nhiên tự nhiên"])
    if d3.button("🎲 Random bộ dữ liệu mới",width="stretch"):
        st.session_state["demo_dataset"]=generate_demo_dataset(int(n_gen),balanced=(gen_mode=="Pha trộn đều Xanh / Vàng / Đỏ"))
    if d4.button("🔄 Reset 6 mẫu mặc định",width="stretch"):
        st.session_state["demo_dataset"]=generate_demo_dataset(6,balanced=True)

    edit_cols=["gpa_hk1","gpa_ky_truoc","gpa_tich_luy_hk1","tc_dang_ky_hk1","tc_truot_hk1","tc_no_cuoi_hk1","tc_tich_luy_hk1"]
    st.caption("Thầy/Cô có thể nhấp đúp trực tiếp vào bất kỳ ô nào bên dưới (hoặc bấm dấu + cuối bảng để thêm dòng) — hệ thống sẽ tự chuẩn hóa bội số 3 tín chỉ, tự tính tỷ lệ trượt/cảnh báo HK1 và dự báo ngay.")
    edited=st.data_editor(
        st.session_state["demo_dataset"][edit_cols],
        num_rows="dynamic",
        width="stretch",
        column_config={
            "gpa_hk1":st.column_config.NumberColumn("GPA HK1",min_value=0.0,max_value=4.0,step=0.05,format="%.2f"),
            "gpa_ky_truoc":st.column_config.NumberColumn("GPA kỳ trước",min_value=0.0,max_value=4.0,step=0.05,format="%.2f"),
            "gpa_tich_luy_hk1":st.column_config.NumberColumn("GPA tích lũy",min_value=0.0,max_value=4.0,step=0.05,format="%.2f"),
            "tc_dang_ky_hk1":st.column_config.NumberColumn("TC ĐK HK1",min_value=12,max_value=21,step=3),
            "tc_truot_hk1":st.column_config.NumberColumn("TC trượt HK1",min_value=0,max_value=21,step=3),
            "tc_no_cuoi_hk1":st.column_config.NumberColumn("Tổng TC nợ",min_value=0,max_value=90,step=3),
            "tc_tich_luy_hk1":st.column_config.NumberColumn("TC tích lũy",min_value=0,max_value=150,step=3),
        },
        key="demo_data_editor",
    )

    clean_rows=[]
    for idx,r in enumerate(edited.fillna(0).to_dict(orient="records"),start=1):
        clean_rows.append(make_valid_record(idx,r))

    if clean_rows:
        valid_full=pd.DataFrame(clean_rows)
        valid_input=valid_full[[ID,"is_synthetic",*features]]
        batch_pred=predict(valid_input,bundle)
        batch_pred["tang_canh_bao"]=batch_pred["diem_nguy_co"].map(lambda s:tier_label(float(s),tiers))

        view=valid_input[[ID,"gpa_hk1","gpa_tich_luy_hk1","tc_dang_ky_hk1","tc_truot_hk1","tc_no_cuoi_hk1","canh_bao_hk1_mo_phong"]].copy()
        view["Điểm nguy cơ"]=batch_pred["diem_nguy_co"].map(percent)
        view["Dự báo F1"]=batch_pred["du_bao_hk2"].map({1:"Cảnh báo",0:"Dưới ngưỡng"})
        view["Phân tầng 2 mức"]=batch_pred["tang_canh_bao"]
        view.columns=["Mã mô phỏng","GPA HK1","GPA TL","TC ĐK","TC trượt","TC nợ","CB HK1","Điểm nguy cơ","Dự báo F1","Phân tầng 2 mức"]

        k1,k2,k3,k4=st.columns(4)
        k1.metric("Tổng hồ sơ",len(batch_pred))
        k2.metric("🟢 Tầng Xanh",int(batch_pred["tang_canh_bao"].str.startswith("🟢").sum()))
        k3.metric("🟡 Tầng Vàng",int(batch_pred["tang_canh_bao"].str.startswith("🟡").sum()))
        k4.metric("🔴 Tầng Đỏ",int(batch_pred["tang_canh_bao"].str.startswith("🔴").sum()))

        st.dataframe(view,hide_index=True,width="stretch")
        dl1,dl2=st.columns(2)
        dl1.download_button("⬇️ Tải Dataset đầu vào chuẩn CSV (dùng lại được ở tab CSV)",csv_bytes(valid_input),"dataset_tuy_chinh_HK1.csv","text/csv",width="stretch")
        dl2.download_button("⬇️ Tải Kết quả dự báo kèm phân tầng (.csv)",csv_bytes(batch_pred),"ket_qua_du_bao_tuy_chinh.csv","text/csv",width="stretch")
    else:
        st.info("Bảng đang trống. Hãy bấm 'Random bộ dữ liệu mới' hoặc thêm dòng để chạy dự báo.")
