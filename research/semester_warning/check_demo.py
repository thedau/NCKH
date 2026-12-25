"""Smoke-check the packaged app, CSV input and frozen model explanations."""
from semester_demo import DATA, RELEASE, HERE, ID, load_model, predict, contributions, read_csv
from streamlit.testing.v1 import AppTest
import pandas as pd


def main():
    model=load_model()
    raw=(RELEASE/"mau_nhap_HK1.csv").read_bytes()
    data=read_csv(raw)
    expected=predict(data,model)
    assert expected.equals(predict(data.assign(canh_bao_hk2_mo_phong=1,gpa_hk2=4),model))
    assert len(contributions(data,model))==12
    for bad in [data.drop(columns="gpa_hk1"), data.assign(is_synthetic=False),
                data.assign(tc_no_cuoi_hk1=-1),data.assign(gpa_hk1=float("nan")),
                pd.concat([data,data.iloc[:1]])]:
        try: predict(bad,model)
        except ValueError: pass
        else: raise AssertionError("Invalid input accepted")
    at=AppTest.from_file(str(HERE/"dashboard.py"),default_timeout=90).run()
    results=pd.read_csv(RELEASE/"so_sanh.csv").query("mo_hinh=='Logistic HK1'").set_index("nam")
    def accuracy(year):
        return f"{results.loc[year,'accuracy']*100:.2f}%".replace(".",",")
    assert not at.exception and at.metric[0].value==accuracy("Y4")
    assert any("30.000" in c.value for c in at.caption)
    at.sidebar.selectbox[0].set_value("Y5").run()
    assert at.metric[0].value==accuracy("Y5") and not at.exception
    at.sidebar.radio[0].set_value("Giải thích một hồ sơ").run()
    for kind in ["Cảnh báo nhầm","Bỏ sót","Phát hiện đúng"]:
        selector=next(w for w in at.selectbox if w.label=="Ca minh họa")
        selector.set_value(kind).run()
        assert not at.exception and len(at.dataframe[0].value)==9
    at.sidebar.radio[0].set_value("Dự báo từ CSV").run()
    assert not at.exception and at.dataframe[0].value[expected.columns].equals(expected)
    assert "tang_canh_bao" in at.dataframe[0].value.columns
    at.file_uploader[0].set_value(("demo.csv",raw,"text/csv")).run()
    assert not at.exception and at.dataframe[0].value[expected.columns].equals(expected)
    at.file_uploader[0].set_value(("bad.csv",b"a,a\n1,2","text/csv")).run()
    assert len(at.error)==1 and not at.exception and not at.dataframe
    at.sidebar.radio[0].set_value("Tạo hồ sơ / Dataset thử nghiệm").run()
    assert not at.exception and len(at.dataframe)>=2
    for btn_label in [
        "🎲 Random 1 hồ sơ",
        "🟢 Mẫu an toàn (Xanh)",
        "🟡 Mẫu cận ngưỡng (Vàng)",
        "🔴 Mẫu nguy cơ cao (Đỏ)",
        "➕ Thêm hồ sơ đang chỉnh vào Dataset thử nghiệm bên dưới",
        "🎲 Random bộ dữ liệu mới",
        "🔄 Reset 6 mẫu mặc định",
    ]:
        btn=next(b for b in at.button if b.label==btn_label)
        btn.click().run()
        assert not at.exception
    assert at.metric[4].value=="6"
    print("PASS: both evaluation years, three case types, CSV upload + 2-tier tags, rejection, interactive custom/Random tab (7 buttons), explanations and frozen inference")


if __name__=="__main__":
    main()
