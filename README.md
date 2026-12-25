# Nghiên cứu ứng dụng Trí tuệ nhân tạo trong phân tích tiến độ học tập của sinh viên ICTU

**Mã số đề tài:** `S2026-07-83` · **Đơn vị:** Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) – Đại học Thái Nguyên  
**Nhóm thực hiện:** Đào Hải Nam (Chủ nhiệm) · Lê Trung Kiên · Đỗ Trường Giang · Tạ Ngọc Dương (Lớp CNTT K22D)  
**Giảng viên hướng dẫn:** ThS. Phạm Thị Liên

---

## Hồ sơ sản phẩm chính thức

| Sản phẩm | Tệp |
|---|---|
| **Báo cáo tổng kết (Word – chuẩn mẫu ICTU)** | [S2026-07-83_Dao_Hai_Nam_Bao_cao_tong_ket.docx](S2026-07-83_Dao_Hai_Nam_Bao_cao_tong_ket.docx) |
| **Báo cáo tổng kết (PDF)** | [S2026-07-83_Dao_Hai_Nam_Bao_cao_tong_ket.pdf](S2026-07-83_Dao_Hai_Nam_Bao_cao_tong_ket.pdf) |
| **Slide trình chiếu bảo vệ (PowerPoint · 14 trang)** | [Slide_bao_ve_de_tai_Dao_Hai_Nam.pptx](Slide_bao_ve_de_tai_Dao_Hai_Nam.pptx) |
| **Slide trình chiếu bảo vệ (PDF)** | [Slide_bao_ve_de_tai_Dao_Hai_Nam.pdf](Slide_bao_ve_de_tai_Dao_Hai_Nam.pdf) |

---

## Tóm tắt kết quả chính

- **Thực nghiệm công khai OULAD (V4 · mốc 90 ngày · lịch sử 2014J, 8.444 lượt):** Accuracy **78,87%**, ROC-AUC **83,80%**, Recall **62,55%**; áp dụng cảnh báo 2 tầng (Xanh/Vàng/Đỏ) giảm số ca bỏ sót từ **1.119 xuống 486** (Recall gộp **83,73%**, Precision tầng Đỏ **75,96%**).
- **Web Demo dự báo học kỳ HK1 → HK2 (Y5 · 7.500 hồ sơ mô phỏng độc lập):** Logistic Regression (9 biến HK1) đạt Accuracy **86,51%**, ROC-AUC **88,37%**; cảnh báo 2 tầng giảm số ca bỏ sót từ **518 xuống 202** (Recall gộp **84,86%**, tầng Đỏ chỉ chiếm **9,73%** với Precision **78,49%**).
- **Sẵn sàng dữ liệu thật ICTU:** Công cụ kiểm tra & ẩn danh hóa **HMAC-SHA256** (`research/ictu_onboarding/prepare_ictu_dataset.py`) tuân thủ Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15 & NĐ 356/2025/NĐ-CP.

---

## Chạy nhanh Web Demo (Streamlit · 4 tab)

1. Cài đặt thư viện:
   ```bash
   pip install -r outputs/tong_ket_HK1_HK2_30000/requirements.txt
   ```
2. Khởi chạy giao diện:
   - **Windows:** mở trực tiếp `outputs/tong_ket_HK1_HK2_30000/MO_DEMO.cmd`
   - **Hoặc dòng lệnh:**
     ```bash
     streamlit run research/semester_warning/dashboard.py --server.port 8514
     ```
3. Kiểm thử tự động:
   ```bash
   python research/semester_warning/check_demo.py
   pytest research/ictu_onboarding/test_prepare_ictu.py -q
   ```
