# Home Credit · DS111 · Nhóm 1

Dashboard Streamlit khảo sát hai chiến dịch Cash và Card. Ba trang EDA dùng thống kê của 109.593 khách trên tập phát triển. Bốn Case Study trình bày kiểm định phân bổ, so sánh mô hình, đánh giá chính sách và hồ sơ rủi ro.

## Chạy ứng dụng

Dùng Python 3.13 và chạy từ thư mục gốc của repo.

```sh
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

Trên Streamlit Community Cloud, chọn nhánh `main` và tệp `dashboard/app.py`.

## Phạm vi dữ liệu

- `dashboard/eda.json.gz` chứa thống kê, bảng hiển thị và phân phối đã tính theo fold, chiến dịch, khu vực và nhóm tuổi. Có 477 tổ hợp từ 20 khách trở lên. Các tổ hợp rỗng hoặc dưới ngưỡng chỉ có trạng thái.
- Nút tải CSV xuất bảng thống kê 40 biến gốc. Repo không chứa tệp hồ sơ khách hàng.
- `dashboard/tables` và `results` chứa kết quả tổng hợp phục vụ bốn Case Study. Bộ lọc EDA không thay đổi mẫu đánh giá Holdout gồm 27.399 khách.
- Nhóm thực hiện phân tích và xây dựng dashboard gốc. Bản công khai được điều chỉnh với sự hỗ trợ của Codex để chạy bằng bảng tổng hợp trên Streamlit Community Cloud.
