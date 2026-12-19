# Home Credit – Khám phá dữ liệu Cash và Card

Mỗi dòng là một khách hàng. Chiến dịch được phân bổ là Cash hoặc Card. Hai kết quả trong 30 ngày là ký khoản vay và mở thẻ. Một khách có thể thực hiện cả hai.

**Mở nhanh** bằng cách nhấp đúp [Chay_dashboard.cmd](Chay_dashboard.cmd). Nếu cần cài thư viện, mở PowerShell tại thư mục `dashboard` và chạy

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Giữ cấu trúc thư mục của dự án. Ứng dụng tìm `data`, `references` và `results` ở thư mục cha. Có thể đặt biến môi trường `HOME_CREDIT_DIR` trỏ đến thư mục gốc nếu dữ liệu nằm ở nơi khác.

[Ảnh trang Tổng quan](Tong_quan.png) · [Ảnh trang Study Case](Study_case.png) · [Notebook EDA](../notebooks/00_kham_pha_du_lieu_eda.ipynb)

## 1. Phạm vi dữ liệu

Ba trang EDA đọc 109.593 khách Dev từ `data/train.csv`. Trang Study Case đọc các bảng kết quả tổng hợp. Khi mở dashboard, ứng dụng không đọc `data/test.csv`, không tuỳ chỉnh mô hình theo Holdout và không xuất dữ liệu từng khách.

**Khi thuyết trình**, có thể giải thích rằng nhóm dùng Dev để khám phá dữ liệu và chọn mô hình. Các kết quả Holdout ở Case 2–4 là phần đánh giá đã tính cho 27.399 khách. Bộ lọc EDA không thay đổi mẫu đánh giá.

Chọn **Đặt lại** để đối chiếu với toàn Dev. Fold k là nhóm dùng để đánh giá ở lượt k của phép chia năm phần với seed 42. Khi chọn một fold, hệ thống chỉ hiển thị khách thuộc phần đó.

## 2. Đối chiếu với mục 4 của báo cáo

### 2.1. Tổng quan và Hình 3

- Có 60.490 khách nhận Cash và 49.103 khách nhận Card. Tỷ lệ ký vay và mở thẻ dùng số khách trong nhóm đang chọn làm mẫu số.
- Trên toàn Dev, 6.486 khách ký vay và 2.972 khách mở thẻ. Có 489 khách thực hiện cả hai nên 8.969 khách tạo 9.458 sản phẩm.
- Mở bảng dưới hai biểu đồ để so sánh Cash với Card. Chênh lệch trước khi gán trọng số là +0,757 điểm phần trăm cho vay và −0,234 điểm phần trăm cho thẻ. Chỉ tính chênh lệch nếu bộ lọc còn đủ hai nhóm. Kết quả chưa tách ảnh hưởng của khác biệt hồ sơ.

### 2.2. Trước xử lý

| Cần kiểm tra | Cách đếm trên toàn Dev |
| --- | --- |
| Ô trống gốc | 1.028.055 ô trên 109.593 × 40 ô, tương ứng 23,45%. |
| Hồ sơ có ô trống gốc | 109.021 khách có ít nhất một ô trống trong CSV. |
| Hồ sơ thiếu sau chuẩn hóa | Quy 9.782 mã XNA và một tuổi 0 về thiếu. Có 109.093 hồ sơ thiếu ít nhất một biến gốc, chiếm 99,54%. Còn 500 hồ sơ đủ dữ liệu. |
| Hồ sơ cần đối soát | Giữ tám khách 17 tuổi và bốn hồ sơ có số tháng làm việc lớn hơn 12 × (tuổi + 1). |
| Hai mức vay bất nhất | 28.208 trên 109.135 khách có đủ hai mức vay, tương ứng 25,85%. Loại 458 hồ sơ thiếu đầu vào khỏi mẫu số của phép kiểm tra này. |

Giữ hai mức vay gốc. Đánh dấu thiếu ở biến chênh lệch khi thiếu đầu vào hoặc khi trung bình nhỏ hơn tối thiểu. Chênh lệch bằng 0 vẫn hợp lệ. Nút **Tải CSV** xuất thống kê của 40 biến gốc kèm điều kiện lọc.

### 2.3. Sau xử lý

Ghép `dashboard_oof.parquet` và `dev_folds.csv` trong `data/processed` với CSV qua `customer_id`. Mỗi phần dùng trung vị học từ bốn phần còn lại. Biến phân loại thiếu được gán mã `__MISSING__`. Cờ thiếu ghi nhận tình trạng trước khi điền.

Bộ 88 biến phục vụ khảo sát gồm 40 biến gốc, 7 biến mới và 41 cờ. Trong 40 biến gốc, 983.876 ô số được điền trung vị và 53.962 ô phân loại được gán mã thiếu. Base dùng 39 biến gốc, điền bằng trung bình hoặc giá trị phổ biến nhất. Nhóm loại `ratio_monthly_amt_l6m_vs_n6m` khỏi mô hình do chưa xác định được thời điểm chốt dữ liệu.

## 3. Đọc kết quả bốn Case Study

### 3.1. Phân bổ chiến dịch và IPW – Bảng 3

AUC ngoài fold là 0,5458. AUC 0,5460 thuộc phép kiểm định riêng trên 25% Dev. Phần này tình cờ cũng có 27.399 khách như Holdout. Trong 1.999 lần tráo nhãn, không lần nào đạt mức quan sát. Cộng một vào cả tử và mẫu cho p = 0,0005.

IPW gán trọng số theo nghịch đảo xác suất nhận chiến dịch. Khi chặn xác suất trong khoảng 0,05–0,95, độ lệch chuẩn hóa tuyệt đối lớn nhất giảm từ 0,1879 xuống 0,0242. Biểu đồ chỉ vẽ 12 thành phần lệch nhất trước IPW. Các thẻ số liệu xét đủ 112 thành phần.

### 3.2. Ăn lấn sản phẩm và Qini – Bảng 4

Tỷ số ăn lấn bằng phần giảm mở thẻ chia cho phần tăng ký vay sau IPW. Kết quả 19,54% dùng số chưa làm tròn. Khoảng tin cậy (KTC) 95% từ −4,26% đến +46,42% chứa 0. Chưa đủ bằng chứng kết luận có ăn lấn.

- Bảng 4 dùng Qini theo công thức DAZONE, nhân 1.000. Điểm Dev trung bình của Base là 2,06 và LightGBM S là 1,90. Biểu đồ Holdout mặc định dùng năm mô hình này. Có thể chọn riêng mười cấu hình của notebook 02b. KTC lấy theo từng lần chạy với 300 mẫu bootstrap.
- Biểu đồ Dev dùng Qini hiệu chỉnh nhân 1.000, trung bình qua seed 42, 7 và 2026. Hai notebook có 6 và 10 cấu hình, trong đó 4 cấu hình trùng nhau. Sau khi đối chiếu còn 12 cấu hình riêng. Base đạt 1,433 và LightGBM S ban đầu đạt 1,288. TO là phương pháp transformed outcome.
- Mở bảng dưới biểu đồ để xem từng seed. Điểm Logistic tương tác và LightGBM S tinh chỉnh lấy từ đầu ra đã làm tròn đến ba chữ số thập phân. Mười cấu hình còn lại giữ độ chính xác của CSV 02b đến bước hiển thị. Chỉ so sánh điểm trên cùng tập và theo cùng công thức.

### 3.3. Chọn chiến dịch theo khách hàng – Bảng 5 và 6

All-Cash gửi Cash cho mọi người. AIPW kết hợp dự báo kết quả và trọng số theo xác suất nhận chiến dịch. Mỗi chênh lệch được quy về 10.000 khách Holdout. KTC dùng 1.000 lần lấy mẫu lại theo khách hàng, seed 42.

Bảng 5 dùng hồi quy logistic 50 biến. All-Cash đạt 891,44 sản phẩm. Base cao hơn 0,73 và LightGBM S cao hơn 9,76. Hai KTC đều chứa 0. Khi đổi cách tính xác suất phân bổ, các thẻ, biểu đồ chính và bảng chi tiết cùng cập nhật. LightGBM S lần lượt tăng 9,37 và 9,94 theo hai cách kiểm tra độ nhạy. Quyết định gửi Card giữ nguyên cho 45 khách của Base và 3.248 khách của LightGBM S.

Bảng 6 giữ mô hình phân bổ chính. Chọn nhãn ký vay hoặc mở thẻ để xem chênh lệch Cash trừ Card theo điểm phần trăm. KTC xét riêng từng nhóm. Muốn so sánh mức tác động giữa hai nhóm cần kiểm định trực tiếp hiệu của hai ước lượng.

### 3.4. Hồ sơ tín dụng và hạn ngạch Card – Bảng 7 đến 9

Tỷ lệ trong Bảng 7–8 chỉ xét khách có thông tin của từng chỉ báo. Ví dụ, 10% cuối bảng Base có 2.740 khách nhưng chỉ 185 người có dữ liệu trạng thái tín dụng. Trong đó 38 người ở mức 3 trở lên, tương ứng 20,54%. Trạng thái này có trước chiến dịch.

Bảng 7 làm tròn lên khi chọn hai đầu bảng. Bảng 9 lấy phần nguyên nên hạn ngạch 10% có 2.739 khách. Hình thoi đánh dấu quyết định theo dấu tổng uplift. Di chuột vào từng mốc để xem KTC. Phần chênh ở nhóm từng nợ xấu vẫn chia cho toàn bộ 27.399 khách. Mỗi KTC xét riêng một mốc, chưa đủ để chọn tỷ lệ Card tối ưu.

## 4. Tra nguồn và cập nhật kết quả

| Tệp | Vai trò |
| --- | --- |
| [app.py](app.py) | Điều hướng, bộ lọc, xuất CSV và thống kê EDA. |
| [data.py](data.py) | Đường dẫn, kiểm tra khóa và ghép bảng theo mã khách hoặc tên mô hình. |
| [study_cases.py](study_cases.py) | Cách chọn chỉ tiêu và diễn giải theo mục 5 của báo cáo. |
| [charts.py](charts.py), [layout.py](layout.py), [style.css](style.css) | Biểu đồ, thẻ, định dạng số và bố cục theo chiều rộng màn hình. |
| `results/tables/` | Kiểm định phân bổ, IPW, bảng thiếu theo chiến dịch và kết quả notebook 02b. |
| `results/case3_4/tables/` | Giá trị chính sách, phân nhóm, hồ sơ tín dụng và đường đánh đổi. |
| [tables](tables/) | Bốn bảng bổ sung đã có sẵn để mở dashboard. |

**Chỉ khi cần tạo lại bốn bảng bổ sung**, dùng môi trường Python của dự án đã cài thư viện ở `../requirements.txt`, cài thêm `lxml` và chạy `python prepare_tables.py` từ thư mục dashboard.

1. [prepare_tables.py](prepare_tables.py) đọc đầu ra đã lưu của notebook 02 ở các ô 35, 52 và 53 (đếm từ 0) để tạo `case2_seeds.csv` và `case2_main.csv`. Giữ các bảng kết quả trong notebook khi lưu.
2. Bước đánh giá riêng này đọc `data/test.csv` và dự đoán `data/processed/case2_holdout.csv`, kiểm tra khóa và tách biệt với Dev. Mô hình phân bổ của Case 1 được học lại trên Dev để tính `case3_refit.csv`. Các dự đoán uplift đã lưu được giữ nguyên.
3. Tạo `case4_intervals.csv` bằng cách lấy mẫu lại trên cùng danh sách khách cho từng hạn ngạch. Đối chiếu ước lượng điểm với kết quả gốc trước khi ghi. Chương trình chỉ ghi vào `dashboard/tables/`.

KTC tỷ số ăn lấn, hệ số Spearman, Qini khi xếp theo xác suất mua và so sánh cặp giữa hai chính sách được ghi theo mục 5.2–5.3 của báo cáo. Nếu thay phiên bản phân tích, đối chiếu lại các diễn giải trong [study_cases.py](study_cases.py).

## 5. Kiểm tra trước khi trình bày

Chạy `python -m unittest test_dashboard.py -v` trong thư mục dashboard. [Bộ kiểm thử](test_dashboard.py) kiểm tra khóa, điền trung vị từng fold, số hồ sơ thiếu, mẫu số khoản vay, các mốc báo cáo và điều khiển trên giao diện.

Để tự kiểm tra nhanh, chọn tuổi **Chưa rõ** rồi chọn **Card**. Ứng dụng sẽ báo không có khách phù hợp. Chọn **Đặt lại** để trở về 109.593 khách. Mở Case 3 và đổi ba cách tính xác suất để xem mức tăng cập nhật tương ứng.
