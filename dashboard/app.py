"""Khảo sát dữ liệu Dev và đọc kết quả bốn câu hỏi nghiên cứu.

Chạy từ thư mục dashboard bằng python -m streamlit run app.py.
Chỉ ba trang EDA dùng bộ lọc. Các bảng kiểm định giữ đúng mẫu của từng thí nghiệm.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

from charts import bars, distribution, overview_charts
from data import (
    AGES,
    ALL,
    FLAG,
    MISSING,
    NAMES,
    REGIONS,
    TARGETS,
    UNKNOWN,
    paths,
    read_dev,
    read_study_cases,
    study_case_paths,
)
from layout import TEAL, brand, footnote, kpis, num, overview, panel, pct, signed
from study_cases import render_study_cases

st.set_page_config(page_title="Home Credit · EDA & Study Case", page_icon="📊", layout="wide")
st.html(Path(__file__).with_name("style.css"))


# 1. Nạp riêng dữ liệu EDA và kết quả nghiên cứu
# Dùng thời điểm sửa tệp làm khóa. Các phiên dùng chung dữ liệu nên chỉ đọc, không sửa tại chỗ.
def cache_key(files):
    # Khi sửa cấu trúc Dataset, làm mới cả đối tượng mà phiên Streamlit cũ đang giữ.
    sources = (*files, Path(__file__).with_name("data.py"))
    return tuple((str(path), path.stat().st_mtime_ns) for path in sources)


@st.cache_resource(show_spinner="Đang đối chiếu dữ liệu CSV và Parquet…", max_entries=2)
def load(modified):
    return read_dev()


@st.cache_resource(show_spinner="Đang nạp kết quả kiểm định 4 Study Case…", max_entries=2)
def load_cases(modified):
    return read_study_cases()


def reset():
    st.session_state.update(fold=0, arm=ALL, region=ALL, age=ALL)


def header_nav():
    with st.container(key="heading"):
        left, right = st.columns([1, 2.5], vertical_alignment="center")
        with left:
            brand()
        views = ["Tổng quan", "Trước xử lý", "Sau xử lý", "Study Case"]
        page = right.radio(
            "Trang báo cáo",
            views,
            horizontal=True,
            label_visibility="collapsed",
            key="pages",
        )
    return page


# 2. Lọc khách hàng trước khi tính lại các chỉ số và xuất bảng theo biến
def eda_controls():
    """Fold k chỉ gồm khách thuộc phần validation của lần chia thứ k."""
    with st.container(key="filters"):
        a, b, c, e, f, g = st.columns([1, 1, 1, 1, 0.82, 0.92], vertical_alignment="bottom")
        fold = a.selectbox(
            "Dev · 5 fold",
            range(6),
            key="fold",
            format_func=lambda k: f"Fold {k}" if k else "Toàn bộ Dev",
            help="Chọn nhóm validation theo seed 42. Các chỉ số được tính trên khách hàng của nhóm đã chọn.",
        )
        arm = b.selectbox("Chiến dịch", [ALL, "Cash", "Card"], key="arm")
        region = c.selectbox("Khu vực", [ALL, *REGIONS.values(), UNKNOWN], key="region")
        age = e.selectbox("Nhóm tuổi", [ALL, *AGES, UNKNOWN], key="age")
        f.button("Đặt lại", icon=":material/restart_alt:", on_click=reset, width="stretch")
    try:
        full = load(cache_key(paths()))
        d = full.select(arm, region, age, fold)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không đọc được dữ liệu Home_credit. Kiểm tra thư mục nguồn. {exc}")
        st.stop()
    if d.raw.empty:
        st.info("Không có khách hàng phù hợp. Hãy đổi điều kiện hoặc chọn Đặt lại.")
        st.stop()
    q = d.quality()
    # Ghi điều kiện lọc vào CSV để có thể đối chiếu sau khi tải. Không xuất từng hồ sơ.
    export = q.reset_index()
    for label, value in [
        ("Nhóm tuổi", age),
        ("Khu vực", region),
        ("Chiến dịch", arm),
        ("Số khách", len(d.raw)),
        ("Tập", f"Dev fold {fold}" if fold else "Dev"),
    ]:
        export.insert(0, label, value)
    g.download_button(
        "Tải CSV",
        data=export.to_csv(index=False, float_format="%.5f").encode("utf-8-sig"),
        file_name=f"HomeCredit_Dev_{fold or 'all'}_40_bien.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
        width="stretch",
        on_click="ignore",
        help="Tải thống kê ô trống của 40 biến gốc theo bộ lọc hiện tại.",
    )
    return fold, d, q


# 3. Phân biệt ô trống có sẵn trong CSV và ô được đưa về thiếu sau khi kiểm tra
def before(d, q):
    valid, invalid = d.loan_audit()
    ratio = pct(invalid / valid, 2) if valid else "—"
    n = len(d.raw)
    empty = q["Trống CSV"].sum()
    xna = d.raw.select_dtypes(exclude="number").eq("XNA").sum().sum()
    age = d.raw.cli_age.le(0).sum()
    # Một hồ sơ có thể thiếu nhiều biến. Đếm một lần sau khi chuẩn hóa XNA và tuổi.
    rows = d.original_missing().any(axis=1).sum()
    months = d.raw.cli_emp_period.gt(12 * (d.raw.cli_age + 1))
    raw_missing = d.raw.isna().sum(axis=1)
    kpis(
        [
            ("users", "Khách hàng", num(n), f"{len(q)} biến gốc"),
            ("grid", "Ô trống trong CSV", num(empty), pct(empty / d.raw.size, 2) + " tổng số ô"),
            (
                "layers",
                "Hồ sơ thiếu sau chuẩn hóa",
                num(rows),
                pct(rows / n, 2) + " · " + num(n - rows) + " hồ sơ đủ",
            ),
            ("card", "Mã XNA", num(xna), "Trong các biến phân loại"),
            ("check", "Ô cần điền", num(q["Cần điền"].sum()), "Sau chuẩn hóa 40 biến gốc"),
        ]
    )
    l, r = st.columns(2)
    with l.container(border=True, key="box_app1"):
        panel("Tỷ lệ ô trống trong CSV", "12 biến cao nhất")
        bars(q["Trống CSV"].head(12) / n, percent=True, height=390, key="bef_top12")
    with r.container(border=True, key="box_app2"):
        panel("Số ô trống trong mỗi hồ sơ", "CSV gốc · số khách")
        groups = pd.cut(
            raw_missing,
            [-1, 0, 5, 10, 15, 20, 40],
            labels=["0 ô", "1–5 ô", "6–10 ô", "11–15 ô", "16–20 ô", "21–40 ô"],
        )
        bars(groups.value_counts(sort=False), height=190, sort=False, key="bef_groups")
        panel("Kiểm tra tính hợp lệ")
        st.dataframe(
            pd.DataFrame(
                {
                    "Điều kiện": [
                        "Tuổi ≤ 0",
                        "Tuổi dương dưới 18",
                        "Tháng làm việc > 12 × (tuổi + 1)",
                        "Vay trung bình < vay nhỏ nhất",
                    ],
                    "Số khách": [
                        num(age),
                        num(d.raw.cli_age.between(1, 17).sum()),
                        num(months.sum()),
                        num(invalid),
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )
    # Báo cáo chỉ chia cho số khách có đủ cả mức vay trung bình và mức vay tối thiểu.
    footnote(
        f"CSV có {num(raw_missing.gt(0).sum())} hồ sơ trống ít nhất một ô. Sau khi quy {num(xna)} mã XNA và "
        f"{num(age)} tuổi không dương về thiếu, con số này là {num(rows)}. Giữ nguyên tuổi dương dưới 18 và số tháng làm việc bất thường. "
        f"Trong {num(valid)} khách có đủ hai mức vay, {num(invalid)} khách ({ratio}) có mức vay tối thiểu "
        f"vượt trung bình. Còn {num(n - valid)} khách thiếu đầu vào. Giữ hai cột gốc và đánh dấu thiếu "
        "ở biến chênh lệch cho hai nhóm này. Chênh lệch bằng 0 vẫn hợp lệ."
    )
    with st.container(border=True, key="box_app3"):
        panel("Chất lượng dữ liệu theo từng biến", "40 biến gốc")
        st.dataframe(q.reset_index().round(3), hide_index=True, width="stretch")


# 4. Kiểm tra kết quả sau khi điền thiếu ngoài fold
def after(d, q):
    # Chỉ đếm số ô được điền trong 40 biến gốc. Các biến mới có biểu đồ riêng.
    n = len(d.final)
    flags = d.flags
    codes = d.final.select_dtypes(exclude="number").eq(MISSING).sum().sum()
    numeric = q["Cần điền"].sum() - codes
    kpis(
        [
            ("users", "Khách hàng", num(n), "Ghép theo customer_id"),
            (
                "layers",
                "Biến sau xử lý",
                num(len(d.final.columns)),
                f"{len(q)} gốc · {len(d.derived)} mới · {len(flags)} cờ",
            ),
            ("check", "Ô trống còn lại", num(d.final.isna().sum().sum()), "Toàn bộ biến sau xử lý"),
            ("grid", "Ô điền trung vị", num(numeric), "Trong các biến gốc dạng số"),
            ("card", "Ô gán mã thiếu", num(codes), "Các biến phân loại gốc"),
        ]
    )
    footnote(
        "Bộ 88 biến dùng để khảo sát sau xử lý. Mô hình Base dùng 39 biến gốc, điền bằng trung bình "
        "hoặc giá trị phổ biến nhất. Các mô hình khác có thể dùng tập biến riêng."
    )
    l, r = st.columns(2)
    with l.container(border=True, key="box_app4"):
        panel("Tỷ lệ cần điền của các biến mới", "Trước khi điền")
        rates = pd.Series({k: d.final[k + FLAG].mean() if k + FLAG in flags else 0 for k in d.derived})
        bars(rates, TEAL, True, 275, key="aft_new")
    with r.container(border=True, key="box_app5"):
        panel("Tỷ lệ cần điền của biến gốc", "Sau chuẩn hóa")
        bars(q.nlargest(8, "Cần điền")["Cần điền"] / n, TEAL, True, 275, key="aft_orig")
    footnote(
        "Mỗi fold được điền bằng trung vị của bốn fold còn lại. Biến phân loại dùng mã __MISSING__. "
        "Cờ thiếu bằng 1 khi giá trị bị thiếu trước khi điền. Ô đã điền không phải là quan sát mới."
    )
    with st.container(border=True, key="box_app6"):
        panel("Khám phá biến mới và cờ thiếu")
        a, b = st.columns([1, 2])
        kind = a.selectbox("Loại biến", ["Biến mới", "Cờ thiếu"], key="feature_kind")
        key = b.selectbox(
            "Tên biến", list(d.derived) if kind == "Biến mới" else flags, format_func=feature_label
        )
        st.caption(d.derived.get(key, "Bằng 1 nếu thiếu giá trị của " + key.removesuffix(FLAG) + "."))
        inspect_series({"Sau xử lý": d.final[key]})


def feature_label(key):
    return f"{NAMES.get(key.removesuffix(FLAG), key)}  ·  {key}"


# 5. Thống kê mô tả theo kiểu dữ liệu
def stats(col, label):
    # Ngưỡng 1,5 IQR chỉ giúp nhận diện giá trị cần xem xét. Không loại khách khỏi mẫu.
    result = {
        "Thống kê": label,
        "Có giá trị": num(col.count()),
        "Ô trống": num(col.isna().sum()),
        "Giá trị khác nhau": num(col.nunique()),
    }
    if pd.api.types.is_numeric_dtype(col):
        q1, median, q3 = col.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        outside = col.lt(q1 - 1.5 * iqr) | col.gt(q3 + 1.5 * iqr)
        for name, value in zip(
            ["Nhỏ nhất", "Q1", "Trung vị", "Trung bình", "Q3", "Lớn nhất", "Độ lệch chuẩn"],
            [col.min(), q1, median, col.mean(), q3, col.max(), col.std()],
        ):
            result[name] = num(value, 3).rstrip("0").rstrip(",")
        result["Ngoài ngưỡng 1,5 IQR"] = num(outside.sum()) if iqr > 0 else "—"
    else:
        counts = col.value_counts()
        result["Phổ biến nhất"] = str(counts.index[0]) if len(counts) else "—"
        result["Số lần xuất hiện"] = num(counts.max())
        result["Mã XNA"] = num(col.eq("XNA").sum())
        result["Mã __MISSING__"] = num(col.eq(MISSING).sum())
    return result


def inspect_series(series):
    left, right = st.columns([1.6, 1])
    with left:
        panel("Phân phối giá trị", "Số khách")
        distribution(series)
    with right:
        panel("Thống kê mô tả")
        table = pd.DataFrame([stats(col, label) for label, col in series.items()]).set_index("Thống kê").T
        st.dataframe(table.rename_axis("Chỉ số").reset_index(), hide_index=True, width="stretch", height=320)


# 6. Hiển thị trang đang chọn
page = header_nav()
if page == "Study Case":
    try:
        bundle = load_cases(cache_key(study_case_paths()))
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Không nạp được bảng kết quả Study Case. Hãy chạy quy trình phân tích trước. {exc}")
        st.stop()
    render_study_cases(bundle)
else:
    fold, d, q = eda_controls()
    if page == "Tổng quan":
        overview(d, q, fold)
        overview_charts(d, q)
        # Một khách mua cả hai sản phẩm chỉ được tính một lần khi đếm số khách.
        products = d.meta[TARGETS].sum(axis=1)
        footnote(
            f"Trong {num(len(products))} khách đang chọn, {num(products.gt(0).sum())} khách có ít nhất một sản phẩm "
            f"trong 30 ngày. Có {num(products.eq(2).sum())} khách vừa ký vay vừa mở thẻ, "
            f"nên tổng số sản phẩm là {num(products.sum())}."
        )
        with st.expander("Hình 3 · Tỷ lệ chuyển đổi theo chiến dịch trong 30 ngày"):
            # Dùng mẫu đã lọc. Chỉ tính chênh lệch khi còn khách ở cả hai chiến dịch.
            grouped = d.meta.groupby("arm")[TARGETS]
            rates = grouped.mean().reindex(["Cash", "Card"]).dropna()
            table = rates.map(lambda value: pct(value, 2))
            table.columns = ["Ký vay", "Mở thẻ"]
            table.insert(0, "Số khách", grouped.size().map(num))
            if len(rates) == 2:
                delta = (rates.loc["Cash"] - rates.loc["Card"]) * 100
                table.loc["Cash trừ Card (điểm %)"] = ["—", *(signed(v, 3) for v in delta)]
            st.dataframe(table.rename_axis("Chiến dịch").reset_index(), hide_index=True, width="stretch")
            st.caption("Đây là chênh lệch quan sát trước IPW. Hai nhóm có thể khác nhau từ trước chiến dịch.")
    elif page == "Trước xử lý":
        before(d, q)
    elif page == "Sau xử lý":
        after(d, q)

with st.expander("Nguồn dữ liệu và cách tính", icon=":material/info:"):
    csv, parquet, *_ = paths()
    st.markdown(
        f"""**Home Credit · DAZONE 2026**
- Ba trang **Tổng quan**, **Trước xử lý** và **Sau xử lý** khảo sát 109.593 khách của tập phát triển (`data/{csv.name}` ghép 1-1 với `data/processed/{parquet.name}` qua `customer_id`). Biến số được điền bằng trung vị học từ 4 fold còn lại (seed 42). Biến phân loại dùng mã `__MISSING__`.
- Khi chạy, dashboard chỉ đọc bảng kết quả tổng hợp cho Study Case. Không nạp từng hồ sơ Holdout. **Case 1** kiểm tra phân bổ trên Dev. **Case 2** so sánh mô hình trên Dev và trình bày riêng kết quả đánh giá trên Holdout. **Case 3 và 4** dùng 27.399 khách Holdout để đánh giá quy tắc đã chọn.
- Các bảng tổng hợp lấy từ `results/tables/`, `results/case3_4/tables/` và `dashboard/tables/`. KTC là khoảng tin cậy. Xem `dashboard/README.md` để tra nguồn và cách tính."""
    )
