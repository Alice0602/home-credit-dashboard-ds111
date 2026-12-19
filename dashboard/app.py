"""Home Credit DS111. Streamlit nạp các thống kê đã tính cho từng bộ lọc."""
import gzip
import json
from io import StringIO
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import show
from controls import eda_controls, header_nav
from data import read_study_cases
from layout import BLUE, TEAL, num, panel
from study_cases import render_study_cases

HERE = Path(__file__).resolve().parent
st.set_page_config(page_title="Home Credit · EDA & Study Case", page_icon="📊", layout="wide")
st.html(HERE / "style.css")


@st.cache_resource
def load_eda():
    with gzip.open(HERE / "eda.json.gz", "rt", encoding="utf8") as file:
        return json.load(file)


@st.cache_resource
def load_cases():
    return read_study_cases()


def bars(values, key, height, percent=False, color=BLUE):
    fig = go.Figure(go.Bar(
        **values, orientation="h", marker_color=color, textposition="outside",
        textfont={"size": 12, "color": "#314261"}, cliponaxis=False,
        hovertemplate="<b>%{customdata}</b><br>%{text}<extra></extra>",
    ))
    fig.update_xaxes(range=[0, max(max(values["x"]), 0.001) * 1.22], nticks=6,
                     tickformat=".0%" if percent else ",d", griddash="dot", tickfont_size=11)
    fig.update_yaxes(type="category", showgrid=False, ticks="outside", tickcolor="white", ticklen=6)
    show(fig, height, key=key)


def display_table(rows):
    st.dataframe(pd.DataFrame(rows[1:], columns=rows[0]), hide_index=True, width="stretch")


def overview(group):
    tiles, panels, jobs, missing, note, rates, explanation = group["overview"]
    st.html(tiles)
    st.html(panels)
    left, right = st.columns(2)
    with left.container(border=True, key="box_charts1"):
        panel("Khách hàng theo nghề nghiệp", "Số khách")
        bars(jobs, "ov_jobs", 226)
    with right.container(border=True, key="box_charts2"):
        panel("Biến có tỷ lệ trống cao nhất", "Trước xử lý")
        bars(missing, "ov_missing", 226, True)
    st.html(note)
    with st.expander("Hình 3 · Tỷ lệ chuyển đổi theo chiến dịch trong 30 ngày"):
        display_table(rates)
        st.html(explanation)


def before(group):
    tiles, missing, counts, audit, note = group["before"]
    st.html(tiles)
    left, right = st.columns(2)
    with left.container(border=True, key="box_app1"):
        panel("Tỷ lệ ô trống trong CSV", "12 biến cao nhất")
        bars(missing, "bef_top12", 390, True)
    with right.container(border=True, key="box_app2"):
        panel("Số ô trống trong mỗi hồ sơ", "CSV gốc · số khách")
        bars(counts, "bef_groups", 190)
        panel("Kiểm tra tính hợp lệ")
        display_table(audit)
    st.html(note)
    with st.container(border=True, key="box_app3"):
        panel("Chất lượng dữ liệu theo từng biến", "40 biến gốc")
        df = pd.read_csv(StringIO(group["csv"])).iloc[:, 5:].round(3)
        st.dataframe(df, hide_index=True, width="stretch")


def flag_summary(n, count):
    """Phân vị nội suy tuyến tính của biến nhị phân từ số lượng cờ bật."""
    p = count / n

    def quantile(q):
        return max(0, min(1, (n - 1) * q - (n - count - 1)))

    q1, median, q3 = [quantile(q) for q in (0.25, 0.5, 0.75)]
    width = 1.5 * (q3 - q1)
    freq = {str(k): v for k, v in enumerate([n - count, count]) if v}
    outside = sum(v for k, v in freq.items() if not q1 - width <= int(k) <= q3 + width)
    stats = [n, 0, len(freq), quantile(0), q1, median, p, q3, quantile(1),
             (n * p * (1 - p) / (n - 1)) ** 0.5, outside if width else None]
    return list(freq), list(freq.values()), stats


def explore(group, cfg):
    panel("Khám phá biến mới và cờ thiếu")
    first, second = st.columns([1, 2])
    kind = first.selectbox("Loại biến", ["Biến mới", "Cờ thiếu"], key="feature_kind")
    derived, flags = group["features"]
    options = range(7) if kind == "Biến mới" else range(7, 48)
    i = second.selectbox("Tên biến", options, format_func=lambda k: cfg["names"][k])
    st.caption(cfg["captions"][i])
    labels, counts, values = derived[i] if i < 7 else flag_summary(group["n"], flags[i - 7])
    left, right = st.columns([1.6, 1])
    with left:
        panel("Phân phối giá trị", "Số khách")
        fig = go.Figure(go.Bar(x=list(range(len(labels))), y=counts, customdata=labels,
                               marker_color=TEAL, name="Sau xử lý",
                               hovertemplate="%{customdata}<br>%{y:,d} khách<extra>Sau xử lý</extra>"))
        step = 3 if len(labels) > 14 else 1
        fig.update_xaxes(tickmode="array", tickvals=list(range(0, len(labels), step)),
                         ticktext=[v.split(" – ")[0] for v in labels[::step]], showgrid=False)
        fig.update_yaxes(rangemode="tozero", tickformat=",d")
        show(fig, 305, True, key="feature_dist")
    with right:
        panel("Thống kê mô tả")
        keys = ["Có giá trị", "Ô trống", "Giá trị khác nhau", "Nhỏ nhất", "Q1", "Trung vị",
                "Trung bình", "Q3", "Lớn nhất", "Độ lệch chuẩn", "Ngoài ngưỡng 1,5 IQR"]
        text = [num(v, 3).rstrip("0").rstrip(",") if v is not None else "—" for v in values]
        st.dataframe(pd.DataFrame({"Chỉ số": keys, "Sau xử lý": text}),
                     hide_index=True, width="stretch", height=320)


def after(group, cfg):
    tiles, intro, derived, original, note = group["after"]
    st.html(tiles)
    st.html(intro)
    left, right = st.columns(2)
    with left.container(border=True, key="box_app4"):
        panel("Tỷ lệ cần điền của các biến mới", "Trước khi điền")
        bars(derived, "aft_new", 275, True, TEAL)
    with right.container(border=True, key="box_app5"):
        panel("Tỷ lệ cần điền của biến gốc", "Sau chuẩn hóa")
        bars(original, "aft_orig", 275, True, TEAL)
    st.html(note)
    with st.container(border=True, key="box_app6"):
        explore(group, cfg)


def eda(page):
    filters, download = eda_controls()
    data = load_eda()
    cfg = data["config"]
    fold, *chosen = filters
    key = str(fold) + "".join(str(opts.index(val)) for opts, val in zip(cfg["filters"][1:], chosen))
    state = cfg["states"][key]
    if state != "ok":
        info = ("Không có khách hàng phù hợp." if state == "empty" else
                "Nhóm có dưới 20 khách nên bản công khai ẩn thống kê chi tiết.")
        st.info(info + " Hãy đổi điều kiện hoặc chọn Đặt lại.")
        st.stop()
    group = data["groups"][key]
    download.download_button("Tải CSV", data=group["csv"].encode("utf-8-sig"),
                             file_name=f"HomeCredit_Dev_{fold or 'all'}_40_bien.csv",
                             mime="text/csv", type="primary", icon=":material/download:",
                             width="stretch", on_click="ignore")
    if page == "Tổng quan":
        overview(group)
    elif page == "Trước xử lý":
        before(group)
    else:
        after(group, cfg)


page = header_nav()
if page == "Study Case":
    render_study_cases(load_cases())
else:
    eda(page)

with st.expander("Nguồn dữ liệu và cách tính", icon=":material/info:"):
    st.markdown("""**Home Credit · DAZONE 2026**

- Ba trang EDA dùng thống kê tổng hợp từ 109.593 khách Dev. Mỗi fold được điền thiếu bằng trung vị học từ bốn fold còn lại (seed 42). Biến phân loại thiếu nhận mã __MISSING__.
- Bộ lọc chỉ áp dụng cho EDA. Nhóm dưới 20 khách được ẩn. Tệp CSV tải về chứa thống kê của 40 biến gốc.
- Case 1 kiểm tra phân bổ trên Dev. Case 2 so sánh mô hình trên Dev và trình bày riêng đánh giá trên Holdout. Case 3 và 4 dùng 27.399 khách Holdout để đánh giá quy tắc đã chọn. KTC là khoảng tin cậy.""")
