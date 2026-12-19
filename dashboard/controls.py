"""Điều hướng và các bộ lọc dùng chung cho ba trang EDA."""
import streamlit as st
from data import AGES, ALL, REGIONS, UNKNOWN
from layout import brand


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
    return (fold, arm, region, age), g
