"""Biểu đồ Plotly cho EDA và 4 Case Study. Chỉ chuyển các thống kê tổng hợp sang trình duyệt."""

import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import MISSING, NAMES
from layout import BLUE, ORANGE, ROSE, TEAL, num, panel, pct

JOBS = {
    "WORKER": "Công nhân",
    "OTHER": "Khác",
    "FARMER": "Nông dân",
    "SALESMAN": "Bán hàng",
    "ADMINISTRATIVE": "Hành chính",
    "XNA": "Chưa rõ (XNA)",
    "SERVICES": "Dịch vụ",
    "ENGINEER": "Kỹ sư",
}
GRID = "#e8edf5"


# 1. Định dạng chung cho các biểu đồ
def show(fig, height=252, legend=False, key=None):
    fig.update_layout(
        template="none",
        height=height,
        margin={"t": 8, "b": 8, "l": 6, "r": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, Arial, sans-serif", "size": 12, "color": "#42516a"},
        hoverlabel={"bgcolor": "#172943", "font_color": "white", "bordercolor": "#172943"},
        showlegend=legend,
        legend={"orientation": "h", "x": 0, "y": 1.14},
        separators=",.",
        bargap=0.34,
        barcornerradius=3,
    )
    fig.update_xaxes(automargin=True, gridcolor=GRID, zeroline=False, fixedrange=True)
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False, fixedrange=True)
    st.plotly_chart(fig, theme=None, width="stretch", config={"displayModeBar": False}, key=key)


def bars(series, color=BLUE, percent=False, height=226, sort=True, key=None):
    series = series.sort_values(ascending=True, kind="stable") if sort else series.iloc[::-1]
    labels = [NAMES.get(k, k) for k in series.index]
    values = [pct(v) if percent else num(v) for v in series]
    trace = go.Bar(
        y=labels,
        x=series.to_list(),
        orientation="h",
        marker_color=color,
        text=values,
        textposition="outside",
        textfont={"size": 12, "color": "#314261"},
        cliponaxis=False,
        customdata=list(series.index),
        hovertemplate="<b>%{customdata}</b><br>%{text}<extra></extra>",
    )
    fig = go.Figure(trace)
    high = max(float(series.max()), 0.001)
    fig.update_xaxes(
        range=[0, high * 1.22],
        nticks=6,
        tickformat=".0%" if percent else ",d",
        griddash="dot",
        tickfont_size=11,
    )
    fig.update_yaxes(type="category", showgrid=False, ticks="outside", tickcolor="white", ticklen=6)
    show(fig, height, key=key)


def overview_charts(d, q):
    a, b = st.columns(2)
    with a.container(border=True, key="box_charts1"):
        panel("Khách hàng theo nghề nghiệp", "Số khách")
        bars(d.raw.cli_job.fillna("Trống").replace(JOBS).value_counts(), key="ov_jobs")
    with b.container(border=True, key="box_charts2"):
        panel("Biến có tỷ lệ trống cao nhất", "Trước xử lý")
        bars(q["Tỷ lệ trống CSV (%)"].head(8) / 100, BLUE, True, key="ov_missing")


def distribution(series):
    # Tính ranh giới các khoảng một lần để so sánh trước và sau trên cùng trục.
    # Histogram bỏ giá trị thiếu. Với biến phân loại, giữ nhóm trống để thấy mã đã điền.
    combined = pd.concat(series.values()).dropna()
    numeric = pd.api.types.is_numeric_dtype(combined)
    histogram = numeric and combined.nunique() > 14
    fig = go.Figure()
    if histogram:
        edges = np.histogram_bin_edges(combined.to_numpy(), bins=24)
    else:
        levels = sorted(combined.unique())
        if not numeric and any(col.isna().any() for col in series.values()):
            levels.append("Trống")
    for name, col in series.items():
        if histogram:
            counts = np.histogram(col.dropna(), bins=edges)[0]
            x = (edges[:-1] + edges[1:]) / 2
            hints = [f"{num(lo, 2)} – {num(hi, 2)}" for lo, hi in itertools.pairwise(edges)]
        else:
            values = col.dropna() if numeric else col.fillna("Trống")
            counts = values.value_counts().reindex(levels, fill_value=0)
            x = [str(k).replace(MISSING, "Đã gán mã thiếu") for k in levels]
            hints = x
        fig.add_bar(
            x=list(x),
            y=list(counts),
            name=name,
            customdata=hints,
            marker_color=BLUE if name.startswith("Trước") else TEAL,
            hovertemplate="%{customdata}<br>%{y:,d} khách<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(barmode="group")
    if not histogram:
        fig.update_xaxes(type="category")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(rangemode="tozero", tickformat=",d")
    show(fig, 305, True)


# 2. Case 1. Chọn theo độ lệch trước IPW và giữ cùng thứ tự sau khi gán trọng số.
def love_plot(smd_df: pd.DataFrame, top_n: int = 12):
    top = smd_df.sort_values("abs_smd_before", ascending=False).head(top_n).iloc[::-1]
    labels = [f"{NAMES.get(r.feature, r.feature)} ({r.component})" for r in top.itertuples()]
    fig = go.Figure()
    fig.add_scatter(
        x=top["abs_smd_before"],
        y=labels,
        mode="markers",
        name="Trước IPW",
        marker={"size": 9, "color": ORANGE, "line": {"width": 1, "color": "#b86b0d"}},
        hovertemplate="%{y}<br>Trước IPW: |SMD| = %{x:.4f}<extra></extra>",
    )
    fig.add_scatter(
        x=top["abs_smd_ipw"],
        y=labels,
        mode="markers",
        name="Sau IPW (0,05–0,95)",
        marker={"size": 9, "color": TEAL, "symbol": "diamond"},
        hovertemplate="%{y}<br>Sau IPW: |SMD| = %{x:.4f}<extra></extra>",
    )
    fig.add_vline(
        x=0.10,
        line_dash="dash",
        line_color=ROSE,
        annotation_text="Ngưỡng 0,10",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="|SMD|", range=[-0.005, max(0.21, float(top["abs_smd_before"].max()) * 1.12)])
    fig.update_yaxes(showgrid=False)
    show(fig, 335, legend=True, key="case1_love")


def permutation_plot(null_df: pd.DataFrame, obs_auc: float):
    counts, edges = np.histogram(null_df["auc_h0"].to_numpy(), bins=28)
    centers = (edges[:-1] + edges[1:]) / 2
    fig = go.Figure()
    fig.add_bar(
        x=centers,
        y=counts,
        name="Phân phối hoán vị H₀ (1.999 lần)",
        marker_color="#9ec3fa",
        hovertemplate="AUC ≈ %{x:.4f}<br>%{y} lần hoán vị<extra></extra>",
    )
    fig.add_vline(
        x=obs_auc,
        line_width=2.4,
        line_color=ROSE,
        annotation_text=f"Quan sát: {num(obs_auc, 4)}",
        annotation_position="top left",
    )
    fig.add_vline(x=0.50, line_dash="dot", line_color="#62718a")
    fig.update_xaxes(title_text="ROC-AUC dự đoán chiến dịch", range=[0.485, 0.555])
    fig.update_yaxes(title_text="Số lần hoán vị")
    show(fig, 215, legend=True, key="case1_perm")


# 3. Case 2. Rút gọn nhãn trên trục, giữ nguyên tên đầy đủ trong bảng và khi rê chuột.
def short_names(names):
    return (
        names.str.replace("Base: Mean/Mode + Logistic S", "Base", regex=False)
        .str.replace("-Learner", "", regex=False)
        .str.replace("(tuning)", "tinh chỉnh", regex=False)
        .str.replace("Transformed-outcome", "TO", regex=False)
    )


def qini_dev_chart(dev_df: pd.DataFrame):
    ordered = dev_df.sort_values("Trung bình", ascending=True, kind="stable")
    colors = [
        TEAL if "LightGBM S" in m else (BLUE if m.startswith("Base") else "#8ea4c8")
        for m in ordered["Mô hình"]
    ]
    fig = go.Figure(
        go.Bar(
            y=short_names(ordered["Mô hình"]),
            x=ordered["Trung bình"],
            orientation="h",
            marker_color=colors,
            text=[num(v, 3) for v in ordered["Trung bình"]],
            textposition="outside",
            cliponaxis=False,
            customdata=ordered[["42", "7", "2026", "Mô hình"]].values.tolist(),
            hovertemplate=(
                "<b>%{customdata[3]}</b><br>TB 3 seed: %{x:.3f}<br>"
                "Seed 42: %{customdata[0]:.3f}<br>Seed 7: %{customdata[1]:.3f}<br>Seed 2026: %{customdata[2]:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_xaxes(title_text="Qini hiệu chỉnh trên Dev (×1.000)", range=[0, 1.72], griddash="dot")
    fig.update_yaxes(showgrid=False)
    show(fig, 340, key="case2_dev")


def qini_holdout_chart(hold_df: pd.DataFrame, target_kind: str = "vay"):
    col_q = f"Qini {target_kind}"
    col_lo = f"KTC thấp {target_kind}"
    col_hi = f"KTC cao {target_kind}"
    ordered = hold_df.sort_values(col_q, ascending=True, kind="stable")
    err_plus = (ordered[col_hi] - ordered[col_q]).to_list()
    err_minus = (ordered[col_q] - ordered[col_lo]).to_list()
    fig = go.Figure(
        go.Scatter(
            x=ordered[col_q],
            y=short_names(ordered["Mô hình"]),
            mode="markers",
            marker={"size": 9, "color": BLUE if target_kind == "vay" else TEAL},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": err_plus,
                "arrayminus": err_minus,
                "color": "#7b8da8",
                "thickness": 1.5,
            },
            customdata=ordered[["Mô hình", col_lo, col_hi]].values.tolist(),
            hovertemplate="<b>%{customdata[0]}</b><br>Qini: %{x:.2f}<br>KTC 95%: %{customdata[1]:.2f} đến %{customdata[2]:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=ROSE)
    fig.update_xaxes(title_text=f"Qini {target_kind} theo đề trên Holdout (kèm KTC 95%)")
    fig.update_yaxes(showgrid=False)
    show(fig, 340, key=f"case2_hold_{target_kind}")


# 4. Case 3. Khoảng tin cậy có thể lệch về một phía nên tính hai độ dài riêng.
def policy_aipw_chart(pol_df: pd.DataFrame, prop_key: str):
    sub = pol_df[pol_df["propensity"].eq(prop_key)].copy()
    label_map = {"products": "Tổng sản phẩm", "cash": "Ký vay tiền mặt", "card": "Mở thẻ tín dụng"}
    policy_map = {"base": "Base (Logistic S)", "lightgbm_s": "LightGBM S-Learner"}
    fig = go.Figure()
    for p_code, color in [("base", BLUE), ("lightgbm_s", TEAL)]:
        rows = sub[sub["policy"].eq(p_code)].set_index("outcome").reindex(["products", "cash", "card"])
        y_labels = [label_map[k] for k in rows.index]
        fig.add_bar(
            name=policy_map[p_code],
            x=y_labels,
            y=rows["delta_per_10000"],
            marker_color=color,
            error_y={
                "type": "data",
                "symmetric": False,
                "array": (rows["ci95_high"] - rows["delta_per_10000"]).to_list(),
                "arrayminus": (rows["delta_per_10000"] - rows["ci95_low"]).to_list(),
                "color": "#334155",
                "thickness": 1.5,
            },
            customdata=rows[["ci95_low", "ci95_high"]].values.tolist(),
            hovertemplate="<b>%{x}</b><br>Chênh so với All-Cash: %{y:+.2f} / 10.000 khách<br>KTC 95%: %{customdata[0]:+.2f} đến %{customdata[1]:+.2f}<extra>%{fullData.name}</extra>",
        )
    fig.add_hline(y=0.0, line_dash="dash", line_color=ROSE)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Chênh so với All-Cash (/10.000 khách)")
    fig.update_xaxes(showgrid=False)
    show(fig, 330, legend=True, key=f"case3_pol_{prop_key}")


def subgroup_chart(sub_df: pd.DataFrame, outcome_col: str):
    valid = sub_df[sub_df["status"].eq("estimated") & sub_df["outcome"].eq(outcome_col)].copy()
    name_map = {
        "North": "Miền Bắc",
        "Central": "Miền Trung",
        "South": "Miền Nam",
        "A": "Nhóm rủi ro A",
        "B": "Nhóm rủi ro B",
        "C": "Nhóm rủi ro C",
        "D": "Nhóm rủi ro D",
        "E": "Nhóm rủi ro E",
    }
    valid["label"] = valid["group"].map(name_map).fillna(valid["group"])
    valid = valid.iloc[::-1]
    colors = [TEAL if lo > 0 else BLUE for lo in valid["ci95_low_pp"]]
    fig = go.Figure(
        go.Scatter(
            x=valid["uplift_cash_minus_card_pp"],
            y=valid["label"],
            mode="markers",
            marker={"size": 9, "color": colors},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": (valid["ci95_high_pp"] - valid["uplift_cash_minus_card_pp"]).to_list(),
                "arrayminus": (valid["uplift_cash_minus_card_pp"] - valid["ci95_low_pp"]).to_list(),
                "color": "#64748b",
                "thickness": 1.5,
            },
            customdata=valid[["n", "ci95_low_pp", "ci95_high_pp"]].values.tolist(),
            hovertemplate="<b>%{y}</b> (n = %{customdata[0]:,d})<br>Cash − Card: %{x:+.2f} điểm %<br>KTC 95%: %{customdata[1]:+.2f} đến %{customdata[2]:+.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=ROSE)
    fig.update_xaxes(title_text="Chênh lệch Cash trừ Card (điểm %, kèm KTC 95%)")
    fig.update_yaxes(showgrid=False)
    show(fig, 330, key=f"case3_sub_{outcome_col}")


def tradeoff_chart(trade_df: pd.DataFrame, y_col: str, y_title: str, key_suffix: str):
    fig = go.Figure()
    # 5. Case 4. Nối các hạn ngạch theo thứ tự tăng dần. Hình thoi là quy tắc theo dấu uplift.
    prefix = "historical_default" if "historical_default" in y_col else "products"
    columns = [f"{prefix}_ci95_{side}_per_10000" for side in ["low", "high"]]
    interval = "<br>KTC 95%: %{customdata[0]:+.2f} đến %{customdata[1]:+.2f}"
    for m_code, label, color, dash in [
        ("base", "Base (Logistic S)", ORANGE, "dash"),
        ("lightgbm_s", "LightGBM S-Learner", BLUE, "solid"),
    ]:
        quotas = trade_df[
            trade_df["model"].eq(m_code) & trade_df["policy"].str.startswith("quota_")
        ].sort_values("share_card")
        curr = trade_df[trade_df["model"].eq(m_code) & trade_df["policy"].eq("current")]
        fig.add_scatter(
            x=quotas["share_card"] * 100,
            y=quotas[y_col],
            mode="lines+markers",
            name=label,
            line={"color": color, "width": 2.3, "dash": dash},
            marker={"size": 6},
            customdata=quotas[columns].values.tolist(),
            hovertemplate="Tỷ lệ gửi Card: %{x:.1f}%<br>Chênh lệch: %{y:+.2f} / 10.000 khách"
            + interval
            + "<extra>"
            + label
            + "</extra>",
        )
        if not curr.empty:
            fig.add_scatter(
                x=curr["share_card"] * 100,
                y=curr[y_col],
                mode="markers",
                name=f"Quy tắc {label.split()[0]} ({num(curr['share_card'].iloc[0] * 100, 2)}%)",
                marker={
                    "size": 11,
                    "symbol": "diamond",
                    "color": "#152642",
                    "line": {"width": 1.5, "color": "white"},
                },
                customdata=curr[columns].values.tolist(),
                hovertemplate="Quy tắc đề xuất: %{x:.2f}% Card<br>Chênh lệch: %{y:+.2f}"
                + interval
                + "<extra>%{fullData.name}</extra>",
            )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#64748b")
    fig.update_xaxes(title_text="Tỷ lệ khách được chọn gửi Card (%)")
    fig.update_yaxes(title_text=y_title)
    show(fig, 320, legend=True, key=f"case4_trade_{key_suffix}")


def risk_profile_chart(risk_df: pd.DataFrame, metric: str = "history_default"):
    # Mỗi chỉ báo có độ phủ riêng. Ghi cả tử số và mẫu số bên cạnh tỷ lệ khi rê chuột.
    title = "Từng nợ xấu nội bộ" if metric == "history_default" else "Trạng thái tín dụng ≥ 3"
    sub = risk_df[
        risk_df["metric"].eq(metric)
        & risk_df["group"].isin(["top_cash_10pct", "all", "top_card_10pct", "recommended_card"])
    ].copy()
    g_map = {
        "top_cash_10pct": "10% đầu",
        "all": "Holdout",
        "top_card_10pct": "10% cuối",
        "recommended_card": "Chọn Card",
    }
    fig = go.Figure()
    for m_code, label, color in [
        ("base", "Base (Logistic S)", BLUE),
        ("lightgbm_s", "LightGBM S-Learner", TEAL),
    ]:
        rows = sub[sub["model"].eq(m_code)].set_index("group").reindex(list(g_map))
        fig.add_bar(
            name=label,
            x=list(g_map.values()),
            y=rows["rate_among_known"] * 100,
            marker_color=color,
            text=[pct(v, 2) for v in rows["rate_among_known"]],
            textposition="outside",
            cliponaxis=False,
            customdata=np.stack([rows["positive_n"], rows["known_n"]], axis=-1),
            hovertemplate="<b>%{x}</b><br>"
            + title
            + ": %{y:.2f}% (%{customdata[0]:.0f}/%{customdata[1]:.0f} hồ sơ có dữ liệu)<extra>"
            + label
            + "</extra>",
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text=title + " (%)", range=[0, sub.rate_among_known.max() * 127])
    fig.update_xaxes(showgrid=False)
    show(fig, 320, legend=True, key="case4_risk_bars")
