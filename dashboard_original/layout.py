"""Các thành phần báo cáo dùng chung. Không đưa hồ sơ cá nhân vào HTML."""

from base64 import b64encode
from html import escape

import pandas as pd
import streamlit as st

from data import TARGETS, UNKNOWN

BLUE = "#2879ed"
TEAL = "#0baf9c"
VIOLET = "#8064dc"
ORANGE = "#f6a544"
ROSE = "#e24a6d"
ICONS = {
    "users": "M15 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2 M12.5 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0 M16 4a4 4 0 0 1 0 7 M18 15q4 1 4 6",
    "layers": "M12 3 2 8l10 5 10-5z M2 12l10 5 10-5 M2 16l10 5 10-5",
    "grid": "M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 17.5h7",
    "cash": "M2 5h20v14H2z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0 M5 12h.5 M18.5 12h.5",
    "card": "M2 7q0-2 2-2h16q2 0 2 2v10q0 2-2 2H4q-2 0-2-2z M2 10h20 M6 15h4",
    "check": "M22 11v1a10 10 0 1 1-6-9 M9 11l3 3 10-10",
}


# Chỉ đổi dấu thập phân và làm tròn ở bước hiển thị. Các phép tính dùng số gốc.
def num(x, digits=0):
    if pd.isna(x):
        return "—"
    return f"{float(x):,.{digits}f}".translate(str.maketrans(",.", ".,"))


def signed(x, digits=2):
    """Dùng dấu cộng cho phần tăng so với mốc đối chiếu."""
    return ("+" if pd.notna(x) and x > 0 else "") + num(x, digits)


def pct(ratio, digits=1):
    if pd.isna(ratio):
        return "—"
    # Ví dụ 1 khách thiếu tuổi trong toàn Dev. Tránh hiển thị thành 0%.
    if 0 < ratio * 100 < 10**-digits:
        return "<" + num(10**-digits, digits) + "%"
    return num(ratio * 100, digits) + "%"


def brand():
    st.html('<div class="brand"><i></i>Home Credit <span>EDA &amp; CASE</span></div>')


def kpis(items):
    cards = []
    for icon, name, value, detail in items:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
            f'stroke="black" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
            f'<path d="{ICONS[icon]}"/></svg>'
        )
        encoded = b64encode(svg.encode()).decode()
        icon_html = f'<i><b style="mask-image:url(data:image/svg+xml;base64,{encoded})"></b></i>'
        cards.append(
            f'<div class="tile kpi"><div class="k-label">{name}{icon_html}</div>'
            f'<div class="k-value">{value}</div><div class="k-detail">{detail}</div></div>'
        )
    st.html('<div class="kpis">' + "".join(cards) + "</div>")


def comparison(a, b):
    return f'{a} <span class="arr">→</span> <span class="new">{b}</span>'


# Vòng tròn dùng số khách để tính góc. Nhãn ở giữa là nhóm đông nhất.
def ring(title, counts, colors):
    counts = counts[counts > 0].sort_values(ascending=False)
    offset, arcs, legend = 0, [], ""
    for label, count in counts.items():
        ratio = count / counts.sum()
        arc = 100 * ratio
        gap = min(0.55, arc * 0.1) if len(counts) > 1 else 0
        color = colors[label]
        hint = escape(f"{label} · {num(count)} khách hàng ({pct(ratio, 2)})")
        arcs.append(f"{color} {offset}% {offset + arc - gap}%, white {offset + arc - gap}% {offset + arc}%")
        offset += arc
        legend += (
            f'<div class="legendrow" title="{hint}"><i style="background:{color}"></i>'
            f"{escape(label)}<b>{pct(ratio)}</b></div>"
        )
    return (
        f'<div class="tile ring"><div class="paneltitle">{title}</div>'
        f'<div class="donut" style="background:conic-gradient({",".join(arcs)})">'
        f"<div><strong>{pct(counts.iloc[0] / counts.sum())}</strong>{escape(counts.index[0])}</div>"
        f'</div><div class="ringlegend">{legend}</div></div>'
    )


def mini_table(title, key, counts):
    total = counts.sum()
    body = "".join(
        f"<tr><td>{escape(str(k))}</td><td>{num(v)}</td><td>{pct(v / total)}</td></tr>"
        for k, v in counts.items()
        if v
    )
    return (
        f'<div class="tile mini"><div class="paneltitle">{title}</div>'
        f"<table><thead><tr><th>{key}</th><th>Số khách</th><th>Tỷ lệ</th></tr></thead>"
        f"<tbody>{body}</tbody><tfoot><tr><td>Tổng</td><td>{num(total)}</td><td>100%</td>"
        f"</tr></tfoot></table></div>"
    )


def overview(d, q, fold):
    n = len(d.raw)
    metrics = [
        ("users", "Khách hàng", num(n), f"Dev · Fold {fold}" if fold else "Dev · 80% mẫu có nhãn"),
        (
            "layers",
            "Số biến",
            comparison(len(d.raw.columns), len(d.final.columns)),
            f"+{len(d.derived)} biến mới · +{len(d.flags)} cờ thiếu",
        ),
        (
            "grid",
            "Tỷ lệ ô trống",
            comparison(
                pct(q["Trống CSV"].sum() / d.raw.size, 2), pct(q["Trống sau xử lý"].sum() / d.raw.size, 0)
            ),
            "Trước → Sau · 40 biến gốc",
        ),
    ]
    # Hai nhãn không loại trừ nhau. Mẫu số của từng tỷ lệ là số khách đã chọn.
    for icon, label, col in zip(["cash", "card"], ["Ký vay", "Mở thẻ"], TARGETS):
        metrics.append(
            (icon, label + " (30 ngày)", pct(d.meta[col].mean(), 2), num(d.meta[col].sum()) + " khách hàng")
        )
    kpis(metrics)
    arms = ring("Chiến dịch", d.meta.arm.value_counts(), {"Cash": BLUE, "Card": TEAL})
    regions = ring(
        "Khu vực liên hệ",
        d.meta.region.value_counts(),
        {"Miền Nam": BLUE, "Miền Bắc": VIOLET, "Miền Trung": ORANGE, UNKNOWN: "#a8bad2"},
    )
    ages = mini_table("Độ tuổi khách hàng", "Tuổi", d.meta.age.value_counts(sort=False))
    edu = d.raw.cli_education.replace(
        {
            "ELEMENTARY_SCHOOL": "Tiểu học",
            "PTCS": "THCS",
            "PTTH": "THPT",
            "BACHELORS": "Đại học",
            "MASTERS": "Thạc sĩ",
        }
    ).fillna(UNKNOWN)
    schools = mini_table("Trình độ học vấn", "Bậc học", edu.value_counts())
    st.html(f'<div class="panels">{arms}{regions}{ages}{schools}</div>')


def insight_cards(cards):
    """Hiển thị 3 thẻ Kiểm định / Kết quả / Insight nghiệp vụ."""
    blocks = []
    for tone, tag, title, body in cards:
        tone_cls = f" {tone}" if tone else ""
        blocks.append(
            f'<div class="insight-card{tone_cls}">'
            f'<div class="insight-tag">{escape(tag)}</div>'
            f'<div class="insight-title">{escape(title)}</div>'
            f'<div class="insight-body">{escape(body)}</div>'
            f"</div>"
        )
    st.html('<div class="insight-grid">' + "".join(blocks) + "</div>")


def panel(title, note=""):
    st.html(f'<div class="paneltitle">{escape(title)}<span>{escape(note)}</span></div>')


def footnote(text):
    st.html(f'<div class="footnote">{escape(text)}</div>')
