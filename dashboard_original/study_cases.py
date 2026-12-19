"""Bốn Case Study của báo cáo. Bộ lọc EDA không thay đổi các mẫu kiểm định này."""

import pandas as pd
import streamlit as st

from charts import (
    love_plot,
    permutation_plot,
    policy_aipw_chart,
    qini_dev_chart,
    qini_holdout_chart,
    risk_profile_chart,
    subgroup_chart,
    tradeoff_chart,
)
from data import PRIMARY, PROPENSITIES, StudyCaseBundle
from layout import comparison, footnote, insight_cards, kpis, num, panel, pct, signed

CASE_OPTIONS = [
    "Case 1 · Phân bổ và IPW",
    "Case 2 · Ăn lấn và Qini",
    "Case 3 · Chính sách AIPW",
    "Case 4 · Hồ sơ rủi ro",
]


def render_study_cases(bundle: StudyCaseBundle):
    # Chỉ dựng biểu đồ của mục đang mở. Các mục còn lại dùng chung bảng kết quả đã nạp.
    choice = st.radio(
        "Chọn Study Case", CASE_OPTIONS, horizontal=True, label_visibility="collapsed", key="case_tabs"
    )
    pages = [_render_case1, _render_case2, _render_case3, _render_case4]
    pages[CASE_OPTIONS.index(choice)](bundle)


# 1. Kiểm tra độ cân bằng trước và sau khi áp dụng IPW trên Dev
def _render_case1(b):
    s = b.summary
    perm = s["permutation"]
    # Ngưỡng chính được chọn trên Dev. So sánh thêm ngưỡng 0,01 để xem ảnh hưởng của trọng số lớn.
    clipping = b.clipping.set_index("clip")
    main = clipping.loc[s["primary_clip"]]
    other = clipping.loc[s["sensitivity_clip"]]
    count = len(b.balance_smd)
    missing = b.missing.loc["f_ever_default"]
    auc_check = s["permutation_without_loan_volumes"]["auc"]

    kpis(
        [
            (
                "check",
                "AUC ngoài fold",
                num(s["auc_oof"], 4),
                f"Trên 25% Dev dùng kiểm định · {num(perm['auc'], 4)}",
            ),
            (
                "layers",
                "Kiểm định hoán vị",
                f"p = {num(perm['p_value'], 4)}",
                f"{num(perm['exceedances'])} / {num(perm['permutations'])} lần lệch ít nhất bằng thực tế",
            ),
            (
                "grid",
                "|SMD| lớn nhất",
                comparison(num(s["max_smd_before"], 4), num(main.max_abs_smd, 4)),
                "Trước và sau IPW",
            ),
            (
                "card",
                "|SMD| ≥ 0,10",
                comparison(num(s["smd_before_ge_01"]), num(main.smd_ge_010)),
                f"Trong {count} thành phần đối chiếu",
            ),
            (
                "users",
                "Cỡ mẫu hiệu dụng",
                num(main.ess),
                f"{pct(main.ess / s['n_train'], 2)} số khách trên Dev",
            ),
        ]
    )

    # Phép hoán vị dùng một phần Dev có cùng kích thước với Holdout nhưng khác khách.
    insight_cards(
        [
            (
                "",
                "Kiểm định phân bổ",
                "Hồ sơ giúp phân biệt nhẹ hai chiến dịch",
                (
                    f"Trên {num(perm['n'])} khách của Dev, AUC đạt {num(perm['auc'], 4)}. "
                    f"Khoảng 95% khi tráo nhãn là {num(perm['null_ci_95'][0], 4)} đến {num(perm['null_ci_95'][1], 4)}. "
                    "Chưa rõ khác biệt do cách phân chiến dịch hay cách lấy mẫu."
                ),
            ),
            (
                "teal",
                "Dữ liệu thiếu",
                "Thông tin nợ xấu nội bộ thiếu nhiều hơn ở nhóm Cash",
                (
                    f"Tỷ lệ thiếu là {pct(missing.missing_rate_cash, 2)} ở Cash và {pct(missing.missing_rate_card, 2)} ở Card. "
                    f"Khi bỏ hai biến mức vay bất thường, AUC vẫn đạt {num(auc_check, 4)}."
                ),
            ),
            (
                "amber",
                "Bảng 3 · Ngưỡng chính",
                "Chặn xác suất trong khoảng 0,05–0,95",
                (
                    f"So với ngưỡng 0,01–0,99, trọng số tối đa giảm từ {num(other.max_ipw)} xuống {num(main.max_ipw)}. "
                    f"|SMD| lớn nhất giảm từ {num(other.max_abs_smd, 4)} xuống {num(main.max_abs_smd, 4)}."
                ),
            ),
        ]
    )

    left, right = st.columns([1.15, 1])
    with left.container(border=True, key="box_c1_left"):
        panel("Độ lệch chuẩn hóa trước và sau IPW", "12 thành phần lệch nhất trước IPW")
        love_plot(b.balance_smd, top_n=12)
    with right.container(border=True, key="box_c1_right"):
        panel("AUC khi tráo nhãn chiến dịch", f"{num(perm['permutations'])} lần · 25% Dev")
        permutation_plot(b.permutation_null, perm["auc"])
        panel("So sánh ngưỡng chặn", "Cash trừ Card · điểm phần trăm")
        # Hiển thị số sau làm tròn, giữ nguyên số gốc để tính chênh lệch.
        rows = []
        for bounds, row in [("0,05–0,95", main), ("0,01–0,99", other)]:
            rows.append(
                {
                    "Ngưỡng": bounds,
                    "IPW tối đa": num(row.max_ipw),
                    "ESS": num(row.ess),
                    "|SMD| max": num(row.max_abs_smd, 4),
                    "Ký vay": signed(row.delta_cash_sign_30d_pp, 3),
                    "Mở thẻ": signed(row.delta_card_sign_30d_pp, 3),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    footnote(
        "Hồi quy logistic ước lượng xác suất nhận Cash ngoài fold trên Dev. "
        "Phần 25% Dev dùng để kiểm định hoán vị tách biệt với Holdout."
    )


# 2. Tách điểm Qini theo đề và điểm hiệu chỉnh để tránh so sánh hai thang đo
def _render_case2(b):
    primary = b.clipping.set_index("clip").loc[b.summary["primary_clip"]]
    loan = primary.delta_cash_sign_30d_pp
    card = primary.delta_card_sign_30d_pp
    # Lấy tỷ số trước khi làm tròn. Khi số khoản vay tăng thêm không dương, tỷ số không xác định.
    ratio = -card / loan if loan > 0 else float("nan")
    main = b.case2_main
    base = main.loc[main["Mô hình"].str.startswith("Base:")].iloc[0]
    adjusted = b.case2_dev.set_index("Mô hình")["Trung bình"]

    kpis(
        [
            ("cash", "Ký vay sau IPW", signed(loan, 3), "Cash trừ Card · điểm % trên Dev"),
            ("card", "Mở thẻ sau IPW", signed(card, 3), "Cash trừ Card · điểm % trên Dev"),
            ("layers", "Tỷ số ăn lấn", pct(ratio, 2), "KTC 95% từ −4,26% đến +46,42%"),
            ("check", "Qini Dev của Base", num(base["Dev TB"], 2), "Bảng 4 · công thức DAZONE × 1.000"),
            ("grid", "Spearman của Base", "+0,99984 / −1", "Uplift và xác suất mua · vay / thẻ"),
        ]
    )

    # KTC của tỷ số và so sánh thứ hạng lấy từ mục 5.2 của báo cáo.
    insight_cards(
        [
            (
                "",
                "Ăn lấn sản phẩm",
                "Ước tính giảm khoảng 20 thẻ trên 100 khoản vay tăng thêm",
                (
                    "KTC 95% qua 400 lần bootstrap chứa 0. Chưa đủ bằng chứng rằng ưu tiên Cash làm giảm số thẻ. "
                    "Tỷ số này cũng không cho biết ai đã chuyển từ thẻ sang vay."
                ),
            ),
            (
                "teal",
                "Độ ổn định trên Dev",
                "Base dẫn đầu về Qini hiệu chỉnh trung bình",
                (
                    f"Qua ba seed 42, 7 và 2026, Base đạt {num(adjusted[base['Mô hình']], 3)}. "
                    f"Trong bốn mô hình chính còn lại, LightGBM S cao nhất với {num(adjusted['LightGBM S-Learner'], 3)}. "
                    "Nhóm dùng hai quy tắc này ở Case 3."
                ),
            ),
            (
                "amber",
                "Xếp hạng trên Holdout",
                "Base xếp khách gần giống thứ tự xác suất ký vay",
                (
                    "Qini vay đạt 4,556 khi xếp theo xác suất mua và 4,558 khi xếp theo uplift. "
                    "Điểm cao chưa cho biết khách nào sẽ đổi hành vi khi đổi lời chào."
                ),
            ),
        ]
    )

    left, right = st.columns(2)
    with left.container(border=True, key="box_c2_left"):
        panel("Qini hiệu chỉnh trên Dev", "12 cấu hình · trung bình 3 seed")
        qini_dev_chart(b.case2_dev)
    with right.container(border=True, key="box_c2_right"):
        panel("Qini theo đề trên Holdout", "KTC 95% · 300 lần bootstrap")
        col1, col2 = st.columns([1.25, 1])
        scope = col1.selectbox(
            "Thực nghiệm",
            ["5 mô hình chính", "10 cấu hình của 02b"],
            key="c2_scope",
            label_visibility="collapsed",
        )
        target = col2.radio(
            "Sản phẩm", ["Ký vay", "Mở thẻ"], horizontal=True, key="c2_target", label_visibility="collapsed"
        )
        # 02 và 02b dùng các mẫu bootstrap khác nhau. Không ghép cận của hai lần chạy.
        if scope == "5 mô hình chính":
            hold = main.rename(columns={"Holdout vay": "Qini vay", "Holdout thẻ": "Qini thẻ"})
        else:
            hold = b.case2_holdout
        product = "vay" if target == "Ký vay" else "thẻ"
        qini_holdout_chart(hold, product)

    footnote(
        "Biểu đồ trái dùng Qini hiệu chỉnh. Biểu đồ phải và Bảng 4 dùng công thức DAZONE. "
        "Cả hai nhân 1.000. Chỉ so sánh mô hình trong cùng thang đo và cùng tập dữ liệu."
    )
    with st.expander("Bảng 4 · Năm mô hình chính và bảng bổ sung theo từng seed"):
        values = main[["Mô hình", "Dev vay", "Dev thẻ", "Dev TB", "Holdout vay", "Holdout thẻ"]].copy()
        for col in values.columns[1:]:
            values[col] = values[col].map(lambda v: num(v, 2))
        st.dataframe(values, hide_index=True, width="stretch")
        st.caption(
            "Dev TB tính trước khi làm tròn. Bảng bổ sung bên dưới dùng Qini hiệu chỉnh ngoài fold trên Dev. "
            "Điểm của Logistic tương tác và LightGBM S tinh chỉnh lấy từ bảng đã làm tròn đến 3 chữ số thập phân."
        )
        seeds = b.case2_dev.sort_values("Trung bình", ascending=False).copy()
        for col in seeds.columns[1:]:
            seeds[col] = seeds[col].map(lambda v: num(v, 3))
        st.dataframe(seeds, hide_index=True, width="stretch")


# 3. Đánh giá hai quy tắc chọn chiến dịch trên cùng khách hàng Holdout
def _render_case3(b):
    # Chọn xác suất phân bổ trước khi tính các thẻ số liệu để chúng khớp với biểu đồ.
    prop = st.radio(
        "Cách ước lượng xác suất nhận Cash",
        list(PROPENSITIES),
        format_func=PROPENSITIES.get,
        horizontal=True,
        key="c3_prop",
    )
    totals = b.case3_policy.loc[b.case3_policy.outcome.eq("products")]
    selected = totals[totals.propensity.eq(prop)].set_index("policy")
    base, lgb = selected.loc["base"], selected.loc["lightgbm_s"]
    components = b.case3_policy.loc[
        b.case3_policy.propensity.eq(prop) & b.case3_policy.policy.eq("lightgbm_s")
    ].set_index("outcome")
    sensitivity = totals[totals.policy.eq("lightgbm_s")].set_index("propensity").delta_per_10000

    # Chỉ xác suất phân bổ thay đổi. Quyết định Cash hoặc Card của mỗi khách giữ nguyên.
    def proposed(row):
        return f"{num(row.n * row.share_card)} khách được chọn Card ({pct(row.share_card, 2)})"

    kpis(
        [
            ("cash", "All-Cash", num(base.all_cash_per_10000, 2), "Sản phẩm trên 10.000 khách"),
            ("card", "Base so với All-Cash", signed(base.delta_per_10000), proposed(base)),
            ("check", "LightGBM S so với All-Cash", signed(lgb.delta_per_10000), proposed(lgb)),
            (
                "layers",
                "KTC 95% của Base",
                f"{signed(base.ci95_low)} → {signed(base.ci95_high)}",
                "Chênh lệch trên 10.000 khách",
            ),
            (
                "users",
                "KTC 95% của LightGBM S",
                f"{signed(lgb.ci95_low)} → {signed(lgb.ci95_high)}",
                "Chênh lệch trên 10.000 khách",
            ),
        ]
    )
    insight_cards(
        [
            (
                "",
                "Bảng 5 · Sản phẩm trong 30 ngày" if prop == PRIMARY else "Độ nhạy · Sản phẩm trong 30 ngày",
                "Chưa đủ bằng chứng để thay All-Cash",
                (
                    f"Với cách tính đang chọn, LightGBM S ước tính tăng {num(components.loc['cash', 'delta_per_10000'], 2)} "
                    f"khoản vay và {num(components.loc['card', 'delta_per_10000'], 2)} thẻ trên 10.000 khách. "
                    "KTC 95% cho tổng chênh lệch của cả hai quy tắc đều chứa 0."
                ),
            ),
            (
                "teal",
                "Kiểm tra độ nhạy",
                "Ba cách ước lượng cho cùng kết luận",
                (
                    f"So với All-Cash, LightGBM S tăng ước tính {signed(sensitivity[PRIMARY])} sản phẩm theo mô hình chính, "
                    f"{signed(sensitivity['constant_dev'])} khi dùng tỷ lệ Cash trên Dev và "
                    f"{signed(sensitivity['case1_refit_dev_clip_05'])} khi dùng mô hình Case 1."
                ),
            ),
            (
                "amber",
                "Bảng 6 · Phân nhóm",
                "Phân tích riêng từng vùng và hạng rủi ro",
                (
                    "Tỷ lệ ký vay của Cash cao hơn Card ở miền Nam và hạng A, C theo từng KTC riêng. "
                    "Chưa thể kết luận mức chênh khác nhau giữa các nhóm. Cả tám KTC mở thẻ đều chứa 0."
                ),
            ),
        ]
    )
    left, right = st.columns(2)
    with left.container(border=True, key="box_c3_left"):
        panel("Chênh lệch so với All-Cash", PROPENSITIES[prop])
        policy_aipw_chart(b.case3_policy, prop)
    with right.container(border=True, key="box_c3_right"):
        # Bảng phân nhóm trong báo cáo chỉ dùng cấu hình chính, không thay theo nút phía trên.
        panel("Cash trừ Card theo nhóm", "Cố định · Logistic 50 biến")
        outcome = st.radio(
            "Nhãn phân khúc",
            ["cash_sign_30d", "card_sign_30d"],
            format_func=lambda k: "Ký vay" if k.startswith("cash") else "Mở thẻ",
            horizontal=True,
            label_visibility="collapsed",
            key="c3_sub_out",
        )
        subgroup_chart(b.case3_subgroups, outcome)
    footnote(
        "AIPW trên 27.399 khách Holdout, bootstrap cặp 1.000 lần. "
        "Mỗi nhóm có ít nhất 300 khách và 100 người mỗi chiến dịch. "
        "Nhóm đề xuất thử nghiệm ngẫu nhiên LightGBM S và All-Cash trong 30 ngày."
    )
    source = "Bảng 5" if prop == PRIMARY else PROPENSITIES[prop]
    with st.expander(f"{source} · Tổng sản phẩm và chênh lệch trên 10.000 khách"):
        table = [
            {
                "Quy tắc": "All-Cash",
                "Sản phẩm": num(base.all_cash_per_10000, 2),
                "Chênh lệch": "0,00",
                "KTC 95%": "—",
            }
        ]
        for name, row in [("Base", base), ("LightGBM S", lgb)]:
            table.append(
                {
                    "Quy tắc": name,
                    "Sản phẩm": num(row.policy_per_10000, 2),
                    "Chênh lệch": signed(row.delta_per_10000),
                    "KTC 95%": f"{signed(row.ci95_low)} đến {signed(row.ci95_high)}",
                }
            )
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        if prop == PRIMARY:
            st.caption(
                "Theo báo cáo, LightGBM S cao hơn Base 9,03 sản phẩm. "
                "KTC cặp từ −2,24 đến +20,29. Hai quy tắc chọn khác nhau ở 3.289 khách."
            )


# 4. Phân biệt vị trí trong bảng xếp hạng với quyết định gửi Card theo dấu tổng uplift
def _render_case4(b):
    risk = b.case4_risk.set_index(["model", "group", "metric"], verify_integrity=True)
    all_def = risk.loc["base", "all", "history_default"]
    base_top = risk.loc["base", "top_cash_10pct", "history_default"]
    lgbm_top = risk.loc["lightgbm_s", "top_cash_10pct", "history_default"]
    lgbm_card = risk.loc["lightgbm_s", "recommended_card", "history_default"]
    low = risk.loc["base", "top_card_10pct", "bureau_3plus"]
    curve = b.case4_tradeoff.loc[b.case4_tradeoff.model.eq("lightgbm_s")].set_index("policy")
    full = curve.loc["quota_100%"]

    kpis(
        [
            (
                "users",
                "Từng nợ xấu nội bộ",
                pct(all_def.rate_among_known, 2),
                f"{num(all_def.known_n)} khách có thông tin",
            ),
            (
                "cash",
                "10% đầu bảng Base",
                pct(base_top.rate_among_known, 2),
                f"{num(base_top.positive_n)} / {num(base_top.known_n)} khách từng nợ xấu",
            ),
            (
                "layers",
                "10% đầu bảng LightGBM S",
                pct(lgbm_top.rate_among_known, 2),
                f"{num(lgbm_top.positive_n)} / {num(lgbm_top.known_n)} khách từng nợ xấu",
            ),
            (
                "card",
                "LightGBM S chọn Card",
                pct(lgbm_card.rate_among_known, 2),
                f"{num(lgbm_card.positive_n)} / {num(lgbm_card.known_n)} khách từng nợ xấu",
            ),
            (
                "grid",
                "All-Card so với All-Cash",
                signed(full.incremental_products_per_10000),
                "Sản phẩm trên 10.000 khách",
            ),
        ]
    )
    insight_cards(
        [
            (
                "",
                "Bảng 7 · Hai đầu bảng",
                "Nhóm nghiêng về Cash có tỷ lệ từng nợ xấu cao hơn",
                (
                    "Mỗi đầu bảng gồm 2.740 khách. Với Base, chỉ 45 khách trong 10% cuối được đề xuất Card. "
                    "LightGBM S chọn cả 2.740 khách cuối bảng của mình và thêm 508 khách."
                ),
            ),
            (
                "amber",
                "Bảng 8 · Độ phủ",
                "Chỉ tính tỷ lệ trên hồ sơ có thông tin",
                (
                    f"Trong 10% cuối bảng Base, chỉ {num(low.known_n)} trên {num(low.n)} khách có dữ liệu tín dụng liên tổ chức. "
                    f"Trong đó, {num(low.positive_n)} người ở mức 3 trở lên ({pct(low.rate_among_known, 2)}). "
                    "Ở 45 khách Base chọn Card, cả 45 có dữ liệu và không ai ở mức này."
                ),
            ),
            (
                "teal",
                "Bảng 9 · Tỷ lệ gửi Card",
                "Chưa xác định được tỷ lệ Card tối ưu",
                (
                    f"Nếu ưu tiên Card cho toàn bộ khách, chênh lệch ước tính là {signed(full.incremental_products_per_10000)} "
                    f"sản phẩm trên 10.000 khách. KTC 95% từ {signed(full.products_ci95_low_per_10000)} "
                    f"đến {signed(full.products_ci95_high_per_10000)} vẫn chứa 0."
                ),
            ),
        ]
    )
    left, right = st.columns(2)
    with left.container(border=True, key="box_c4_left"):
        panel("Chênh lệch so với All-Cash", "Trên 10.000 khách Holdout")
        mode = st.radio(
            "Chỉ tiêu đường đánh đổi",
            ["Tổng sản phẩm", "Khách từng nợ xấu"],
            horizontal=True,
            label_visibility="collapsed",
            key="c4_curve_mode",
        )
        if mode == "Tổng sản phẩm":
            tradeoff_chart(
                b.case4_tradeoff, "incremental_products_per_10000", "Chênh lệch tổng sản phẩm", "tot"
            )
        else:
            tradeoff_chart(
                b.case4_tradeoff,
                "incremental_products_historical_default_per_10000",
                "Phần chênh ở khách từng nợ xấu",
                "def",
            )
    with right.container(border=True, key="box_c4_right"):
        panel("Hồ sơ tín dụng theo nhóm", "Chỉ tính trên khách có dữ liệu")
        metric = st.radio(
            "Chỉ báo tín dụng",
            ["history_default", "bureau_3plus"],
            format_func=lambda k: "Từng nợ xấu nội bộ" if k == "history_default" else "Trạng thái ≥ 3",
            horizontal=True,
            label_visibility="collapsed",
            key="c4_risk",
        )
        risk_profile_chart(b.case4_risk, metric)
    footnote(
        "Hai chỉ báo phản ánh lịch sử trước chiến dịch. Phần chênh ở khách từng nợ xấu vẫn chia cho "
        "toàn bộ 27.399 khách. Cần theo dõi trả nợ mới đánh giá được nợ xấu phát sinh."
    )
    with st.expander("Bảng 9 · Sáu mốc gửi Card theo thứ hạng LightGBM S"):
        # Hạn ngạch lấy phần nguyên, khác với 10% đầu và cuối bảng được làm tròn lên ở Bảng 7.
        rows = []
        for key in ["quota_10%", "current", "quota_25%", "quota_50%", "quota_75%", "quota_100%"]:
            row = curve.loc[key]
            rows.append(
                {
                    "Tỷ lệ Card": pct(row.share_card, 2) if key == "current" else pct(row.share_card, 0),
                    "Số khách": num(row.card_n),
                    "Chênh lệch tổng": signed(row.incremental_products_per_10000),
                    "KTC 95% tổng": f"{signed(row.products_ci95_low_per_10000)} đến {signed(row.products_ci95_high_per_10000)}",
                    "Phần từng nợ xấu": signed(row.incremental_products_historical_default_per_10000),
                    "KTC 95% phần này": f"{signed(row.historical_default_ci95_low_per_10000)} đến {signed(row.historical_default_ci95_high_per_10000)}",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            "Bảng 7 làm tròn lên thành 2.740 khách. Hạn ngạch 10% ở Bảng 9 lấy phần nguyên là 2.739 khách. "
            "Mỗi KTC xét riêng một mốc, giữ cố định quyết định khi lấy mẫu lại."
        )
