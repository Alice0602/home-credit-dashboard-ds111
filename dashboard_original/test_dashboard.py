"""Kiểm thử độc lập dữ liệu EDA và 4 Study Case trên Dashboard. Không sửa dữ liệu nguồn."""

import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from data import (
    AGES,
    ALL,
    FLAG,
    PROPENSITIES,
    ROOT,
    TARGETS,
    UNKNOWN,
    read_dev,
    read_study_cases,
)
from study_cases import CASE_OPTIONS


# 1. Tái tính kết quả từ nguồn độc lập với các hàm hiển thị.
class DashboardDataTest(unittest.TestCase):
    def test_train_exports_and_imputation(self):
        d = read_dev()
        data = ROOT / "data/processed"
        for name in ["experiment_train.csv", "ipw_weights.csv"]:
            ids = pd.read_csv(data / name, usecols=["customer_id"], index_col="customer_id").index
            self.assertTrue(ids.sort_values().equals(d.raw.index.sort_values()), name)
        raw = pd.read_parquet(data / "clean_features_no_impute.parquet").set_index("customer_id")
        baseline = pd.read_parquet(data / "clean_features.parquet").set_index("customer_id")
        self.assertTrue(raw.index.sort_values().equals(d.raw.index.sort_values()))
        medians = raw.select_dtypes("number").median().fillna(0)
        pd.testing.assert_frame_equal(raw.fillna(medians), baseline, check_exact=True)
        folds = d.meta.loc[raw.index, "fold_42"]
        # Giữ nguyên các dòng validation khi đối chiếu và loại chúng khi học trung vị.
        for k in range(1, 6):
            val = folds.eq(k)
            medians = raw.loc[~val].select_dtypes("number").median().fillna(0)
            expected = raw.loc[val].fillna(medians)
            pd.testing.assert_frame_equal(expected, d.final.loc[expected.index], check_exact=True)

    def test_quality_and_keys(self):
        saved = pd.read_csv(ROOT / "results/tables/missing_by_arm.csv").set_index("feature")
        d = read_dev()
        self.assertEqual(sum(len(d.select(ALL, ALL, ALL, k).raw) for k in range(1, 6)), len(d.raw))
        self.assertTrue(d.raw.index.equals(d.final.index))
        self.assertEqual(d.raw.shape, (109_593, 40))
        self.assertEqual(d.final.shape, (109_593, 88))
        self.assertEqual(len(d.flags), 41)
        self.assertFalse(d.final.isna().any().any())
        q = d.quality()
        self.assertTrue(q["Trống CSV"].eq(saved.raw_missing_n).all())
        self.assertTrue(q["Cần điền"].eq(saved.missing_n).all())
        self.assertEqual(q["Trống sau xử lý"].sum(), 0)
        for col in d.raw:
            values = d.raw[col]
            mask = values.isna() | values.eq("XNA")
            if col == "cli_age":
                mask |= values.le(0)
            self.assertEqual(q.at[col, "Cần điền"], mask.sum(), col)
            if col + FLAG in d.flags:
                self.assertTrue(d.final[col + FLAG].eq(mask).all(), col)
            self.assertTrue(values[~mask].eq(d.final.loc[~mask, col]).all(), col)

    def test_filters_and_outcomes(self):
        d = read_dev()
        saved = pd.read_csv(ROOT / "results/tables/conversion_by_arm.csv").set_index("arm")
        for campaign in [ALL, "Cash", "Card"]:
            sub = d.select(campaign, ALL, ALL)
            ref = saved.loc["Toàn mẫu" if campaign == ALL else campaign.lower()]
            self.assertEqual(len(sub.raw), ref.n)
            self.assertEqual(sub.meta.cash_sign_30d.sum(), ref.cash_n)
            self.assertEqual(sub.meta.card_sign_30d.sum(), ref.card_n)
        sub = d.select("Cash", "Miền Nam", AGES[1])
        self.assertGreater(len(sub.raw), 0)
        self.assertTrue(sub.raw.index.equals(sub.final.index))
        self.assertTrue(sub.raw.cli_age.between(25, 34).all())
        self.assertTrue(sub.raw.cli_contact_region_level.eq("South").all())
        self.assertTrue(sub.meta.arm.eq("Cash").all())
        self.assertEqual(len(d.select(ALL, ALL, UNKNOWN).raw), 1)

    def test_report_denominators(self):
        d = read_dev()
        # Số sản phẩm có tính cả trường hợp một khách mua hai sản phẩm.
        count = d.meta[TARGETS].sum(axis=1)
        self.assertEqual((count.gt(0).sum(), count.eq(2).sum(), count.sum()), (8969, 489, 9458))
        self.assertEqual(d.raw.isna().any(axis=1).sum(), 109021)
        self.assertEqual(d.original_missing().any(axis=1).sum(), 109093)
        complete, invalid = d.loan_audit()
        self.assertEqual((complete, invalid), (109135, 28208))
        self.assertEqual(round(100 * invalid / complete, 2), 25.85)
        self.assertEqual(d.select("Card", ALL, UNKNOWN).loan_audit(), (0, 0))

    def test_study_cases_bundle(self):
        b = read_study_cases()
        self.assertEqual(b.summary["n_train"], 109_593)
        self.assertAlmostEqual(b.summary["permutation"]["p_value"], 0.0005, places=4)
        self.assertEqual(set(b.clipping["clip"]), {0.05, 0.01})
        self.assertEqual(len(b.balance_smd), 112)
        self.assertEqual(len(b.permutation_null), 1999)
        self.assertEqual(b.case2_dev["Mô hình"].nunique(), 12)
        self.assertEqual(len(b.case2_main), 5)
        self.assertEqual(b.case2_main["Dev TB"].tolist(), [2.06, 1.90, 1.83, 1.19, 0.90])
        self.assertTrue(b.case2_main["KTC thấp thẻ"].le(0).all())
        self.assertTrue(b.case2_main["KTC cao thẻ"].ge(0).all())
        scores = b.case2_dev.set_index("Mô hình")["Trung bình"]
        self.assertAlmostEqual(scores.max(), 1.433, places=3)
        self.assertAlmostEqual(scores["LightGBM S-Learner"], 1.288, places=3)
        self.assertEqual(len(b.case2_holdout), 10)
        lgbm_pol = b.case3_policy[
            b.case3_policy["propensity"].eq("case2_logistic_clip_05")
            & b.case3_policy["policy"].eq("lightgbm_s")
            & b.case3_policy["outcome"].eq("products")
        ]
        self.assertEqual(len(lgbm_pol), 1)
        self.assertAlmostEqual(float(lgbm_pol["delta_per_10000"].iloc[0]), 9.7597, places=3)
        self.assertTrue({"base", "lightgbm_s"} <= set(b.case4_risk["model"]))
        self.assertTrue({"base", "lightgbm_s"} <= set(b.case4_tradeoff["model"]))

    def test_policy_and_quota(self):
        b = read_study_cases()
        estimates = b.case3_policy.query("outcome == 'products' and policy == 'lightgbm_s'")
        self.assertEqual(len(b.case3_policy), 18)
        self.assertEqual(
            estimates.set_index("propensity").delta_per_10000.round(2).to_dict(),
            {"case2_logistic_clip_05": 9.76, "constant_dev": 9.37, "case1_refit_dev_clip_05": 9.94},
        )
        self.assertTrue((estimates.ci95_low.lt(0) & estimates.ci95_high.gt(0)).all())

        # Bảng 7 làm tròn lên. Bảng 9 lấy phần nguyên và dùng chung mẫu bootstrap với Bảng 5.
        bottom = b.case4_risk.query(
            "model == 'base' and group == 'top_card_10pct' and metric == 'bureau_3plus'"
        ).iloc[0]
        self.assertEqual((bottom.n, bottom.known_n, bottom.positive_n), (2740, 185, 38))
        curve = b.case4_tradeoff.query("model == 'lightgbm_s'").set_index("policy")
        keys = ["quota_10%", "current", "quota_25%", "quota_50%", "quota_75%", "quota_100%"]
        columns = [
            "card_n",
            "incremental_products_per_10000",
            "products_ci95_low_per_10000",
            "products_ci95_high_per_10000",
            "incremental_products_historical_default_per_10000",
            "historical_default_ci95_low_per_10000",
            "historical_default_ci95_high_per_10000",
        ]
        self.assertEqual(
            curve.loc[keys, columns].round(2).values.tolist(),
            [
                [2739, 8.51, -2.25, 19.48, 0.14, -0.12, 0.34],
                [3248, 9.76, -1.85, 20.82, 0.22, -0.06, 0.44],
                [6849, 10.34, -5.20, 25.41, 1.96, -0.16, 4.92],
                [13699, 5.75, -18.59, 29.72, -1.03, -5.22, 3.11],
                [20549, 12.46, -27.17, 54.26, -8.91, -19.38, 0.92],
                [27399, -63.02, -131.80, 3.50, -12.16, -34.13, 8.20],
            ],
        )


# 2. Mô phỏng người xem chuyển trang, thay bộ lọc và đọc nội dung Streamlit đã dựng.
class DashboardUITest(unittest.TestCase):
    def setUp(self):
        self.ui = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=45).run()
        self.check_page()

    def check_page(self):
        self.assertFalse(self.ui.exception, [item.message for item in self.ui.exception])
        self.assertFalse(self.ui.error, [item.value for item in self.ui.error])

    def html(self, name):
        return next(item.proto.body for item in self.ui.get("html") if f'class="{name}"' in item.proto.body)

    def choose(self, key, value):
        self.ui.radio(key=key).set_value(value).run()
        self.check_page()

    def test_eda_filters(self):
        self.assertIn("8.969", self.html("footnote"))
        self.assertEqual(self.ui.dataframe[0].value.iloc[-1, 2:].tolist(), ["+0,757", "-0,234"])
        self.ui.selectbox(key="arm").set_value("Cash").run()
        self.assertEqual(len(self.ui.dataframe[0].value), 1)
        self.ui.button[0].click().run()
        self.choose("pages", "Trước xử lý")
        self.assertIn("109.093", self.html("kpis"))
        self.assertIn("25,85%", self.html("footnote"))
        self.ui.selectbox(key="fold").set_value(3).run()
        self.ui.selectbox(key="region").set_value("Miền Nam").run()
        self.ui.selectbox(key="age").set_value(UNKNOWN).run()
        self.assertIn("1 khách", self.html("footnote"))
        self.ui.selectbox(key="arm").set_value("Card").run()
        self.assertIn("Không có khách", self.ui.info[0].value)
        self.ui.button[0].click().run()
        self.assertIn("109.593", self.html("kpis"))
        self.choose("pages", "Sau xử lý")
        self.assertIn("41 cờ", self.html("kpis"))
        self.ui.selectbox(key="feature_kind").set_value("Cờ thiếu").run()
        self.check_page()

    def test_cases_and_controls(self):
        self.choose("pages", "Study Case")
        self.assertIn("0,0242", self.html("kpis"))
        self.choose("case_tabs", CASE_OPTIONS[1])
        self.assertIn("19,54%", self.html("kpis"))
        self.ui.selectbox(key="c2_scope").set_value("10 cấu hình của 02b").run()
        self.choose("c2_target", "Mở thẻ")
        self.assertEqual(len(self.ui.get("plotly_chart")), 2)
        self.choose("case_tabs", CASE_OPTIONS[2])
        # Chỉ tìm trong thẻ số liệu để tránh khớp nhầm đoạn so sánh cả ba cách tính.
        for prop, score in zip(PROPENSITIES, ["+9,76", "+9,37", "+9,94"], strict=True):
            self.choose("c3_prop", prop)
            self.assertIn(score, self.html("kpis"))
            self.assertIn("3.248", self.html("kpis"))
        self.choose("c3_sub_out", "card_sign_30d")
        self.choose("case_tabs", CASE_OPTIONS[3])
        self.choose("c4_curve_mode", "Khách từng nợ xấu")
        self.choose("c4_risk", "bureau_3plus")
        self.assertIn("20,54%", self.html("insight-grid"))
        self.assertIn("20,54%", self.ui.get("plotly_chart")[1].proto.spec)


if __name__ == "__main__":
    unittest.main()
