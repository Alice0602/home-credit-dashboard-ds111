"""Tạo các bảng tổng hợp còn thiếu cho dashboard, không ghi vào data/ hay results/."""

import json
import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data import ID, ROOT, TARGETS, combine_seeds

# Dùng lại đúng hàm tính trọng số và AIPW của đồ án. Chỉ chạy tệp này khi cần cập nhật kết quả.
sys.path.insert(0, str(ROOT / "src"))
from case1_ipw import PRIMARY_CLIP, propensity_predict
from features import AS_OF_UNCONFIRMED, FEATURE_SETS, build_matrix, read_data, sanitize
from policy_risk import BOOTSTRAPS, MODELS, PER, SEED, dr_scores, summarize_policy

OUTPUT = Path(__file__).parent / "tables"


# 1. Trích ba bảng đã lưu trong notebook 02, không chạy lại các ô huấn luyện.
def case2_tables():
    path = ROOT / "notebooks/02_mo_hinh_uplift_case2.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))

    def read_table(index, expected):
        # Chỉ lấy đầu ra bảng HTML của pandas. Kiểm tra tên cột phòng khi thứ tự ô thay đổi.
        for output in notebook["cells"][index].get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", []))
            if "<table" not in html:
                continue
            frame = pd.read_html(StringIO(html), index_col=0)[0]
            frame.columns = frame.columns.get_level_values(0)
            if frame.columns.tolist() == expected:
                return frame
        raise ValueError(f"Không tìm thấy bảng ở ô {index} của {path.name}. Kiểm tra đầu ra đã lưu.")

    seeds = read_table(35, ["Dev seed 42", "Seed 7", "Seed 2026"])
    seeds.columns = ["42", "7", "2026"]
    seeds = seeds.rename_axis("Mô hình").reset_index()
    extra = pd.read_csv(ROOT / "results/tables/case2_bo_sung_chon_mo_hinh.csv")
    if len(combine_seeds(extra, seeds)) != 12:
        raise ValueError("Chưa đủ 12 cấu hình Qini trên Dev.")

    main = read_table(52, ["Dev vay", "Dev thẻ", "Dev TB", "Holdout vay", "Holdout thẻ"])
    intervals = read_table(53, ["Mô hình", "Sản phẩm", "Qini", "KTC thấp", "KTC cao", "KTC chứa 0"])
    for product in ["vay", "thẻ"]:
        # Hai bảng xếp mô hình theo thứ tự khác nhau. Ghép theo tên và so lại điểm ước lượng.
        bounds = intervals[intervals["Sản phẩm"].eq(product)].set_index("Mô hình", verify_integrity=True)
        np.testing.assert_allclose(main["Holdout " + product], bounds.loc[main.index, "Qini"])
        for column in ["KTC thấp", "KTC cao"]:
            main[column + " " + product] = bounds[column]
    return seeds, main.rename_axis("Mô hình").reset_index()


# 2. Tính thêm một phương án kiểm tra độ nhạy cho Bảng 5.
def refit_case1(dev, holdout, features):
    """Học xác suất nhận Cash trên Dev rồi dự báo cho Holdout theo thứ tự đã ghép."""
    # Cờ thiếu được chọn từ Dev. Loại cả biến chưa rõ thời điểm chốt lẫn cờ tương ứng.
    values = sanitize(pd.concat([dev[features], holdout[features]], ignore_index=True))
    flags = list(values.columns[values.iloc[: len(dev)].isna().any()])
    matrix = build_matrix(values, flags, FEATURE_SETS[1]).drop(
        columns=[AS_OF_UNCONFIRMED, AS_OF_UNCONFIRMED + "__missing"]
    )
    received = dev.treatment.eq("cash").to_numpy(dtype=int)
    with threadpool_limits(limits=2, user_api="blas"):
        predicted = propensity_predict(
            matrix, received, np.arange(len(dev)), np.arange(len(dev), len(values))
        )
    return np.clip(predicted, PRIMARY_CLIP, 1 - PRIMARY_CLIP)


# 3. Ước lượng khoảng tin cậy cho từng hạn ngạch trong Bảng 9.
def tradeoff_intervals(holdout, curve):
    # Với mỗi khách, chỉ thay đổi số sản phẩm ước tính nếu quy tắc chuyển họ sang Card.
    cash, card = dr_scores(holdout, holdout.e_cash_clip_05)
    change = card.sum(axis=1) - cash.sum(axis=1)
    history = holdout.f_ever_default.eq(1).to_numpy()
    n = len(holdout)
    differences = []
    for model, prefix in MODELS.items():
        # Cùng điểm thì xét customer_id để chọn đúng khách ở ranh giới hạn ngạch.
        rank = holdout.sort_values([prefix + "uplift_expected_products", ID]).index
        for row in curve[curve.model.eq(model)].itertuples():
            selected = np.zeros(n, dtype=bool)
            if row.policy == "current":
                selected = holdout[prefix + "recommended_treatment"].eq("card").to_numpy()
            else:
                selected[rank[: row.card_n]] = True
            delta = change * selected
            # Cả hai cột đều chia cho toàn Holdout, kể cả khách thiếu lịch sử nợ xấu.
            differences.extend([delta, delta * history])

    # Một mẫu bootstrap dùng chung cho mọi mốc. Đếm số lần từng khách được rút để tính trung bình.
    matrix = np.array(differences)
    rng = np.random.default_rng(SEED)
    samples = np.empty((BOOTSTRAPS, len(matrix)))
    with threadpool_limits(limits=1, user_api="blas"):
        for k in range(BOOTSTRAPS):
            weights = np.bincount(rng.integers(n, size=n), minlength=n)
            samples[k] = matrix @ weights * PER / n

    result = curve[["model", "policy", "card_n"]].copy()
    for i, name in enumerate(["products", "historical_default"]):
        original = "incremental_products" + ("" if i == 0 else "_historical_default") + "_per_10000"
        np.testing.assert_allclose(matrix[i::2].mean(axis=1) * PER, curve[original], atol=1e-8)
        low, high = np.quantile(samples[:, i::2], [0.025, 0.975], axis=0)
        result[name + "_ci95_low_per_10000"] = low
        result[name + "_ci95_high_per_10000"] = high
    return result


def main():
    seeds, models = case2_tables()
    # Giữ thứ tự của tệp dự đoán để các lần lấy mẫu với seed 42 khớp notebook.
    dev, features = read_data(ROOT / "data")
    raw = pd.read_csv(ROOT / "data/test.csv")
    predictions = pd.read_csv(ROOT / "data/processed/case2_holdout.csv")
    holdout = predictions.merge(raw, on=[ID, "treatment", *TARGETS], validate="one_to_one")
    if len(holdout) != 27_399 or len(raw) != len(holdout) or len(predictions) != len(holdout):
        raise ValueError("Không ghép đủ Holdout theo mã, chiến dịch và hai nhãn.")
    if holdout[ID].isin(dev[ID]).any() or not holdout[ID].is_unique:
        raise ValueError("Mã khách lặp hoặc xuất hiện ở cả hai tập.")

    # Case 3 có thêm phép kiểm tra độ nhạy khi dùng mô hình phân bổ của Case 1.
    e = refit_case1(dev, holdout, features)
    cash, card = dr_scores(holdout, e)
    comparisons = []
    for model, prefix in MODELS.items():
        mask = holdout[prefix + "recommended_treatment"].eq("card")
        comparisons.append(summarize_policy(holdout, cash, card, mask, "case1_refit_dev_clip_05", model))

    curve = pd.read_csv(ROOT / "results/case3_4/tables/case4_tradeoff.csv")
    curve = curve.sort_values(["model", "share_card"]).reset_index(drop=True)
    intervals = tradeoff_intervals(holdout, curve)
    OUTPUT.mkdir(exist_ok=True)
    seeds.to_csv(OUTPUT / "case2_seeds.csv", index=False)
    models.to_csv(OUTPUT / "case2_main.csv", index=False)
    pd.concat(comparisons).to_csv(OUTPUT / "case3_refit.csv", index=False)
    intervals.to_csv(OUTPUT / "case4_intervals.csv", index=False)


if __name__ == "__main__":
    main()
