"""Dữ liệu chỉ đọc cho EDA và 4 Case Study. Mọi phép ghép nối đều theo customer_id."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


# 1. Xác định thư mục dự án và các tệp đầu vào
# Có thể chuyển cả dự án sang máy khác mà không phải sửa đường dẫn trong mã.
def _resolve_root() -> Path:
    env_dir = os.getenv("HOME_CREDIT_DIR")
    if env_dir:
        return Path(env_dir)
    parent = Path(__file__).resolve().parents[1]
    if (parent / "data" / "train.csv").exists() or (parent / "results" / "tables" / "summary.json").exists():
        return parent
    return parent / "Home_credit"


ROOT = _resolve_root()
SUPPLEMENT = Path(__file__).resolve().parent / "tables"
PRIMARY = "case2_logistic_clip_05"
PROPENSITIES = {
    PRIMARY: "Logistic 50 biến",
    "constant_dev": "Tỷ lệ Cash trên Dev",
    "case1_refit_dev_clip_05": "Logistic của Case 1",
}
ID = "customer_id"
TARGETS = ["cash_sign_30d", "card_sign_30d"]
REGION = "cli_contact_region_level"
REGIONS = {"South": "Miền Nam", "North": "Miền Bắc", "Central": "Miền Trung"}
AGES = ["Dưới 25", "25–34", "35–44", "45–54", "Từ 55"]
ALL = "Tất cả"
UNKNOWN = "Chưa rõ"
MISSING = "__MISSING__"
FLAG = "__missing"

NAMES = {
    "cli_age": "Tuổi",
    "cli_job": "Nghề nghiệp",
    "cli_marital_status": "Hôn nhân",
    REGION: "Miền",
    "cli_contact_region_population_grp": "Loại khu vực",
    "cli_education": "Học vấn",
    "cli_emp_period": "Thâm niên làm việc",
    "cnt_month_from_last_appl": "Số tháng từ lần nộp đơn",
    "last_offer_limit": "Hạn mức chào vay",
    "last_process_channel": "Kênh xử lý hồ sơ",
    "f_approve_last_process": "Duyệt hồ sơ gần nhất",
    "cnt_connected_tls": "Cuộc gọi kết nối",
    "cnt_fail_tls_3m": "Cuộc gọi thất bại",
    "f_appointment_3m": "Đặt lịch hẹn (3 tháng)",
    "ratio_conn_tls_weekend_12m": "Kết nối cuối tuần",
    "ratio_conn_tls_endmonth_12m": "Kết nối cuối tháng",
    "cnt_inbound_tls_12m": "Cuộc gọi đến (12 tháng)",
    "min_sign_vol": "Khoản vay nhỏ nhất",
    "avg_sign_vol": "Khoản vay trung bình",
    "cnt_total_payment": "Số lần thanh toán",
    "cnt_noinsurance_loan_24m": "Đơn vay không bảo hiểm",
    "cnt_earlyterminated_cash": "Vay tiền mặt kết thúc sớm",
    "cnt_earlyterminted_pos": "Trả góp kết thúc sớm",
    "cnt_bank_inst_appl_12m": "Ngân hàng nhận đơn vay",
    "cnt_fi_inst_appl_12m": "Tổ chức nhận đơn vay",
    "cnt_report_bank_6m": "Ngân hàng có báo cáo",
    "cnt_report_institution_12m": "Tổ chức có báo cáo",
    "cnt_lender_has2pay_last_24m": "Số bên cho vay",
    "max_cntr_len_fi_12m": "Kỳ hạn dài nhất",
    "ratio_monthly_amt_l6m_vs_n6m": "Tỷ lệ chi trả hai kỳ",
    "ratio_vol_hcvn_cash_appl_12m": "Tỷ trọng vay tiền mặt",
    "amt_terminated_loan_12m": "Giá trị hợp đồng đã hủy",
    "cnt_terminated_loan_12m": "Số hợp đồng đã hủy",
    "cnt_month_over3_credit_card_6m": "Tháng có trên 3 thẻ",
    "risk_grp": "Nhóm rủi ro",
    "f_ever_default": "Từng có nợ xấu",
    "worst_credit_status": "Trạng thái tín dụng xấu nhất",
    "cnt_month_status1": "Số tháng ở trạng thái 1",
    "cnt_month_from_first_transaction": "Tháng từ giao dịch đầu",
    "cnt_month_from_last_transaction": "Tháng từ giao dịch cuối",
    "loan_sign_volume_spread": "Chênh lệch khoản vay",
    "offer_to_avg_sign_vol": "Hạn mức / vay trung bình",
    "installment_lender_count_sum": "Số bên nhận đơn trả góp",
    "avg_terminated_contract_amt": "Giá trị hủy trung bình",
    "spend_history_span_months": "Độ dài lịch sử chi tiêu",
    "early_termination_hcvn_total": "Tổng khoản kết thúc sớm",
    "has_spending_history": "Có lịch sử chi tiêu",
}


def paths():
    return (
        ROOT / "data/train.csv",
        ROOT / "data/processed/dashboard_oof.parquet",
        ROOT / "references/feature_dictionary.csv",
        ROOT / "results/tables/summary.json",
        ROOT / "data/processed/dev_folds.csv",
    )


def study_case_paths():
    # Các tệp này cũng là khóa bộ nhớ đệm. Đổi tệp thì trang đọc lại kết quả.
    t = ROOT / "results/tables"
    c = ROOT / "results/case3_4/tables"
    return (
        t / "summary.json",
        t / "ipw_clipping_comparison.csv",
        t / "balance_smd.csv",
        t / "permutation_null.csv",
        t / "case2_bo_sung_chon_mo_hinh.csv",
        t / "case2_bo_sung_holdout.csv",
        c / "case3_policy_bootstrap.csv",
        c / "case3_cash_vs_card_by_subgroup.csv",
        c / "case4_risk_profile.csv",
        c / "case4_tradeoff.csv",
        t / "missing_by_arm.csv",
        SUPPLEMENT / "case2_seeds.csv",
        SUPPLEMENT / "case2_main.csv",
        SUPPLEMENT / "case3_refit.csv",
        SUPPLEMENT / "case4_intervals.csv",
    )


# 2. Dữ liệu của ba trang EDA
@dataclass
class Dataset:
    """Ba bảng cùng chỉ mục khách hàng. raw giữ nguyên dữ liệu trước chuẩn hóa."""

    raw: pd.DataFrame
    final: pd.DataFrame
    meta: pd.DataFrame
    descriptions: dict
    derived: dict

    def select(self, arm, region, age, fold=0):
        # Dùng chung một mặt nạ để số khách trước và sau xử lý luôn so sánh được.
        keep = pd.Series(True, index=self.meta.index)
        for field, value in zip(["arm", "region", "age"], [arm, region, age]):
            if value != ALL:
                keep &= self.meta[field].eq(value)
        if fold:
            keep &= self.meta.fold_42.eq(fold)
        if keep.all():
            return self
        return Dataset(
            self.raw.loc[keep],
            self.final.loc[keep],
            self.meta.loc[keep],
            self.descriptions,
            self.derived,
        )

    @property
    def flags(self):
        return [k for k in self.final if k.endswith(FLAG)]

    def loan_audit(self):
        # Chỉ so sánh hai mức vay nếu khách có đủ cả hai. Hiệu bằng 0 vẫn hợp lệ.
        gap = self.raw.avg_sign_vol - self.raw.min_sign_vol
        complete = gap.dropna()
        return len(complete), int(complete.lt(0).sum())

    def original_missing(self):
        # Báo cáo mục 4.2 chỉ xét 40 biến gốc. Tách các cờ của 7 biến mới ra trước khi đếm.
        cols = [name + FLAG for name in self.raw if name + FLAG in self.final]
        return self.final[cols].rename(columns=lambda name: name.removesuffix(FLAG))

    def quality(self):
        # Các cờ trong Parquet ghi lại trạng thái sau chuẩn hóa, trước khi điền.
        report = pd.DataFrame(index=self.raw.columns.copy())
        report.index.name = "Biến"
        report["Diễn giải"] = report.index.map(NAMES)
        report["Trống CSV"] = self.raw.isna().sum()
        flags = self.original_missing()
        report["Cần điền"] = flags.sum().reindex(report.index, fill_value=0).astype(int)
        report["Trống sau xử lý"] = self.final[self.raw.columns].isna().sum()
        report["Tỷ lệ trống CSV (%)"] = report["Trống CSV"] * 100 / len(self.raw)
        report["Tỷ lệ cần điền (%)"] = report["Cần điền"] * 100 / len(self.raw)
        return report.sort_values("Trống CSV", ascending=False, kind="stable")


@dataclass
class StudyCaseBundle:
    summary: dict
    clipping: pd.DataFrame
    balance_smd: pd.DataFrame
    permutation_null: pd.DataFrame
    case2_dev: pd.DataFrame
    case2_holdout: pd.DataFrame
    case3_policy: pd.DataFrame
    case3_subgroups: pd.DataFrame
    case4_risk: pd.DataFrame
    case4_tradeoff: pd.DataFrame
    missing: pd.DataFrame
    case2_main: pd.DataFrame


def read_dev():
    csv, parquet, dictionary, summary, fold_file = paths()
    folds = pd.read_csv(fold_file, index_col=ID)
    source = pd.read_csv(csv, index_col=ID)
    final = pd.read_parquet(parquet).set_index(ID)
    if (
        not source.index.is_unique
        or not final.index.is_unique
        or source.index.hasnans
        or not source.index.sort_values().equals(final.index.sort_values())
    ):
        raise ValueError("Khóa customer_id bị thiếu, trùng hoặc khác nhau giữa CSV và Parquet.")
    # CSV và Parquet có thể khác thứ tự hàng. Đưa cả hai về cùng thứ tự mã khách.
    if not source.index.equals(final.index):
        final = final.loc[source.index]
    raw = source.drop(columns=["Unnamed: 0", "treatment", *TARGETS])
    descriptions = pd.read_csv(dictionary).set_index("feature").description.to_dict()
    report = json.loads(summary.read_text(encoding="utf-8"))
    derived = report["engineered_features"]
    if set(raw) != set(descriptions) or not (set(raw) | set(derived)) <= set(final):
        raise ValueError("Các cột trong dữ liệu không khớp với từ điển biến.")
    if (
        len(source) != report["n_train"]
        or len(source) != 109_593
        or not source.treatment.isin(["cash", "card"]).all()
        or len(final.columns) != 88
        or final.isna().any().any()
        or not folds.index.sort_values().equals(source.index.sort_values())
        or set(folds.fold_42) != set(range(1, 6))
        or not source[TARGETS].isin([0, 1]).all().all()
    ):
        raise ValueError("Chỉ chấp nhận train khớp danh sách 5 fold.")
    # Lọc trên tuổi và vùng gốc để tránh gán tuổi trung vị cho khách không rõ tuổi.
    meta = source[TARGETS].copy()
    meta["fold_42"] = folds.loc[source.index, "fold_42"]
    meta["arm"] = source.treatment.str.title()
    meta["region"] = raw[REGION].map(REGIONS).fillna(UNKNOWN)
    meta["age"] = (
        pd.cut(raw.cli_age, [0, 24, 34, 44, 54, float("inf")], labels=AGES)
        .cat.add_categories(UNKNOWN)
        .fillna(UNKNOWN)
    )
    return Dataset(raw, final, meta, descriptions, derived)


# 3. Kết quả tổng hợp cố định của bốn Case Study
def combine_seeds(extra, main):
    # Notebook 02 và 02b cùng có Base và ba mô hình LightGBM.
    # Đối chiếu phần giao trước khi ghép. Giữ độ chính xác gốc của bảng 02b.
    seeds = ["42", "7", "2026"]
    other = extra.set_index("Mô hình", verify_integrity=True)
    first = main.set_index("Mô hình", verify_integrity=True)
    common = first.index.intersection(other.index)
    if len(common) != 4 or not other.loc[common, seeds].round(3).equals(first.loc[common, seeds]):
        raise ValueError("Qini của các mô hình chung giữa 02 và 02b không khớp.")
    missing = first.loc[~first.index.isin(common)].copy()
    missing["Trung bình"] = missing[seeds].mean(axis=1)
    return pd.concat([other, missing]).reset_index()


def read_study_cases() -> StudyCaseBundle:
    # Đọc bảng đã tổng hợp để thao tác trên dashboard không chạy lại huấn luyện.
    (
        summary_file,
        clip_file,
        smd_file,
        perm_file,
        c2_dev_file,
        c2_hold_file,
        c3_pol_file,
        c3_sub_file,
        c4_risk_file,
        c4_trade_file,
        missing_file,
        seed_file,
        main_file,
        refit_file,
        interval_file,
    ) = study_case_paths()

    # Bản xuất cũ có hai cách ước lượng xác suất. Chỉ ghép cách thứ ba nếu còn thiếu.
    policies = pd.read_csv(c3_pol_file)
    if "case1_refit_dev_clip_05" not in policies.propensity.values:
        policies = pd.concat([policies, pd.read_csv(refit_file)], ignore_index=True)
    keys = ["propensity", "policy", "outcome"]
    expected = pd.MultiIndex.from_product(
        [list(PROPENSITIES), ["base", "lightgbm_s"], ["cash", "card", "products"]]
    )
    actual = policies.set_index(keys, verify_integrity=True).index
    if not expected.difference(actual).empty or not policies.n.eq(27_399).all():
        raise ValueError("Thiếu kết quả chính sách hoặc sai kích thước Holdout.")

    # Mỗi mốc có một khoảng tin cậy riêng. Hai mô hình có thể gửi Card cho số khách khác nhau.
    curve = pd.read_csv(c4_trade_file)
    bounds = pd.read_csv(interval_file)
    join = ["model", "policy", "card_n"]
    new_columns = [col for col in bounds if col not in curve]
    if new_columns:
        curve = curve.merge(bounds[join + new_columns], on=join, how="left", validate="one_to_one")
    if curve[bounds.columns].isna().any().any():
        raise ValueError("Chưa đủ khoảng tin cậy trên đường đánh đổi. Kiểm tra prepare_tables.py.")

    # Giữ riêng Qini theo đề (Bảng 4) và Qini hiệu chỉnh (ba seed).
    return StudyCaseBundle(
        summary=json.loads(summary_file.read_text(encoding="utf-8")),
        clipping=pd.read_csv(clip_file),
        balance_smd=pd.read_csv(smd_file),
        permutation_null=pd.read_csv(perm_file),
        case2_dev=combine_seeds(pd.read_csv(c2_dev_file), pd.read_csv(seed_file)),
        case2_holdout=pd.read_csv(c2_hold_file),
        case3_policy=policies,
        case3_subgroups=pd.read_csv(c3_sub_file),
        case4_risk=pd.read_csv(c4_risk_file),
        case4_tradeoff=curve,
        missing=pd.read_csv(missing_file).set_index("feature"),
        case2_main=pd.read_csv(main_file),
    )
