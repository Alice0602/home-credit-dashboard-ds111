# Tạo đặc trưng Home Credit và xuất hai phiên bản điền số / giữ NaN

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
PROCESSED = DATA_DIR / 'processed'
ID = 'customer_id'
ARM = 'treatment'
TARGETS = ('cash_sign_30d', 'card_sign_30d')
SEED = 42
ROW_ORDER = 'Unnamed: 0'
NON_FEATURES = {ID, ARM, *TARGETS, ROW_ORDER}
CATEGORICAL = (
    'cli_job', 'cli_marital_status', 'cli_contact_region_level', 'cli_education',
    'last_process_channel', 'risk_grp', 'cli_contact_region_population_grp',
)
UNKNOWN = '__MISSING__'
FEATURE_SETS = ('goc', 'goc_va_co_thieu', 'goc_co_thieu_va_bien_moi')
AS_OF_UNCONFIRMED = 'ratio_monthly_amt_l6m_vs_n6m'
DERIVED = {
    'loan_sign_volume_spread': 'Trung bình trừ tối thiểu. Giữ hai cột gốc. Nếu thiếu đầu vào hoặc hiệu âm, chỉ đánh dấu thiếu ở biến chênh lệch. Hiệu bằng 0 hợp lệ.',
    'offer_to_avg_sign_vol': 'last_offer_limit / avg_sign_vol, nếu mẫu số dương.',
    'installment_lender_count_sum': 'cnt_bank_inst_appl_12m + cnt_fi_inst_appl_12m khi cả hai có dữ liệu.',
    'avg_terminated_contract_amt': 'amt_terminated_loan_12m / cnt_terminated_loan_12m khi mẫu số dương.',
    'spend_history_span_months': 'Số tháng từ giao dịch đầu trừ số tháng từ giao dịch cuối.',
    'early_termination_hcvn_total': 'cnt_earlyterminated_cash + cnt_earlyterminted_pos.',
    'has_spending_history': '1 nếu ít nhất một mốc giao dịch được ghi nhận, 0 nếu cả hai mốc đều thiếu.',
}


def read_data(input_dir):
    # Đọc dữ liệu huấn luyện theo thứ tự dòng gốc để cố định các fold
    labeled = pd.read_csv(input_dir / 'train.csv').sort_values(ROW_ORDER, ignore_index=True)
    features = [col for col in labeled if col not in NON_FEATURES]
    if len(features) != 40:
        raise ValueError('Dữ liệu phải có 40 biến nền.')
    if len(labeled) != 109_593:
        raise ValueError('Số dòng không khớp phép chia đã định.')
    if labeled[ID].isna().any() or not labeled[ID].is_unique:
        raise ValueError('customer_id thiếu hoặc trùng.')
    if set(labeled[ARM]) != {'cash', 'card'}:
        raise ValueError('Treatment phải là cash hoặc card.')
    if not labeled[list(TARGETS)].isin([0, 1]).all().all():
        raise ValueError('Nhãn phải là 0/1.')
    return labeled, features


def sanitize(raw):
    # Giữ giá trị đã quan sát, quy XNA và tuổi không dương về thiếu
    clean = raw.copy()
    for col in clean.columns.intersection(CATEGORICAL):
        clean[col] = clean[col].astype('string').str.strip().replace({'XNA': pd.NA, '': pd.NA})
    clean['cli_age'] = clean['cli_age'].where(clean['cli_age'] > 0)
    return clean


def derive(clean):
    spread = clean.avg_sign_vol - clean.min_sign_vol
    valid_avg = clean.avg_sign_vol.where(clean.avg_sign_vol > 0)
    valid_count = clean.cnt_terminated_loan_12m.where(clean.cnt_terminated_loan_12m > 0)
    return pd.DataFrame({
        'loan_sign_volume_spread': spread.where(spread.ge(0)),
        'offer_to_avg_sign_vol': clean.last_offer_limit / valid_avg,
        'installment_lender_count_sum': clean.cnt_bank_inst_appl_12m + clean.cnt_fi_inst_appl_12m,
        'avg_terminated_contract_amt': clean.amt_terminated_loan_12m / valid_count,
        'spend_history_span_months': clean.cnt_month_from_first_transaction - clean.cnt_month_from_last_transaction,
        'early_termination_hcvn_total': clean.cnt_earlyterminated_cash + clean.cnt_earlyterminted_pos,
        'has_spending_history': clean[['cnt_month_from_first_transaction', 'cnt_month_from_last_transaction']].notna().any(axis=1).astype('uint8'),
    }, index=clean.index)


def build_matrix(clean, indicators, feature_set):
    frame = clean.copy()
    if feature_set != FEATURE_SETS[0]:
        flags = clean[indicators].isna().astype('uint8').add_suffix('__missing')
        frame = pd.concat([frame, flags], axis=1)
    if feature_set == FEATURE_SETS[2]:
        engineered = derive(clean)
        flags = engineered.isna().astype('uint8').add_suffix('__missing')
        derived_flags = flags.drop(columns=['early_termination_hcvn_total__missing', 'has_spending_history__missing'])
        frame = pd.concat([frame, engineered, derived_flags], axis=1)
    return frame


def apply_medians(frame, medians):
    out = frame.copy()
    out[medians.index] = out[medians.index].fillna(medians)
    for col in frame.columns.difference(medians.index, sort=False):
        out[col] = out[col].fillna(UNKNOWN).astype(str)
    return out


def fill_from_fit(train, other):
    # Điền theo tập fit của fold đang xét
    return apply_medians(other, train.select_dtypes('number').median().fillna(0))


def export_features(labeled, full, output):
    # Xuất hai bản đặc trưng của train, điền trung vị hoặc giữ NaN số
    output.mkdir(parents=True, exist_ok=True)
    filled = fill_from_fit(full, full)
    if filled.isna().any().any() or not np.isfinite(filled.select_dtypes('number')).all().all():
        raise ValueError('Bản đã điền còn ô thiếu hoặc giá trị vô hạn.')
    unfilled = full.copy()
    for col in CATEGORICAL:
        unfilled[col] = full[col].fillna(UNKNOWN).astype(str)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        for frame, variant in [(filled, ''), (unfilled, '_no_impute')]:
            frame.insert(0, ID, labeled[ID])
            frame.to_parquet(stage / f'clean_features{variant}.parquet', index=False)
        labeled[[ID, ARM, *TARGETS]].to_csv(stage / 'experiment_train.csv', index=False)
        for file in stage.iterdir():
            file.replace(output / file.name)


def export_dashboard(train, full, folds, output):
    # Ghép các phần validation sau khi điền bằng bốn fold còn lại
    valid = []
    fold_ids = np.zeros(len(train), dtype='uint8')
    for k, (fit, val) in enumerate(folds, 1):
        valid.append(fill_from_fit(full.iloc[fit], full.iloc[val]))
        fold_ids[val] = k
    filled = pd.concat(valid).loc[train.index]
    if (fold_ids == 0).any() or len(filled) != len(train) or filled.isna().any().any():
        raise ValueError('Dữ liệu dashboard chưa đủ các dòng train hoặc còn ô thiếu.')
    filled.insert(0, ID, train[ID])
    filled.to_parquet(output / 'dashboard_oof.parquet', index=False)
    pd.DataFrame({ID: train[ID], 'fold_42': fold_ids}).to_csv(output / 'dev_folds.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--output-dir', type=Path, default=PROCESSED)
    args = parser.parse_args()
    labeled, columns = read_data(args.input_dir)
    clean = sanitize(labeled[columns])
    indicators = clean.columns[clean.isna().any()].tolist()
    export_features(labeled, build_matrix(clean, indicators, FEATURE_SETS[-1]), args.output_dir)


if __name__ == '__main__':
    main()
