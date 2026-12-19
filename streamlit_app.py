"""Khởi chạy dashboard nguyên bản trên Streamlit Community Cloud."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import features as ft

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "dashboard_original"
URL = "https://drive.google.com/uc?export=download&id=12K-z9Qu8xrCA1OsGhJynQtSkeaxzrIY8"
SHA256 = "7df0ece81bd188888c561ed57043d373fd42e697be3711a32c334e333490eacc"


def strata(frame):
    cash = frame.treatment.eq("cash").astype(int)
    return 4 * cash + 2 * frame.cash_sign_30d + frame.card_sign_30d


@st.cache_resource(show_spinner=False)
def prepare_inputs():
    # Dùng đúng bản dazone_sample.csv của ban tổ chức và phép chia của nhóm.
    with requests.get(URL, timeout=(10, 60)) as response:
        response.raise_for_status()
        if sha256(response.content).hexdigest() != SHA256:
            raise ValueError("Tệp DAZONE tải về không khớp phiên bản dùng trong báo cáo.")
        raw = pd.read_csv(BytesIO(response.content))
    dev, _ = train_test_split(np.arange(len(raw)), test_size=0.20,
                              stratify=strata(raw), random_state=ft.SEED)
    folder = ROOT / "data"
    output = folder / "processed"
    output.mkdir(parents=True, exist_ok=True)
    raw.iloc[dev].to_csv(folder / "train.csv", index=False)
    del raw
    # Giống notebook 01, xếp theo thứ tự ban đầu trước khi chia năm fold.
    train, cols = ft.read_data(folder)
    clean = ft.sanitize(train[cols])
    flags = clean.columns[clean.isna().any()].tolist()
    full = ft.build_matrix(clean, flags, ft.FEATURE_SETS[-1])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=ft.SEED)
    ft.export_dashboard(train, full, folds.split(full, strata(train)), output)
    return True


prepare_inputs()
if str(DASHBOARD) not in sys.path:
    sys.path.insert(0, str(DASHBOARD))
runpy.run_path(str(DASHBOARD / "app.py"), run_name="__main__")
