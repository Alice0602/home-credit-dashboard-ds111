"""Giữ đường dẫn khởi chạy của ứng dụng Streamlit Cloud hiện có."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parents[1]
if str(root) not in sys.path:
    sys.path.insert(0, str(root))
runpy.run_path(str(root / "streamlit_app.py"), run_name="__main__")
