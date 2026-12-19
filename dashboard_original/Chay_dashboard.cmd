@echo off
setlocal
pushd "%~dp0"
python -m streamlit run app.py --server.headless=false --server.address=127.0.0.1
if errorlevel 1 (
    echo Kiem tra Python va cac thu vien theo huong dan trong README.md.
    pause
)
popd
endlocal
