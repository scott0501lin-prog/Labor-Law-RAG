@echo off
chcp 65001 >nul
REM Windows 啟動腳本：在檔案總管點兩下即可執行
cd /d "%~dp0"

where python >nul 2>&1
if errorlevel 1 (
  echo 找不到 python，請先安裝 Python 3.10 以上並勾選 "Add to PATH"：https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo 首次執行：建立虛擬環境並安裝套件（約 3-10 分鐘）...
  python -m venv .venv || (echo 建立虛擬環境失敗 & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (echo 套件安裝失敗 & pause & exit /b 1)
)

REM 每次啟動補裝 requirements.txt 新增的套件（已安裝的會略過，很快）
".venv\Scripts\python.exe" -m pip install -q -r requirements.txt

REM 索引為 bge-m3（backend/embeddings/*_bgem3，Git LFS），不需設定 EMBED_MODEL

if exist ".env" (
  echo 偵測到 .env：以正式模式啟動
) else (
  echo 未偵測到 .env：以測試模式（DEMO_MODE，只看前台）啟動
  set DEMO_MODE=1
)

echo 啟動中，瀏覽器會自動開啟 http://localhost:8501 （關閉此視窗即停止）
".venv\Scripts\python.exe" -m streamlit run Fronted\app.py --server.port 8501
pause
