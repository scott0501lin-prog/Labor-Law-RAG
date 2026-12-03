@echo off
chcp 65001 >nul
setlocal
REM ============================================================
REM  Windows 一鍵安裝：建立虛擬環境並安裝 requirements.txt 全部套件
REM  用法：在檔案總管點兩下 install.bat
REM  裝完後點兩下 start.bat 啟動
REM ============================================================
cd /d "%~dp0"

echo [1/4] 檢查 Python...
where python >nul 2>&1
if errorlevel 1 (
  echo   找不到 python。請先安裝 Python 3.10 以上：https://www.python.org/downloads/
  echo   安裝時務必勾選 "Add python.exe to PATH"，裝完後重新點兩下本檔案。
  pause
  exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
  echo   Python 版本太舊，需要 3.10 以上。目前版本：
  python --version
  pause
  exit /b 1
)
python --version

echo [2/4] 建立虛擬環境 .venv（已存在則略過）...
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 (
    echo   建立虛擬環境失敗。
    pause
    exit /b 1
  )
)

echo [3/4] 更新 pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [4/4] 安裝所有套件（第一次約 5-15 分鐘，視網速而定；torch 較大請耐心等候）...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo   套件安裝失敗。常見原因：網路中斷、公司網路擋下載。
  echo   請重新點兩下本檔案再試一次，已下載的部分不會重來。
  pause
  exit /b 1
)

echo.
echo 檢查關鍵套件...
".venv\Scripts\python.exe" -c "import streamlit, chromadb, sentence_transformers, ddgs; print('  OK：streamlit / chromadb / sentence-transformers / ddgs 都已安裝')"
if errorlevel 1 (
  echo   有套件沒有裝好，請把上面的錯誤訊息截圖給負責同學。
  pause
  exit /b 1
)

echo.
echo ============================================================
echo  安裝完成！接下來點兩下 start.bat 啟動系統。
echo  沒有 .env 時會以 Demo 模式啟動（不需 API key）。
echo ============================================================
pause
