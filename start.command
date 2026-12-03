#!/bin/bash
# macOS 啟動腳本：在 Finder 點兩下即可執行
cd "$(dirname "$0")" || exit 1

PY=python3
command -v $PY >/dev/null 2>&1 || { echo "找不到 python3，請先安裝 Python 3.10 以上：https://www.python.org/downloads/"; read -n1 -r -p "按任意鍵結束..."; exit 1; }

if [ ! -x ".venv/bin/python" ]; then
  echo "首次執行：建立虛擬環境並安裝套件（約 3-10 分鐘）..."
  $PY -m venv .venv || { read -n1 -r -p "建立虛擬環境失敗，按任意鍵結束..."; exit 1; }
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt || { read -n1 -r -p "套件安裝失敗，按任意鍵結束..."; exit 1; }
fi

# requirements.txt 比上次安裝新 → 補裝新增的套件
if [ ! -f ".venv/.req_installed" ] || [ "requirements.txt" -nt ".venv/.req_installed" ]; then
  echo "偵測到套件清單有更新，安裝中..."
  .venv/bin/python -m pip install -r requirements.txt && touch .venv/.req_installed
fi

# 現有索引檔為 text2vec 版本
export EMBED_MODEL="${EMBED_MODEL:-text2vec}"

if [ -f ".env" ]; then
  echo "偵測到 .env：以正式模式啟動"
else
  echo "未偵測到 .env：以測試模式（DEMO_MODE，只看前台）啟動"
  export DEMO_MODE=1
fi

echo "啟動中，瀏覽器會自動開啟 http://localhost:8501 （關閉此視窗即停止）"
.venv/bin/python -m streamlit run Fronted/app.py --server.port 8501
