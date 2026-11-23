# ML-CART

Assignment 1：以 Titanic 資料實作 CART 決策樹。

## 環境

```bash
cd ~/Project/ML-CART
source .venv/bin/activate
python -m jupyterlab
```

VS Code 請選 `.venv/bin/python` 作為 interpreter / kernel。

已安裝套件：pandas、numpy、openpyxl、matplotlib、seaborn、scikit-learn、jupyterlab、ipykernel、pytest、ruff。

## 目錄

```text
data/raw/         # 原始資料（放各組的 Titanic 檔）
data/processed/   # 前處理後的資料
notebooks/        # Jupyter notebook
src/ml_cart/      # 共用程式
tests/            # 測試
models/           # 模型輸出
reports/          # 圖表與結果
```

## 重建環境

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
```
