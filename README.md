# ML-LGR：Titanic LASSO / Ridge Logistic Regression（Hold-out + 3-fold CV）

以 Titanic 資料（**第 6 組**）實作 **LASSO LGR（L1）** 與 **Ridge LGR（L2）**，
只調整 **1 個超參數 `C`**，採 **外層 Hold-out + 內層 3-fold CV**。

- 專案由 [machine-learning-cart](https://github.com/BennettJiang/machine-learning-cart) fork 而來（保留 git 歷史）。
- 作法參考助教課程 `20261218_碩職班機器學習助教課程_KNN_LGR/PythonDemo/Titanic_LGR_HoldOut_CV_手動調整版.ipynb`。
- 本文件的數字都來自執行 `notebooks/Titanic_LGR_LASSO_Ridge_HoldOut_CV.ipynb` 的結果（scikit-learn 1.9.1，見第 6 節版本說明）。

---

## 1. 實驗設定總覽

| 項目 | 設定 |
| --- | --- |
| 資料 | `data/raw/Titanic_assignment_data/Titanic_assignment_data_6.csv`（1047 筆 × 8 欄） |
| 特徵 | `Pclass, Sex, Age, SibSp, Parch, Fare, Embarked`；目標 `Survived`（yes → 1） |
| 缺值 | **補中位數**（不刪除資料）；只用訓練資料計算中位數（見 2.2） |
| 編碼 | `Pclass`（先轉成類別）、`Sex`、`Embarked` one-hot → 共 12 個特徵 |
| 縮放 | `MinMaxScaler`，只縮放數值欄 `Age, SibSp, Parch, Fare`；只用訓練資料 fit（見 2.3） |
| 外層 Hold-out | `train_test_split(test_size=0.2, random_state=outer_seed=6)`（第 6 組） |
| 內層 CV | `KFold(n_splits=3, shuffle=True, random_state=inner_seed)`，`inner_seed = 6, 60, 600` |
| 模型 | `LogisticRegression(solver="saga", max_iter=10000, random_state=4)` |
| 正則化 | LASSO：L1（`penalty="l1"` / `l1_ratio=1`）；Ridge：L2（`penalty="l2"` / `l1_ratio=0`） |
| 超參數 | `C = 10^n, n = -3…3` → `{0.001, 0.01, 0.1, 1, 10, 100, 1000}`（LASSO、Ridge 相同） |
| 評估指標 | 選參數：CV 的 ACC；模型績效：ACC 準確率、測試錯誤率、F1、精確率、敏感度 / 召回率、特異度、ROC AUC（見 4.2） |

> 助教範例的外層用 `outer_seed=4`；本專案依第 6 組改用 `outer_seed=6`。

### `C` 與教材 λ 的關係

`C = 1/λ`，方向相反：

- **`C` 越小 → 懲罰越強**：係數被壓得越小，太小會欠擬合（LASSO 甚至會把所有係數壓成 0）。
- **`C` 越大 → 懲罰越弱**：越接近沒有正則化的 LGR，可能過擬合。

LASSO（L1）會讓部分係數變成 **0**，有特徵選擇的效果；Ridge（L2）只會縮小係數，通常全部保留。

---

## 2. 資料與前處理

### 2.1 第 6 組資料概況

| 欄位 | 說明 |
| --- | --- |
| Survived | no 646（61.7%）、yes 401（38.3%），類別不平均 |
| Age | **缺 251 筆**（約 24%），是唯一有缺值的欄位 |
| Pclass | 1 等艙 258、2 等艙 217、3 等艙 572 |
| Sex | male 674、female 373 |
| Embarked | S 720、C 227、Q 100 |

### 2.2 缺值處理：補中位數

助教範例用 `dropna()` 刪掉缺值列（1047 → 803 筆）。本專案改成 **補中位數**，保留全部 1047 筆。

> **備註：** 中位數一律在切分**之後**、只用訓練資料計算。Test 是要預測的資料，不能拿來當中位數的參考，
> 所以**不計算、也不使用「全部資料（含 Test）」的中位數**。
> 最終模型採用**外層訓練集的中位數 29 歲**，填補訓練集中的 **208 筆**年齡缺值；
> 測試集中的 43 筆年齡缺值也是用這個 29 歲來補（不用測試集重新計算）。

中位數跟 Min-Max 縮放一樣，「只在訓練的那一份資料上計算」：

| 階段 | 用哪份資料算中位數與 Min-Max 範圍 | 套用到 |
| --- | --- | --- |
| CV 的每一折 | 該折的 Training（約 558 筆，每折各自計算） | 該折 Training + 該折 Validation |
| 最終模型 | 完整外層 Training（837 筆）→ Age 中位數 **29** | Training（208 筆缺值）+ Test（43 筆缺值） |

最終模型使用的 Training 中位數：`Age = 29.0`（`SibSp = 0`、`Parch = 0`、`Fare = 14.4542`，這三欄沒有缺值）。

CV 每一折實際使用的 Age 中位數（只用該折 Training 計算，所以每折可能不同；
Validation 的缺值用同一折 Training 的中位數補）：

| inner_seed | Fold | 該折 Training 筆數 | Age 中位數（該折 Training） | Training 補值筆數 | Validation 補值筆數 |
| --- | --- | --- | --- | --- | --- |
| 6 | Fold 0 | 558 | 29 | 138 | 70 |
| 6 | Fold 1 | 558 | 28 | 137 | 71 |
| 6 | Fold 2 | 558 | 29 | 141 | 67 |
| 60 | Fold 0 | 558 | 28 | 137 | 71 |
| 60 | Fold 1 | 558 | 29 | 134 | 74 |
| 60 | Fold 2 | 558 | 28 | 145 | 63 |
| 600 | Fold 0 | 558 | 29 | 131 | 77 |
| 600 | Fold 1 | 558 | 29 | 139 | 69 |
| 600 | Fold 2 | 558 | 27.5 | 146 | 62 |

各折中位數落在 27.5～29 歲之間。其中出現 28 是因為那一折 Training 的中位數剛好是 28，
是用該折 Training 算出來的，沒有用到 Validation 或 Test。

實作在 `src/ml_lgr/lgr.py` 的 `impute_scale_fit_transform()`。

### 2.3 MinMaxScaler（投影片第 16 頁：切分完資料後要做，兩處都要改）

| 位置 | `fit` 用的資料 | `transform` 套用到 |
| --- | --- | --- |
| ① Train-validation（CV 每一折） | 該折 Training | 該折 Training + 該折 Validation |
| ② Train-Test（最終模型） | 完整外層 Training | 外層 Training + Test |

- 只縮放數值欄 `Age, SibSp, Parch, Fare`；one-hot 欄位本來就是 0/1，不需縮放。
- 順序：先補中位數 → 再 `MinMaxScaler`（兩者都只用 Training 計算）。
- 程式：`impute_scale_fit_transform()` 內 `scaler.fit_transform(Training)`、`scaler.transform(Validation 或 Test)`；
  CV 由 `cv_fold_acc()` 每折呼叫一次，最終模型由 `fit_final()` 呼叫。

notebook 第 3 節的檢查結果（縮放後的範圍；① 以 inner_seed=6 的 Fold 0 為例）：

| 資料 | Age min～max | SibSp | Parch | Fare |
| --- | --- | --- | --- | --- |
| ① 該折 Training | 0～1 | 0～1 | 0～1 | 0～1 |
| ① 該折 Validation | 0～0.8734 | 0～1 | 0～0.6667 | 0～1 |
| ② 外層 Training | 0～1 | 0～1 | 0～1 | 0～1 |
| ② Test | 0～0.8734 | 0～1 | 0～1 | 0～1 |

Training 一定剛好是 0～1；Validation / Test 沿用 Training 的範圍，不一定剛好是 0～1
（若出現比 Training 更極端的值，會小於 0 或大於 1），代表縮放沒有用到它們的資訊。

### 2.4 外層 Hold-out 切分（`outer_seed = 6`）

| 資料 | 筆數 | 生還比例 | Age 缺值數 | 補值用的 Age 中位數 |
| --- | --- | --- | --- | --- |
| Training | 837 | 38.11% | 208 | **29**（由 Training 計算） |
| Test | 210 | 39.05% | 43 | 沿用 Training 的 29（不用 Test 計算） |

Test 只在第 4 節最後評估一次，**不參與 CV 與任何參數選擇**。

---

## 3. 找出最佳 `C` 的過程

### 3.1 流程

```text
全部資料 (1047)
 └─ Hold-out (outer_seed=6)
     ├─ Test 20% (210)  ← 最後才用
     └─ Training 80% (837)
          └─ for kind in [LASSO, Ridge]:
               for C in [10^-3, 10^-2, …, 10^3] (7 個):
                 for inner_seed in [6, 60, 600]:
                   3-fold CV（每折：補中位數 → Min-Max → fit → 算 Validation ACC）
                   → 得到 3 個 fold ACC → 平均 cv_mean、折間標準差 cv_std
                 → 3 個 seed 的 cv_mean 再平均 = mean_acc（選參數依據）
```

每個 `(模型, C)` 共訓練 3 seed × 3 fold = **9 個模型**；兩種模型 × 7 個 C，總共 126 次 fit。

C 取 10 的 n 次方，每一格相差 10 倍，方便看出懲罰強度從「很強」到「很弱」的整體趨勢。助教投影片（第 19、23 頁）使用 0.001、0.01、1、10、100，本專案補上 0.1 與 1000 讓次方連續，投影片的 5 個值都包含在內。

### 3.2 選擇規則

1. **3 個 inner_seed 的平均 Validation ACC（`mean_acc`）最高者優先**。
   用 3 個 seed 平均，避免只因某一種分組剛好比較有利就選到某個 C。
2. 平均相同時，取 **seed 間標準差（`seed_std`）較小者**（結果較穩定）。
3. 仍相同時，取 **較小的 `C`**（懲罰較強、模型較簡單）。

> 助教範例中 `KFold` 的 `random_state` 寫死為 4，改 `inner_seed` 其實不會改變分組；
> 本專案改為 `random_state=inner_seed`，3 個 seed 才是真的 3 種分組。

### 3.3 第一步：手動調整版（單一 seed、單一 C）

與課程相同的觀察方式，先試 `LASSO, C=1, inner_seed=6`：

| Fold | Validation ACC |
| --- | --- |
| Fold 0 | 72.40% |
| Fold 1 | 75.99% |
| Fold 2 | 75.27% |
| **3-fold CV** | **74.55% ± 1.55 個百分點** |

接著把所有 C 與 3 個 seed 跑完，結果如下。

### 3.4 LASSO（L1）：每個 C × seed 的 3-fold CV 結果

ACC 單位：%；`cv_mean ± cv_std` 為該 seed 內 3 折的平均 ± 折間標準差。

| C | seed | Fold 0 | Fold 1 | Fold 2 | cv_mean ± cv_std |
| --- | --- | --- | --- | --- | --- |
| 0.001 | 6 | 57.35 | 63.80 | 64.52 | 61.89 ± 3.22 |
| 0.001 | 60 | 67.74 | 57.35 | 60.57 | 61.89 ± 4.34 |
| 0.001 | 600 | 59.86 | 60.22 | 65.59 | 61.89 ± 2.62 |
| 0.01 | 6 | 57.35 | 63.80 | 64.52 | 61.89 ± 3.22 |
| 0.01 | 60 | 67.74 | 57.35 | 60.57 | 61.89 ± 4.34 |
| 0.01 | 600 | 59.86 | 60.22 | 65.59 | 61.89 ± 2.62 |
| 0.1 | 6 | 69.89 | 75.27 | 74.91 | 73.36 ± 2.45 |
| 0.1 | 60 | 77.06 | 75.63 | 70.25 | 74.31 ± 2.93 |
| 0.1 | 600 | 71.68 | 74.19 | 72.76 | 72.88 ± 1.03 |
| 1 | 6 | 72.40 | 75.99 | 75.27 | 74.55 ± 1.55 |
| 1 | 60 | 77.42 | 76.34 | 70.97 | 74.91 ± 2.82 |
| 1 | 600 | 76.34 | 75.99 | 72.76 | 75.03 ± 1.61 |
| 10 | 6 | 72.04 | 74.91 | 76.70 | 74.55 ± 1.92 |
| 10 | 60 | 78.14 | 75.63 | 71.68 | 75.15 ± 2.66 |
| 10 | 600 | 75.99 | 75.63 | 74.19 | 75.27 ± 0.77 |
| 100 | 6 | 72.40 | 74.91 | 76.70 | 74.67 ± 1.76 |
| 100 | 60 | 78.49 | 75.63 | 71.68 | 75.27 ± 2.79 |
| 100 | 600 | 75.63 | 75.63 | 74.19 | 75.15 ± 0.68 |
| 1000 | 6 | 72.40 | 74.91 | 76.70 | 74.67 ± 1.76 |
| 1000 | 60 | 78.49 | 75.27 | 71.68 | 75.15 ± 2.78 |
| 1000 | 600 | 75.63 | 75.63 | 74.19 | 75.15 ± 0.68 |

### 3.5 Ridge（L2）：每個 C × seed 的 3-fold CV 結果

| C | seed | Fold 0 | Fold 1 | Fold 2 | cv_mean ± cv_std |
| --- | --- | --- | --- | --- | --- |
| 0.001 | 6 | 57.35 | 63.80 | 64.52 | 61.89 ± 3.22 |
| 0.001 | 60 | 67.74 | 57.35 | 60.57 | 61.89 ± 4.34 |
| 0.001 | 600 | 59.86 | 60.22 | 65.59 | 61.89 ± 2.62 |
| 0.01 | 6 | 64.16 | 75.27 | 77.06 | 72.16 ± 5.71 |
| 0.01 | 60 | 79.21 | 68.46 | 70.25 | 72.64 ± 4.70 |
| 0.01 | 600 | 68.46 | 70.97 | 74.55 | 71.33 ± 2.50 |
| 0.1 | 6 | 72.40 | 75.27 | 74.91 | 74.19 ± 1.28 |
| 0.1 | 60 | 77.06 | 76.70 | 70.25 | 74.67 ± 3.13 |
| 0.1 | 600 | 74.91 | 75.27 | 72.76 | 74.31 ± 1.11 |
| 1 | 6 | 73.48 | 75.99 | 75.99 | 75.15 ± 1.18 |
| 1 | 60 | 78.14 | 76.70 | 71.68 | 75.51 ± 2.77 |
| 1 | 600 | 77.06 | 75.63 | 73.84 | 75.51 ± 1.32 |
| 10 | 6 | 72.40 | 74.91 | 76.70 | 74.67 ± 1.76 |
| 10 | 60 | 78.14 | 76.34 | 71.68 | 75.39 ± 2.72 |
| 10 | 600 | 75.99 | 75.63 | 74.19 | 75.27 ± 0.77 |
| 100 | 6 | 72.40 | 74.91 | 76.70 | 74.67 ± 1.76 |
| 100 | 60 | 78.49 | 75.99 | 71.68 | 75.39 ± 2.81 |
| 100 | 600 | 75.63 | 75.63 | 74.19 | 75.15 ± 0.68 |
| 1000 | 6 | 72.40 | 74.91 | 76.70 | 74.67 ± 1.76 |
| 1000 | 60 | 78.49 | 75.27 | 71.68 | 75.15 ± 2.78 |
| 1000 | 600 | 75.63 | 75.63 | 74.19 | 75.15 ± 0.68 |

### 3.6 彙整：3 個 seed 平均 → 選 C

`mean_acc` = 3 個 seed 的 `cv_mean` 平均；`seed_std` = 3 個 `cv_mean` 的標準差；
`fold_std` = 3 個 seed 的折間標準差平均。LASSO 另列出在完整 Training 上、該 C 的**非零係數數量**（共 12 個特徵）。

| C | LASSO mean_acc | LASSO seed_std | LASSO fold_std | LASSO 非零係數 | Ridge mean_acc | Ridge seed_std | Ridge fold_std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 61.89 | 0.00 | 3.40 | 0 | 61.89 | 0.00 | 3.40 |
| 0.01 | 61.89 | 0.00 | 3.40 | 0 | 72.04 | 0.67 | 4.30 |
| 0.1 | 73.52 | 0.73 | 2.14 | 5 | 74.39 | 0.25 | 1.84 |
| 1 | 74.83 | 0.25 | 1.99 | 8 | **75.39** | 0.21 | 1.76 |
| 10 | 74.99 | 0.38 | 1.78 | 10 | 75.11 | 0.38 | 1.75 |
| 100 | **75.03** | 0.32 | 1.74 | 11 | 75.07 | 0.37 | 1.75 |
| 1000 | 74.99 | 0.28 | 1.74 | 12 | 74.99 | 0.28 | 1.74 |

**判斷過程：**

- **LASSO**：`C=100` 平均 75.03% 為唯一最高（次高為 C=10 與 C=1000 的 74.99%）→ **最佳 `C = 100`**。
- **Ridge**：`C=1` 平均 75.39% 為唯一最高 → **最佳 `C = 1`**。

各 seed 單獨看時的最佳 C：

| 模型 | seed=6 | seed=60 | seed=600 | 3 seed 平均後 |
| --- | --- | --- | --- | --- |
| LASSO | 100 | 100 | 10 | **100** |
| Ridge | 1 | 1 | 1 | **1** |

LASSO 只看 seed=600 會選到 C=10，三個 seed 平均後才確定是 C=100；Ridge 三個 seed 都選 C=1，結果很穩定。

### 3.7 從 CV 曲線觀察到的現象

（圖：`reports/cv_acc_vs_C.png`、`reports/coef_path.png`，執行 notebook 後產生）

1. **欠擬合區（C ≤ 0.01）**：LASSO 在 C ≤ 0.01 時 12 個係數全部是 0，模型只會猜多數類（未生還），
   CV ACC = 61.89%，剛好等於 Training 中未生還的比例。Ridge 在 C = 0.001 時也一樣；
   但 Ridge 係數不會變 0，所以 C = 0.01 就回升到 72.04%（LASSO 仍是 61.89%）。
2. **快速上升區（0.01 → 1）**：LASSO 在 C = 0.1 時只保留 5 個非零係數
   （`Sex_female`、`Sex_male`、`Pclass_1`、`Pclass_3`、`Embarked_S`）就有 73.52%，
   代表性別與艙等就解釋了大部分的生還差異；C = 1 時加入 `Age`、`SibSp`、`Embarked_Q`（8 個），
   C = 10 再加入 `Parch`、`Fare`（10 個），C = 1000 時 12 個係數全部非零。
3. **最佳區附近（C ≥ 1）**：
   - Ridge 在 C=1 達到最高（75.39%），C 再變大反而略降到 74.99%（C=1000），表示適度的 L2 懲罰有一點幫助。
   - LASSO 在 C ≥ 1 之後幾乎持平（74.83%～75.03%），C=100 最高。
   - 不過這些差距（約 0.1～0.4 個百分點）都小於折間標準差（約 1.7 個百分點），差異不大。
4. **seed 的影響**：同一個 C，不同 inner_seed 的 cv_mean 最多差約 1.4 個百分點（LASSO C=0.1），
   在最佳區附近約差 0.4～0.7 個百分點，足以讓單一 seed 選到不同的 C（見 3.6 LASSO），這是把 3 個 seed 平均起來的原因。

---

## 4. 最終模型（最佳 C，在完整 Training 重新訓練）

用完整外層 Training（837 筆）計算中位數（Age = 29）與 Min-Max 範圍，以最佳 C 重新訓練。

### 4.1 係數（數值欄已 Min-Max 縮放）

| 特徵 | LASSO (C=100) | Ridge (C=1) |
| --- | --- | --- |
| Age | -1.8974 | -1.3791 |
| SibSp | -0.7137 | -0.4090 |
| Parch | -0.2190 | -0.1569 |
| Fare | 0.1787 | 0.1135 |
| Pclass_1 | 0.5954 | 0.6514 |
| Pclass_2 | **-0.000003**（≈ 0） | 0.1316 |
| Pclass_3 | -0.9440 | -0.7808 |
| Sex_female | 1.2917 | 0.9586 |
| Sex_male | -0.6604 | -0.9564 |
| Embarked_C | **0.0000** | 0.0198 |
| Embarked_Q | 0.2413 | 0.2178 |
| Embarked_S | -0.2382 | -0.2354 |
| intercept | 0.6313 | 0.6035 |

- LASSO 把 `Embarked_C` 壓成剛好 0，`Pclass_2` 也只剩 -0.000003（實質上是 0）。one-hot 的類別本來就有一欄是多餘的
  （可由同組其他欄推得），L1 自動把它去掉，等於選了一個參考類別。Ridge 則保留所有係數。
- Ridge 的 C=1 懲罰比 LASSO 的 C=100 強得多，所以 Ridge 的係數絕對值整體較小（例如 Age：-1.38 vs -1.89）。
- 兩個模型方向一致：女性、頭等艙、票價較高的乘客生還機率較高；年齡越大、同行家人越多，生還機率越低。

### 4.2 Train / Test 表現

模型績效指標共 7 項，單位皆為 %：

| 指標 | 定義 |
| --- | --- |
| ACC 準確率 | 預測正確的比例 =（TP + TN）/ 全部 |
| 測試錯誤率 | 1 − ACC（在 Train 上稱為訓練錯誤率） |
| F1 | 精確率與敏感度的調和平均 |
| 精確率 | 預測為生還的人中，實際生還的比例 = TP /（TP + FP） |
| 敏感度 / 召回率 | 實際生還的人中，被預測為生還的比例 = TP /（TP + FN） |
| 特異度 | 實際未生還的人中，被預測為未生還的比例 = TN /（TN + FP） |
| ROC AUC | ROC 曲線下面積，用預測機率計算，不受 0.5 門檻影響 |

前 6 項由 `predict()`（門檻 0.5）計算，ROC AUC 由 `predict_proba()` 計算。
ROC 圖上的 Youden's J 點只作觀察，不拿來調門檻，也不列入績效。

**Test 模型績效（%）**

| 指標 | LASSO (C=100) | Ridge (C=1) |
| --- | --- | --- |
| ACC 準確率 | 76.67 | 77.62 |
| 測試錯誤率 | 23.33 | 22.38 |
| F1 | 69.18 | 70.06 |
| 精確率 | 71.43 | 73.33 |
| 敏感度 / 召回率 | 67.07 | 67.07 |
| 特異度 | 82.81 | 84.38 |
| ROC AUC | 81.75 | 81.50 |

**Train 模型績效（%）**（用來和 Test 比較，判斷是否過擬合）

| 指標 | LASSO (C=100) | Ridge (C=1) |
| --- | --- | --- |
| ACC 準確率 | 76.82 | 76.94 |
| 訓練錯誤率 | 23.18 | 23.06 |
| F1 | 66.89 | 67.12 |
| 精確率 | 73.41 | 73.51 |
| 敏感度 / 召回率 | 61.44 | 61.76 |
| 特異度 | 86.29 | 86.29 |
| ROC AUC | 78.91 | 78.78 |

選參數時的 CV ACC（3 個 seed 平均）：LASSO 75.03%、Ridge 75.39%（見 3.6）。

混淆矩陣（格式：預測 0 / 預測 1）：

| 實際 | LASSO Train | Ridge Train | LASSO Test | Ridge Test |
| --- | --- | --- | --- | --- |
| 0（未生還） | 447 / 71 | 447 / 71 | 106 / 22 | 108 / 20 |
| 1（生還） | 123 / 196 | 122 / 197 | 27 / 55 | 27 / 55 |

### 4.3 結論

- **最佳超參數**：LASSO `C=100`（懲罰弱）、Ridge `C=1`（懲罰較強）。
- **Ridge 略優**：CV ACC 75.39% vs 75.03%，Test ACC 77.62% vs 76.67%（210 筆中只差 2 筆預測，都是 LASSO 把未生還者誤判為生還）。
  不過差距小於折間標準差，實務上兩者表現相當；LASSO 的好處是少用 1～2 個係數。
- **沒有過擬合**：Train ACC（約 77%）、CV ACC（約 75%）、Test ACC（約 77%）都很接近。
  Test 稍高於 CV，屬於這次 Hold-out 切分的正常波動；Test 結果沒有拿回去調參。
- **敏感度 / 召回率（約 61%～67%）明顯低於特異度（83%～86%）**：模型比較容易漏掉實際生還者，
  跟資料中生還者較少（類別不平均）一致。

---

## 5. 檔案

```text
notebooks/Titanic_LGR_LASSO_Ridge_HoldOut_CV.ipynb   # 主要 notebook（含手動調整版 cell）
src/ml_lgr/lgr.py                                    # 前處理、補值＋縮放、CV、選 C、評估
tests/test_lgr.py                                    # pytest（含「中位數只用 fit 資料」的測試）
data/raw/Titanic_assignment_data/                    # 原始資料（老師提供 30 組，本作業用第 6 組）
reports/                                             # 執行 notebook 後產生（不進 git）
  cv_results_by_seed.csv   # 3.4、3.5 的完整表
  cv_summary.csv           # 3.6 彙整表
  final_performance.csv    # 4.2 模型績效（7 項指標，Test / Train）
  cv_acc_vs_C.png          # CV ACC vs C（每個 seed + 平均）
  coef_path.png            # LASSO / Ridge 係數路徑
  train_roc_confusion.png  # Train ROC + 混淆矩陣
  test_roc_confusion.png   # Test ROC + 混淆矩陣
```

`src/ml_lgr/lgr.py` 主要函式：

| 函式 | 用途 |
| --- | --- |
| `preprocess(df)` | Pclass 轉類別、one-hot，回傳 `(x, y)`（缺值保留，留給後面補） |
| `holdout_split(x, y, outer_seed)` | 外層 80/20 切分 |
| `make_lgr(kind, C)` | 建 LASSO / Ridge 模型（依 sklearn 版本選 `penalty` 或 `l1_ratio`） |
| `impute_scale_fit_transform(x_fit, x_apply)` | 用 `x_fit` 算中位數與 Min-Max，套到兩邊 |
| `cv_fold_acc(...)` | 單一 C、單一 seed 的 3-fold CV ACC |
| `tune_c(...)` / `summarize_by_c(...)` / `select_best_c(...)` | 網格搜尋、跨 seed 彙整、依規則選 C |
| `fit_final(...)` / `evaluate(...)` / `Metrics.report(split)` | 完整 Training 重新訓練；計算 7 項績效指標與 ROC |
| `coef_path(...)` | 不同 C 的係數（觀察 L1 / L2 差異） |

---

## 6. 環境與執行

```bash
cd ~/Project/ML-LGR
source .venv/bin/activate
python -m jupyterlab          # 開 notebooks/Titanic_LGR_LASSO_Ridge_HoldOut_CV.ipynb
python -m pytest              # 跑測試
```

重建環境：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install --no-deps -e .
```

> **scikit-learn 版本：** 課程指定 1.6.1（用 `penalty="l1"/"l2"`）；本專案環境為 1.9.1，
> 1.8 起 `penalty` 已棄用，改用 `l1_ratio=1`（L1）/ `l1_ratio=0`（L2），模型完全相同。
> `make_lgr()` 會依版本自動切換。
> **注意：本文件的結果是在 1.9.1 跑出來的，尚未在課程指定的 1.6.1 上驗證。**
> 1.6.1 沒有提供 Python 3.15 的安裝檔，要驗證需另建 Python 3.12 的環境。
