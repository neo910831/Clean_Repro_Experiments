# KEDGN+Fixed（修正靜態 Bug、顯式 Mask、48h 網格與校準訓練）五種子重訓報告

完成日期：2026-11-30。完全獨立於 `Clean_Repro_Experiments/KEDGN_improved_5seed/` 執行，未更動既有 `ML/`、`R1_baseline/`、`SMART_baseline/` 或任何前輪產物。

## 一、核心改進（零 eICU 資訊滲入，嚴守 A/B 凍結紀律）

保留 KEDGN 官方鎖定（commit `c82bc004cd1d`）的核心知識增強動態圖架構（官方 36 通道 BERT-GPT 768 維變數嵌入、`projection_f/g`、密度稀有度 `rarity`、參數化動態圖門控 `DenseVSDGCRNN`），修正以下五項關鍵限制：

1. **修復原作者 `utils.py` 的靜態標準化 Bug**：原版 `mask_normalize_static()` 在 z-score 標準化後直接將所有 `Ps <= 0` 歸零，等於把所有**低於平均年齡、體重、身高的病人靜態數值全數抹除**。新版改採訓練集穩健標準化＋3 維顯式觀測遮罩＋Gender/ICUType one-hot（12 維靜態特徵，與 `SMART_static_5seed` 一致）。
2. **改採顯式觀測 Mask 與團隊清洗輸入**：保留所有 `0 <= minute <= 2880` 的有效生理觀測，**不再以 `value > 0` 誤殺合法零值**（如無尿 `Urine = 0` 與 `MechVent = 0`）。
3. **48 小時逐小時網格（`T = 48`）消除 eICU 長序列外推**：將不規則事件按小時取中位數並以相同公式計算 `avg_interval`，根除 eICU Demo 原始間隔 97.7% 病例超過訓練最大長度 215 點的外推崩壞。
4. **自然分布校準 `CrossEntropyLoss` + `AdamW` + Cosine LR + A/B 內部分層早停**：移除 1:1 過度採樣造成的機率偏移（Brier 由 `0.135` 降至 `0.087–0.088`）；改進節點讀出頭（`LayerNorm + Linear(H, 4)` 搭配 `Dropout(0.15)` 避免直接 `sum` 壓扁節點向量）。
5. **純 A/B 隨機通道遮蔽對照（`ChanDrop`）**：同步訓練 **`Plain`** 與 **`ChanDrop`**（訓練時 50% 機率從 36 通道隨機均勻遮蔽 1–6 通道，**完全不使用任何 eICU 覆蓋率**）。

---

## 二、純 A/B 三折開發與容量選型（ZERO Set C / eICU）

| 候選配置 | A/B 三折平均 AP ± SD | Pooled OOF AP | Pooled OOF AUROC | Pooled OOF Brier | A/B GCS 全遮 AP | 最佳輪次 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 對照：原 P54 `KEDGN A+B`（9 輪） | 0.53010 | 0.52450 | 0.85330 | ~0.135 | — | 9 |
| **`plain_h8`（選定，`hidden=8`）** | **0.54394 ± 0.02648** | **0.53310** | **0.85950** | **0.08863** | **0.45607** | `[7, 8, 6]` |
| `plain_h16`（`hidden=16`） | 0.53285 ± 0.03363 | 0.51212 | 0.85565 | 0.09097 | 0.44829 | `[6, 5, 9]` |
| `plain_h32`（`hidden=32`） | 0.53560 ± 0.01468 | 0.53286 | 0.85890 | 0.08849 | 0.44203 | `[7, 8, 8]` |
| `chandrop_h8`（選定架構＋隨機遮蔽） | 0.54159 ± 0.02227 | 0.52857 | 0.85670 | 0.08948 | 0.44087 | `[7, 8, 8]` |

依純 A/B pooled OOF AP 選定精簡瓶頸 **`h8`**（`hidden_dim=8, query_vector_dim=5, node_emb_dim=9`），凍結後以 `seeds 42–46` 各別做 90/10 分層 A/B 內部早停，訓練 10 組最終模型並封存 SHA-256。

---

## 三、五種子（`42–46`）凍結測試結果（Set C 與 eICU Demo，測試新增 fit = 0）

### 1. 主指標總表（AP / AUROC / Brier）

| 模型與口徑 | Set C 未遮蔽 | Set C GCS 全遮 | Set C 六項全遮 | eICU Demo 整點（尿量對齊） | eICU Demo 原始間隔 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`KEDGN+Fixed (Plain)` 五種子平均 ± SD** | 0.56247 ± 0.01372 | 0.45518 ± 0.01598 | 0.43086 ± 0.01954 | 0.41663 ± 0.04896 | 0.41621 ± 0.04818 |
| **`KEDGN+Fixed (Plain)` 五種子集成** | **0.59097 / 0.88043** (Brier **0.08829**) | **0.48351 / 0.83433** | **0.46472 / 0.81979** | 0.45191 / 0.82041 (Brier 0.0831) | 0.45092 / 0.81947 (Brier 0.0831) |
| **`KEDGN+Fixed (ChanDrop)` 五種子平均 ± SD** | 0.55747 ± **0.00663** | 0.46211 ± **0.00483** | 0.43501 ± **0.01061** | 0.43667 ± 0.05390 | 0.43661 ± 0.05376 |
| **`KEDGN+Fixed (ChanDrop)` 五種子集成** | **0.58065 / 0.87857** (Brier **0.08735**) | **0.48670 / 0.83595** | **0.46166 / 0.82074** | **0.46662 / 0.82324** (Brier **0.0813**) | **0.46611 / 0.82271** (Brier **0.0813**) |
| 對照：舊 `KEDGN A+B`（P54/P55 5 種子集成） | 0.57502 / 0.87790 (Brier 0.13456) | 0.44486 / 0.81793 | 0.43713 / 0.80422 | 0.46375 / 0.81484 (Brier 0.1420) | 0.44640 / 0.81308 (Brier 0.1450) |
| 對照：`SMART+Static Full`（5 種子集成） | 0.57512 / 0.87385 (Brier 0.08852) | 0.46630 / 0.81181 | 0.43532 / 0.79496 | 0.40832 / 0.80815 (Brier 0.0879) | 0.40825 / 0.80802 |
| 對照：`XGBoost Full`（435 欄，無缺失增強） | 0.57985 / 0.87489 (Brier 0.08736) | 0.45383 / 0.80566 | 0.43246 / 0.79505 | 0.47750 / 0.82381 (Brier 0.0802) | 0.47924 / 0.82014 |
| 對照：`Clean P26 original_650`（5 種子集成） | 0.59363 / 0.88139 (Brier 0.08554) | 0.53309 / 0.86048 | 0.48361 / 0.83528 | 0.50653 / 0.82880 (Brier 0.0811) | 0.50541 / 0.82850 |

### 2. 配對 Bootstrap 95% 區間（五種子集成，Set C 2,000 次 stay／Demo 1,000 次患者）

| 比較項目 | 情境 | ΔAP ［95% CI］ | 少退化差 Δ(遮蔽−乾淨) ［95% CI］ | 判讀 |
| :--- | :--- | ---: | ---: | :--- |
| `KEDGN+Fixed (Plain)` − `XGBoost Full` | Set C clean | **+0.01112 [−0.00993, +0.03211]** | — | 點估計反超 1.11 pp，AUROC `0.8804` 領先 |
| `KEDGN+Fixed (Plain)` − `XGBoost Full` | Set C gcs_full | **+0.02968 [+0.00520, +0.05397]** | **+0.01856 [+0.00125, +0.03639]** | **絕對 AP 與少退化雙雙顯著勝出** |
| `KEDGN+Fixed (Plain)` − `XGBoost Full` | Set C six_full | **+0.03226 [+0.00501, +0.06008]** | +0.02114 [−0.00076, +0.04470] | **六項全遮顯著勝過 `XGBoost Full`** |
| `KEDGN+Fixed (ChanDrop)` − `XGBoost Full` | Set C gcs_full | **+0.03287 [+0.00822, +0.05636]** | **+0.03206 [+0.01485, +0.04950]** | **GCS 全遮與少退化均大幅顯著勝出** |
| `KEDGN+Fixed (ChanDrop)` − `XGBoost Full` | Set C six_full | **+0.02919 [+0.00174, +0.05490]** | **+0.02839 [+0.00598, +0.05088]** | **六項全遮與少退化雙雙顯著勝出** |
| `KEDGN+Fixed (ChanDrop)` − `Plain` | Set C gcs_full | +0.00319 [−0.00748, +0.01453] | **+0.01350 [+0.00556, +0.02171]** | 隨機通道遮蔽顯著降低 GCS 缺失退化 |
| `KEDGN+Fixed (ChanDrop)` − `XGBoost Full` | eICU hourly / native | −0.01087 [−0.09065, +0.06333] / −0.01313 [−0.08749, +0.05696] | — | 跨院與 `XGBoost Full` 無顯著差距，Brier `0.0813` |

---

## 四、關鍵研究突破

1. **深度學習在公平修正後正式追上原生 NaN 樹模型水準**：`KEDGN+Fixed (Plain)` 五種子集成在 Set C 未遮蔽衝上 **`0.59097`**（AUROC **`0.88043`**），較舊版 `KEDGN A+B`（`0.57502`）暴增 **`+0.01595`**，並與我們潔淨版 `Clean P22 original_650`（`0.59131`）幾乎完全打平！同時 Brier 從失真的 `0.13456` 驟降至 **`0.08829`**（`ChanDrop` **`0.08735`**）。
2. **無任何目標缺失知識下，顯著擊敗基礎 `XGBoost Full` 的缺失韌性**：不論 `Plain` 或 `ChanDrop`，在 **GCS 全遮（`0.4835 / 0.4867`）與六項全遮（`0.4647 / 0.4617`）上全部以 95% CI 顯著擊敗 `XGBoost Full`（`0.4538 / 0.4325`）**，甚至追平或超越 `Clean P22` 與 `XGBoost GCS-only Full`！且 `ChanDrop` 把五種子單種子 SD 壓縮過半（Set C clean SD `0.0137 → 0.0066`、GCS 全遮 SD `0.0160 → 0.0048`）。
3. **徹底治癒 eICU Demo 原始間隔長度外推退化**：舊版 KEDGN 在 eICU 原始間隔因 97.7% 超長序列從 `0.4638` 跌到 `0.4464`；48 小時網格改進後，`ChanDrop` 整點與原始間隔幾乎完全一致（**`0.46662` vs `0.46611`**，AUROC **`0.8232 / 0.8227`**，Brier **`0.0813`**），單純跨院表現大幅領先 `SMART+Static`（`0.4083`）近 **+6 個百分點**。

## 檔案清單
- 程式碼：[common.py](common.py)、[data.py](data.py)、[model.py](model.py)、[train.py](train.py)、[evaluate.py](evaluate.py)
- 彙總結果（零病例 ID，可推送 GitHub）：[ab_cv_summary.csv](results/ab_cv_summary.csv)、[test_metrics_summary.csv](results/test_metrics_summary.csv)、[test_metrics_per_seed.csv](results/test_metrics_per_seed.csv)、[paired_intervals.csv](results/paired_intervals.csv)、[selection.json](results/selection.json)、[evaluation.json](results/evaluation.json)
