# Survey Co-Pilot — 完整系統技術報告

> 撰寫日期：2026-09-23　涵蓋範圍：整個系統（L0-L6 統計核心 + LLM 對話助理 + 8 階段功能路線圖）

本文件是目前為止最完整的一份系統說明，整合並取代 `ARCHITECTURE.md`／`PROFESSOR_REPORT.md`／`DEVELOPMENT_LOG.md` 三份文件中仍然正確的內容，並補上這三份文件都還沒涵蓋的 LLM 對話助理層與 8 階段功能路線圖（形成性測量、二階構面等）。三份舊文件保留不刪，但技術細節請以本文件為準。

---

## 目錄

1. [系統定位與核心設計原則](#1-系統定位與核心設計原則)
2. [整體架構圖](#2-整體架構圖)
3. [L0–L6 分層架構](#3-l0l6-分層架構)
4. [雙引擎設計：Python 近似版 vs. R/seminr 完整版](#4-雙引擎設計)
5. [完整 API 端點清單](#5-完整-api-端點清單)
6. [LLM 對話助理架構](#6-llm-對話助理架構)
7. [資料庫結構](#7-資料庫結構)
8. [R 整合層細節](#8-r-整合層細節)
9. [8 階段功能路線圖](#9-8-階段功能路線圖)
10. [前端（Streamlit）](#10-前端streamlit)
11. [部署架構](#11-部署架構)
12. [已知限制與刻意排除的範疇](#12-已知限制與刻意排除的範疇)

---

## 1. 系統定位與核心設計原則

Survey Co-Pilot 是一套 PLS-SEM（偏最小平方法結構方程模型）問卷診斷與優化系統，目標是「處理各種不同的問卷，都能精準正確地提供優化建議」。系統不是單純算統計數字的工具，而是把三篇方法論文獻的建議直接寫成程式碼層級的強制規則：

**原則一：測量模型是結構模型的硬性前提**（Hair et al., *A Primer on PLS-SEM*）
測量模型（信度、收斂效度）沒過關，結構模型分析會被直接擋下（HTTP 403），除非使用者明確登記理由強制略過，而這個略過動作會完整寫入不可竄改的稽核紀錄。

**原則二：排除任何一筆樣本需要「統計 + 實質」雙重理由**（Curran, 2016）
系統不會只憑一個統計影響力指標（如 Cook's Distance）就判定某筆資料有問題。L1 層用多訊號收斂偵測標記「疑似隨意作答」樣本；L4 優化引擎要排除樣本時，必須同時滿足「統計上有影響力」與「L1 已標記」兩個條件，缺一不可。

**原則三：驗證性與探索性分析必須明確區分**（Simmons, Nelson & Simonsohn, 2011, *False-Positive Psychology*）
使用者必須在跑任何分析前，先用「宣告」機制記錄理論假設（構面、題項、路徑）並蓋上時間戳記，作為驗證性分析的基準點。此後任何「搜尋顯著性」的動作，都在稽核紀錄裡被明確標記為探索性（`is_exploratory=1`），與原始宣告清楚分開。

這三個原則貫穿整個系統，包括後來加上的 LLM 對話助理——助理的每一條系統提示規則，幾乎都是在把這些原則翻譯成「AI 該怎麼做」的具體行為（例如：規則 10 明確禁止 AI 因為結果「不符合使用者期待」就主動觸發重新優化，這正是原則三的直接體現）。

---

## 2. 整體架構圖

```
┌─────────────────────────────────────────────────────────────────┐
│                         使用者（瀏覽器）                           │
└───────────────────────────────┬───────────────────────────────────┘
                                 │ HTTP
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│  Streamlit 前端（streamlit_app/）— 8 個頁面                        │
│  landing／對話助手／上傳／資料品質／測量結構診斷／                    │
│  優化模擬器／審計歷程／情境比較／(實驗性)客服式助手                    │
│  共用 api_client.py：session-id、渲染元件、錯誤處理                 │
└───────────────────────────────┬───────────────────────────────────┘
                                 │ HTTP + x-api-key
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│           Python / FastAPI 主服務（app/main.py，~3000 行）          │
│                                                                   │
│  api_key_guard 中介層（除了 /health /docs /session/issue|revoke   │
│  |switch 之外，每個路徑都要驗證 x-api-key）                        │
│                                                                   │
│  ┌─────────────┐  ┌──────────────┐  ┌───────────────────────┐   │
│  │ L0 宣告層    │  │ L1-L3 分析    │  │ L4 優化引擎            │   │
│  │ /declare    │  │ /analyze/*   │  │ /optimize/*           │   │
│  └─────────────┘  └──────┬───────┘  └───────────┬───────────┘   │
│                          │                       │               │
│                          ▼                       ▼               │
│              app/stats_engine.py（Python 近似引擎，~1160 行）      │
│              cronbach / AVE / CR / cross-loadings / bootstrap /  │
│              VIF / R² / IPMA 路徑追蹤 / L1 多訊號偵測 / Stage A-B  │
│                          │                                       │
│  ┌───────────────────────┴───────────────────────────────┐      │
│  │  LLM 對話助理層（/chat, /chat/staged）                    │      │
│  │  CHAT_TOOLS_OPENAI(6) / STAGED_CHAT_TOOLS_OPENAI(8)     │      │
│  │  _call_llm_chat：OpenAI / Anthropic 雙分支              │      │
│  │  （Groq／Gemini 透過 base_url 假裝成 OpenAI 相容端點）    │      │
│  │  _inprocess_sessions（記憶體內 session）                 │      │
│  └──────────────────────────────────────────────────────────┘   │
│                          │                                       │
│              app/r_bridge.py（run_efa / run_seminr）              │
│                          │ subprocess 呼叫（每次重啟 R）           │
│                          ▼                                       │
└──────────────────────────┼─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              R 統計運算核心（r/*.R，選用、較嚴謹）                   │
│  efa_wrapper.R  — psych::fa.parallel + fa()（EFA + 因子保留數）    │
│  seminr_wrapper.R — seminr::estimate_pls/bootstrap_model          │
│    HTMT / f² / Q²predict / mediation / moderation /              │
│    formative(mode_B) / higher_composite(二階構面)                 │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    SQLite（app/db.py，WAL 模式）                   │
│  declarations（不可變）／datasets（不可變）／audit_log（只增不改）   │
│  reference_documents（文獻，只增不改）                              │
│  optimization_sessions／messages（L6，不可變快照+對話）              │
│  optimization_scenarios（L6，唯一可 UPDATE 的表：模擬結果回寫）      │
└─────────────────────────────────────────────────────────────────┘
```

**部署時的實際容器邊界**：上圖的 FastAPI 主服務與 R 核心其實跑在**同一個 Docker 容器**內（`Dockerfile` 同時裝了 Python 與 R），R 是用 subprocess 方式被呼叫，不是獨立服務；Streamlit 前端是**另一個容器**，透過 Docker 內部 DNS（`http://api:8000`）呼叫後端。

---

## 3. L0–L6 分層架構

| 層級 | 名稱 | 功能 | 對應原則 |
|---|---|---|---|
| **L0** | 研究設計宣告層 | 上傳資料前先宣告構面、題項、假設路徑，時間戳記是驗證性/探索性的分界點 | 原則三 |
| **L1** | 資料品質層 | 多訊號收斂偵測疑似隨意作答樣本，**只診斷不刪除** | 原則二 |
| **L2** | 測量模型層 | 信度、收斂效度、區辨效度，是否過關決定能否往下分析 | 原則一 |
| **L3** | 結構模型層 | 路徑顯著性、解釋力、預測力等結構指標 | — |
| **L4** | 自動優化引擎 | 分兩階段搜尋：先確保測量模型過關（Stage A），再對不顯著路徑找最小幅度合理調整（Stage B） | 原則二 |
| **L5** | 審計與版本層 | 每一步操作的完整、不可竄改紀錄，可完整重放 | — |
| **L6** | 後續優化討論層 | 凍結分析快照後，讓使用者與 LLM 討論候選方案，並用既有引擎正式模擬 | 原則三 |

L6 是三份舊文件裡唯一有記錄的「進階」功能，機制是：把某一次分析結果凍結成不可變快照（`optimization_sessions`），使用者與 LLM 在這個快照的基礎上討論候選方案（`optimization_messages`），任何方案都要用既有的 `optimize_unified` 引擎正式模擬過（`optimization_scenarios`，模擬結果回寫進同一張表）才算數——LLM 本身不能生出任何統計數字。

---

## 4. 雙引擎設計

系統有**兩套平行的統計計算引擎**，這是理解「這個數字從哪來」的關鍵：

| | **Python 近似引擎**（`stats_engine.py`） | **R/seminr 完整引擎**（`seminr_wrapper.R`） |
|---|---|---|
| 觸發端點 | `/analyze/measurement`、`/analyze/structural`、`/optimize/*`（**L4 全部走這條**）、`run_full_pipeline`／`rerun_optimization` 對話工具 | `/analyze/seminr`、`run_seminr_validation` 對話工具、`/analyze/composite?weighting=pls` |
| 潛在變數分數 | 題項簡單平均 | 真正 PLS 迭代演算法權重 |
| Loadings/AVE/CR | 單因子 EFA 近似 | seminr 內建正式公式 |
| 路徑顯著性 | 手寫 bootstrap 迴圈 + OLS | seminr `bootstrap_model()` |
| 額外指標 | 無 | HTMT、f²、Q²predict、mediation、moderation、formative weights、higher-order |
| 為什麼要分兩套 | **速度**：Stage B 對單一路徑要反覆重跑上百次迴歸 | **嚴謹**：正式寫進論文的數字要用業界標準演算法 |

**實務建議**：L4 優化引擎找出的「最終構面/樣本設定」是系統最有價值的產出，但決定之後應該用 `/analyze/seminr` 針對這組**已定案**的設定重新算一次正式數字——優化引擎負責「探路」，R/seminr 負責「定案」。

**SRMR 刻意未實作**：兩套引擎都沒有 SRMR（標準化殘差均方根）。這是刻意的方法論判斷，不是遺漏——`r/seminr_wrapper.R` 原始碼註解明確寫：「seminr 沒有內建 SRMR 函式，撰寫當下也沒有經過獨立驗證的公式可用。在跟 SmartPLS 或其他參照實作對過答案之前，不要自己刻一個 SRMR 公式——一個默默算錯的配適度指標，比完全沒有這個指標更危險。」

---

## 5. 完整 API 端點清單

### 上傳／資料
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/upload` | 上傳 CSV/XLSX，自動偵測構面與人口統計欄位；若檔案自帶結構模型工作表且尚無宣告，自動建立 L0 宣告 |
| POST | `/session/reset` | 清除目前使用者的 session |
| GET | `/session/info` | `{user_id, has_data, rows, constructs}` |
| POST | `/session/switch` | 切換使用者身分（token 或 user_id） |

### 宣告（L0）
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/declare` | 宣告構面/結構路徑/期待結果/形成性構面/二階構面，寫入不可變 `declarations` |
| GET | `/declare/{id}` | 讀取單筆宣告 |

### 測量／結構分析
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/analyze/measurement` | α、loadings/AVE/CR、cross-loadings、反向題偵測 |
| POST | `/analyze/structural` | bootstrap 路徑係數、VIF、R²（L2 關卡） |
| POST | `/analyze/ipma` | 重要性-表現分析（L2 關卡） |
| POST | `/optimize/measurement` | 貪婪刪題演算法，儲存 `optimized_construct_dict` |
| POST | `/analyze/full` | 測量+結構一次算完（L2 關卡） |
| POST | `/analyze/deleted-alpha` | α-if-item-deleted 表 |
| POST | `/analyze/composite` | 複合分數，`weighting`: simple/loading/pls |

### 優化引擎
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/optimize/path` | 單一路徑 Stage B 搜尋（探索性） |
| POST | `/optimize/full-search` | 統一 Stage A→B 引擎 |
| POST | `/analyze/data-quality` | L1 多訊號隨意作答偵測 |

### R/seminr 完整版分析
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/analyze/efa` | R `psych` 探索性因素分析 + Parallel Analysis |
| POST | `/analyze/seminr` | 完整 PLS-SEM：HTMT/f²/路徑/R²/VIF/weights/Q²predict，選填 mediation/moderation/formative_constructs/higher_order |

### 文獻依據
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/reference-documents` | 上傳 PDF/文字文獻，綁定 declaration |
| GET | `/reference-documents` | 列出目前宣告的文獻中繼資料 |

### 對話
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/chat` | 主要 tool-calling 對話迴圈 |
| GET/POST | `/chat/history`、`/chat/reset` | 對話紀錄查詢/清除 |
| POST | `/chat/staged` | 單步驟版對話（每輪只能呼叫一個分析工具） |
| POST | `/chat/staged/reset` | 清除 staged 對話紀錄 |

### L6 後續優化討論
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/optimization-sessions` | 凍結分析快照 |
| GET | `/optimization-sessions/{id}` | 讀取快照+對話+方案 |
| POST | `/optimization-sessions/{id}/scenarios` | 建立候選方案草稿 |
| POST | `/optimization-scenarios/{id}/simulate` | 正式模擬（呼叫既有引擎） |
| POST | `/optimization-sessions/{id}/messages` | 在快照基礎上與 LLM 討論 |

### 圖表／稽核／管理
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/diagram`、`/diagram/image` | 構面關係圖（DOT / PNG） |
| GET | `/audit/history`、`/audit/{id}` | 稽核紀錄查詢 |
| POST | `/session/issue`、`/session/revoke` | 核發/撤銷 API token |
| GET | `/health` | 存活檢查 |

**全域中介層**：`api_key_guard` 對除了 `/health`、`/docs`、`/redoc`、`/openapi.json`、`/session/issue`、`/session/revoke`、`/session/switch` 以外的每一條路徑，驗證 `x-api-key`/`Authorization` header 是否等於 `API_KEY` 環境變數。

---

## 6. LLM 對話助理架構

### 兩套並行的對話設定

系統有 `/chat` 與 `/chat/staged` 兩套對話介面，共用底層迴圈（`_call_llm_chat`），但系統提示與工具組不同：

- **`/chat`**：`CHAT_SYSTEM_PROMPT` + 6 個工具，允許同一輪呼叫多個工具，是主要的對話助手頁面使用的版本。
- **`/chat/staged`**：`STAGED_CHAT_SYSTEM_PROMPT` + 8 個工具，強制每輪只能呼叫一個分析工具（模擬逐步精靈式 UX），只有實驗性的「客服式助手」頁面使用，不影響 `/chat` 的行為。

### `/chat` 的 6 個工具

1. **`set_declaration`** — 合併更新構面/結構路徑/期待結果/形成性構面/二階構面宣告
2. **`run_full_pipeline`** — L1+L2+L3 一次跑完
3. **`rerun_optimization`** — 重跑 Stage A/B 統一優化搜尋
4. **`search_reference_documents`** — 在使用者上傳的文獻裡關鍵字搜尋
5. **`run_seminr_validation`** — 完整 R/seminr 引擎，選填 mediation/moderation/formative_constructs/higher_order
6. **`run_ipma`** — 重要性-表現分析

### LLM 供應商抽象層

程式碼裡實際上**只有兩個分支**：`openai` 與 `anthropic`（`SUPPORTED_PROVIDERS = {"openai", "anthropic"}`）。Groq 與 Gemini 並不是獨立分支，而是透過把 `provider="openai"` 搭配自訂 `base_url` 指向 Groq／Gemini 的 OpenAI 相容端點來實現——程式碼裡有明確的 Gemini 專屬處理（`thought_signature` 回傳機制的相容性 workaround）與 Groq 專屬處理（因應其較嚴格的 TPM 限制而做的訊息裁剪邏輯）留下痕跡，證實這個設計。

兩個分支都設有 `MAX_CHAT_TOOL_ITERATIONS=4` 的迴圈上限，並且會偵測「重複呼叫完全相同的工具+參數」直接回傳快取結果而不重新執行。任何供應商回傳的原始錯誤訊息都經過 `_friendly_llm_error` 轉譯成中性的中文訊息，**絕不把原始例外字串**（可能含帳務連結、機構 ID 等敏感資訊，Groq 的 OpenAI 相容錯誤格式尤其容易外洩）直接回傳給使用者。

### Session 模型

`_inprocess_sessions` 是一個模組層級的記憶體字典，每個使用者一筆，透過 `x-api-key`／`x-session-id`／`request.state.user` 依序解析身分。Session 內容包含：上傳的 DataFrame、構面/結構宣告、期待結果、形成性/二階構面宣告、對話歷史、最後一次分析結果快取等。**這個記憶體字典會在每次服務重啟時清空**；跨重啟的資料延續是靠獨立的 `app/session_store.py` 把最後一次的 DataFrame/構面設定寫到磁碟。

對話歷史的權杖預算管理：`_build_llm_messages` 只把最近 8 輪原始對話送給 LLM，超過時會在前面補一段用**確定性規則**（不是 LLM）從快取的分析結果產生的摘要——這是為了避免真實使用中遇到過的供應商速率限制問題（見第 9 節 Phase 1 之前的既有修復紀錄）。

### 系統提示裡的安全規則（17 條，兩份提示共用）

1. 絕不捏造統計數字——所有數字必須來自工具結果
2. 每次工具執行完必須說明用了什麼參數，不能悄悄執行
3. L2 擋下 L3 時要照實告知，不能假裝跑出結構結果
4. 沒資料先請使用者上傳
5. 嚴格區分 `construct_dict`（題項欄位名）與 `structural_model`（構面名稱），不確定就問，不能亂猜
6. 工具失敗要先讀懂錯誤原因，不能用完全一樣的參數重試
7. 討論低負荷題項要引用真實題目文字（`item_stems`），沒有就照實說沒有
8. 顯著但方向為負的路徑必須主動特別標出來
9. 建議刪除/改寫/新增題項前必須先查文獻依據；新增題項一律標記「未經真實資料驗證」
10. **期待結果只能用於解釋結果、絕不能成為觸發重新優化的理由**——這是防止 AI 幫忙 p-hacking 的核心規則
11. 建議合併/拆分構面前必須先取得真實 HTMT 數字，不能只憑目測
12. IPMA 相關：重要性是總效果不是顯著性，表現分數是用觀察到的範圍換算，不是量表理論範圍
13. 中介分析：同時報告直接效果與間接效果，判讀完全中介/部分中介/無中介證據
14. 調節分析：一次最多 1-2 筆（因為每筆都要重跑整個模型），不能為了迎合使用者誇大不顯著結果
15. 形成性構面：只能用權重顯著性與題項 VIF 判斷，絕不能用 AVE/α（方法論錯誤，非判準較嚴格而已）
16. 二階構面：其信度/權重描述的是「一階構面之間」的關係非題項層級；沒有 Q²predict 是正常現象
17. 用繁體中文回覆

---

## 7. 資料庫結構

SQLite（WAL 模式），除了 `optimization_scenarios` 之外，**每張表都是只能新增、不能修改或刪除**：

| 資料表 | 關鍵欄位 | 可變性 | 用途 |
|---|---|---|---|
| `declarations` | measurement_model, structural_model, expected_outcome, formative_constructs, higher_order_constructs | 不可變 | L0 研究設計宣告，`created_at` 是驗證性/探索性分界點 |
| `datasets` | file_hash（內容雜湊）, row_count, column_count | 不可變 | 每次上傳的檔案版本紀錄 |
| `audit_log` | action, request_params, result_summary, is_exploratory | **只增不改** | 每一步分析操作的完整紀錄 |
| `reference_documents` | extracted_text, file_hash | 只增不改 | 上傳的文獻全文 |
| `optimization_sessions` | snapshot（json） | 不可變 | L6 凍結的分析快照 |
| `optimization_messages` | role, content | 只增不改 | L6 討論的對話紀錄 |
| `optimization_scenarios` | constraints, result, status | **唯一可 UPDATE 的表** | 候選方案草稿→模擬後回寫結果 |

`optimization_scenarios` 是整個資料庫裡唯一一張允許 `UPDATE` 的表（`status` 從 `draft` 變成 `simulated`，`result` 從空值填入模擬結果），這是刻意的、有註解說明的例外，不是疏漏。

---

## 8. R 整合層細節

### `app/r_bridge.py`

透過 `subprocess` 呼叫 `Rscript`，每次呼叫都是全新的 R process（沒有常駐 R 服務）。`_find_rscript()` 用 `shutil.which("Rscript")` 尋找執行檔，找不到時回傳合成的 501 錯誤而不是拋例外，讓呼叫端自行決定要不要降級處理。

`run_seminr()` 的所有選填參數（`mediation`、`moderation`、`formative_constructs`、`higher_order`）都會 JSON 序列化後作為 CLI 參數傳給 `r/seminr_wrapper.R`，全部有預設值，對舊呼叫端完全向下相容。

### `r/seminr_wrapper.R` 裡幾個重要的、已經驗證過的技術細節

- **API 版本要求**：鎖定 `seminr >= 2.5.0`。舊版的 `pls()`/`pls_model()`/`boot()` 已經被 `estimate_pls()`/`bootstrap_model()` 取代；`composite()` 直接吃題項向量（不用 `items()` 包裝）；`paths()` 一定要包在 `relationships()` 裡才會產生正確的結構模型矩陣（否則會出現「incorrect number of dimensions」錯誤）。
- **權重欄位命名格式**：seminr 回傳的 bootstrap 權重列名格式是 `"FI1  ->  F"`（雙空格箭頭雙空格），程式碼用 `trimws()` 正規化，`bootstrapped_paths` 也是同樣格式。
- **二階構面只能用 `higher_composite()`**：seminr 的 `higher_reflective()` 官方文件明講「目前只適用於 CBSEM，不適用於 PLS」，這個系統只呼叫 `estimate_pls()`，所以完全不用 `higher_reflective()`；`higher_composite(..., method = two_stage)`（Becker et al., 2012）同時支援反映性與形成性兩種二階構面權重模式。
- **中介 vs. 調節的成本差異**：中介分析用 `specific_effect_significance()`，直接在**既有已經 bootstrap 過的模型**上算，不用額外跑一次 bootstrap；調節分析的 `interaction_term()` 必須在**估計當下**就是測量模型的一部分，所以每一筆調節請求都要重新建構整個模型並重新 bootstrap 一次——這是所有 seminr 功能裡最昂貴的一個，對話系統提示明確限制一次最多請求 1-2 筆。
- **Q²predict 的限制**：用 `predict_pls(technique = predict_DA, noFolds = 10)`（10-fold 交叉驗證，不是傳統的 blindfolding），只對內生（依變數）構面的題項計算；對二階構面模型，seminr 完全沒有已發表的計算方法，程式碼用既有的 `tryCatch` 讓它優雅地回傳空結果，不會讓整個分析失敗。

### `r/efa_wrapper.R`

跑 `psych::fa.parallel()` 做 Parallel Analysis 判斷建議保留的因子數，再用 `fa(rotate="oblimin", fm="minres")` 做探索性因素分析（失敗會降級到 varimax，再失敗降級到主成分分析），輸出每題的因子指派、負荷量與正負號。

---

## 9. 8 階段功能路線圖

以下 8 個階段是在既有 L0-L6 架構穩定之後，針對「越完整越好，可以處理各種不同問卷」這個目標陸續加上的進階 PLS-SEM 分析方法。**每一個新統計方法在寫進程式碼之前，都先查證 seminr 官方文件、用已知生成係數的合成資料實際跑過 R 驗證數字正確，再自動化成測試**——這個紀律在每一階段的 commit 訊息裡都有明確記錄。

| 階段 | 內容 | 狀態 | Commit |
|---|---|---|---|
| 1 | 文獻依據上傳 + 期待結果宣告 | ✅ 已完成 | `c62f60b` |
| 2 | HTMT / f² / Q²predict 接線到對話助理 | ✅ 已完成 | `0a394f7` |
| 3 | IPMA（重要性-表現分析） | ✅ 已完成 | `1100c9d` |
| 4 | 中介（間接效果）分析 | ✅ 已完成 | `a93d13c` |
| 5 | 調節（交互作用）分析 | ✅ 已完成 | `6fd3081` |
| 6 | 形成性測量模型支援 | ✅ 已完成 | `3cefe11` |
| 7 | 多群組比較（MGA）+ 測量恆等性（MICOM） | ❌ **深入查證後決定不做** | — |
| 8 | 二階/高階構面 | ✅ 已完成 | `88862c3` |

### Phase 1 — 文獻依據 + 期待結果

新增 `reference_documents` 資料表與純關鍵字搜尋（刻意不用向量嵌入——論文通常只引用少數幾篇量表來源文獻，不是搜尋整個語料庫的場景）。`expected_outcome` 是**純敘事用途**：使用者描述這份問卷想驗證什麼，AI 只能用來說明「這符合/不符合預期」，絕對不能被任何決定「要不要搜尋、要不要調整」的函式讀取——`optimize_unified`／`optimize_structural_path`／`rerun_optimization`／`calc_bootstrapping` 的函式簽章完全不接受這個參數，從架構層面杜絕被拿來做 p-hacking 的可能。

### Phase 2 — HTMT/f²/Q²predict 接線

沒有新統計方法，純粹是把已經存在但沒接上對話系統的 seminr 輸出，透過新的 `run_seminr_validation` 工具接上——底層呼叫的是跟 `/analyze/seminr` 完全相同的函式，用真實 R 驗證過兩邊數字逐位一致。

### Phase 3 — IPMA

重要性用 `calc_total_effects()`（Wright's path-tracing rule，對結構模型的 DAG 做遞迴路徑追蹤，含防循環機制）算總效果（直接+間接效果加總）；表現用每個前因構面的題項平均分數換算成 0-100，換算基準是這份資料裡**實際觀察到**的最大最小值（因為系統從未要求宣告量表的理論範圍）。用真實 `survey.csv` 驗證：總效果數字與「直接 beta × 中介路徑 beta」手動相乘完全一致。

### Phase 4 — 中介分析

`specific_effect_significance()` 在既有的 bootstrap 模型上直接算，不必額外跑一次 bootstrap。合成資料驗證：A→M→B 鏈式生成係數 0.6/0.5，算出的間接效果與兩個直接 beta 相乘結果一致；真實資料驗證：`TE→ATT→BI` 的間接效果精確等於 `TE→ATT` 乘以 `ATT→BI` 的直接 beta。

### Phase 5 — 調節分析

`interaction_term(method=product_indicator)`，每筆請求都要重新估計+重新 bootstrap 整個模型（seminr 功能裡最貴的一個）。合成資料驗證：真實交互作用係數 0.4，估計出來的顯著交互作用路徑為 0.464（p<0.001），方向與量級都吻合。

### Phase 6 — 形成性測量模型

`composite(weights=mode_B)`，回傳外部權重顯著性 + 題項 VIF，而不是 AVE/Cronbach's α（後者對形成性構面是方法論錯誤，不只是不適用）。`optimize_measurement()` 的 L2 關卡對宣告成形成性的構面會正確略過 AVE 判斷。這一階段的驗證過程中額外抓到兩個既有 bug 並修正：`_enforce_l2_gate` 原本沒讀取 `/analyze/seminr` 請求本身帶的 `formative_constructs`，會誤擋合法請求；`weights` 欄位原本對每個反映性（mode_A）構面都會洩漏出來（因為 seminr 內部對任何模式都會算「權重」），已修正為只保留真正宣告成形成性的構面。

**已知、有意保留的限制**：對話系統的快速診斷路徑（`run_full_pipeline`）背後的內聯 AVE/α 迴圈仍然不認得形成性構面，會回報「不通過」，但系統會附上 `formative_constructs_note` 說明這是判準用錯而非構面真的有問題，兩份系統提示都被明確告知要轉達這個說明。

### Phase 7 — 多群組比較 + 測量恆等性（未實作）

這是唯一沒有上線的階段，經過兩輪深入查證：

**第一輪**：`seminr` 完全沒有 MICOM（測量恆等性檢定）函式，`tools::Rd_db()` 搜尋整個套件文件庫都找不到相關內容；`estimate_pls_mga()`（跨群組路徑係數差異檢定）本身存在且驗證正確，但發現一個 seminr 自己的限制——結構模型只有單一路徑時會直接報錯。

**第二輪**：安裝 `cSEM` 套件測試其 `testMICOM()`（Henseler, Ringle & Sarstedt 2016 的排列檢定法，正式發表、標記 `[Stable]`）。正確性驗證通過（合成資料的真實不變/真實有差異兩種情境都正確判斷），但用真實公開資料（cSEM 內建的 ECSI 顧客滿意度資料集，250 人/組，5 構面標準模型）深入測試後發現**隨機分組 8 次全部因估計不收斂而失敗**，簡化成 2 構面模型才有 6/8 次成功。這代表這個統計方法本身對「每組樣本數 vs. 構面/路徑複雜度」高度敏感，在這個系統鎖定的多構面問卷情境下，很可能大多數時候都跑不出結果。權衡後判斷風險過高，決定不實作，已解除安裝 `cSEM`、刪除相關草稿程式碼，未在系統裡留下未使用的依賴。

### Phase 8 — 二階/高階構面

`higher_composite(method=two_stage)`（Becker et al., 2012），新增 `declarations.higher_order_constructs` 欄位（比照既有欄位的 `ALTER TABLE` 遷移模式）。Python 端新增 `_validate_higher_order_spec()`，在呼叫 R 之前先檢查維度構面名稱是否存在、至少 2 個、不能自我引用——因為 seminr 自己對抓不到的維度只會回傳一個沒有構面名稱的「subscript out of bounds」，對使用者或 AI 都不好判斷問題在哪。

合成資料驗證：二階構面由兩個一階構面組成（真實負荷 0.8/0.7），二階構面影響一個結果變數（真實係數 0.5），估計出來的維度負荷/權重都顯著，路徑係數在抽樣誤差範圍內吻合，反映性與形成性兩種模式都驗證過。也確認 seminr 對二階模型沒有已發表的 Q²predict 方法，會優雅地回傳空值而不是報錯或算出錯誤數字。

---

## 10. 前端（Streamlit）

| 頁面 | 檔案 | 功能 |
|---|---|---|
| 首頁 | `app.py` | 後端健康檢查、session 摘要、5 步驟使用導覽 |
| 對話助手 | `pages/1_對話助手.py` | 主要對話介面，驅動 `/chat` 的 tool-calling 迴圈，用共用元件渲染工具結果（不是純文字） |
| 上傳 | `pages/2_上傳.py` | CSV/XLSX 上傳 |
| 資料品質 | `pages/3_資料品質.py` | L1 診斷頁面 |
| 測量結構診斷 | `pages/4_測量結構診斷.py` | L2/L3 診斷：信效度表、R²/f²/HTMT/VIF/Q² 狀態 |
| 優化模擬器 | `pages/5_優化模擬器.py` | L4 統一優化引擎的逐步精靈式 UI |
| 審計歷程 | `pages/6_審計歷程.py` | L5 稽核紀錄查詢 |
| 情境比較 | `pages/7_情境比較.py` | L4/L6 多個優化情境並列比較 |
| 客服式助手（實驗性） | `pages/8_客服式助手.py` | 驅動 `/chat/staged` 的單步驟對話變體 |

所有頁面共用 `api_client.py` 的渲染元件（`render_measurement`、`render_structural`、`render_optimize_result`、`show_diagram` 等），確保按鈕觸發跟 AI 工具觸發的結果用同一套 Streamlit 元件呈現（`st.metric`/`st.expander`/`st.dataframe`），不是原始 JSON 傾印。

---

## 11. 部署架構

Docker Compose 管理兩個容器：

- **`api`**：`Dockerfile` 建置，`python:3.10-slim` 基底裝 R（`r-base`/`r-base-dev`）、Graphviz（圖表渲染用）、Pandoc；Python 套件走 `requirements.txt`；R 套件（`psych`、`seminr`）透過 `Rscript -e install.packages(...)` 裝好烘進映像檔。掛載整個專案目錄（volume mount），改 R 腳本不用重建容器，改 Python 程式碼需要 `docker compose restart`。
- **`frontend-streamlit`**：獨立輕量映像，只依賴 `streamlit_app/requirements.txt`，透過 `depends_on: api` 確保啟動順序，用 Docker 內部 DNS（`http://api:8000`）連到後端。

資料庫用 SQLite，是刻意的簡化選擇（部署零額外設定成本），未來有正式量能需求可平順遷移到 PostgreSQL，不需重寫應用邏輯。

**主要環境變數**：`API_KEY`（後端存取金鑰）、`LLM_PROVIDER`/`LLM_MODEL`/`LLM_API_KEY`/`LLM_BASE_URL`（LLM 供應商設定，`LLM_BASE_URL` 是讓 `openai` provider 假裝成 Groq/Gemini 端點的機制）、`BACKEND_URL`（Streamlit 找後端的位址）、`AUDIT_DB_PATH`、`SESSION_DIR`。

---

## 12. 已知限制與刻意排除的範疇

| 項目 | 狀態 | 說明 |
|---|---|---|
| SRMR | 刻意不做 | 沒有可信賴的參照公式，寧可缺一項指標也不要一個默默算錯的數字 |
| 多群組比較 + 測量恆等性（Phase 7） | 深入查證後決定不做 | 見第 9 節，統計方法本身對真實問卷規模不夠穩定 |
| 問卷排版與樣本代表性 | 明確排除在系統範疇外 | 屬於問卷設計/發放階段，跟本系統「分析已回收資料」的定位不同 |
| 形成性構面在快速診斷路徑的誤判 | 已知、有文件記錄的限制 | 對話系統會主動說明是判準用錯，不是構面真的有問題 |
| 審計歷程匯出成論文附錄格式 | 尚未實作 | 目前只能透過 API/對話介面查詢 |
| R 呼叫方式 | 每次 subprocess 重啟 R | 目前呼叫頻率尚未達到會感知延遲的程度，未來高頻場景可能需要改成常駐 R 服務（如 `plumber`） |

---

*本報告所有技術細節均直接來自程式碼（`app/main.py`、`app/db.py`、`app/r_bridge.py`、`app/stats_engine.py`、`r/*.R`、`streamlit_app/*`、`Dockerfile*`、`docker-compose.yml`）與 `git log` 的 commit 訊息，不是從舊文件轉抄——三份舊文件（`ARCHITECTURE.md`、`PROFESSOR_REPORT.md`、`DEVELOPMENT_LOG.md`）部分內容已經過時，遇到衝突時請以本文件為準。*
