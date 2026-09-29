# Survey Co-Pilot — 完整系統技術報告

> 最後更新：2026-09-29　涵蓋範圍：整體系統技術架構、使用者體驗 pipeline、技術 pipeline（L0–L6）、LLM 對話助理、8 階段功能路線圖、部署與本機開發
>
> 本文件是系統的**唯一完整說明**，技術細節一律以本文件為準。`ARCHITECTURE.md`／`PROFESSOR_REPORT.md` 部分內容已過時，保留作歷史參考；`DEVELOPMENT_LOG.md` 保存決策歷程；`README.md` 是安裝與 API 快速手冊。

---

## 目錄

1. [系統定位與核心設計原則](#1-系統定位與核心設計原則)
2. [整體技術架構](#2-整體技術架構)
3. [使用者體驗 Pipeline](#3-使用者體驗-pipeline)
4. [技術 Pipeline：每一步後端實際做了什麼](#4-技術-pipeline每一步後端實際做了什麼)
5. [雙引擎設計：Python 近似版 vs. R/seminr 完整版](#5-雙引擎設計)
6. [LLM 對話助理架構](#6-llm-對話助理架構)
7. [資料流與儲存](#7-資料流與儲存)
8. [完整 API 端點清單](#8-完整-api-端點清單)
9. [R 整合層細節](#9-r-整合層細節)
10. [8 階段功能路線圖](#10-8-階段功能路線圖)
11. [前端（Streamlit）頁面一覽](#11-前端streamlit頁面一覽)
12. [部署與本機開發](#12-部署與本機開發)
13. [已知限制與刻意排除的範疇](#13-已知限制與刻意排除的範疇)

---

## 1. 系統定位與核心設計原則

Survey Co-Pilot 是一套 **PLS-SEM（偏最小平方法結構方程模型）問卷診斷與優化系統**。使用者上傳已回收的問卷資料，系統依序做資料品質檢查、測量模型信效度、結構路徑顯著性、進階分析（HTMT、中介、調節、IPMA…）與優化建議，並提供一個 LLM 對話助理，讓不熟統計的使用者用自然語言完成整套流程。

系統不是單純「算數字」的工具，而是把三篇方法論文獻的建議寫成**程式碼層級的強制規則**：

| 原則 | 文獻 | 在系統裡的具體機制 |
|---|---|---|
| **一、測量模型是結構模型的硬性前提** | Hair et al., *A Primer on PLS-SEM* | 測量模型（L2）沒過關，結構分析（L3）與 IPMA 直接回傳 HTTP 403；要強制執行必須登記理由，並以「探索性」寫入稽核紀錄 |
| **二、排除樣本需要「統計＋實質」雙重理由** | Curran, 2016 | L1 用多訊號收斂偵測疑似隨意作答；L4 要刪樣本時，必須同時「Cook's Distance 影響力大」**且**「L1 已標記」 |
| **三、驗證性與探索性必須明確區分** | Simmons, Nelson & Simonsohn, 2011 | L0 宣告蓋時間戳記作為分界點；之後任何「搜尋顯著性」的動作都標記 `is_exploratory=1`；「預期結果」在架構上無法影響任何計算 |

LLM 對話助理的 17 條系統提示規則，幾乎都是把這三個原則翻成「AI 該怎麼做」（例如規則 10 禁止 AI 因為結果不符預期就主動觸發優化，避免 p-hacking）。另外一條貫穿全系統的紀律是：**LLM 永遠不能自己產生統計數字**，所有數字都必須來自工具（真正的統計函式）的回傳結果。

---

## 2. 整體技術架構

### 2.1 架構圖

```
┌──────────────────────────────────────────────────────────────────────┐
│                           使用者（瀏覽器）                               │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ HTTP
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Streamlit 前端（streamlit_app/）                                       │
│  首頁（含側邊欄 AI 快速問答）＋ 8 個頁面：                                │
│  1 對話助手／2 上傳／3 資料品質／4 測量結構診斷／5 優化模擬器／            │
│  6 審計歷程／7 情境比較／8 客服式助手（實驗）                              │
│  api_client.py：x-session-id、x-api-key、共用渲染元件、錯誤處理           │
│  components/ai_assistant.py：側邊欄 AI 快速問答                          │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ HTTP（x-session-id + x-api-key）
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Python / FastAPI 主服務（app/main.py）                                 │
│  api_key_guard 中介層：/health /docs /session/issue|revoke|switch 以外    │
│  的路徑都要驗證 x-api-key（API_KEY 未設定時不檢查）                         │
│                                                                        │
│  ┌──────────┐ ┌──────────────┐ ┌─────────────┐ ┌──────────────────┐  │
│  │ 上傳/L0   │ │ L1–L3 分析    │ │ L4 優化引擎  │ │ L6 後續優化討論    │  │
│  │ /upload  │ │ /analyze/*   │ │ /optimize/* │ │ /optimization-*  │  │
│  │ /declare │ │ L2 關卡 403   │ │ Stage A → B │ │ 快照/方案/模擬     │  │
│  └──────────┘ └──────┬───────┘ └──────┬──────┘ └──────────────────┘  │
│                      ▼                ▼                                 │
│          app/stats_engine.py（Python 近似引擎）                          │
│          α / AVE / CR / 交叉負荷 / bootstrap / VIF / R² /                │
│          L1 多訊號偵測 / Stage A-B / IPMA 路徑追蹤 / 架構圖               │
│                                                                        │
│  ┌──────────────────────────────────────────────────────────────┐    │
│  │ LLM 對話助理層（/chat、/chat/staged、L6 messages）               │    │
│  │ _call_llm_chat：openai / anthropic 兩個分支                      │    │
│  │   （Gemini、Groq 透過 LLM_BASE_URL 走 OpenAI 相容端點）            │    │
│  │ 模型鏈：LLM_MODEL → LLM_FALLBACK_MODELS（429/5xx 自動換模型）       │    │
│  │ 工具迴圈 ≤4 次、重複呼叫攔截、工具結果瘦身、thought_signature 回傳   │    │
│  └──────────────────────────────────────────────────────────────┘    │
│                      │                                                  │
│          app/r_bridge.py（run_efa / run_seminr，subprocess 呼叫 Rscript） │
└──────────────────────┼─────────────────────────────────────────────────┘
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  R 統計核心（r/*.R）                                                     │
│  efa_wrapper.R    psych::fa.parallel + fa()                            │
│  seminr_wrapper.R seminr::estimate_pls / bootstrap_model               │
│    HTMT / f² / Q²predict / 中介 / 調節 / 形成性(mode_B) / 高階構面        │
└──────────────────────────────────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────────┐
│  儲存                                                                   │
│  記憶體 session（_inprocess_sessions，依使用者分開）                       │
│  磁碟快照（app/session_store.py → SESSION_DIR）                          │
│  SQLite（app/db.py，WAL）：declarations / datasets / audit_log /         │
│    reference_documents / optimization_sessions / messages / scenarios  │
└──────────────────────────────────────────────────────────────────────┘
```

### 2.2 元件與技術選型

| 元件 | 技術 | 位置 | 說明 |
|---|---|---|---|
| 前端 | Streamlit ≥ 1.36 | `streamlit_app/` | 多頁式；所有頁面共用 `api_client.py` 的渲染元件，按鈕觸發與 AI 工具觸發的結果用同一套元件呈現 |
| 後端 API | FastAPI + Uvicorn | `app/main.py` | 所有端點、L2 關卡、LLM 對話迴圈、session 管理 |
| 統計引擎（快） | pandas / numpy / scipy / statsmodels | `app/stats_engine.py` | 信效度、bootstrap、L1、L4、IPMA、架構圖 DOT |
| 統計引擎（嚴謹） | R 4.4 + seminr 2.5.0 + psych | `r/*.R`、`app/r_bridge.py` | PLS 正式演算法與進階指標 |
| 架構圖 | Graphviz（dot）+ Noto Sans CJK | `build_model_diagram_dot` / `render_diagram_png` | 中文字型可用 `DIAGRAM_FONT` 覆寫 |
| 資料庫 | SQLite（WAL） | `app/db.py` | 宣告、資料集、稽核、文獻、L6 |
| LLM | OpenAI SDK / Anthropic SDK | `_call_llm_chat` | Gemini、Groq 走 OpenAI 相容端點 |
| 部署 | Docker Compose（2 容器） | `Dockerfile`、`Dockerfile.streamlit`、`docker-compose.yml` | API 容器內含 R；前端獨立容器 |
| CI | GitHub Actions | `.github/workflows/` | pytest（含真實 R 測試）、Docker build、真的打 LLM 的 smoke test |

### 2.3 L0–L6 分層

| 層級 | 名稱 | 功能 | 原則 |
|---|---|---|---|
| **L0** | 研究設計宣告 | 構面、題項、假設路徑、預期結果、形成性/高階構面；時間戳記是驗證性/探索性分界 | 三 |
| **L1** | 資料品質 | 多訊號偵測疑似隨意作答，**只標記不刪除** | 二 |
| **L2** | 測量模型 | 信度、收斂效度、區辨效度；決定能否往下 | 一 |
| **L3** | 結構模型 | 路徑顯著性、R²、VIF、f²、Q²predict | — |
| **L4** | 自動優化 | Stage A 純化題項 → Stage B 對不顯著路徑搜尋最小幅度的合理樣本排除 | 二 |
| **L5** | 稽核 | 每一步操作只增不改的完整紀錄 | 三 |
| **L6** | 後續優化討論 | 凍結快照、與 AI 討論候選方案、用既有引擎正式模擬 | 三 |

---

## 3. 使用者體驗 Pipeline

系統提供三條使用路線。三條路線背後是**同一個後端、同一套統計引擎、同一份 session**，差別只在互動方式。使用者可以混用（例如先在對話助手上傳與分析，再去「審計歷程」頁查紀錄）。

```
             ┌─────────────── 開啟 http://localhost:8501 ───────────────┐
             ▼                          ▼                               ▼
   路線 A：對話助手              路線 B：分步驟頁面               路線 C：客服式助手
   （一次說完，AI 自己挑工具）    （精靈式，一頁一步，手動控制）   （聊天，但每輪只做一步＋建議按鈕）
```

### 3.0 首頁

- 顯示後端健康狀態與位址、目前 session 是否已上傳資料（「目前已上傳資料：N 筆，M 個構面」或「請從左側上傳頁面開始」）。
- 5 步驟使用導覽（上傳 → 資料品質 → 測量結構診斷 → 優化模擬器 → 審計歷程）。
- 除錯用的 session ID。
- **側邊欄「💬 🤖 AI 問卷優化助手」**：可收合的快速問答框，呼叫同一個 `/chat`，跟對話助手頁共用後端對話與資料。

### 3.1 路線 A：對話助手（`1_對話助手`，主要推薦）

| 步驟 | 使用者動作 | 使用者看到的 | 背後發生的事 |
|---|---|---|---|
| 1. 準備檔案 | 看側邊欄的檔案格式說明 | 三級格式建議：① 最低限度「字母＋數字」（TR1/TR2）② 建議「構面 - 完整題目」③ 加分：Excel 多一個 `structural_model` 工作表；人口統計欄位可以直接放 | — |
| 2. 上傳 | 側邊欄上傳 CSV / XLSX | 聊天室出現「✅ 已上傳 N 筆、M 欄」＋自動偵測的構面分組；若檔案有結構路徑，顯示讀到的路徑與「已自動建立宣告 #id」 | `/upload`：編碼偵測、構面偵測、缺失值處理、寫入 session 與 `datasets`、必要時自動建立 L0 宣告、在對話紀錄種下「已上傳」訊息 |
| 3. 看架構圖 | — | 側邊欄出現構面／結構路徑圖（中文正常），可下載 PNG | `/diagram?include_png`，結果依內容雜湊快取，模型沒變就不重抓 |
| 4. 說明路徑 | 例：「ATT 受 TRU、PE 影響；BI 受 ATT 影響」（檔案已附路徑可跳過） | AI 回覆說明設定了什麼 | AI 呼叫 `set_declaration`，構面名放 `structural_model`、題項放 `construct_dict` |
| 5. 開始分析 | 「開始分析」 | 白話摘要＋表格化結果：L1 疑似異常筆數、L2 各構面 α/AVE/CR 是否通過、低負荷題項（有題目文字就引用）、L3 路徑 β/p、R²；**顯著但為負的路徑會被特別標出** | AI 呼叫 `run_full_pipeline` → L1＋L2＋L3 |
| 6. 進階提問 | 用自然語言問 | 對應結果與白話判讀 | AI 自行挑工具（見下表） |
| 7. 文獻依據 | 側邊欄上傳量表來源 PDF／TXT（可加備註） | 已上傳文獻清單；AI 建議刪改題前會先引用文獻原文，查不到會說「這是我的建議，不是文獻改寫」 | `/reference-documents`、工具 `search_reference_documents` |
| 8. 重置 | 「🔄 重置對話」 | 清空對話 | `/chat/reset` |

**步驟 6 常見問法 → AI 使用的工具：**

| 使用者問 | 工具 | 回覆重點 |
|---|---|---|
| 「區別效度有沒有問題？」「這兩個構面要不要合併？」 | `run_seminr_validation`（HTMT） | 真實 HTMT 數字，門檻 0.85／0.90；沒超過就不建議合併拆分 |
| 「ATT 有沒有中介 TE 對 BI？」 | `run_seminr_validation` + `mediation` | 同時報告直接效果與間接效果，判讀完全中介／部分中介／無中介證據 |
| 「年齡會不會改變 A 對 B 的影響？」 | `run_seminr_validation` + `moderation` | 交互作用項是否顯著；會提醒比較慢，一次 1–2 筆 |
| 「哪個構面該優先改善？」 | `run_ipma` | 只有「重要性高、表現低」才是優先目標；表現分數用觀察到的範圍換算 |
| 「這個構面是形成性的」 | `set_declaration` + `run_seminr_validation` | 改用外部權重顯著性與 VIF 判斷，不用 AVE/α |
| 「服務品質由可靠性、回應性組成」 | `set_declaration`（高階構面）+ `run_seminr_validation` | 二階構面的信度/權重描述的是一階構面之間的關係 |
| 「幫我重跑優化，刪除比例低一點」 | `rerun_optimization` | Stage A/B 結果；**只有使用者主動要求 AI 才會重跑** |

**使用者可能遇到的訊息：**

| 情境 | 訊息 |
|---|---|
| 沒設定 LLM key | 「請提供有效的 LLM provider 與 api_key…」 |
| 免費額度每分鐘上限（429，且所有備用模型也滿） | 「AI 服務的使用頻率或額度到上限了…請等一分鐘左右再試一次」 |
| 對話太長（413） | 「目前這段對話內容有點多…建議開新的對話」 |
| 供應商暫時無法服務（且備用模型也失敗） | 「LLM 服務暫時無法回應，請稍後再試一次…」 |
| L2 沒過 | AI 照實說明哪些構面沒過、結構分析被擋下，不會假裝有結構結果 |
| 工具呼叫失敗 | AI 必須說明哪一步失敗、原因，不能說成已完成 |

### 3.2 路線 B：分步驟頁面

| 頁面 | 使用者動作 | 看到的結果 |
|---|---|---|
| **2 上傳** | 選 CSV/XLSX；可另外上傳結構路徑 `.txt`（格式 `依變數: 自變數1, 自變數2`）；按「上傳並解析」 | 自動偵測的構面分組、從檔案讀到的結構路徑、構面架構圖；有路徑時顯示「已自動建立宣告 #id」；CSV＋`.txt` 時由前端呼叫 `/declare` 補上宣告 |
| **3 資料品質（L1）** | 滑桿設定「至少幾個訊號同時亮起才建議複查」（1–3，預設 2）；按「執行資料品質診斷」 | 使用了哪些訊號、建議複查的樣本清單與每筆觸發的訊號 |
| **4 測量結構診斷（L2/L3）** | 按「執行測量模型診斷」；貼上結構路徑；可勾「用 R/seminr 算完整版」「L2 沒過也要強制執行（需填理由）」；按「執行結構模型分析」 | 逐構面信效度總覽（通過/未達標）、路徑顯著性表、R²、HTMT、VIF、Q²predict、架構圖預覽；L2 沒過且沒勾 override 時顯示 403 說明 |
| **5 優化模擬器（L4/L6）** | 按「執行統一優化搜尋」；可「套用 Stage A 純化後的構面分組到後續頁面」；切到「💬 與 AI 繼續優化（L6）」分頁：「以目前結果建立後續優化討論」→ 和 AI 討論 →「建立並模擬手動候選方案」 | Stage A 刪了哪些題、Stage B 每條路徑刪了幾筆樣本後的 p 值與狀態、L6 快照、對話、候選方案與正式模擬結果 |
| **6 審計歷程（L5）** | 按「重新整理」；選一筆紀錄 | 每一步操作的時間、動作、是否探索性；單筆的完整參數與結果 |
| **7 情境比較** | 選幾個優化情境 | 多個方案並排比較 |

### 3.3 路線 C：客服式助手（`8_客服式助手`，實驗版）

- 和路線 A 一樣用聊天，但走 `/chat/staged`：**每一輪最多執行一個分析工具**，做完就停下來講解並問要不要繼續。
- 每輪結束後出現 1–2 個「建議下一步」按鈕。**按鈕由規則表決定，不是 AI 決定**：

| 目前狀態 | 建議按鈕 |
|---|---|
| 還沒上傳 | （無） |
| 已上傳、沒有結構路徑 | 「說明如何設定結構路徑」 |
| 還沒跑 L1 | 「✅ 開始 L1：資料品質檢測」 |
| L1 做完、還沒 L2/L3 | 「➡️ 繼續 L2/L3：測量與結構診斷」 |
| L2 沒過 | 「哪些構面沒過關？我該怎麼處理？」 |
| 路徑全部顯著 | 「🎉 都顯著了，幫我總結」 |
| 有 N 條不顯著、還沒優化 | 「🔍 繼續 L4：針對 N 條不顯著路徑搜尋優化」 |
| 優化後仍有路徑失敗 | 「調降刪除比例，更保守地重試」「這些路徑代表什麼理論意涵？」 |
| 全部處理完 | 「🎉 都處理完了，幫我總結」 |

- 結果以分頁呈現（L2／L3、Stage A／Stage B）。

### 3.4 一次完整使用的範例（路線 A）

1. 上傳 `survey.csv`（185 筆、39 欄）→ 自動偵測 TRU、PE、EE、SI、FC、TE、OE、EC、ATT、BI 等構面。
2. 「結構路徑：ATT 受 TRU, PE, EE, SI, FC, TE, OE, EC 影響；BI 受 ATT 影響。開始分析。」
3. AI 回覆（2026-09-29 實測）：14 筆疑似隨意作答；所有構面 α 0.763–0.886、AVE 0.551–0.727 全數通過；SI1、SI3、OE3 負荷量偏低（資料沒有題目文字，只能就數字判斷）；EE、SI、TE→ATT 顯著正向，ATT→BI β=0.711；**FC→ATT β=−0.254 顯著負向**，建議檢查反向題或列為意外發現；ATT R²=0.594、BI R²=0.506。
4. 追問 HTMT、中介、IPMA…
5. 需要時要求重跑優化 → 到「優化模擬器」建立 L6 討論與候選方案 → 到「審計歷程」查紀錄。

---

## 4. 技術 Pipeline：每一步後端實際做了什麼

### 4.1 上傳（`POST /upload` → `stats_engine.load_data`）

1. **讀檔**：CSV 或 XLSX。CSV 依序嘗試多種編碼（含 UTF-8、Big5）；Big5 必須排在 latin1/cp1252 之前，因為單位元組編碼永遠不會報錯，排前面會把中文讀成亂碼且回報成功。
2. **構面偵測**（兩種格式**合併**使用，不是擇一）：
   - 「構面 - 題目」：`" - "` 前面是構面、後面是題目文字（`calc_item_stems` 取 `[1]` 作為題目文字供 AI 引用）。
   - 「字首＋數字」：`TRU1/TRU2/TRU3 → TRU`。
   - 只有一題的群組 → 歸為 `demographic_columns`（人口統計／控制變數），不當構面，避免卡住 L2 關卡與 Stage A。
3. **缺失值**：`dropna()`，並回報被刪掉的列數。
4. **結構路徑**：XLSX 若有 `structural_model` 工作表（`dependent`、`independent` 兩欄，一列一條路徑）就讀取。
5. **寫入**：
   - 記憶體 session：DataFrame、`construct_dict`、結構路徑。
   - 磁碟快照（`session_store.save_session`，以明確傳入的 `user_id` 定位）。
   - `datasets` 表：檔案雜湊、列數、欄數。
   - 若這個 session 還沒有宣告且檔案帶結構路徑 → `audit_db.create_declaration()` **自動建立 L0 宣告**（不覆蓋既有宣告）。
   - 在 `chat_history` 與 `staged_chat_history` 種下一則「系統提示：已上傳…（檔名、筆數、欄數、構面分組）」，確保上傳後第一句話 AI 就知道有資料。
6. **回傳**：`rows`、`columns`、`constructs`、`structural_model`、`declaration_id`、`auto_declared`。

### 4.2 L0 宣告（`POST /declare` 或工具 `set_declaration`）

- 欄位：`construct_dict`（構面→題項欄位）、`structural_model`（依變數構面→自變數構面）、`expected_outcome`、`formative_constructs`、`higher_order_constructs`。
- `/declare` 寫入 `declarations` 表（不可修改），`created_at` 是驗證性/探索性分界。
- `set_declaration` 工具的檢查（依序）：
  1. 題項被黏成一個字串（`"SI1, SI2, SI3"`）且每段都是真實欄位 → 自動拆開（分隔符 `, ， 、 ; ；`）。
  2. 題項不存在於資料 → 回傳錯誤、**整筆不套用**；若「不存在的題項」其實是構面名稱，錯誤訊息會提示「請放進 structural_model」。
  3. 高階構面：`_validate_higher_order_spec` 檢查維度構面存在、至少 2 個、不能自我引用。
  4. 通過後與 session 既有宣告**合併**（不是覆蓋）。
- `expected_outcome` **只供敘事**：`optimize_unified`、`optimize_structural_path`、`rerun_optimization`、`calc_bootstrapping` 的函式簽章都不接受它。

### 4.3 L1 資料品質（`detect_careless_responses`）

| 訊號 | 判定 | 預設參數 |
|---|---|---|
| Mahalanobis 距離 | 全部題項的多變量距離超過卡方臨界值 | `mahalanobis_alpha=0.001` |
| 低 IRV | 每列標準差 ≤ 全體第 5 百分位（幾乎都填同一分） | `irv_percentile=5.0` |
| Long string | 最長連續相同答案 ≥ max(2, 題數×50%) | `long_string_ratio=0.5` |
| 作答過快 | 有時間欄位時，落在最快 5% | `fast_response_percentile=5.0` |

- `signal_count ≥ min_signals`（預設 2）→ `recommend_review=True`。
- 輸出：`signals_used`、`total_respondents`、`flagged_count`、`flagged_indices`、逐筆 `respondents`。
- **只標記、不刪除**；L4 Stage B 會以此作為「實質理由」的來源。
- 逐筆 `respondents` 不會送進 LLM（見 6.4），但 API 回應與稽核紀錄保留完整版。

### 4.4 L2 測量模型

- **Python 快速版**（`/analyze/measurement`、`run_full_pipeline`）：
  - Cronbach's α ≥ 0.7（`calc_cronbach`）
  - 負荷量、AVE ≥ 0.5、CR ≥ 0.7（`calc_loadings_ave_cr`，單因子近似）
  - 負荷量 < 0.7 的題項列入 `low_loading_flags`
  - 交叉負荷（`calc_cross_loadings`）、疑似反向題（`calc_reverse_item_flags`）、α-if-item-deleted
  - 只評估 ≥2 題的潛在構面
- **L2 關卡**（`_check_l2_gate` / `_enforce_l2_gate`）：
  1. 對每個構面跑 `optimize_measurement`（貪婪刪題：優先刪負荷 < 0.7 的題，直到 AVE ≥ 0.5 或只剩 2 題）。
  2. 仍有構面「無可救藥」→ `/analyze/structural`、`/analyze/ipma`、`/analyze/full`、`/analyze/seminr`、`/optimize/path` 回傳 **403**。
  3. 帶 `override_l2_gate=true` ＋ 非空 `override_reason` → 放行，並記一筆 `*_l2_override`（`is_exploratory=True`）。
  4. 形成性構面不套用 AVE/α 判準。

### 4.5 L3 結構模型（Python 快速版）

- 構面分數：題項平均。
- `calc_bootstrapping`：OLS ＋ bootstrap（對話路徑預設 300 次），輸出每條路徑的 β、樣本平均、標準差、t、p、`significant`（p < 0.05）與中文判讀。
- `calc_vif`、`calc_r_squared`（附強度等級）。
- `unexpected_direction_paths`：顯著但 β < 0 的路徑，AI 必須主動特別標示。
- L2 沒過時 L3 不執行（`run_full_pipeline` 回傳說明，AI 必須照實轉達）。
- **注意**：bootstrap 每次重抽不同，p 值貼近 0.05 的路徑結論可能在不同次執行間翻轉（實測 TRU→ATT：p=0.050／0.060）。

### 4.6 R/seminr 完整版（`/analyze/seminr`、工具 `run_seminr_validation`）

- `r_bridge.run_seminr()` 把資料寫成暫存 CSV，參數 JSON 序列化成 CLI 參數，以 subprocess 執行 `Rscript r/seminr_wrapper.R`；找不到 Rscript 回傳合成的 501，不拋例外。
- `estimate_pls()`（真正的 PLS 迭代權重）＋ `bootstrap_model()`。
- 輸出：路徑、R²、信度（α、rhoC、AVE、rhoA）、HTMT、f²、VIF、Q²predict（`predict_pls`，10-fold）、權重（只保留宣告為形成性的構面）。
- 選填：
  - `mediation`：`specific_effect_significance()`，直接用已 bootstrap 的模型計算
  - `moderation`：`interaction_term(product_indicator)`，每筆重建模型並重新 bootstrap（最慢）
  - `formative_constructs`：`composite(weights = mode_B)`
  - `higher_order`：`higher_composite(method = two_stage)`
- 同樣受 L2 關卡約束（會讀取請求本身帶的 `formative_constructs`）。

### 4.7 IPMA（`/analyze/ipma`、工具 `run_ipma`）

- 重要性：`calc_total_effects`，依 Wright's path-tracing 對結構 DAG 遞迴加總直接＋間接效果（含防循環）。
- 表現：前因構面題項平均換算 0–100，換算基準是**資料中實際觀察到的最小／最大值**（`observed_min/observed_max`）。
- 優先改善對象＝重要性高、表現低。

### 4.8 L4 統一優化（`/optimize/full-search`、工具 `rerun_optimization` → `optimize_unified`）

1. **Stage A（測量關卡）**：`optimize_measurement` 對每個構面貪婪刪題至 AVE ≥ 0.5（最少留 2 題）；任一構面救不回來 → 停止，不進 Stage B。產出 `optimized_construct_dict` 並存進 session。
2. **基準**：用純化後的構面跑一次 bootstrap，找出不顯著路徑。
3. **L1 標記**：`detect_careless_responses`（`require_data_quality_flag` 開啟時）。
4. **Stage B（逐條路徑）**：`optimize_structural_path`
   - 對該路徑的迴歸算 Cook's Distance，由大到小排序候選樣本。
   - **只有同時在 L1 標記名單中的樣本才能刪**。
   - 逐筆刪除並重跑 bootstrap，直到 p < 0.05 或達上限 `max_drop_ratio`（預設 10%；L6 限制 2–30%）。
   - 每條路徑回傳 `status`（success／failed／already_significant）、`final_p`、`drop_log`。
5. 寫稽核紀錄，`is_exploratory=1`。
- `drop_log` 逐次紀錄不送進 LLM（6.4）。

### 4.9 L6 後續優化討論

| 步驟 | 端點 | 資料表 |
|---|---|---|
| 凍結快照（基準指標、宣告、第一次優化結果） | `POST /optimization-sessions` | `optimization_sessions`（不可變） |
| 和 AI 討論 | `POST /optimization-sessions/{id}/messages` | `optimization_messages`（只增） |
| 建立候選方案草稿 | `POST /optimization-sessions/{id}/scenarios` | `optimization_scenarios`（status=draft） |
| 正式模擬 | `POST /optimization-scenarios/{id}/simulate` | 同上，回寫 result、status=simulated（全庫唯一允許 UPDATE 的表） |

- 候選方案只能調整 `max_drop_ratio`（0.02–0.30）、`boot_iterations`（50–1000）、`require_data_quality_flag`。
- 資料集或宣告與快照不一致時拒絕執行。AI 呼叫 `rerun_optimization` 的結果會自動存成候選方案。第一版不提供「套用到正式問卷」。

### 4.10 L5 稽核

- 每個分析、優化、宣告、對話回合都寫入 `audit_log`：`user_id`、`dataset_id`、`declaration_id`、`action`、`created_at`、`request_params`、`result_summary`、`is_exploratory`。
- 只增不改；對話紀錄存的是**完整、未瘦身**的工具結果。
- 查詢：`GET /audit/history`、`GET /audit/{id}`、「審計歷程」頁。

### 4.11 架構圖（`POST /diagram`、`/diagram/image`）

- `build_model_diagram_dot`：每個構面一個節點，題項列在節點標籤裡（不再畫成獨立子節點，避免版面爆長）。
- `render_diagram_png`：Graphviz dot，字型預設 `Noto Sans CJK TC`（`DIAGRAM_FONT` 可覆寫）。
- `include_png=true` 一次回傳 DOT＋PNG；前端依模型內容雜湊快取。

---

## 5. 雙引擎設計

| | **Python 近似引擎**（`stats_engine.py`） | **R/seminr 完整引擎**（`seminr_wrapper.R`） |
|---|---|---|
| 觸發 | `/analyze/measurement`、`/analyze/structural`、`/optimize/*`（**L4 全部**）、`run_full_pipeline`、`rerun_optimization`、`analyze_*` 工具 | `/analyze/seminr`、`run_seminr_validation`、`/analyze/composite?weighting=pls` |
| 構面分數 | 題項平均 | PLS 迭代權重 |
| 負荷/AVE/CR | 單因子近似 | seminr 正式公式 |
| 路徑顯著性 | 手寫 bootstrap + OLS | `bootstrap_model()` |
| 額外指標 | — | HTMT、f²、Q²predict、中介、調節、形成性權重、高階構面 |
| 目的 | **速度**：Stage B 要反覆重跑上百次 | **嚴謹**：論文數字用業界標準演算法 |

**實務建議**：Python 版負責「探路」（快速試探、L4 找方向），決定之後用 `/analyze/seminr`（或頁面上的「用 R/seminr 算完整版」）以**已定案**的設定重算正式數字。兩者方向性結論在資料正常時應一致；不一致代表落在近似誤差大的邊界。

**SRMR 刻意未實作**：seminr 沒有內建，也沒有經過獨立驗證的公式；「默默算錯的配適度指標比沒有更危險」。

---

## 6. LLM 對話助理架構

### 6.1 兩套對話設定

| | `/chat` | `/chat/staged` |
|---|---|---|
| 使用頁面 | 對話助手、首頁側邊欄快速問答 | 客服式助手（實驗） |
| 系統提示 | `CHAT_SYSTEM_PROMPT` | `STAGED_CHAT_SYSTEM_PROMPT` |
| 工具 | 6 個 | 7 個 |
| 行為 | 同一輪可以呼叫多個工具 | 每輪最多一個分析工具，做完就停 |
| 對話紀錄 | `session["chat_history"]` | `session["staged_chat_history"]` |

**`/chat` 的 6 個工具**：`set_declaration`、`run_full_pipeline`（L1+L2+L3）、`rerun_optimization`（L4）、`search_reference_documents`、`run_seminr_validation`、`run_ipma`。

**`/chat/staged` 的 7 個工具**：把 `run_full_pipeline` 拆成 `analyze_data_quality`（只 L1）與 `analyze_measurement_structural`（L2＋L3），其餘 5 個與 `/chat` 共用。

### 6.2 一輪對話的完整流程（`POST /chat`）

```
1. 收到 {message, provider?, api_key?, model?, base_url?}
2. 依 x-session-id 解析使用者 → 取得 session（資料、宣告、對話紀錄）
3. 決定 provider / key / model / base_url（請求參數優先，否則讀環境變數）
   └─ 缺 key 或 provider 不支援 → 400
4. 把使用者訊息加入 chat_history
5. _build_llm_messages：只送最近 8 輪（MAX_RAW_CHAT_TURNS）；
   更早的以「固定規則」從 last_pipeline_result 產生一段摘要取代（不是再叫一次 LLM，不會幻覺數字）
6. _call_llm_chat（openai 分支）：
   a. models = [LLM_MODEL] + LLM_FALLBACK_MODELS
   b. 迴圈最多 4 次（MAX_CHAT_TOOL_ITERATIONS）：
      - _openai_create_with_fallback：依序嘗試模型；429 / 5xx → 換下一個；
        400/401/404 → 直接拋出（設定問題，換模型也沒用）；
        接手成功的模型成為本輪之後的首選
      - 沒有 tool_calls → 回傳最終文字
      - 有 tool_calls：
          · 把 assistant 訊息（含 Gemini 的 extra_content.thought_signature）放回對話
          · 對每個呼叫：(工具名, 參數) 已執行過 → 回「不要重試」罐頭訊息，不再執行
                        否則 _execute_chat_tool → 真正的統計函式
          · _trim_tool_result_for_llm：拿掉逐筆 respondents、drop_log 等大欄位再送回 LLM
   c. 4 次用完 → 回 CHAT_TOOL_LIMIT_MESSAGE
7. 回覆加入 chat_history；audit_log 記 chat_message（完整工具結果）
8. 回傳 {reply, tool_calls:[{name, args, result}]} → 前端用共用元件渲染每個工具結果
9. 例外 → _friendly_llm_error：記錄原始錯誤於伺服器 log，回給使用者中文訊息
   （413 對話太長／429 頻率上限請等一分鐘／其他 暫時無法回應）
```

### 6.3 LLM 供應商與模型

- 程式只有兩個分支：`SUPPORTED_PROVIDERS = {"openai", "anthropic"}`。
- **Gemini**：`LLM_PROVIDER=openai`、`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`。多輪工具呼叫必須原樣回傳 `thought_signature`，否則下一輪 400。
- **Groq**：`LLM_BASE_URL=https://api.groq.com/openai/v1`；免費層 TPM 很低（8K），是訊息瘦身機制的起因。
- **本機模型（Ollama）**：`LLM_BASE_URL=http://localhost:11434/v1`，`LLM_API_KEY` 任意字串；品質明顯較低，適合當備援。
- **自動換模型**（`LLM_FALLBACK_MODELS`，逗號分隔）：只在 `openai` 分支。
- **目前建議設定（Gemini 免費方案，2026-09 實測）**：`LLM_MODEL=gemini-3-flash-preview`、`LLM_FALLBACK_MODELS=gemini-3.8-flash,gemini-flash-lite-latest,gemini-3.1-flash-lite`。免費方案每模型每分鐘約 5 次請求，一輪對話會用掉數次；`gemini-2.5-flash` 已不開放新用戶。
- 訂閱制方案（ChatGPT Plus、Claude Pro、Gemini 訂閱）**無法**作為後端 API 使用。

### 6.4 工具結果「給人看」與「給 LLM 看」分兩份

| 內容 | API 回應／稽核紀錄 | 送回 LLM |
|---|---|---|
| L1 `respondents`（每筆一個 entry） | 完整 | 換成一行摘要字串 |
| Stage B `drop_log`（每次刪除嘗試） | 完整 | 摘要 |
| 反映性構面的 seminr `weights` | — | 只保留宣告為形成性的構面 |

原因：185 筆的逐筆明細序列化後約 9000 tokens，會直接超過免費層單次請求上限，而且 LLM 只需要彙總數字。

### 6.5 系統提示的 17 條規則（兩份提示共用精神）

1. 絕不捏造統計數字，所有數字必須來自工具結果
2. 每次工具執行完說明做了什麼、用了什麼參數，不能悄悄執行
3. L2 擋下 L3 時要照實告知
4. 沒資料先請使用者上傳
5. `construct_dict` 只放題項欄位、`structural_model` 只放構面名稱；不確定就問
6. 工具失敗先讀懂原因，不能用相同參數重試；**工具回傳 error 代表那一步沒有生效，必須照實說失敗與原因，不能說成已完成；後續若沿用先前設定要講清楚**
7. 低負荷題項要引用 `item_stems` 題目原文；沒有就說沒有
8. 顯著但為負的路徑必須主動特別標示
9. 刪改增題前先查文獻；新增/改寫題項一律註明「尚未經真實資料驗證」
10. **預期結果只能用來解釋，絕不能成為觸發重新優化的理由**（防 p-hacking）
11. 建議合併/拆分構面前必須取得真實 HTMT；沒 R 就照實說算不了
12. IPMA：重要性是總效果不是顯著性；表現分數以觀察範圍換算
13. 中介：同時報告直接與間接效果，判讀完全/部分/無中介
14. 調節：一次最多 1–2 筆，不能為迎合使用者誇大不顯著結果
15. 形成性構面：只用權重顯著性與 VIF，不用 AVE/α
16. 二階構面：信度/權重描述一階構面之間；沒有 Q²predict 屬正常
17. 用繁體中文回覆

### 6.6 防護機制總表

| 機制 | 防的是什麼 |
|---|---|
| 工具迴圈上限 4 次 | 無限呼叫、燒額度 |
| 相同 (工具, 參數) 只執行一次 | 模型盲目重試失敗呼叫 |
| 錯誤訊息內嵌修正提示（構面名放錯欄位） | 模型不知道怎麼修 |
| 題項黏成一個字串自動拆開 | 模型格式錯誤導致整筆宣告失敗 |
| 上傳時在對話紀錄種下「已上傳」訊息 | 上傳後第一句話 AI 以為沒資料 |
| 只送最近 8 輪＋固定規則摘要 | 超過 token 上限 |
| 工具結果瘦身 | 單次請求過大（413） |
| 自動換模型 | 單一模型 503/429 |
| `_friendly_llm_error` | 外洩 provider 原始錯誤（org id、帳務連結） |
| `expected_outcome` 不進任何計算函式 | p-hacking |

---

## 7. 資料流與儲存

### 7.1 使用者身分與 session

- 前端每個瀏覽器分頁產生隨機 `x-session-id`（`api_client.session_id()`），每個請求都帶上。
- 後端 `_resolve_user_id` 依 token／`x-session-id` 解析使用者；沒有任何標頭時所有人共用 `default`（只適合單人本機使用）。
- 記憶體 session（`_inprocess_sessions`）與磁碟快照都以**同一個明確傳入的 `user_id`** 定位（之前兩套解析邏輯可能不一致，已統一）。

### 7.2 儲存位置

| 資料 | 位置 | 特性 |
|---|---|---|
| DataFrame、宣告、對話紀錄、最後分析結果 | 記憶體 session | 服務重啟即清空 |
| 最後一次的資料與構面設定 | 磁碟 `SESSION_DIR`（預設 `/app/data/latest_session`） | 重啟後可延續 |
| 宣告、資料集、稽核、文獻、L6 | SQLite `AUDIT_DB_PATH`（預設 `/app/data/audit.db`） | 見下表 |

### 7.3 資料庫結構（SQLite，WAL）

| 資料表 | 關鍵欄位 | 可變性 | 用途 |
|---|---|---|---|
| `declarations` | measurement_model, structural_model, expected_outcome, formative_constructs, higher_order_constructs | 不可變 | L0 宣告；`created_at` 為分界點 |
| `datasets` | file_hash, row_count, column_count | 不可變 | 每次上傳的版本 |
| `audit_log` | action, request_params, result_summary, is_exploratory | 只增 | 所有操作紀錄 |
| `reference_documents` | extracted_text, file_hash | 只增 | 文獻全文（關鍵字搜尋，刻意不用向量嵌入） |
| `optimization_sessions` | snapshot | 不可變 | L6 快照 |
| `optimization_messages` | role, content | 只增 | L6 對話 |
| `optimization_scenarios` | constraints, result, status | **唯一可 UPDATE** | 候選方案 draft → simulated |

新欄位一律用 `ALTER TABLE` 遷移模式加入，相容既有資料庫。

---

## 8. 完整 API 端點清單

### 上傳／資料／session
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/upload` | 上傳 CSV/XLSX，自動偵測構面與人口統計欄位；帶結構路徑且尚無宣告時自動建立 L0 宣告 |
| POST | `/session/reset` | 清除目前使用者的 session |
| GET | `/session/info` | `{user_id, has_data, rows, constructs}` |
| POST | `/session/switch` | 切換使用者身分 |
| POST | `/session/issue`、`/session/revoke` | 核發／撤銷 token |

### 宣告（L0）
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/declare` | 宣告構面/路徑/預期結果/形成性/高階構面 |
| GET | `/declare/{id}` | 讀取單筆宣告 |

### 分析（L1–L3）
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/analyze/data-quality` | L1 多訊號偵測 |
| POST | `/analyze/measurement` | α、負荷/AVE/CR、交叉負荷、反向題 |
| POST | `/analyze/structural` | bootstrap 路徑、VIF、R²（L2 關卡） |
| POST | `/analyze/full` | 測量＋結構（L2 關卡） |
| POST | `/analyze/ipma` | IPMA（L2 關卡） |
| POST | `/analyze/deleted-alpha` | α-if-item-deleted |
| POST | `/analyze/composite` | 複合分數（simple/loading/pls） |
| POST | `/analyze/efa` | R psych EFA + Parallel Analysis |
| POST | `/analyze/seminr` | 完整 PLS-SEM（L2 關卡）＋選填 mediation/moderation/formative/higher_order |
| POST | `/analyze/llm-suggestions` | LLM 題項建議（guardrailed） |

### 優化（L4）
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/optimize/measurement` | 貪婪刪題，儲存 `optimized_construct_dict` |
| POST | `/optimize/path` | 單一路徑 Stage B（探索性） |
| POST | `/optimize/full-search` | 統一 Stage A → B |

### 文獻
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/reference-documents` | 上傳 PDF/文字文獻，綁定宣告 |
| GET | `/reference-documents` | 列出目前宣告的文獻 |

### 對話
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/chat` | 主要工具呼叫對話 |
| GET/POST | `/chat/history`、`/chat/reset` | 對話紀錄查詢/清除 |
| POST | `/chat/staged`、`/chat/staged/reset` | 單步驟對話 |

### L6
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/optimization-sessions` | 凍結快照 |
| GET | `/optimization-sessions/{id}` | 快照＋對話＋方案 |
| POST | `/optimization-sessions/{id}/messages` | 與 LLM 討論 |
| POST | `/optimization-sessions/{id}/scenarios` | 建立候選方案 |
| POST | `/optimization-scenarios/{id}/simulate` | 正式模擬 |

### 圖表／稽核／健康
| 方法 | 路徑 | 說明 |
|---|---|---|
| POST | `/diagram`、`/diagram/image` | 架構圖 DOT / PNG |
| GET | `/audit/history`、`/audit/{id}` | 稽核紀錄 |
| GET | `/health` | 存活檢查 |

完整參數見 Swagger：`http://localhost:8000/docs`。

---

## 9. R 整合層細節

### `app/r_bridge.py`
- `subprocess` 呼叫 `Rscript`，每次都是全新 R process（沒有常駐 R 服務）。
- `_find_rscript()` 用 `shutil.which` 尋找；找不到回傳合成 501，由呼叫端決定是否降級。
- `run_seminr()` 的選填參數全部有預設值，向下相容。

### `r/seminr_wrapper.R` 已驗證的技術細節
- 鎖定 `seminr >= 2.5.0`：用 `estimate_pls()`／`bootstrap_model()`；`composite()` 直接吃題項向量；`paths()` 必須包在 `relationships()` 裡。
- bootstrap 權重列名格式 `"FI1  ->  F"`（雙空格），以 `trimws()` 正規化。
- 二階構面只能用 `higher_composite()`；`higher_reflective()` 只適用 CBSEM。
- 中介在既有 bootstrap 模型上算；調節每筆重建＋重新 bootstrap。
- Q²predict：`predict_pls(technique = predict_DA, noFolds = 10)`，只對內生構面題項；高階構面模型沒有已發表方法，`tryCatch` 優雅回傳空值。

### `r/efa_wrapper.R`
- `psych::fa.parallel()` 判斷保留因子數 → `fa(rotate="oblimin", fm="minres")`；失敗降級到 varimax，再失敗降級到主成分分析。

---

## 10. 8 階段功能路線圖

每個新統計方法寫進程式前，都先查證 seminr 官方文件、用已知生成係數的合成資料在 R 實際驗證，再自動化成測試。

| 階段 | 內容 | 狀態 | Commit |
|---|---|---|---|
| 1 | 文獻依據上傳 + 預期結果宣告 | ✅ | `c62f60b` |
| 2 | HTMT / f² / Q²predict 接到對話助理 | ✅ | `0a394f7` |
| 3 | IPMA | ✅ | `1100c9d` |
| 4 | 中介分析 | ✅ | `a93d13c` |
| 5 | 調節分析 | ✅ | `6fd3081` |
| 6 | 形成性測量模型 | ✅ | `3cefe11` |
| 7 | 多群組比較（MGA）+ 測量恆等性（MICOM） | ❌ 查證後決定不做 | — |
| 8 | 二階／高階構面 | ✅ | `88862c3` |

- **Phase 1**：`reference_documents` 與純關鍵字搜尋；`expected_outcome` 純敘事用途，架構上無法影響計算。
- **Phase 2**：新工具 `run_seminr_validation`，與 `/analyze/seminr` 呼叫同一函式，數字逐位一致。
- **Phase 3**：總效果＝路徑追蹤；以 `survey.csv` 驗證總效果與「直接 β × 中介 β」手算一致。
- **Phase 4**：合成資料 A→M→B（0.6/0.5）驗證；真實資料 `TE→ATT→BI` 間接效果精確等於兩段 β 相乘。
- **Phase 5**：合成資料真實交互係數 0.4，估計 0.464（p<0.001）。
- **Phase 6**：`mode_B`；過程中修正 `_enforce_l2_gate` 沒讀請求內 `formative_constructs`、反映性構面權重外洩兩個 bug。已知限制：`run_full_pipeline` 對形成性構面仍會顯示未通過，附 `formative_constructs_note`，AI 會轉達。
- **Phase 7**：seminr 沒有 MICOM；cSEM 的 `testMICOM()` 正確性通過，但真實 5 構面資料隨機分組 8 次全部不收斂，風險過高，決定不做且未留依賴。
- **Phase 8**：`higher_composite(two_stage)`；合成資料（負荷 0.8/0.7、路徑 0.5）在反映性與形成性兩種模式都驗證通過。

---

## 11. 前端（Streamlit）頁面一覽

| 頁面 | 檔案 | 功能 |
|---|---|---|
| 首頁 | `app.py` | 後端狀態、session 摘要、使用導覽、側邊欄 AI 快速問答 |
| 對話助手 | `pages/1_對話助手.py` | 主要對話介面（`/chat`）：上傳、檔案格式說明、文獻上傳、架構圖、工具結果渲染 |
| 上傳 | `pages/2_上傳.py` | 上傳＋選填結構路徑 `.txt`，自動宣告 |
| 資料品質 | `pages/3_資料品質.py` | L1，可調 `min_signals` |
| 測量結構診斷 | `pages/4_測量結構診斷.py` | L2/L3，可切 R/seminr 完整版、override |
| 優化模擬器 | `pages/5_優化模擬器.py` | L4 搜尋結果＋L6 與 AI 繼續優化 |
| 審計歷程 | `pages/6_審計歷程.py` | L5 紀錄查詢 |
| 情境比較 | `pages/7_情境比較.py` | 多方案並排 |
| 客服式助手 | `pages/8_客服式助手.py` | `/chat/staged` 單步驟對話＋規則式建議按鈕 |

共用渲染元件（`api_client.py`）：`render_measurement`、`render_structural`、`render_optimize_stage_a/_b`、`render_optimize_result`、`render_seminr_validation`、`render_ipma`、`render_reference_search`、`render_data_quality_caption`、`show_diagram`。

---

## 12. 部署與本機開發

### 12.1 Docker Compose（正式／完整環境）

| 服務 | 映像 | Port | 說明 |
|---|---|---|---|
| `api` | `Dockerfile`（python:3.10-slim + r-base + graphviz + fonts-noto-cjk + pandoc；R 套件 psych、magrittr、seminr） | 8000 | 掛載整個專案目錄；改 R 腳本不用重建，改 Python 要 `docker compose restart` |
| `frontend-streamlit` | `Dockerfile.streamlit` | 8501 | `BACKEND_URL=http://api:8000`（Docker 內部 DNS） |

```bash
cp .env.example .env   # 填入 LLM 設定
docker compose up -d
# 前端 http://localhost:8501　後端 http://localhost:8000/docs
```

### 12.2 本機開發（不用 Docker，macOS 實測）

```bash
# Python 相依
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt -r streamlit_app/requirements.txt pytest httpx
# R + Graphviz + 中文字型（不需管理員權限，用 micromamba）
micromamba create -n qos -c conda-forge r-base=4.4 r-psych r-magrittr r-jsonlite graphviz font-ttf-noto-cjk \
  r-diagrammer r-diagrammersvg r-v8 r-dplyr r-tidyr r-readr r-igraph r-rmarkdown
# seminr 不在 conda-forge：下載原始碼後安裝
curl -LO https://cloud.r-project.org/src/contrib/seminr_2.5.0.tar.gz && R CMD INSTALL seminr_2.5.0.tar.gz
# 啟動（後端不會自己讀 .env，要先載入；資料路徑改成可寫的位置）
set -a; . ./.env; set +a
AUDIT_DB_PATH=./data/audit.db SESSION_DIR=./data/latest_session uvicorn app.main:app --port 8000
cd streamlit_app && BACKEND_URL=http://localhost:8000 streamlit run app.py
```

### 12.3 環境變數

| 變數 | 用途 |
|---|---|
| `API_KEY` | 後端存取金鑰（空值＝不檢查） |
| `LLM_PROVIDER` | `openai` 或 `anthropic` |
| `LLM_MODEL` | 主模型 |
| `LLM_API_KEY` | LLM 金鑰 |
| `LLM_BASE_URL` | OpenAI 相容端點（Gemini/Groq/Ollama） |
| `LLM_FALLBACK_MODELS` | 備用模型（逗號分隔），429/5xx 時依序使用 |
| `BACKEND_URL` | Streamlit 找後端的位址 |
| `AUDIT_DB_PATH` | SQLite 路徑 |
| `SESSION_DIR` | 磁碟 session 快照目錄 |
| `SESSION_TOKEN_TTL` | token 有效秒數 |
| `DIAGRAM_FONT` | 架構圖字型 |

`.env`、`data/` 都在 `.gitignore` 裡，**不可 commit**。

### 12.4 測試與 CI

- `pytest tests/`：200 個測試（`test_survey_copilot.py`＋`test_r_endpoints.py`）；有 R 時會實際呼叫 R，沒有 R 自動跳過 R 測試。
- GitHub Actions：pytest、Docker build、`docker-api` 開機 smoke test，以及真的呼叫 LLM 的 roundtrip（模型放 repo variable `CI_LLM_MODEL`、金鑰放 secret `CI_LLM_API_KEY`；沒設定時乾淨跳過）。

---

## 13. 已知限制與刻意排除的範疇

| 項目 | 狀態 | 說明 |
|---|---|---|
| SRMR | 刻意不做 | 沒有可信賴的參照公式 |
| 多群組比較 + MICOM（Phase 7） | 查證後不做 | 方法本身在真實多構面問卷規模下不穩定 |
| 形成性構面在快速診斷路徑顯示未通過 | 已知限制 | AI 會說明是判準用錯 |
| p 值貼近 0.05 的路徑結論不穩定 | 方法特性 | Python 版 bootstrap 未固定種子；論文數字請用 R 版或提高 bootstrap 次數確認 |
| Gemini 免費方案頻繁 503/429 | 外部限制 | 已有自動換模型；每模型每分鐘約 5 次請求 |
| 記憶體 session 在重啟時清空 | 設計取捨 | 磁碟快照只保留最後一次資料與構面設定，對話紀錄不保留 |
| 審計歷程匯出成論文附錄格式 | 尚未實作 | 目前只能透過頁面／API 查詢 |
| R 每次 subprocess 重啟 | 設計取捨 | 高頻場景未來可改常駐 R 服務（如 plumber） |
| 問卷排版與樣本代表性 | 範疇外 | 本系統只分析已回收的資料 |

---

*本報告所有技術細節直接來自程式碼（`app/main.py`、`app/db.py`、`app/r_bridge.py`、`app/stats_engine.py`、`r/*.R`、`streamlit_app/*`、`Dockerfile*`、`docker-compose.yml`）、測試與 `git log`，並在 2026-09-29 以真實資料與 Gemini API 實測驗證。*
