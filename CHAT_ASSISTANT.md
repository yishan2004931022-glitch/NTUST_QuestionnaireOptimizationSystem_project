# 對話助手 — 完整技術與使用者體驗說明

> 最後更新：2026-09-29　範圍：Streamlit「🗨️ 對話助手」頁（`streamlit_app/pages/1_對話助手.py`）與它背後的 `/chat` 工具呼叫對話迴圈（`app/main.py`）
>
> 整個系統的說明見 `SYSTEM_REPORT.md`；本文件只談對話助手，但寫到可以單獨閱讀的程度。

---

## 目錄

1. [對話助手是什麼](#1-對話助手是什麼)
2. [技術架構](#2-技術架構)
3. [使用者體驗 Pipeline](#3-使用者體驗-pipeline)
4. [技術 Pipeline：一輪對話從頭到尾](#4-技術-pipeline一輪對話從頭到尾)
5. [6 個工具逐一說明](#5-6-個工具逐一說明)
6. [上下文管理：AI 每一輪到底看到什麼](#6-上下文管理ai-每一輪到底看到什麼)
7. [狀態與資料：前端、後端、資料庫各存什麼](#7-狀態與資料前端後端資料庫各存什麼)
8. [系統提示詞：17 條規則與它們防的事](#8-系統提示詞17-條規則與它們防的事)
9. [防護機制總表](#9-防護機制總表)
10. [LLM 供應商、模型與自動換模型](#10-llm-供應商模型與自動換模型)
11. [錯誤處理：使用者會看到什麼](#11-錯誤處理使用者會看到什麼)
12. [稽核紀錄](#12-稽核紀錄)
13. [測試](#13-測試)
14. [已知限制](#14-已知限制)
15. [相關入口：側邊欄快速問答與客服式助手](#15-相關入口側邊欄快速問答與客服式助手)

---

## 1. 對話助手是什麼

對話助手讓使用者**用自然語言完成整套 PLS-SEM 問卷分析**：上傳資料、說明構面與結構路徑、跑診斷、問 HTMT／中介／調節／IPMA、要求重跑優化，全部在同一個聊天串裡完成，不用在分步驟頁面之間切換。

它的核心設計是 **LLM tool calling（工具呼叫）**：

- LLM 本身**不做任何統計計算**。它只負責理解使用者的話、決定要呼叫哪個工具、帶什麼參數，然後把工具算出來的結果用白話講給使用者聽。
- 每個工具背後都是系統既有的統計函式（Python 近似引擎或 R/seminr 完整引擎），跟分步驟頁面按按鈕呼叫的是同一套。
- 所有數字都必須來自工具回傳的結果；系統提示詞第 1 條明文禁止 AI 自己編數字。
- 工具結果除了給 AI 講解，也會在畫面上用表格、指標卡等元件直接呈現，使用者可以自己核對 AI 講的數字。

一句話概括：**AI 是口譯員和操作員，不是計算機。**

---

## 2. 技術架構

```
┌──────────────────────────────────────────────────────────────────────┐
│  瀏覽器：Streamlit「對話助手」頁（pages/1_對話助手.py）                     │
│                                                                        │
│  側邊欄                               主區域                            │
│  ├ 檔案格式說明                        ├ 聊天紀錄（assistant_turns）        │
│  ├ 上傳問卷 → POST /upload            │   ├ 文字回覆                       │
│  ├ 上傳文獻 → POST /reference-documents│   └ 每個工具結果 → 共用渲染元件      │
│  ├ 構面／結構路徑圖 → POST /diagram     └ 輸入框 → POST /chat               │
│  └ 重置對話 → POST /chat/reset                                          │
│                                                                        │
│  api_client.py：每個分頁一個 x-session-id；x-api-key；逾時 300 秒           │
└──────────────────────────────────┬───────────────────────────────────┘
                                   │ HTTP
                                   ▼
┌──────────────────────────────────────────────────────────────────────┐
│  FastAPI  POST /chat（app/main.py）                                     │
│                                                                        │
│  _get_user_session ─► session（df、construct_dict、chat_structural_model、│
│                        chat_history、last_pipeline_result…）            │
│  _build_llm_messages ─► 最近 8 輪 ＋ 固定規則摘要                          │
│  _call_llm_chat                                                        │
│   ├ CHAT_SYSTEM_PROMPT（17 條規則）＋ CHAT_TOOLS_OPENAI（6 個工具）         │
│   ├ 模型鏈：LLM_MODEL → LLM_FALLBACK_MODELS（429/5xx 自動換）              │
│   └ 工具迴圈 ≤ 4 次                                                     │
│       ├ 重複呼叫攔截（_dedupe_key）                                      │
│       ├ _execute_chat_tool ─► 6 個 _tool_exec_*                        │
│       └ _trim_tool_result_for_llm（大欄位瘦身後才送回 LLM）               │
│  _friendly_llm_error ─► 中文錯誤訊息                                    │
└──────┬───────────────────────────┬──────────────────────┬────────────┘
       ▼                           ▼                      ▼
 stats_engine.py              r_bridge.py → Rscript     SQLite（app/db.py）
 L1 / L2 / L3 / L4 / IPMA     seminr_wrapper.R           audit_log、datasets、
 （Python 近似引擎）           （HTMT、中介、調節…）        declarations、reference_documents
```

| 元件 | 檔案 | 在對話助手裡的角色 |
|---|---|---|
| 對話助手頁 | `streamlit_app/pages/1_對話助手.py` | 畫面、上傳、送訊息、渲染工具結果 |
| 前端共用 | `streamlit_app/api_client.py` | HTTP、session id、`render_*` 元件、`show_diagram` |
| 對話端點 | `app/main.py` `chat()` | 驗證、組上下文、呼叫迴圈、寫稽核 |
| 對話迴圈 | `app/main.py` `_call_llm_chat()` | 模型鏈、工具迴圈、防護 |
| 工具實作 | `app/main.py` `_tool_exec_*()` | 6 個工具的前置檢查、呼叫統計函式、寫稽核 |
| 統計引擎 | `app/stats_engine.py`、`r/seminr_wrapper.R` | 真正算數字 |
| 資料庫 | `app/db.py` | 稽核、資料集、宣告、文獻 |

---

## 3. 使用者體驗 Pipeline

### 3.1 畫面配置

- **標題**：「🗨️ 對話助手」，副標說明「所有回答只根據後端實際算出來的統計數字，不會自己編數字」。
- **左側邊欄**（由上到下）：
  1. 📤 上傳問卷資料（含「📋 檔案格式說明」展開區、檔案上傳框）
  2. 📚 上傳參考文獻（檔案上傳框、備註欄、「上傳這份文獻」按鈕、已上傳文獻清單）
  3. 構面／結構路徑圖（上傳後自動出現，附「下載架構圖（PNG）」按鈕）
  4. 🔄 重置對話
- **主區域**：聊天紀錄；還沒有任何對話時顯示「請先從左側上傳問卷資料，或直接在下面開始跟我聊（例如問我這個系統能做什麼）」。
- **輸入框**：「上傳資料後，直接在這裡跟我討論...」。送出後顯示「AI 正在分析...」的等待動畫。

### 3.2 完整流程（一步一步）

| # | 使用者做什麼 | 畫面上出現什麼 | 背後發生什麼 |
|---|---|---|---|
| 1 | 展開「檔案格式說明」 | 格式規則與範例（見 3.3） | — |
| 2 | 上傳 CSV / XLSX | 等待「上傳並解析中...」→ 聊天室出現一則助手訊息：「✅ 已上傳『檔名』：N 筆資料、M 個欄位」＋每個構面的題項清單；檔案附結構路徑時再列出路徑，並說明「這組路徑已經直接生效」「系統已自動建立宣告 #id」；沒有路徑時提示「接下來可以跟我說結構路徑要怎麼設定」 | `POST /upload`（見 4.2）。這則訊息是**前端直接組出來的**，不經過 LLM，所以馬上出現、不花額度 |
| 3 | 看側邊欄 | 構面／結構路徑圖；每個構面一個節點，題項列在節點裡；中文正常顯示 | `POST /diagram`（`include_png=true`），依模型內容雜湊快取，模型沒變就不重抓 |
| 4 | 說明結構路徑（檔案已附可略過） | AI 回覆設定了哪些路徑；聊天泡泡下方出現一個框：「已更新結構路徑宣告」＋JSON；這個 session 還沒有宣告時，框裡再出現「已建立宣告 #id（時間），作為驗證性分析的時間基準點；之後在對話中的修改不會改寫這筆宣告」；側邊欄架構圖自動畫出箭頭 | 工具 `set_declaration`；第一次湊齊構面＋路徑時自動寫入資料庫宣告 |
| 5 | 「開始分析」 | AI 的白話摘要，下面接著工具結果框：L1 一行（「資料品質（L1）：14 / 185 份樣本被標記需複查」）、L2 指標卡（構面數、AVE 過關 x/y、α 過關 x/y）＋每個構面的 α/AVE/CR 表＋低負荷題項警示、L3 路徑表（β、t、p、🟢/🔴）＋可展開的 VIF 與 R² | 工具 `run_full_pipeline` |
| 6 | 進階提問（見 3.4） | AI 解讀＋對應結果框 | 工具 `run_seminr_validation`、`run_ipma`、`search_reference_documents` |
| 7 | 要求重跑優化 | Stage A 通過／未通過橫幅與構面明細；Stage B 三張指標卡（原始已顯著、搜尋後達顯著、未能顯著）＋每條路徑的狀態；「原始 JSON（除錯用）」展開區；「審計紀錄 #id」 | 工具 `rerun_optimization` |
| 8 | 上傳量表來源文獻 | 「已上傳『檔名』（N 字元）」；已上傳清單更新 | `POST /reference-documents`；之後 AI 建議刪改題前會先搜尋 |
| 8b | 刪除文獻（例如同一篇論文上傳了兩份） | 「已上傳的文獻」清單每份旁有 🗑；按下後出現「確定要刪除『檔名』嗎？刪除後 AI 就不會再搜尋到它（稽核紀錄仍會保留）」與「確定刪除／取消」；刪除後跳出「已刪除『檔名』」並更新清單，同一個檔案之後可以重新上傳 | `DELETE /reference-documents/{id}`：只能刪目前宣告底下的文獻（否則 404）；**不修改或刪除任何資料列**，而是在 `reference_document_removals` 新增一筆移除紀錄，清單與搜尋排除有移除紀錄的文獻；另寫一筆 `delete_reference_document` 稽核紀錄 |
| 8c | 下載成果（側邊欄「📦 成果下載」） | 「產生分析報告（Word）」：約 15–30 秒後出現「⬇️ 下載分析報告」；「產生成果資料（Excel）」：出現「⬇️ 下載成果資料」 | `GET /export/report`、`GET /export/results`（見 3.7） |
| 9 | 按「🔄 重置對話」 | 聊天紀錄清空 | `POST /chat/reset` 清空後端對話紀錄；**上傳的資料和宣告不會被清掉** |
| 10 | 已經有對話後，再上傳另一個檔案 | 舊對話保留在上方，下面出現分隔線與藍色說明框：「🔄 已重新上傳『檔名』。先前在對話中調整的構面、結構路徑、預期結果、形成性與高階構面設定都已清除，AI 也不會記得上面的對話；以上內容只供對照，以下是新資料的分析。」；側邊欄架構圖換成新檔案的構面（新檔案沒附路徑時舊路徑會被清掉） | `/upload` 重建後端 session（只保留 `declaration_id`）；前端同步清掉 `declared_structural_model` 並插入分隔線 |

### 3.3 檔案格式說明（畫面上的原文重點）

- 每一列＝一位受訪者，每一欄＝一道題目或一個變數。
- ⚠️ 任何一列只要有欄位是空白，那一整列會被自動排除，上傳後請確認筆數符合預期。
- **① 最低限度**：欄位名稱用「字母＋數字」（`TR1, TR2, TR3, PE1…`）。系統自動把開頭字母相同的欄位歸成同一構面；可以跑全部分析，但 AI 討論題目時只能講代號。
- **② 建議**：欄位名稱改成「構面 - 完整題目」（`信任 - 我相信這個系統是可以信賴的。`）。一樣自動分組，而且 AI 討論低負荷題項時可以直接引用題目文字。
- **③ 加分**：Excel 多一個 `structural_model` 工作表，兩欄 `dependent`（依變數構面）、`independent`（自變數構面），一列一條路徑。上傳後自動建立結構路徑宣告，不用再打字跟 AI 講。只支援 .xlsx。
- **其他欄位**：性別、年齡、教育程度等人口統計欄位直接放（不用加數字），系統判斷成「單一變數」而非構面，之後可用在調節分析。

### 3.4 可以怎麼問、AI 會做什麼

| 使用者可能這樣說 | AI 呼叫 | 畫面上的結果框 | AI 回覆會包含 |
|---|---|---|---|
| 「ATT 受 TRU、PE 影響；BI 受 ATT 影響」 | `set_declaration(structural_model=…)` | 已更新結構路徑宣告（JSON） | 設定了哪些路徑 |
| 「SI 這個構面只用 SI1、SI2」 | `set_declaration(construct_dict=…)` | 已更新構面宣告（JSON） | 構面的新題項 |
| 「我預期信任會正向影響態度」 | `set_declaration(expected_outcome=…)` | — | 之後每次解釋結果都會說「符合／不符合你的預期」 |
| 「開始分析」「幫我跑診斷」 | `run_full_pipeline` | L1／L2／L3 | 白話摘要、低負荷題項（引用題目文字或說明沒有）、負向顯著路徑提醒、下一步建議 |
| 「區別效度有沒有問題？」「這兩個構面要不要合併？」 | `run_seminr_validation` | HTMT 表（構面多於 8 個時只列超過 0.85 的配對）、f²、Q²predict | 真實 HTMT 與門檻（0.85／0.90）比較；沒超過就不建議合併拆分 |
| 「ATT 是不是中介了 TE 對 BI 的影響？」 | `run_seminr_validation(mediation=[{from:TE, through:[ATT], to:BI}])` | 中介分析表（間接效果、p、顯著性） | 直接效果＋間接效果；判讀完全中介／部分中介／無中介證據 |
| 「年齡會不會改變 PE 對 ATT 的影響？」 | `run_seminr_validation(moderation=[{iv:PE, moderator:年齡, dv:ATT}])` | 調節分析表（交互作用項 β、p） | 交互作用是否顯著；不顯著就照實說沒證據 |
| 「FC 其實是形成性構面」 | `set_declaration(formative_constructs=[FC])` ＋ `run_seminr_validation(formative_constructs=[FC])` | 形成性構面外部權重表、題項 VIF | 只用權重顯著性與 VIF（>3.3 提醒共線性）判斷，不用 AVE/α |
| 「服務品質由可靠性、回應性、保證性組成」 | `set_declaration(higher_order_constructs=…)` ＋ `run_seminr_validation(higher_order=…)` | 🔷 二階構面說明 | 信度／權重描述的是一階構面之間；沒有 Q²predict 屬正常 |
| 「哪個構面最該優先改善？」 | `run_ipma(target_construct=BI)` | IPMA 表（重要性＝總效果、表現 0–100） | 只有重要性高、表現低的才是優先目標；說明表現是用資料中觀察到的範圍換算 |
| 「SI3 要不要刪掉或改寫？」 | `search_reference_documents(query=…)` | 文獻段落引文或「沒有找到」 | 有文獻就引用原文；沒有就說「這是我的建議，不是文獻改寫」；改寫或新增題項一律註明尚未經真實資料驗證 |
| 「幫我重跑優化，刪除比例 5%」 | `rerun_optimization(max_drop_ratio=0.05)` | Stage A／B 結果 | 哪些路徑搜尋後顯著、刪了幾筆；**只有使用者主動要求才會執行** |

### 3.5 實測範例（2026-09-29，`survey.csv`，Gemini）

> **使用者**：結構路徑：ATT 受 TRU, PE, EE, SI, FC, TE, OE, EC 影響；BI 受 ATT 影響。設定好並開始分析，三句話摘要。
>
> **AI**：
> 1. 全體 10 個構面的 α（0.763～0.886）與 AVE（0.551～0.727）皆通過，資料品質偵測出 14 筆疑似異常樣本；SI1（0.661）、SI3（0.581）、OE3（0.696）負荷量偏低（資料檔未附題目文字，只能就數字判斷）。
> 2. EE（β=0.289, p=0.003）、SI（β=0.230, p=0.022）、TE（β=0.384, p=0.001）對 ATT 顯著正向，ATT→BI β=0.711；TRU（p=0.060）、PE、OE、EC 未達顯著。
> 3. **FC→ATT β=−0.254（p=0.010）顯著負向**，屬預期外的反向關係，建議優先檢查反向計分、多重共線性，或列為論文中的意外發現。
>
> 工具：`set_declaration` → `run_full_pipeline`。主模型 `gemini-3-flash-preview` 回 429，自動改用 `gemini-3.8-flash` 完成。

### 3.7 成果下載

側邊欄「📦 成果下載」（側邊欄順序：上傳問卷資料 → 重置對話 → 架構圖 → 上傳參考文獻 → 成果下載）：勾選要產生的檔案（中文 6 個預設全選、英文版預設不選），按「產生所選檔案」；只選稽核紀錄附錄或對話紀錄時不跑 R。產生後可下載所選檔案的 ZIP 或個別下載；之後又做了新分析會提醒重新產生，重新上傳資料會清掉舊檔案。後端為 `GET /export/package?files=檔名1,檔名2`（不帶 files 時產生全部中文檔案）。

| 檔案 | 內容 |
|---|---|
| **分析報告（.docx／.pdf）** | 兩種格式同一份內容。封面（資料檔、樣本數、資料 SHA-256、宣告編號與時間）；**重點結論**與**建議下一步**（依結果自動列出要修改的題目、區別效度、共線性、負向／不支持的路徑、可疑樣本）；研究模型（構面角色、假設 H1…Hn）；資料品質（各訊號觸發人數）；測量模型（R 版逐題負荷量＋VIF、α／ρA／CR／AVE 與判定、HTMT 下三角矩陣、形成性權重）；結構模型（**模型結果圖**：β 與顯著星號、R²；假設檢定表含 95% CI、f² 與支持／不支持／顯著（負向）；R²＋Q²predict；結構 VIF）；**結果敘述範例**（可改寫進論文的句子）；進階分析（中介、調節、IPMA 四象限）；優化搜尋（**探索性**）；文獻依據；說明與限制。APA 表格，未達判準的數值以紅字標示，章節依實際內容連續編號 |
| **分析成果資料（.xlsx）** | 說明（檔案資訊、每張工作表的內容與用途、顏色說明）；假設檢定；信效度；區別效度 HTMT（矩陣）；解釋力與預測力；題項清單（代碼、負荷量、VIF、判定、建議）；樣本品質（各訊號 ✓）；樣本排除紀錄（含 **Cook's D**）；原始資料（**未修改**，標記欄放在最前面並凍結）；優化後資料（刪過題才有）；構面對照；structural_model |
| **題項定稿清單（.docx）** | 1. 逐題判定：每個構面一張表（標題附 α／CR／AVE），每題的負荷量與判定理由（保留／保留・建議檢視措辭／保留・可考慮精簡／建議修改或刪除／建議刪除／已刪除）；2. 下一版問卷草稿：只留保留的題目，重新編號 Q1…，需檢視者以 ※ 標示 |
| **稽核紀錄附錄（.pdf，橫式）** | 時間軸（上傳、宣告、第一個探索性步驟）；每一步的時間、動作、驗證性／探索性（探索性以淡黃底標示）、可讀的內容摘要（例如「樣本排除上限 5%；bootstrap 次數：300」） |
| **對話紀錄（.pdf）** | 對話助手的完整討論（依前端畫面存下的內容，`/ui-state`）：提問以淡色底標示；回覆保留粗體、列表與表格，LaTeX 數學符號轉成一般文字（→、β、R²），emoji 移除；每則回覆下方列出執行的分析、失敗的工具，以及引用的文獻段落與頁碼（依首次出現編號） |
| **英文版分析報告（Analysis_Report_EN.docx／.pdf）** | 勾選「同時產生英文版分析報告」才產生（`GET /export/package?english=true`）。與中文版同一份程式、同樣的表格與判斷，只有文字是英文（含 Table／Figure／Note／Page）；構面名稱、題目文字、模型說明等使用者輸入的內容維持原文 |
| **樣本與題項描述、CMV、Fornell-Larcker** | 對話工具 `describe_sample`（樣本基本資料表：各人口統計類別人數與百分比；題項描述統計：平均數、標準差、偏態、峰度。使用者說明代碼意義時帶 `value_labels`，存在 session 供報告使用）與 `check_common_method_bias`（Harman 單因子 < 50%、Kock 完全共線性 VIF < 3.3；有 R 構面分數時用 PLS 分數）；Fornell-Larcker 附在 `run_seminr_validation` 結果。報告新增「樣本與題項描述」一節，FL 與 CMV 表放在測量模型；Excel 新增 樣本基本資料／題項描述統計／Fornell-Larcker／共同方法變異 四張工作表 |
| **資料品質（L1）與依作答品質排除樣本** | 對話助手的偵測把「作答變異過低」與「連續相同答案」合併為一個「直線作答」訊號（同一種行為不再算兩次），整份答案完全相同單獨就建議複查，其餘仍需 ≥ 2 個獨立訊號（多變量離群、直線作答、作答過快）；每筆附離群距離 D²、最長連續相同題數、作答標準差與原始檔案列號（`flagged_details`，AI 只能依此說明原因）。工具 `check_data_quality`（可調訊號門檻、指定作答時間欄位）與 `exclude_respondents`（需列號與理由；未被標記的列會標為探索性；`restore` 可加回）。原始資料保留不改（`df_original`），報告列出排除清單、Excel「原始資料」多一欄「依作答品質排除（理由）」、「優化後資料」為實際分析的資料。客服式助手與舊分頁維持原本的偵測方法 |

- 報告的 R 數字以目前的宣告與資料重算（稽核 `export_report_seminr`；有刪題時另跑一次刪題後模型 `export_report_seminr_optimized`）；每次匯出也記一筆 `export_package` 等紀錄。
- 原始資料永遠不覆蓋；探索性結果一律另外標示。PDF 中文字型：Docker 用 `fonts-wqy-zenhei`，macOS 用 Arial Unicode，可用 `PDF_FONT_PATH` 指定。

### 3.6 使用建議

- **欄位用「構面 - 題目」命名**，AI 才能討論題目內容；否則只能講代號。
- **一次講清楚依變數與自變數**，例如「A 受 B、C 影響」，比「A 由 B、C 組成」清楚（後者可能被理解成題項）。
- **Excel 附 `structural_model` 工作表**，可以省去說明路徑，上傳當下就建立宣告。只上傳 CSV 也沒關係：在對話裡第一次說清楚路徑時，系統會自動建立宣告，之後就能上傳與搜尋文獻。
- **免費 LLM 額度有限**：每模型每分鐘約 5 次請求，一輪對話可能用掉 2–4 次，連續快問容易撞上限，等一分鐘即可。
- **寫進論文的數字**：Python 快速版負責探索；定案後請 AI「用 R 完整版驗證」（`run_seminr_validation`）或到「測量結構診斷」頁勾選 R 完整版。

---

## 4. 技術 Pipeline：一輪對話從頭到尾

### 4.1 前端送出訊息

```python
# pages/1_對話助手.py
st.session_state["assistant_turns"].append({"role": "user", "content": prompt})
answer = post_json("/chat", {"message": prompt}, timeout=300)
# 成功：append {"role": "assistant", "content": reply, "tool_calls": [...]}
#       並用回應裡的 construct_dict / structural_model 更新側邊欄架構圖
# 失敗：append {"role": "assistant", "content": "❌ " + detail}
st.rerun()
```

- `post_json` 自動帶 `x-session-id`（每個瀏覽器分頁隨機產生一次）與 `x-api-key`（有設定 `API_KEY` 時）。
- 前端**只送 `message`**；provider、model、key 都由後端環境變數決定。
- Streamlit 每次互動都會整頁重跑，所以架構圖、文獻清單都有快取，避免每則訊息都重抓。

### 4.2 上傳（對話的起點）

`POST /upload` 對對話助手最重要的三件事：

1. **建立全新 session**：`_set_user_session` 會**清空**這個使用者原本的 session，再寫入 `df`、`construct_dict`、`demographic_columns`、`dataset_id`、`declaration_id`；檔案帶路徑時寫入 `chat_structural_model`。唯一沿用的是原本的 `declaration_id`（上傳前先讀出來再寫回），所以既有宣告不會被新檔案覆蓋。
2. **自動宣告**：XLSX 帶 `structural_model` 工作表、且這個 session 還沒有宣告時，呼叫 `audit_db.create_declaration()` 寫入資料庫，取得 `declaration_id`。
3. **種下對話上下文**：把 `chat_history` 直接設成一則訊息（以 user 角色、標明「系統提示，非使用者本人輸入」）：

```
（系統提示，非使用者本人輸入）我剛剛上傳了問卷資料「survey.csv」，185 筆、39 個欄位。
自動偵測到的構面分組：TRU: TRU1, TRU2, TRU3；PE: …
[這份檔案裡也附了結構路徑宣告：ATT ← TRU, PE…]
[系統已經自動建立宣告 #3（時間戳記：…），作為驗證性分析的基準點。]
[欄位只有代號時：這份資料的欄位只有代號，沒有構面的中文名稱、定義或題目文字；除非我之後說明，回答時一律只用代號（例如 TRU、PE、EE），不要推測或補上它們代表什麼]
之後的對話請根據這份已上傳的資料回答，不用再問我有沒有上傳資料。
```

為什麼要種：前端那則「✅ 已上傳」泡泡只存在畫面上，從來不會送進後端。如果不種，使用者上傳後第一句就說「開始分析」，AI 看到的對話只有這一句，會回「您尚未上傳資料」（開發日誌階段 16 的真實 bug）。

### 4.3 `POST /chat` 端點

```
請求  {message, provider?, api_key?, model?, base_url?, temperature?, max_tokens?}
回應  {reply, tool_calls: [{name, args, result}], construct_dict, structural_model}
```

1. `_get_user_session(request)`：依 `x-session-id`（或 token）解析使用者，取得記憶體 session。
2. 空訊息 → **400**「訊息不能是空的」。
3. 決定 provider／key／model／base_url：請求參數優先，否則讀 `LLM_PROVIDER`、`LLM_API_KEY`、`LLM_MODEL`、`LLM_BASE_URL`。缺 key 或 provider 不是 `openai`／`anthropic` → **400**。
4. 使用者訊息加入 `chat_history`。
5. `_build_llm_messages(history, session)` 組出要送給 LLM 的訊息（見 6.2）。
6. `_call_llm_chat(...)`，`temperature` 預設 0.3、`max_tokens` 預設 4096（`CHAT_MAX_TOKENS`）。原本是 1500，但 Gemini 3 的思考 token 也算在同一個上限裡，長的中文回覆常在句子中間被截斷。供應商因為到達上限而停止時（`finish_reason == "length"`／Anthropic `stop_reason == "max_tokens"`），回覆後面會加上「⚠️ 這則回覆超過長度上限，後面被截斷了。可以跟我說『繼續』，或把問題拆小一點再問。」，不會把半句話當成完整回覆顯示。
7. 失敗：**把剛加入的使用者訊息移除**（避免對話紀錄留下沒有回覆的半輪），回 500＋`_friendly_llm_error` 的中文訊息。
8. 成功：回覆加入 `chat_history`；寫一筆 `chat_message` 稽核紀錄；回傳回覆、完整工具結果、目前的構面與結構路徑。

### 4.4 `_call_llm_chat`：工具迴圈（openai 分支）

```
models = [LLM_MODEL] + LLM_FALLBACK_MODELS      # 去重
convo  = [system: CHAT_SYSTEM_PROMPT] + messages
seen_calls = {}

重複最多 4 次（MAX_CHAT_TOOL_ITERATIONS）：
  completion, used = _openai_create_with_fallback(models, tools=CHAT_TOOLS_OPENAI, messages=convo)
  models = models 從 used 開始                  # 接手的模型成為本輪之後的首選
  若回覆沒有 tool_calls → 回傳 (文字, tool_results)
  把 assistant 訊息（含每個 tool_call 的 extra_content，也就是 Gemini 的 thought_signature）加回 convo
  對每個 tool_call：
     args = JSON 解析（失敗就當 {}）
     若 (工具名, 正規化參數) 已在 seen_calls → result = 「你剛剛已經用完全相同的參數呼叫過…不要再重試」
     否則 → result = _execute_chat_tool(工具名, args, session, request)
     tool_results 記下 {name, args, result}（完整版）
     convo 加入 {role: tool, content: _trim_tool_result_for_llm(result)}（瘦身版）
4 次用完 → 回傳 CHAT_TOOL_LIMIT_MESSAGE（「這一輪已經連續呼叫太多次工具…」）
```

- **anthropic 分支**邏輯相同（`messages.create`、`tool_use`／`tool_result` 格式、`CHAT_TOOLS_ANTHROPIC` 由同一份 OpenAI 定義轉換），但沒有自動換模型。
- 工具呼叫的中間訊息（assistant 的 tool_calls、tool 結果）**只存在這一輪的 `convo` 裡，不寫回 `chat_history`**，所以對話紀錄與 provider 格式無關，換 provider 也能延續。

### 4.5 `_openai_create_with_fallback`：自動換模型

| 狀態碼 | 行為 | 原因 |
|---|---|---|
| 429 | 換下一個模型 | Gemini 免費方案的頻率／額度限制是**每個模型分開算**，別的模型通常還有額度 |
| 500 / 502 / 503 / 504 | 換下一個模型 | Gemini 常見 503「model is currently experiencing high demand」 |
| 400 / 401 / 404  等 | 直接拋出，不換 | key 錯、模型名稱不存在是設定問題，換模型也沒用，而且不該被默默掩蓋 |
| 全部模型都失敗 | 拋出最後一個錯誤 | 交給 `_friendly_llm_error` |

### 4.6 送回前端、渲染

AI 的文字回覆顯示前會先經過 `fix_cjk_bold`：CommonMark 對「`**區辨效度（HTMT）**提供`」這種粗體結尾緊鄰全形括號、後面接中文字的寫法不認得，會直接顯示 `**`。函式會依序配對每一行的 `**`，只在這種位置補一個空格。

前端 `_render_tool_call(name, result)` 依工具名稱選擇元件：

| 工具 | 渲染方式 |
|---|---|
| 任何工具回傳 `error` | 黃色警示「⚠️ 執行 `工具名` 時：錯誤訊息」 |
| `set_declaration` | 更新了什麼就列什麼：預期結果、形成性構面、二階構面各一行，加上「已更新構面宣告／結構路徑宣告」JSON、已建立宣告的說明；什麼都沒有可顯示時不畫框（原本只更新預期結果或形成性構面時會出現一個空白外框） |
| `run_full_pipeline` | `render_data_quality_caption` ＋ `render_measurement` ＋ `render_structural` |
| `rerun_optimization` | 「審計紀錄 #id」＋ `render_optimize_result` |
| `run_seminr_validation` | `render_seminr_validation`：最上方是「路徑係數（R/seminr 完整版，論文數字以此為準）」表（β、t、p、95% CI、顯著性），接著 HTMT、f²（附 Cohen 門檻 0.02／0.15／0.35）、Q²predict 等 |
| `run_ipma` | `render_ipma` |
| `search_reference_documents` | 不另外畫結果框，改成**註腳**：AI 在用到文獻的句子後標 `[R3]`，`render_reply_with_citations` 把它換成藍色上標數字（連續的 `[R2][R1]` 合併成「²˒¹」），並在回覆正下方列出「📚 引用文獻」，每段一個可展開的 `[1] 檔名：開頭…`；這一輪搜到但沒被引用的段落收在一個預設收合的區塊；引用前幾輪搜到的段落也能對應；沒搜到時只顯示一行說明。側邊欄快速問答使用同一套顯示 |

這些元件與分步驟頁面共用，所以 AI 觸發的結果和按鈕觸發的結果長得一樣。

---

## 5. 6 個工具逐一說明

### 5.1 `set_declaration` — 設定或更新宣告

| 項目 | 內容 |
|---|---|
| 用途 | 把使用者對構面、結構路徑、預期結果、形成性構面、高階構面的描述，轉成結構化宣告 |
| 參數 | `construct_dict`（構面→題項欄位陣列）、`structural_model`（依變數構面→自變數構面陣列）、`expected_outcome`（字串）、`formative_constructs`（構面名稱陣列）、`higher_order_constructs`（{二階構面: {dimensions: [...], formative: bool}}）；全部選填，只帶要改的部分 |
| 前置 | 有上傳資料時才驗證題項 |
| 處理步驟 | ① 題項被黏成一個字串（`"SI1, SI2, SI3"`）且每段都是真實欄位 → 拆開（分隔符 `, ， 、 ; ；`）② 題項不在資料欄位中 → 回錯誤、**整筆不套用**；若不存在的名稱其實是構面名稱，錯誤訊息附提示「請放進 structural_model」③ 高階構面：維度必須是已知構面、至少 2 個、不能自我引用 ④ 與 session 既有宣告**合併**（不是覆蓋） |
| 寫入 | session 的 `construct_dict`、`chat_structural_model`、`expected_outcome`、`formative_constructs`、`higher_order_constructs` |
| 自動宣告 | 這個 session **還沒有** `declaration_id`，且處理完後同時有構面與結構路徑時，呼叫 `audit_db.create_declaration()` 寫入資料庫（連同當下的預期結果、形成性與高階構面），把新 ID 存進 session，回傳 `declaration_id` 與 `declaration_created_at`。已經有宣告（上傳時自動建立或 `/declare` 手動建立）就不會再建。宣告不可修改：之後在對話中的調整只更新 session，不會改寫這筆宣告 |
| 先檢查、後套用 | 所有部分都通過檢查才寫入 session（原本二階構面檢查在構面與路徑寫入之後才做，失敗時會只套用一半）。另外：結構路徑裡的名稱必須是既有構面、二階構面或資料欄位（10-01 實測 AI 把「信任」改名為「信賴與信任」並自創「結構路徑」構面）；形成性構面必須是已宣告的構面；「構面 - 題目」格式下只送題目文字時，會自動補回前綴 |
| 回傳 | `{success: true, 有更新的欄位…}` 或 `{error}` |

### 5.2 `run_full_pipeline` — L1＋L2＋L3 一次跑完

| 項目 | 內容 |
|---|---|
| 參數 | 無 |
| 前置 | 已上傳資料（否則「使用者還沒有上傳資料檔案」）、已有構面（否則「請先呼叫 set_declaration」） |
| L1 | `detect_careless_responses`：Mahalanobis（α=0.001）、低 IRV（最低 5%）、long string（≥ 題數 50%）、作答過快（有時間欄位時）；同時 ≥2 個訊號才標記 |
| L2 | 對每個 ≥2 題的構面算 Cronbach's α（≥0.7）、負荷量／AVE（≥0.5）／CR（≥0.7）；負荷 <0.7 列入 `low_loading_flags`；`item_stems` 提供題目文字；`summary` 統計過關數 |
| L2 關卡 | `_check_l2_gate`：每個構面跑貪婪刪題，仍救不回來就擋 L3 |
| L3 | 沒有結構路徑 → `{skipped, reason}`；L2 沒過 → `{blocked_by_l2_gate, blocked_constructs}`；否則 300 次 bootstrap 路徑（β、t、p、顯著）、`unexpected_direction_paths`（顯著且 β<0）、VIF、R² |
| 附加 | 有預期結果 → `expected_outcome`；有形成性宣告 → `formative_constructs_note`（說明快速版用 AVE/α 判斷形成性構面不適用） |
| 寫入 | `session["last_pipeline_result"]`；稽核 `chat_run_full_pipeline`（驗證性） |
| 回傳 | `{data_quality, measurement, structural, expected_outcome?, formative_constructs_note?}` |

### 5.3 `rerun_optimization` — 重跑 L4 統一優化

| 項目 | 內容 |
|---|---|
| 參數 | `max_drop_ratio`（預設 0.10，**強制限制在 0.02–0.30**）、`boot_iterations`（預設 300，限制 50–1000）、`require_data_quality_flag`（預設 true） |
| 前置 | 已上傳、已有構面**且**已有結構路徑 |
| 處理 | `optimize_unified`：Stage A 貪婪刪題至 AVE ≥ 0.5 → 用純化後構面找出不顯著路徑 → Stage B 對每條路徑依 Cook's Distance 由大到小，只刪同時被 L1 標記的樣本，逐筆刪並重跑 bootstrap，直到 p<0.05 或到上限 |
| 寫入 | `session["optimized_construct_dict"]`、`last_pipeline_result.optimize_full_search`；稽核 `optimize_full_search`（**探索性**，`triggered_by: chat`） |
| 回傳 | `{audit_entry_id, stage_a, stage_b, data_quality, construct_review_suggestions…}` |
| 規則 | 系統提示第 10 條：只有使用者主動要求才可以呼叫；結果不符預期不能成為呼叫理由 |
| 結果摘要 | 回傳多一個系統產生的 `summary`：原本就顯著、沒有搜尋也沒有重新估計的路徑；刪樣本後變顯著的路徑；仍不顯著的路徑；以及說明（已顯著的路徑不能說成「刪樣本後仍顯著」或「這次變顯著」；每條路徑各自搜尋；此引擎是 Python 快速版，不套用形成性／二階構面設定）。09-30 實測 AI 把原本就顯著的促成條件說成「這次重算才變顯著」 |
| 二階構面與快速版 | 宣告的結構路徑含二階構面時，快速診斷、優化、IPMA 會把它還原成一階構面各自預測來計算，結果附 `fast_engine_note` 並在畫面顯示（原本 TOE 路徑會悄悄消失，連帶讓促成條件的估計改變） |

### 5.4 `search_reference_documents` — 文獻關鍵字搜尋

| 項目 | 內容 |
|---|---|
| 參數 | `query`（必填） |
| 前置 | session 必須有 `declaration_id`（文獻綁在宣告上）；已移除的文獻不會被搜尋 |
| 頁碼 | PDF 上傳時各頁以分頁符號串接，搜尋時據此算出每段所在的 **PDF 頁碼**（`page`），註腳顯示「投稿0729.pdf・第 12 頁」。頁碼是 PDF 檔的實際頁序，不一定等於期刊印刷頁碼；純文字檔、以及加入此功能前上傳的 PDF 沒有頁碼（重新上傳即可） |
| 相關性門檻 | 多個關鍵字的查詢，段落至少要命中 2 個關鍵字才會回傳（只命中一個的通常離題，10-01 實測被引用在錯的論點上）；完全沒有文獻時，說明改為「目前沒有上傳任何文獻（不是沒找到），不用再換關鍵字搜尋」，同一輪重複的說明只顯示一次 |
| 處理 | 查詢字串依空白、逗號拆成多個關鍵字；每個關鍵字的每個命中都取前後約 400 字作為候選段落，依段落內含的不同關鍵字數排序、去掉重疊段落，最多回傳 10 段（附 `matched_terms`）。刻意不用向量嵌入。原本整串當成一個子字串比對，AI 用「促成條件 態度 負向 影響 關係」這類查詢時永遠找不到；論文又是英文，所以工具說明與規則 9 都要求中文找不到時改用英文術語（例如 facilitating conditions）再搜一次。每次最多傳 5 段給 AI（`REFERENCE_MATCHES_PER_SEARCH`），每段帶 session 內唯一的 `ref_id`（R1、R2…）供引用；搜尋前先把連續空白與換行壓成一個空格（有些 PDF 文字層每個字後面都換行，段落原本會一字一行） |
| 回傳 | `{matches: [{filename, user_note, excerpt…}]}`；沒找到時 `note` 會說明「沒有任何文獻」或「有 N 份但沒有包含這個關鍵字的段落」 |
| 規則 | 系統提示第 9 條：刪改增題前必須先搜尋；找到要引用原文，沒找到要照實說 |
| 文獻上傳 | `POST /reference-documents`：PDF（pypdf 抽文字）或 UTF-8／Big5 純文字；抽不出文字（例如掃描圖檔）會拒絕 |

### 5.5 `run_seminr_validation` — R/seminr 完整版

| 項目 | 內容 |
|---|---|
| 參數 | `bootstrap`（預設 5000，`SEMINR_BOOTSTRAP_DEFAULT`）、`mediation`（[{from, through[], to}]）、`moderation`（[{iv, moderator, dv}]）、`formative_constructs`、`higher_order` |
| bootstrap 次數 | seminr 的 p 值＝2 × min(估計值 ≤ 0 的比例, > 0 的比例)，是抽樣次數的比例，所以 B 次只能以 2/B 為單位變動。原本預設 200 次，p 只能是 0.01 的倍數（實測：調節效果 p=0.05 判定不顯著，但 95% CI 不含 0）。改成 PLS-SEM 報告標準 5000 次，300×32 的模型約 14 秒。論文用的 SmartPLS 以 t 分配算 p，兩者數值會略有差異 |
| 單題調節變數 | 調節變數（或被調節的自變數）是單題的人口統計欄位（例如年齡、性別）時，會以單題構面的形式加進這次送給 R 的測量模型；原本 seminr 會直接報錯。名稱既不是構面也不是欄位時，回傳「不是已宣告的構面，也不是資料裡的欄位」 |
| 二階構面接進結構模型 | 宣告「A、B、C 組成二階構面 X」時，這次送給 R 的結構路徑會把作為預測變數的 A、B、C 改成 X（宣告本身不變）；X 若仍無法接到任何路徑就回傳錯誤。原本 X 沒接上任何路徑，seminr 默默估計了一階模型（09-30 實測 TOE 那題完全沒有 TOE 的結果）。改正後 BotSync 資料：TOE → 態度 β=0.176、p=0.022 |
| 模型說明 | 結果附 `model_notes` 與 `structural_model_used`：這次實際包含哪個二階構面、哪些構面以形成性估計、結構路徑怎麼改；因為宣告會延續，後面的分析（例如形成性測試）可能帶著先前宣告的二階構面，AI 必須說明，畫面也以藍色說明框顯示 |
| 中介路徑檢查 | 送進 R 前確認中介鏈的每一段都是這次模型的路徑；不是的話直接說明是哪一段、是否已被二階構面取代（原本 seminr 回「subscript out of bounds」，畫面只顯示「（沒有資料）」）；畫面也會顯示中介／調節的個別錯誤 |
| HTMT 與形成性 | HTMT 只適用於反映性構面，宣告為形成性的構面其配對會被排除並附 `htmt_note`（09-30 實測 AI 拿形成性構面的 HTMT 0.912 做討論） |
| 前置 | 已上傳、已有構面與結構路徑；高階構面設定合法；**L2 關卡必須通過**（否則回錯誤「跑區辨效度驗證沒有意義」） |
| 處理 | `run_seminr()` → subprocess 執行 `Rscript r/seminr_wrapper.R`：`estimate_pls()` ＋ `bootstrap_model()`；中介用 `specific_effect_significance()`（沿用已 bootstrap 的模型）；調節用 `interaction_term()`（每筆重建模型並重新 bootstrap，最慢）；形成性 `mode_B`；高階 `higher_composite(two_stage)` |
| 沒有 R | 回錯誤「這個系統環境沒有可用的 R/seminr，沒辦法算區辨效度」，AI 必須照實轉達 |
| 寫入 | 稽核 `chat_run_seminr_validation`（完整結果） |
| 回傳給 LLM 與畫面 | `_trim_seminr_result_for_llm` 只留 seminr 獨有的資訊：**R 版路徑係數**（每條路徑一列：β、t、p、95% CI、是否顯著；和 Python 快速版的數字會不同，例如 Test_1 的 TRU→ATT：快速版 p=0.065、R 版 p=0.11，論文以 R 版為準）、HTMT（構面 ≤8 個給完整矩陣，>8 個只列超過 0.85 的配對；構面數以矩陣兩軸聯集計算，因為 seminr 的 HTMT 是三角矩陣）、f²（**只保留宣告的路徑**；seminr 原本回傳完整的構面×構面矩陣，10 個構面有 100 格，其中 91 格是不存在路徑的 0）、Q²predict、中介、調節、題項 VIF、形成性構面的權重（反映性構面的權重會被濾掉，避免 AI 誤判）、高階構面說明；丟掉每位受訪者的構面分數等大量資料 |

### 5.6 `run_ipma` — 重要性-表現分析

| 項目 | 內容 |
|---|---|
| 參數 | `target_construct`（必填，必須是結構模型裡的依變數）、`boot_iterations`（預設 300） |
| 前置 | 已上傳、已有構面與結構路徑 |
| 處理 | bootstrap 路徑 → `calc_total_effects` 用路徑追蹤加總直接＋間接效果（重要性）→ 每個前因構面的題項平均，以資料中**實際觀察到的**最小／最大值換算 0–100（表現） |
| 寫入 | 稽核 `chat_run_ipma` |
| 回傳 | `{target_construct, map: {構面: {importance, performance, observed_min, observed_max}}}` |
| 規則 | 系統提示第 12 條：優先改善＝重要性高、表現低；重要性不是顯著性；要說明換算基準 |

---

## 6. 上下文管理：AI 每一輪到底看到什麼

### 6.1 每一輪送給 LLM 的內容

```
[system]  CHAT_SYSTEM_PROMPT（角色說明 + 6 個工具簡介 + 17 條規則）
[tools]   CHAT_TOOLS_OPENAI（6 個工具的名稱、說明、JSON Schema 參數）
[歷史]    _build_llm_messages 的結果（見 6.2）
[本輪]    工具迴圈中新增的 assistant tool_calls 與 tool 結果（瘦身版）
```

### 6.2 `_build_llm_messages`：只送最近 8 則

- `chat_history` ≤ 8 則 → 全部照送。
- 超過 8 則 → 只送最後 8 則，前面加一則**固定規則產生的摘要**（`_summarize_pipeline_state`，不呼叫 LLM，所以不會幻覺數字）：

```
（系統提示，非使用者本人輸入，是先前對話的摘要）目前為止已完成：
L1 資料品質：14/185 筆待複查；L2 測量模型：10/10 構面信度過關、10/10 構面效度過關；
L3 結構路徑：顯著 [ATT → BI, EE → ATT, …]；不顯著 […]；L4 優化搜尋：…。
更早的對話原文因為篇幅過長已經省略，回覆時延續這個進度即可，不用重新詢問或重新執行已經做過的步驟。
```

- 完整對話紀錄仍保存在 session 與稽核紀錄，只有「送出去的這份」被裁切。
- 起因：AI 的回覆常含完整 markdown 表格，第 3–4 輪就超過 Groq 免費層每分鐘 8000 tokens（實測 8436）。

### 6.3 工具結果瘦身：給人看的和給 AI 看的分兩份

| 欄位 | API 回應／稽核 | 送回 LLM |
|---|---|---|
| L1 `data_quality.respondents`（每位受訪者一筆） | 完整 | `<185 筆逐一受訪者訊號明細已省略>` |
| Stage B 每條路徑的 `drop_log`（每次刪除嘗試一筆） | 完整 | `<N 步逐步刪除搜尋紀錄已省略，最終結果見 status/final_p/…>` |
| seminr 每位受訪者的構面分數、與快速版重複的負荷量 | 完整（稽核） | 不送 |
| seminr f² 矩陣 | 完整（稽核） | 只留宣告的路徑 |
| seminr 路徑結果 | 完整（稽核） | 每條路徑一列：β、t、p、95% CI、是否顯著 |
| seminr 反映性構面的 `weights` | — | 濾掉，只留形成性構面 |
| HTMT（構面 > 8 個） | 完整 | 只列超過 0.85 的配對＋說明 |

起因：185 筆的逐筆明細單獨就約 9000 tokens，會讓單次請求超過免費層上限（413），而 AI 只需要彙總數字。

---

## 7. 狀態與資料：前端、後端、資料庫各存什麼

### 7.1 前端 `st.session_state`（每個瀏覽器分頁各自一份）

| 鍵 | 內容 |
|---|---|
| `session_id` | 隨機 UUID，所有請求的 `x-session-id` |
| `assistant_turns` | 畫面上的聊天紀錄（含每輪的 tool_calls 完整結果，用來重新渲染） |
| `construct_dict`、`declared_structural_model`、`declaration_id` | 側邊欄架構圖與跨頁共用的宣告 |
| `chat_last_uploaded`、`ref_doc_last_uploaded` | 檔案指紋（檔名＋大小），避免 Streamlit 重跑時重複上傳 |
| `ref_docs_cache` | 已上傳文獻清單快取 |
| `_diagram_cache_<sha256>` | 架構圖快取（只保留最新一張） |

### 7.2 後端記憶體 session（`_inprocess_sessions[user_id]`）

| 鍵 | 誰寫入 | 內容 |
|---|---|---|
| `df` | `/upload` | 上傳的資料（已刪除缺值列） |
| `construct_dict` | `/upload`、`set_declaration` | 構面→題項 |
| `demographic_columns` | `/upload` | 單一變數欄位 |
| `chat_structural_model` | `/upload`（檔案帶路徑）、`set_declaration` | 結構路徑 |
| `expected_outcome`、`formative_constructs`、`higher_order_constructs` | `set_declaration` | 其他宣告 |
| `dataset_id`、`declaration_id` | `/upload`；`declaration_id` 也可能由 `set_declaration` 自動宣告寫入 | 資料庫 ID |
| `chat_history` | `/upload`（種子）、`/chat` | `{role, content}` 純文字對話，不含工具中間訊息 |
| `last_pipeline_result` | 工具 | 最近一次 L1–L4 結果，給摘要用 |
| `optimized_construct_dict` | `rerun_optimization` | Stage A 純化後的構面 |

服務重啟時記憶體 session 會清空；`session_store` 只把最後一次的資料與構面寫到磁碟，對話紀錄不保留。

### 7.3 前後端的兩份對話紀錄

| | 前端 `assistant_turns` | 後端 `chat_history` |
|---|---|---|
| 用途 | 畫面顯示 | 餵給 LLM |
| 「✅ 已上傳」訊息 | 有（前端組的） | 沒有；改成種子訊息 |
| 工具結果 | 有（完整，用來渲染） | 沒有 |
| 重置對話 | 清空 | 清空 |
| 重新上傳 | 保留舊泡泡，並插入分隔線說明先前設定已清除 | **整份換成**新的種子訊息 |

---

## 8. 系統提示詞：17 條規則與它們防的事

系統提示詞開頭定義角色（「你是 Survey Co-Pilot，協助使用者診斷與優化問卷（PLS-SEM）的助理」）並簡介 6 個工具，接著是 17 條規則：

| # | 規則 | 防的是什麼 |
|---|---|---|
| 1 | 絕對不能自己編造統計數字，所有數字都必須來自工具結果；沒有工具結果就不講具體數字。也不能自己補上資料裡沒有的資訊：構面代號的中文全名或意義、題目內容、樣本比例「正常與否」這類判斷；不知道就用代號，需要時請使用者說明 | 幻覺數字；自行猜測構面全名（09-29 實測：AI 把 TE、OE、EC 自行解釋成「技術預期」「預期成果」「外部條件」） |
| 2 | 每次工具執行完，用白話解釋結果、指出問題、給下一步建議，並講清楚執行了什麼、用了什麼參數，不能悄悄執行 | 黑箱操作 |
| 3 | L2 沒過導致結構分析被擋下，要照實告訴使用者，不能假裝有結構結果 | 繞過方法論關卡 |
| 4 | 還沒上傳資料就先請使用者上傳 | 空跑 |
| 5 | `construct_dict` 只放題項欄位、`structural_model` 只放構面名稱；「A 由 B、C、D 組成」若 B、C、D 是已知構面，幾乎一定是結構路徑；不確定就問 | 構面與題項混淆（階段 15 的真實 bug） |
| 6 | 工具失敗先讀懂原因，不能用相同參數重試；卡住就說卡在哪。**工具回傳 error 就代表那一步沒有生效，必須照實說失敗與原因，不能說成「已完成」「已設定」；後續若沿用先前設定要講清楚用的是哪一份** | 盲目重試；誤報成功（2026-09-29 實測發現） |
| 7 | 講低負荷題項時，`item_stems` 有題目文字就引用；沒有就說「這份資料沒有題目文字，只能就數字本身判斷」 | 編造題目內容 |
| 8 | `unexpected_direction_paths`（顯著但為負）要主動特別標出，提醒檢查反向題、共線性，或列為意外發現 | 把異常結果輕描淡寫帶過 |
| 9 | 建議刪改增題前一定先 `search_reference_documents`；找到引用原文，沒找到照實說；新增／改寫題項要註明尚未經真實資料驗證 | 假裝有文獻依據；把未驗證建議當成已驗證 |
| 10 | 有 `expected_outcome` 時要說明符合／不符合預期；但這**絕不能**成為呼叫 `rerun_optimization` 或調整參數的理由，唯一正當理由是使用者主動要求。「下一步建議」也不能主動提議用優化搜尋讓不顯著路徑變顯著；回覆裡不能出現內部工具名稱 | 幫使用者 p-hacking；把內部術語丟給使用者（09-29 實測：AI 主動建議「用 rerun_optimization 讓 TRU→ATT 顯著」） |
| 11 | 建議合併／拆分構面前一定先取得真實 HTMT；未超過 0.85（寬鬆 0.90）就不能建議；沒有 R 要照實說 | 憑交叉負荷目測下結論 |
| 12 | IPMA：只有重要性高、表現低才是優先目標；重要性是總效果不是顯著性；表現是用觀察範圍換算，要說明 | 誤讀 IPMA |
| 13 | 中介：帶 `mediation` 參數；同時報告直接與間接效果；判讀完全中介／部分中介／無證據，不能自己另外算。**模型裡沒有 A→B 直接路徑時，要說明無法判定完全或部分中介並建議加上直接路徑，不能直接說成完全中介**；各段係數用同一次 R 結果的 paths，不混用快速版；橫斷面資料不說成因果或「策略非常有效」 | 只報一半數字、自己算；把模型設定當成檢定結果、混用兩個引擎的數字、因果誇大（09-29 實測） |
| 14 | 調節：帶 `moderation` 參數；一次最多 1–2 筆；看交互作用項是否顯著；不顯著就照實說，不能因為使用者想要就誇大 | 迎合使用者 |
| 15 | 形成性構面：加進 `formative_constructs` 並呼叫 R 版；只看外部權重顯著性與題項 VIF（>3.3 提醒）；絕不能用 AVE/α；看到 `formative_constructs_note` 要主動說明是判準用錯 | 方法論錯誤 |
| 16 | 高階構面：加進 `higher_order_constructs` 並呼叫 R 版；dimensions 是一階構面名稱；信度／權重描述一階構面之間；沒有 Q²predict 屬正常 | 誤讀二階構面、把正常現象當錯誤 |
| 17 | 用繁體中文回覆 | — |
| 補充 | (a) p 值在 0.04–0.06 或與信賴區間判斷不一致時，要提醒是邊界結果；(b) 有 `model_notes` 時要說明實際估計的模型；(c) 優化結果照 `summary` 分類講。引用規則也加強：只有原文**確實寫到**的內容才能標 [R編號]，自己的推論、一般統計知識、工具算出的數字都不標（09-30 實測有引用與原文不符、同一段被標在它沒寫到的論點上） | 邊界結果說得太肯定；模型設定沒交代；誤讀優化結果；引用灌水 |

---

## 9. 防護機制總表

| 機制 | 位置 | 防的是什麼 | 起因 |
|---|---|---|---|
| 工具迴圈上限 4 次 | `MAX_CHAT_TOOL_ITERATIONS` | 無限呼叫、燒額度 | — |
| 每次 LLM 呼叫最多 90 秒、關閉 SDK 自動重試 | `LLM_REQUEST_TIMEOUT`、`max_retries=0` | OpenAI SDK 原本對 429/5xx 先重試 2 次才丟錯，每個塞車模型都空等，換模型的一輪超過前端 180 秒上限；前端等待時間同步放寬到 300 秒 | 09-30 實測逾時 |
| 相同（工具, 參數）只執行一次 | `_dedupe_key`、`REPEAT_TOOL_CALL_RESULT` | 模型盲目重試 | 階段 15 |
| 錯誤訊息內嵌修正提示 | `_tool_exec_set_declaration` | 構面名稱放錯欄位 | 階段 15 |
| 題項黏成一個字串自動拆開 | `_split_joined_items` | 格式錯誤導致整筆宣告失敗 | 2026-09-29 實測 |
| 上傳時種下對話上下文 | `/upload` | 上傳後第一句 AI 以為沒資料 | 階段 16 |
| 只送最近 8 則＋固定規則摘要 | `_build_llm_messages` | 對話越長越超過 token 上限 | Groq 8K TPM |
| 工具結果瘦身 | `_trim_tool_result_for_llm`、`_trim_seminr_result_for_llm` | 單次請求過大（413） | 階段 17 |
| 自動換模型 | `_openai_create_with_fallback` | 單一模型 503／429 | Gemini 免費方案 |
| Gemini `thought_signature` 原樣回傳 | `_tool_call_dict` | 多輪工具呼叫 400 | 換用 Gemini 時 |
| 中文錯誤訊息 | `_friendly_llm_error` | 外洩 provider 原始錯誤（org id、帳務連結） | Groq 錯誤格式 |
| 失敗時移除半輪 | `chat()` | 對話紀錄留下沒有回覆的使用者訊息 | — |
| 參數強制限制範圍 | `rerun_optimization` | 過度刪樣本 | — |
| `expected_outcome` 不進任何計算函式 | 函式簽章 | p-hacking | Phase 1 |
| L2 關卡在工具內再檢查一次 | `run_full_pipeline`、`run_seminr_validation` | 透過對話繞過關卡 | — |

---

## 10. LLM 供應商、模型與自動換模型

### 10.1 設定方式（後端 `.env`）

| 變數 | 說明 |
|---|---|
| `LLM_PROVIDER` | `openai` 或 `anthropic`（程式只有這兩個分支） |
| `LLM_MODEL` | 主模型 |
| `LLM_API_KEY` | 金鑰 |
| `LLM_BASE_URL` | OpenAI 相容端點；空值＝OpenAI 官方 |
| `LLM_FALLBACK_MODELS` | 備用模型（逗號分隔），只在 `openai` 分支生效 |

後端不會自己讀 `.env`：Docker Compose 透過 `env_file` 注入；本機啟動前要先 `set -a; . ./.env; set +a`。

### 10.2 供應商對照

| 供應商 | 設定 | 備註 |
|---|---|---|
| **Gemini（目前使用）** | `LLM_PROVIDER=openai`、`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/` | Google AI Studio 免費 key；每模型每分鐘約 5 次請求；常見 503 |
| Groq | `LLM_BASE_URL=https://api.groq.com/openai/v1` | 免費層每分鐘 token 上限低；已下架 llama-3.x |
| Ollama（本機） | `LLM_BASE_URL=http://localhost:11434/v1`、`LLM_API_KEY` 填任意字串 | 不用錢、資料不外流；16GB Mac 可跑 `qwen3:8b`，但常把構面與題項搞混 |
| OpenAI／Anthropic | 官方 API | 付費 |

ChatGPT Plus、Claude Pro、Gemini 訂閱等**消費者訂閱方案無法**作為後端 API 使用。

### 10.3 目前建議設定（2026-09 實測）

```
LLM_PROVIDER=openai
LLM_MODEL=gemini-3-flash-preview
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_FALLBACK_MODELS=gemini-3.8-flash,gemini-flash-lite-latest,gemini-3.1-flash-lite
```

- `gemini-flash-latest` 在測試當下持續 503；`gemini-2.5-flash` 已不開放新用戶（404）。
- 每一輪對話會呼叫 LLM 2–4 次（每次工具呼叫算一次），加上每模型每分鐘 5 次的限制，連續快問很容易撞上限，自動換模型可以撐住大部分情況。

---

## 11. 錯誤處理：使用者會看到什麼

### 11.1 請求層級（整輪失敗，畫面顯示 ❌）

| 情況 | HTTP | 畫面訊息 |
|---|---|---|
| 空訊息 | 400 | 訊息不能是空的 |
| 沒設定 LLM key 或 provider 不支援 | 400 | 請提供有效的 LLM provider 與 api_key（或在後端環境變數設定 LLM_PROVIDER / LLM_API_KEY） |
| 單次請求過大 | 500（原始 413） | 目前這段對話內容有點多，AI 一次讀不完（LLM 服務的長度限制）。建議開新的對話重新開始，或把問題拆成比較短的幾句話再試一次。 |
| 頻率／額度上限，且所有備用模型也滿 | 500（原始 429） | AI 服務的使用頻率或額度到上限了（免費方案每分鐘可呼叫的次數有限），請等一分鐘左右再試一次。 |
| 其他（含所有模型都 503） | 500 | LLM 服務暫時無法回應，請稍後再試一次；如果一直發生，麻煩告訴系統管理員。 |
| 後端連不到 | — | 連不到後端服務：… |

原始錯誤只寫在伺服器 log（`LLM call failed: …`），不給使用者看。

### 11.2 工具層級（整輪成功，但某個工具失敗，畫面顯示 ⚠️）

| 工具 | 可能的錯誤 |
|---|---|
| 所有需要資料的工具 | 使用者還沒有上傳資料檔案 |
| `run_full_pipeline` | 還沒有構面宣告，請先呼叫 set_declaration |
| `set_declaration` | 這些題項欄位在資料檔裡找不到，沒有套用這次宣告：[…]（可能附「看起來是構面名稱」提示）；高階構面設定有問題 |
| `rerun_optimization`、`run_seminr_validation`、`run_ipma` | 還沒有完整的構面與結構路徑宣告 |
| `run_seminr_validation` | 測量模型還沒過 L2 關卡；這個系統環境沒有可用的 R/seminr |
| `run_ipma` | 沒有帶 target_construct；X 不是結構模型裡的依變數 |
| `search_reference_documents` | 目前沒有宣告 ID，無法查詢文獻 |
| 重複呼叫 | 你剛剛已經用完全相同的參數呼叫過這個工具、而且失敗了… |

AI 依規則 6 必須在回覆裡照實說明失敗與原因。

---

## 12. 稽核紀錄

| action | 寫入時機 | is_exploratory | 內容 |
|---|---|---|---|
| `chat_message` | 每一輪成功的對話 | 這輪有 `rerun_optimization` 時為 true | 使用者訊息、呼叫的工具名稱、AI 回覆、**完整**工具結果 |
| `chat_run_full_pipeline` | `run_full_pipeline` 執行時 | false | 構面、結構路徑、L1–L3 完整結果 |
| `optimize_full_search` | `rerun_optimization` 執行時 | **true** | `triggered_by: chat`、參數、Stage A/B 完整結果 |
| `chat_run_seminr_validation` | R 版執行時 | false | 測量、結構、中介、調節、形成性、高階設定與完整結果 |
| `chat_run_ipma` | IPMA 執行時 | false | 結構路徑、目標構面、結果 |

每筆都帶 `user_id`、`dataset_id`、`declaration_id`、`created_at`，只增不改，可在「審計歷程」頁或 `GET /audit/history` 查詢。

---

## 13. 測試

`tests/test_survey_copilot.py::TestChatEndpoint` 等涵蓋對話助手的測試（全部以假的 LLM 客戶端執行，不花額度）：

| 測試 | 驗證什麼 |
|---|---|
| `test_chat_requires_api_key`、`test_chat_rejects_empty_message` | 請求驗證 |
| `test_upload_seeds_chat_history_so_first_message_has_grounding`、`test_reupload_replaces_chat_history_not_appends` | 上傳種子訊息 |
| `test_upload_seed_says_code_only_headers_have_no_meaning` | 欄位只有代號時，種子訊息會說明沒有構面名稱 |
| `test_set_declaration_merges_not_overwrites`、`…_rejects_unknown_columns`、`…_hints_when_construct_names_used_as_items`、`…_splits_items_joined_into_one_string`、`…_creates_declaration_once_theory_is_complete`、`…_keeps_existing_declaration` | 宣告工具（含自動宣告） |
| `test_repeated_identical_tool_call_is_not_re_executed` | 重複呼叫攔截 |
| `test_overloaded_model_falls_back_and_stays_on_fallback`、`test_non_retryable_error_does_not_fall_back` | 自動換模型 |
| `test_reply_cut_off_at_token_cap_is_flagged` | 回覆被截斷時加上提示 |
| `test_trim_tool_result_for_llm_strips_respondent_list`、`…_strips_stage_b_drop_log`、`TestTrimSeminrResultForLLM` | 結果瘦身 |
| `test_run_full_pipeline_via_chat`、`…_blocked_by_l2_gate`、`…_without_upload_errors` | 診斷工具與 L2 關卡 |
| `test_rerun_optimization_via_chat_is_exploratory_and_audited`、`…_clamps_out_of_range_params` | 優化工具 |
| `test_chat_history_persists_and_reset_clears_it`、`test_chat_failure_does_not_leave_dangling_user_turn` | 對話紀錄 |
| `TestExpectedOutcome`、`TestFormativeConstructs`、`TestHigherOrderConstructs`、`TestRunIPMAChatTool`、`TestRunSeminrValidationChatTool`、`TestReferenceDocuments` | 各進階工具 |

另外 CI 有一個**真的呼叫 LLM** 的 smoke test（`docker-api` job），送一句話到 `/chat` 並確認有回覆，用來抓「供應商下架模型」這類問題。

---

## 14. 已知限制

| 限制 | 影響 | 建議 |
|---|---|---|
| 資料庫宣告只記錄第一次湊齊的理論 | 之後在對話中修改構面或路徑，分析會用新設定，但驗證性分析的基準點仍是第一筆宣告（宣告刻意不可修改）；第一筆宣告之後才補充的預期結果、形成性或高階構面，也不會補寫進去 | 想以新理論為基準時，用 `/declare` 另建一筆宣告；稽核紀錄會保留先後順序 |
| 重新上傳會清空後端 session（只保留 `declaration_id`） | 之前在對話裡設定的結構路徑、預期結果、形成性／高階構面、對話紀錄都會消失（這是刻意的：新資料不該默默套用舊設定） | 畫面會插入分隔線說明哪些設定已清除、側邊欄舊路徑會被清掉；需要時重新跟 AI 說明設定 |
| 快速版用 AVE/α 判斷形成性構面 | `run_full_pipeline` 會顯示形成性構面「未通過」 | AI 會依 `formative_constructs_note` 說明；請改用 R 版 |
| Python 版 bootstrap 未固定亂數種子 | p 值貼近 0.05 的路徑，每次結論可能不同（實測 TRU→ATT：0.050／0.060） | 論文數字用 R 版或提高 bootstrap 次數 |
| LLM 仍可能不照規則 | 小模型尤其明顯（8B 模型常把構面與題項搞混） | 用較強的模型；畫面上的工具結果框可直接核對數字 |
| 免費方案頻率限制 | 每模型每分鐘約 5 次請求 | 自動換模型；等一分鐘 |
| 對話紀錄不跨重啟 | 服務重啟後 AI 不記得之前聊過什麼 | — |
| L6 後續優化討論沒有接進對話助手 | 要在「優化模擬器」頁操作 | — |

---

## 15. 相關入口：側邊欄快速問答與客服式助手

| 入口 | 端點 | 與對話助手的關係 |
|---|---|---|
| 首頁側邊欄「💬 🤖 AI 問卷優化助手」（`components/ai_assistant.py`） | `/chat` | **同一個後端對話與 session**：在這裡問的內容，對話助手頁的 AI 也看得到；但它只顯示文字回覆，不渲染工具結果表格、沒有上傳功能 |
| 「🤖 客服式助手」頁（實驗版） | `/chat/staged` | 同一個對話迴圈，但換成另一份系統提示與 7 個工具（`run_full_pipeline` 拆成 `analyze_data_quality` 與 `analyze_measurement_structural`），每輪只做一步，並有規則產生的建議按鈕；對話紀錄獨立（`staged_chat_history`） |

---

*本文件內容直接來自 `streamlit_app/pages/1_對話助手.py`、`streamlit_app/api_client.py`、`app/main.py`、`app/stats_engine.py`、`app/db.py` 與測試，並在 2026-09-29 以 `survey.csv` 與 Gemini API 實測驗證。*
