# 問卷分析助手（Survey Analysis Assistant）API

AI-powered PLS-SEM diagnostic + optimization engine.

## 文件

| 文件 | 對象 | 內容 |
|---|---|---|
| [docs/使用者手冊.md](docs/使用者手冊.md) | 使用者、指導教授 | 使用流程、各功能、成果下載、常見問題 |
| [docs/技術架構.md](docs/技術架構.md) | 開發者、審查者 | 系統與部署架構、請求流程、LLM 工具、統計方法與公式、判準、匯出、資料庫、API |
| [docs/測試清單.md](docs/測試清單.md) | 測試者 | 最終功能測試清單（PDF 版：docs/Survey_Co-Pilot_測試清單.pdf） |

舊文件（含已停用的分頁版本說明與開發紀錄）移至 [docs/archive/](docs/archive/)，僅供參考。

## Quick Start (Windows 11 + Docker Desktop)

外在需求：
- Docker Desktop 已安裝並啟動
- 建議用 **Git Bash** 或 **PowerShell**（先不要用 CMD）

1) Clone / 進入專案資料夾
2) Build image + 啟動 container

```bash
docker compose up --build
```

3) OpenAPI / Swagger

- Swagger UI：http://localhost:8000/docs
- ReDoc：http://localhost:8000/redoc

4) Health

```bash
curl http://localhost:8000/health
```

5) 上傳資料（CSV）

```bash
curl -F "file=@/c/Users/Selina/path/to/data.csv" http://localhost:8000/upload
```

> Windows 絕對路徑在 curl 裡建議用 `/c/Users/...` 這種 Git Bash 格式。

6) Stop

```bash
docker compose down
```

## Environment

- `.env`：端口等設定
- `.env.example`：可攜帶的模板

## Data format

- 上傳支援 `.csv` 或 `.xlsx`。
- 首欄建議放 item 名稱，其餘 metadata 會被自動忽略。
- 在記憶體內的一個 session 內，`/upload` → `/analyze/...` 可連續呼叫。

```csv
TR1,TR2,TR3,PE1,PE2
3.2,2.8,3.1,4.0,3.9
2.9,3.0,2.7,3.8,4.1
```

## Session 與 construct_dict

`/upload` 會自動偵測構面；也可手動帶入：

```json
{
  "Trust": ["TR1","TR2","TR3"],
  "Performance": ["PE1","PE2"]
}
```

## APIs + Error codes

| 方法 | 路徑 | 說明 | 成功碼 | 常見錯誤 |
|------|------|------|--------|----------|
| GET | `/health` | 健康檢查 | 200 | - |
| POST | `/upload` | 上傳問卷 | 200 | 400 解析失敗 |
| POST | `/analyze/measurement` | 測量模型診斷 | 200 | 400 沒上傳資料 |
| POST | `/analyze/structural` | 結構模型診斷 | 200 | 400 沒上傳資料；500 分析失敗 |
| POST | `/analyze/efa` | EFA + PA | 200 | 400 沒上傳資料；500 R 錯誤 |
| POST | `/analyze/seminr` | PLS-SEM | 200 | 400 measurement/structural 為空；500 R 錯誤 |
| POST | `/analyze/llm-suggestions` | LLM 建議（可選 provider） | 200 | 400 沒上傳資料；500 外部 LLM 錯誤 |
| POST | `/optimize/measurement` | 測量模型最佳化 | 200 | 400 沒上傳資料 |
| POST | `/optimize/path` | 結構路徑最佳化 | 200 | 400 沒上傳資料 |
| POST | `/analyze/full` | 完整 pipeline | 200 | 400 沒上傳資料；500 分析失敗 |
| GET | `/session/info` | 目前 session | 200 | - |

### /analyze/llm-suggestions

```bash
# 本地 fallback（不用 provider）
curl -H 'x-api-key: NTUSTProject' \
  -H 'Content-Type: application/json' \
  -d '{"action":"optimize_items","target_items":["TR1","TR2"]}' \
  http://localhost:8000/analyze/llm-suggestions
```

```bash
# 接 OpenAI
curl -H 'x-api-key: NTUSTProject' \
  -H 'Content-Type: application/json' \
  -d '{"action":"optimize_items","provider":"openai","model":"gpt-4o-mini","api_key":"sk-...","target_items":["TR1","TR2"]}' \
  http://localhost:8000/analyze/llm-suggestions
```

```bash
# 接 Claude
curl -H 'x-api-key: NTUSTProject' \
  -H 'Content-Type: application/json' \
  -d '{"action":"optimize_items","provider":"anthropic","model":"claude-3-5-haiku-20241022","api_key":"sk-ant-...","target_items":["TR1","TR2"]}' \
  http://localhost:8000/analyze/llm-suggestions
```

| 參數 | 說明 |
|------|------|
| `provider` | `openai`、`anthropic`，省略則用後端 guardrailed fallback |
| `model` | 模型名稱，省略則用預設：`gpt-4o-mini` / `claude-3-5-haiku-20241022` |
| `api_key` | provider API key，也可透過 `LLM_API_KEY` 注入 |
| `temperature` | 建立 prompt 用，預設 `0.2` |
| `max_tokens` | 預設 `1200` |

## LLM Environment（建議用 `.env`）

```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=sk-...
```

- `provider` 只接受 `openai`、`anthropic`
- 若呼叫端未帶 `api_key`，後端會 fallback 成 guardrailed 建議，不會中斷
- Gemini 免費 API（OpenAI 相容端點）：`LLM_PROVIDER=openai`、`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`、`LLM_MODEL=gemini-3-flash-preview`
- `LLM_FALLBACK_MODELS`（選填，逗號分隔）：主模型回 429（頻率/額度上限）或 5xx（例如 Gemini 的「模型目前需求量過高」503）時，依序改用這些備用模型；同一輪工具呼叫之後會留在接手的模型上。僅 `openai` provider 路徑支援

### /analyze/efa

```json
{
  "par_suggest": null,
  "efa_factors": 2,
  "rmse": null,
  "loadings": {...},
  "item_assignments": {...}
}
```

### /analyze/seminr

```json
{
  "measurement_loadings": [...],
  "reliability": [...],
  "paths": [...],
  "r_squared": [...],
  "vif": [...],
  "error": {}
}
```

### 400 / 422 常見原因
- 尚未上傳資料
- `construct_dict` / `measurement` / `structural` 為空
- 題項名稱在 uploaded data 裡找不到
- 上傳檔案格式不支援或損毀

### 500 常見原因
- container 內缺少 R 套件：`psych`、`magrittr`、`seminr`
- R 版本/相依性與 image 不符

## Tests

```bash
python -m pytest -q
```

## Notes

- `/analyze/efa` 與 `/analyze/seminr` 需要在 container 內安裝 `Rscript`、
  `psych`、`magrittr`、`seminr`；若未安裝，api 通常會回 500。
- Stage 3 目前先不涵蓋在 Docker 範圍內。
- 建議不要把 `.env` 推上 repo；自己用 `.env.example` 建立。

## Production Hardening Checklist

Use this checklist before exposing the API beyond a trusted admin network.

- [ ] `APP_PASSWORD`: set it in `.env` -- every Streamlit page asks for it; without it anyone with the URL can use the system (and your LLM quota).
- [ ] `API_KEY`: set a strong shared key in `.env`; rotate periodically.
- [ ] `LLM_API_KEY`: store in a real secret manager instead of `.env` for production.
- [ ] Per-user isolation: require every client to send a distinct `x-session-id` (or an issued token) -- without one, all callers share the `default` session.
- [ ] `SESSION_TOKEN_TTL`: reduce from default `86400` to the minimum acceptable window.
- [ ] CORS: lock `allow_origins` from `*` to your frontend origin(s).
- [ ] TLS: terminate TLS at a reverse proxy (Nginx/Caddy/Traefik), not uvicorn.
- [ ] Persistence: mount `/app/data` to external storage in `docker-compose.yml`.
- [ ] Secrets: use Docker secrets, an external `.env`, or a vault for API/LLM keys.
- [ ] Observability: add request logging, structured JSON logs, and metrics.

## 後續優化討論（L6）

在完成既有統計分析與第一次 L4 優化後，可建立一個固定的討論快照，讓使用者以自然語言討論後續方案。LLM 僅解釋已保存的數值或呼叫既有優化器；不會修改統計計算、原始資料或正式問卷。

Streamlit 使用者可直接在「優化模擬器」頁面的「與 AI 繼續優化（L6）」區塊操作。後端 API 為：

- `POST /optimization-sessions`：保存基準與第一次建議。
- `POST /optimization-sessions/{id}/messages`：以固定快照和 LLM 對話。
- `POST /optimization-sessions/{id}/scenarios`、`POST /optimization-scenarios/{id}/simulate`：建立並模擬候選方案。

完整架構見 [docs/技術架構.md](docs/技術架構.md)。
