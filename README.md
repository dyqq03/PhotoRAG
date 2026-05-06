# PhotoRAG 摄影参数调节系统

PhotoRAG 是一个面向摄影参数调节的多模态 RAG 应用。用户可以输入拍摄场景，也可以上传照片，系统会结合摄影知识库、EXIF 信息、视觉模型分析和确定性摄影规则，给出光圈、快门、ISO、白平衡、对焦、曝光补偿等参数建议。

项目当前包含：

- `scripts/photorrag/`：核心 LangGraph RAG 流程。
- `scripts/backend/`：FastAPI 后端。
- `scripts/front-end/`：Streamlit 前端。
- `scripts/data_processing/ingest_to_milvus.py`：将知识库导入 Milvus。
- `photography_knowledge_main.jsonl`：核心摄影知识库。
- `photography_knowledge_auxiliary.jsonl`：辅助摄影知识库。

## 功能

- 文本摄影问题分析。
- 图片上传、EXIF 解析和图文联合分析。
- OpenAI-compatible 文本模型、Embedding 模型和视觉模型接入。
- Milvus dense retrieval + 本地 BM25 sparse retrieval 混合检索。
- 基于规则引擎的摄影参数硬约束、自检和冲突提醒。
- 多轮追问，支持轻量增量回答。
- SQLite 本地保存历史记录、追问和用户反馈。
- Streamlit 页面展示参数建议、当前照片诊断、EXIF、视觉分析、规则引擎、检索证据和完整 JSON。

## 环境要求

- Python 3.10 或更高版本。
- 可用的 Milvus 服务。
- 可用的 OpenAI-compatible LLM / Embedding API。
- 如果需要图片视觉分析，还需要 OpenAI-compatible 视觉模型 API。

## 安装依赖

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 配置环境变量

复制示例配置：

```powershell
Copy-Item .env.example .env
```

然后编辑 `.env`，至少配置：

```text
LLM_API_KEY=你的文本模型 Key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

EMBEDDING_API_KEY=你的 Embedding Key
EMBEDDING_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_MODEL=text-embedding-v4

MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_COLLECTION=photography_knowledge
```

如果要启用图片视觉分析：

```text
PHOTORAG_ENABLE_VISION=true
VISION_API_KEY=你的视觉模型 Key
VISION_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
VISION_MODEL=qwen-vl-plus
```

本项目直接读取系统环境变量，不会自动加载 `.env`。本地调试时，可以在 PowerShell 中临时加载：

```powershell
Get-Content .env | Where-Object { $_ -match '^[^#].+=' } | ForEach-Object {
  $name, $value = $_ -split '=', 2
  [Environment]::SetEnvironmentVariable($name.Trim(), $value.Trim(), 'Process')
}
```

Docker 部署时，建议通过 `env_file: .env` 注入环境变量。

## 初始化 Milvus 知识库

首次部署时，需要把项目自带的两份知识库导入 Milvus：

```powershell
python .\scripts\data_processing\ingest_to_milvus.py --drop-existing --run-search-test
```

Linux / macOS：

```bash
python scripts/data_processing/ingest_to_milvus.py --drop-existing --run-search-test
```

说明：

- `--drop-existing` 会删除同名 collection 并重建，只建议首次初始化或重新导入时使用。
- 默认读取 `photography_knowledge_main.jsonl` 和 `photography_knowledge_auxiliary.jsonl`。
- 默认写入 collection：`photography_knowledge`。
- 入库完成后会生成 `data/milvus_ingest_report.json`，该文件是运行产物，不需要打进镜像。

## 启动后端

```powershell
python -m uvicorn scripts.backend.main:app --host 0.0.0.0 --port 8000
```

启动后可以访问：

```text
http://127.0.0.1:8000/health
http://127.0.0.1:8000/docs
```

主要 API：

| 方法 | 路径 | 说明 |
|---|---|---|
| `POST` | `/api/analyze/text` | 文本摄影问题分析 |
| `POST` | `/api/analyze/image` | 图片或图文联合分析 |
| `POST` | `/api/followup` | 基于上次结果继续追问 |
| `POST` | `/api/feedback` | 提交评分和反馈 |
| `GET` | `/api/history` | 查看历史记录 |
| `GET` | `/api/history/{session_id}` | 查看单个历史会话 |
| `DELETE` | `/api/history/{session_id}` | 删除历史会话 |

## 启动前端

保持后端运行，然后打开新的终端：

```powershell
python -m streamlit run .\scripts\front-end\streamlit_app.py
```

默认访问：

```text
http://localhost:8501
```

页面左侧可以配置后端地址，默认读取：

```text
PHOTORAG_API_BASE_URL=http://127.0.0.1:8000
```

部署到服务器后，建议使用 Nginx 或 Caddy 做 HTTPS 反向代理，把用户访问入口指向 Streamlit 前端，同时把 `/api/*` 转发到 FastAPI 后端。

## 使用方式

部署完成后，普通用户只需要访问前端页面：

1. 输入摄影场景，例如“晚上街边拍人像，背景有霓虹灯，想要背景虚化和电影感，怎么调参数？”
2. 可选上传一张照片。
3. 点击生成参数建议。
4. 查看参数建议、当前照片诊断、EXIF、视觉分析、规则引擎和检索证据。
5. 可以继续追问，例如“我用 50mm f/1.8，手持拍，快门应该多少？”
6. 可以提交评分和反馈。

如果只想命令行测试核心流程：

```powershell
python .\scripts\photorrag\run_text_rag.py --question "晚上街边拍人像，背景有霓虹灯，想要背景虚化和电影感，怎么调参数？"
```

## Docker 部署建议

Docker 镜像应包含：

- `scripts/`
- `requirements.txt`
- `photography_knowledge_main.jsonl`
- `photography_knowledge_auxiliary.jsonl`

不要把以下运行时数据打进镜像。它们不是部署前必须准备好的文件，而是应用运行后会自动生成的数据：

- `.env`
- `data/photorrag_app.sqlite3`
- `data/uploaded_images/`
- `data/milvus_ingest_report.json`
- Milvus volume 数据

推荐的容器结构：

```text
Streamlit 前端容器
FastAPI 后端容器
Milvus standalone / 外部 Milvus 服务
SQLite 和上传图片挂载到 data volume
```

如果用 Docker Compose，建议：

- 后端和前端都使用 `env_file: .env`。
- 后端挂载 `./data:/app/data`，用于保存 SQLite、上传图片和入库报告。第一次启动时这个目录可以是空的，程序会自动创建 SQLite 数据库和上传目录。
- Milvus、etcd、MinIO 使用独立 volume 持久化。
- 不要使用 `docker compose down -v` 删除生产数据卷。

## 数据说明

项目自带两份最终知识库：

- `photography_knowledge_main.jsonl`：核心知识块，适合优先召回。
- `photography_knowledge_auxiliary.jsonl`：辅助规则，用于补充细粒度参数知识。

部署者需要在自己的 Milvus 中运行一次入库脚本。向量库数据不随代码仓库分发，也不应该打进 Docker 镜像。

## 常见问题

**1. 图片上传后没有视觉分析？**

检查：

- `PHOTORAG_ENABLE_VISION=true`
- `VISION_API_KEY` 是否配置。
- `VISION_BASE_URL` 和 `VISION_MODEL` 是否正确。

如果视觉模型不可用，系统仍会继续读取 EXIF，并基于文本、EXIF、RAG 和规则引擎给出建议。

**2. 提示无法连接 Milvus？**

检查：

- Milvus 是否已启动。
- `MILVUS_HOST` 和 `MILVUS_PORT` 是否正确。
- Docker 内部访问时，`MILVUS_HOST` 应该写服务名，例如 `milvus-standalone`，不要写 `127.0.0.1`。

**3. 没有检索证据或答案质量很差？**

先确认是否已经运行入库脚本，并检查 collection 名称是否与 `MILVUS_COLLECTION` 一致。

**4. SQLite 数据在哪里？**

默认位置是：

```text
data/photorrag_app.sqlite3
```

可以通过环境变量修改：

```text
PHOTORAG_SQLITE_PATH=/app/data/photorrag_app.sqlite3
```

生产部署时请把 `data/` 目录挂载到宿主机或持久化 volume。

