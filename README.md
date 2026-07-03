# TravelPilot-Agent

TravelPilot-Agent 是一个面向自由行场景的智能旅行规划 Agent。项目基于 FastAPI、LangGraph、RAG、本地旅行知识库和 Vue3 前端，将用户的自然语言旅行需求拆解为可执行任务，并生成景点、美食、交通、预算和分日行程建议。

## 项目简介

传统旅行规划通常需要用户在攻略、地图、交通、预算和美食信息之间反复切换。TravelPilot-Agent 尝试把这个过程封装成一个可追踪、可调试、可多轮调整的 Agent 工作流：

1. 用户输入旅行需求，例如目的地、天数、人数、预算和偏好。
2. 后端解析关键信息，识别用户意图。
3. Agent 根据意图拆解任务，调用 RAG、景点推荐、美食推荐、交通建议、预算估算和行程生成等工具。
4. 如果信息不足或预算冲突，系统会向用户追问或给出可选调整方向。
5. 前端展示最终回答、结构化行程、预算结果、参考资料和调试追踪信息。

> 当前项目定位是 AI Agent 学习与展示项目，不直接替代真实旅行平台。实时票价、酒店库存、天气、开放时间等信息仍需用户出行前再次确认。

## 核心功能

- **旅行需求解析**：从自然语言中提取目的地、出发地、天数、人数、预算、偏好和约束。
- **意图识别与任务拆解**：支持完整旅行规划、行程修改、旅行问答、预算检查、美食推荐、交通建议和普通咨询。
- **LangGraph Agent 工作流**：使用状态流转方式组织解析、路由、检索、工具执行、冲突检查和最终回答生成。
- **本地 RAG 检索**：基于 `data/travel` 下的 Markdown 旅行知识库，支持向量检索与关键词兜底。
- **受控工具调用**：将景点、美食、交通、预算、行程生成和行程优化封装为独立工具，由任务队列按规则执行。
- **预算冲突追问**：当预算估算超过用户预算时，系统会进入人机确认流程，提示用户选择压缩预算、降低强度或接受超预算。
- **多轮状态恢复**：前端可将 `state_snapshot` 带回后端，支持继续修改上一轮行程。
- **调试与评测**：提供 `trace_id`、`node_logs`、`tool_calls`、RAG 诊断和本地评测脚本，便于问题定位。
- **前端界面**：提供 Vue3 + Vite 前端，用于展示对话、行程、预算、参考资料和调试信息。
- **Docker 本地部署**：支持通过 Docker Compose 启动前后端服务。

## 技术栈

### 后端

- Python
- FastAPI
- Pydantic
- LangGraph
- OpenAI-compatible LLM Client
- ChromaDB
- Markdown 本地知识库

### 前端

- Vue3
- Vite
- Axios
- ECharts

### 工程化与调试

- Docker / Docker Compose
- Streamlit 调试前端
- 本地评测脚本
- API 契约测试
- Trace 日志与调试开关

## 整体架构

```text
用户输入
  ↓
Vue3 前端 / API Client
  ↓
FastAPI /api/v1/travel/chat
  ↓
create_initial_state()
  ↓
LangGraph Agent Workflow
  ↓
解析需求 → 意图路由 → 信息检查 → 任务拆解
  ↓
RAG 检索 / 景点推荐 / 美食推荐 / 交通建议 / 预算估算 / 行程生成
  ↓
预算冲突检查 / 人机确认
  ↓
最终回答生成
  ↓
结构化响应 + state_snapshot + trace_id
```

核心工作流位于 `backend/travel_graph.py`，状态结构定义在 `backend/travel_state.py`。

## Agent 工作流

当前 LangGraph 流程如下：

```text
parse_user_request_node
  ↓
route_primary_intent_node
  ↓
check_required_info_node
  ↓
是否需要用户补充信息？
  ├── 是 → build_response_node → END
  └── 否
        ↓
        detect_task_list_node
        ↓
        retrieve_context_node
        ↓
        execute_task_list_node
        ↓
        check_plan_conflict_node
        ↓
        final_answer_node
        ↓
        build_response_node
        ↓
        END
```

### State 设计

`TravelAgentState` 是整个 Agent 流程中的共享状态，主要包含：

- 请求基础信息：`message`、`session_id`、`trace_id`
- 旅行事实：`destination`、`departure_city`、`days`、`travelers`、`budget`
- 偏好约束：`preferences`、`constraints`、`missing_fields`
- 路由任务：`primary_intent`、`task_list`
- 工具结果：`rag_context`、`candidate_attractions`、`candidate_foods`、`transport_result`、`budget_result`、`itinerary`
- 人机交互：`need_human_input`、`human_question`、`human_options`、`state_snapshot`
- 调试信息：`tool_calls`、`node_logs`、`error`

## 快速开始

### 1. 克隆项目

```bash
git clone <your-repo-url>
cd TravelPilot-Agent
```

### 2. 创建 Python 环境

```bash
python -m venv .venv
```

macOS / Linux：

```bash
source .venv/bin/activate
```

Windows：

```bash
.venv\Scripts\activate
```

### 3. 安装后端依赖

```bash
pip install -r requirements.txt
```

### 4. 配置环境变量

复制 `.env.example` 为 `.env`：

```bash
cp .env.example .env
```

填写大模型配置：

```env
LLM_API_KEY=你的通义千问或 OpenAI-compatible API Key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL_NAME=qwen-plus
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=1
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=1200
```

如果不配置 LLM，项目会走规则兜底链路，适合本地调试和离线。

### 5. 启动后端

```bash
uvicorn backend.main:app --reload --port 8010
```

健康检查：

```bash
curl http://127.0.0.1:8010/api/v1/health
```

### 6. 启动前端

```bash
cd frontend
npm install
npm run dev
```

访问：

```text
http://127.0.0.1:5173
```

## API 示例

### 健康检查

```http
GET /api/v1/health
```

### 旅行规划接口

```http
POST /api/v1/travel/chat
```

请求示例：

```bash
curl -X POST http://127.0.0.1:8010/api/v1/travel/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "我和女朋友从上海去杭州玩 3 天，预算 3000，喜欢自然风景和美食，想轻松一点",
    "session_id": "session_001",
    "planning_mode": "standard",
    "previous_state": {},
    "extra_inputs": {},
    "include_debug": false
  }'
```

响应会返回：

- `answer`：面向用户的自然语言回答
- `data`：前端展示用结构化数据
- `primary_intent`：识别出的主意图
- `task_list`：本轮任务拆解结果
- `need_human_input`：是否需要用户补充或确认
- `state_snapshot`：下一轮继续规划时需要带回的状态
- `trace_id`：本轮请求追踪 ID
- `debug`：可选调试信息，仅 `include_debug=true` 时返回

## RAG 知识库

本地旅行知识库位于：

```text
data/travel/
```

当前按目的地、预算、美食和交通等主题组织 Markdown 资料，例如：

```text
data/travel/destinations/
data/travel/foods/
data/travel/budget/
data/travel/transport/
```

查看索引状态：

```bash
python -m backend.rag.build_index --status
```

构建或重建 Chroma 索引：

```bash
python -m backend.rag.build_index --force
```

执行一次检索测试：

```bash
python -m backend.rag.build_index --query "杭州 西湖 美食" --top-k 3
```

## 本地评测

项目提供了几个轻量评测脚本，用于验证 Agent 主流程、RAG 检索和 API 契约。

```bash
python -m eval.eval_travel_agent --json
python -m eval.eval_rag --json
python -m eval.eval_api_contract --json
```

前端构建检查：

```bash
cd frontend
npm run build
```

推荐在提交代码前执行：

```bash
python -m py_compile $(find backend eval -name '*.py' | sort)
python -m eval.eval_rag --json
python -m eval.eval_travel_agent --json
python -m eval.eval_api_contract --json
cd frontend && npm run build
```

## Docker 本地部署

项目支持 Docker Compose 本地部署。

```bash
docker compose up --build
```

访问前端：

```text
http://localhost:8080
```

健康检查：

```bash
curl http://localhost:8080/api/v1/health
```

在后端容器中查看或构建 RAG 索引：

```bash
docker compose exec backend python -m backend.rag.build_index --status
docker compose exec backend python -m backend.rag.build_index --force
```

## 项目结构

```text
TravelPilot-Agent/
├── backend/
│   ├── main.py                # FastAPI 入口
│   ├── travel_graph.py        # LangGraph Agent 工作流
│   ├── travel_state.py        # TravelAgentState 状态定义
│   ├── travel_tools.py        # 旅行规划工具层
│   ├── llm_client.py          # OpenAI-compatible LLM 客户端
│   ├── schemas.py             # API 请求/响应结构
│   ├── tracing.py             # trace_id 与节点日志
│   ├── prompts/               # Prompt 模板
│   └── rag/                   # RAG 文档加载、检索与向量库
├── data/
│   └── travel/                # 本地旅行 Markdown 知识库
├── eval/                      # 本地评测与 API 契约测试
├── frontend/                  # Vue3 + Vite 前端
├── docs/                      # API、工作流、测试、部署等文档
├── Dockerfile.backend
├── Dockerfile.frontend
├── docker-compose.yml
├── requirements.txt
└── README.md
```


