import requests  # 用于从 Streamlit 前端调用 FastAPI 后端
import streamlit as st  # Streamlit 用于快速构建前端页面


BACKEND_URL = "http://127.0.0.1:8010/travel/chat"  # 后端旅行规划接口地址


st.set_page_config(
    page_title="TravelPilot-Agent",  # 浏览器页面标题
    page_icon="🧭",  # 页面图标
    layout="wide",  # 宽屏布局
)

st.title("🧭 TravelPilot-Agent")
st.caption("基于 RAG 与多级路由 Agent 的智能旅行规划助手")


with st.sidebar:
    st.header("参数设置")

    session_id = st.text_input(
        "会话 ID",
        value="session_001",
        help="后续用于多轮对话和人机干预状态恢复",
    )  # 会话 ID

    top_k = st.slider(
        "RAG top_k",
        min_value=1,
        max_value=10,
        value=5,
        help="后续用于控制知识库检索返回多少条资料",
    )  # RAG 检索数量


message = st.text_area(
    "请输入你的旅行需求",
    value="我和女朋友去杭州玩 3 天，预算 3000，喜欢自然风景和美食，想轻松一点。",
    height=140,
)  # 用户旅行需求


send_button = st.button("发送给 TravelPilot", type="primary")  # 发送按钮


if send_button:
    if not message.strip():
        st.warning("请先输入旅行需求。")
    else:
        request_payload = {
            "message": message,  # 用户本轮输入
            "session_id": session_id,  # 会话 ID
            "previous_state": {},  # 当前阶段还没有多轮状态
            "top_k": top_k,  # RAG 检索数量
        }

        try:
            response = requests.post(
                BACKEND_URL,
                json=request_payload,
                timeout=30,
            )  # 调用 FastAPI 后端

            response.raise_for_status()  # 如果 HTTP 状态码不是 2xx，会抛出异常

            result = response.json()  # 后端返回的 JSON 数据

            tab_answer, tab_process, tab_sources, tab_budget, tab_raw = st.tabs(
                ["最终行程", "执行过程", "引用来源", "预算分析", "原始数据"]
            )

            with tab_answer:
                st.subheader("最终回答")
                st.write(result.get("answer", ""))

            with tab_process:
                st.subheader("工具调用轨迹")
                tool_calls = result.get("tool_calls", [])  # 工具调用轨迹列表

                if tool_calls:
                    st.json(tool_calls)
                else:
                    st.info("当前阶段还没有接入工具调用，后续会在这里展示 Agent 执行过程。")

            with tab_sources:
                st.subheader("RAG 引用来源")
                sources = result.get("sources", [])  # RAG 引用来源列表

                if sources:
                    st.json(sources)
                else:
                    st.info("当前阶段还没有接入 RAG，后续会在这里展示知识库引用来源。")

            with tab_budget:
                st.subheader("预算分析")
                budget_result = result.get("data", {}).get("budget_result", {})  # 预算分析结果

                if budget_result:
                    st.json(budget_result)
                else:
                    st.info("当前阶段还没有接入预算估算工具。")

            with tab_raw:
                st.subheader("原始响应数据")
                st.json(result)

        except requests.exceptions.ConnectionError:
            st.error("无法连接后端服务。请确认已经执行：uvicorn backend.main:app --reload --port 8010")

        except requests.exceptions.Timeout:
            st.error("请求超时。后续接入大模型后，如果响应较慢，可以适当增加 timeout。")

        except requests.exceptions.RequestException as error:
            st.error(f"请求后端失败：{error}")
