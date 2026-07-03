import requests  # 用于从 Streamlit 前端调用 FastAPI 后端
import streamlit as st  # Streamlit 用于快速构建前端页面


BACKEND_URL = "http://127.0.0.1:8010/api/v1/travel/chat"  # 后端旅行规划接口地址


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

    planning_mode = st.selectbox(
        "规划模式",
        options=["quick", "standard", "deep"],
        index=1,
        format_func=lambda value: {
            "quick": "快速规划",
            "standard": "标准规划",
            "deep": "深度规划",
        }.get(value, value),
        help="后端会根据规划模式映射 RAG top_k、预算检查和交通建议策略。",
    )  # 规划模式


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
            "planning_mode": planning_mode,  # 规划模式
            "previous_state": {},  # 当前阶段还没有多轮状态
            "extra_inputs": {},  # 前端结构化输入，后续可从表单收集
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
                planning_progress = result.get("data", {}).get("planning_progress", [])

                if planning_progress:
                    st.json(planning_progress)
                else:
                    st.info("当前没有可展示的任务执行进度。")

            with tab_sources:
                st.subheader("RAG 引用来源")
                references = result.get("data", {}).get("reference_summaries", [])

                if references:
                    st.json(references)
                else:
                    st.info("当前没有可展示的参考依据。")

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
