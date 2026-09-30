# -*- coding: utf-8 -*-
"""
Sidebar AI assistant: a collapsible quick-question box in the sidebar.

Talks to the same /chat endpoint as 1_對話助手.py, through api_client's
post_json -- so it carries this tab's x-session-id (the backend's chat
history and uploaded data are keyed off it) and reads BACKEND_URL /
API_KEY from the environment instead of hardcoding them. Because both
share the backend session, what's asked here is part of the same
conversation the full 對話助手 page sees.
"""
import streamlit as st

from api_client import fix_cjk_bold, is_error, post_json

MESSAGES_KEY = "sidebar_assistant_messages"


def render_ai_assistant() -> None:
    st.session_state.setdefault(MESSAGES_KEY, [])

    with st.sidebar:
        st.divider()
        with st.expander("💬 🤖 AI 問卷優化助手", expanded=False):
            st.caption("快速提問用；完整功能（上傳、宣告、分析結果表格）請到「對話助手」頁面。")

            chat_container = st.container(height=320)
            with chat_container:
                if not st.session_state[MESSAGES_KEY]:
                    st.info("👋 嗨！我是 AI 助手，請問有關問卷分析的任何問題！")
                for msg in st.session_state[MESSAGES_KEY]:
                    with st.chat_message(msg["role"]):
                        st.write(fix_cjk_bold(msg["content"]))

            if user_input := st.chat_input("詢問有關問卷的問題...", key="sidebar_expander_chat_input"):
                st.session_state[MESSAGES_KEY].append({"role": "user", "content": user_input})
                with chat_container:
                    with st.chat_message("user"):
                        st.write(user_input)
                    with st.chat_message("assistant"):
                        with st.spinner("AI 思考中..."):
                            result = post_json("/chat", {"message": user_input}, timeout=300)
                        if is_error(result):
                            ai_reply = f"❌ {result.get('detail') or '後端回傳錯誤，請檢查伺服器狀態。'}"
                        else:
                            ai_reply = result.get("reply") or "（AI 沒有回覆內容）"
                        st.write(fix_cjk_bold(ai_reply))
                st.session_state[MESSAGES_KEY].append({"role": "assistant", "content": ai_reply})
                st.rerun()
