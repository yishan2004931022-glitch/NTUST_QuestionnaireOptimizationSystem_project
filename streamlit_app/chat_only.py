# -*- coding: utf-8 -*-
"""Survey Analysis Assistant, chat assistant only -- the deployment given to users.

Run `streamlit run chat_only.py` instead of app.py: st.navigation with a
single page turns off Streamlit's automatic pages/ discovery, so the
step-by-step pages (上傳, 資料品質, ..., 客服式助手) are neither listed nor
reachable by URL. The chat page itself is the same file app.py serves.
"""
import streamlit as st

st.navigation([st.Page("pages/1_對話助手.py", title="對話助手", icon="🗨️", default=True)], position="hidden").run()
