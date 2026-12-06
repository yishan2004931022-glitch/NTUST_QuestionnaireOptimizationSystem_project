# -*- coding: utf-8 -*-
"""Interface language for the 對話助手 page: 中文 (default) or English.

Strings stay where they are used, as tr("中文", "English"), so a label and
its translation are edited together. The choice lives in st.session_state
and in the URL (?lang=en), so a refresh keeps it. Pages that never set it
(the step-by-step pages, the 客服式助手) stay in Chinese.
"""
import streamlit as st

LANGS = {"zh": "中文", "en": "English"}


def lang() -> str:
    if "ui_lang" not in st.session_state:
        st.session_state["ui_lang"] = "en" if st.query_params.get("lang") == "en" else "zh"
    return st.session_state["ui_lang"]


def is_en() -> bool:
    return lang() == "en"


def set_lang(code: str) -> None:
    st.session_state["ui_lang"] = code if code in LANGS else "zh"
    if code == "en":
        st.query_params["lang"] = "en"
    elif "lang" in st.query_params:
        del st.query_params["lang"]


def tr(zh: str, en: str) -> str:
    return en if is_en() else zh


def sep() -> str:
    """List separator: 、 in Chinese, a comma in English."""
    return ", " if is_en() else "、"
