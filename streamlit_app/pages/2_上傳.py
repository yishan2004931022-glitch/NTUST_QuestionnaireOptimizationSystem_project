# -*- coding: utf-8 -*-
"""Upload questionnaire data, auto-detect constructs, and auto-declare when possible."""
import streamlit as st

from api_client import is_error, parse_line_dict, post_file, post_json, show_diagram, show_error

from api_client import require_login
st.set_page_config(page_title="上傳 | Survey Co-Pilot", page_icon="📤", layout="wide")
require_login()
st.title("📤 上傳問卷資料")

with st.expander("📋 檔案格式說明（第一次上傳請先看這裡）"):
    st.markdown(
        "**檔案格式**：CSV 或 Excel（.xlsx），每一列 = 一位受訪者，每一欄 = 一道題目或一個變數。\n\n"
        "⚠️ 任何一列只要有欄位是空白，那一整列會被自動排除，上傳後請確認筆數符合預期。"
    )
    st.markdown("---")
    st.markdown("**① 最低限度：欄位名稱用「字母 + 數字」**")
    st.code("TR1, TR2, TR3, PE1, PE2, PE3, ...", language=None)
    st.caption("系統會自動把開頭字母相同的欄位歸成同一個構面（TR1/TR2/TR3 → 構面「TR」）。可以跑全部分析，但 AI 討論題目時只能講代號。")

    st.markdown("**② 建議：欄位名稱改成「構面 - 完整題目」**")
    st.code("信任 - 我相信這個系統是可以信賴的。\n信任 - 這個系統不會誤導我。", language=None)
    st.caption("一樣會自動分組，但 AI 討論低負荷題項、建議刪改題目時，可以直接引用你寫的題目文字。")

    st.markdown("**③ 加分：Excel 檔多加一個「structural_model」工作表**")
    st.caption("兩欄，欄名固定要叫 `dependent`（依變數構面）跟 `independent`（自變數構面），一列一條路徑：")
    st.dataframe(
        {"dependent": ["態度", "態度", "使用意向"], "independent": ["信任", "效能期望", "態度"]},
        hide_index=True, width="stretch",
    )
    st.caption("上傳後系統會自動讀到這個工作表、直接建立好結構路徑宣告。只有 .xlsx 支援，CSV 不行。沒有附在同一個檔案裡的話，也可以用下面的補充上傳。")

    st.markdown("**其他可以加的欄位**")
    st.caption("性別、年齡、教育程度等人口統計欄位可以直接放（不用加數字），系統會自動判斷成「單一變數」而非構面，之後可以用在調節分析。")

uploaded = st.file_uploader("選擇 CSV 或 Excel 檔案", type=["csv", "xlsx"])
st.caption(
    "如果是 .xlsx，且檔案裡有另一個叫 `structural_model` 的工作表（欄位為 `dependent`／`independent`，"
    "一列一組依變數-自變數），上傳時會一併讀出結構路徑並自動宣告，不用另外輸入。"
)

structural_file = st.file_uploader(
    "沒有附在同一個檔案裡的話，可以另外上傳結構路徑檔（.txt，選填）：一行一個依變數，例如 `BI: TRU, PE`",
    type=["txt"], key="structural_file_uploader",
)

if uploaded is not None:
    if st.button("上傳並解析", type="primary"):
        with st.spinner("解析中..."):
            result = post_file("/upload", uploaded.name, uploaded.getvalue())
        if is_error(result):
            show_error(result)
        else:
            st.session_state["construct_dict"] = result["constructs"]
            if result.get("structural_model"):
                st.session_state["declared_structural_model"] = result["structural_model"]
            if result.get("declaration_id"):
                st.session_state["declaration_id"] = result["declaration_id"]
            st.success(result["message"])
            if result.get("auto_declared"):
                st.info(f"這份檔案同時有構面跟結構路徑，系統已經自動幫你建立宣告 #{result['declaration_id']}。")
            elif structural_file is not None:
                # Main file alone didn't carry a structural model (e.g. CSV,
                # or an .xlsx without a structural_model sheet) -- fall back
                # to the supplementary .txt file, parsed the same way as
                # everywhere else, and declare explicitly through the same
                # /declare endpoint the old L0 page used to call.
                structural_text = structural_file.read().decode("utf-8")
                parsed_structural = parse_line_dict(structural_text)
                if parsed_structural:
                    declared = post_json("/declare", {
                        "measurement_model": result["constructs"],
                        "structural_model": parsed_structural,
                    })
                    if is_error(declared):
                        show_error(declared)
                    else:
                        st.session_state["declared_structural_model"] = parsed_structural
                        st.session_state["declaration_id"] = declared["id"]
                        st.info(f"已用附加的結構路徑檔案建立宣告 #{declared['id']}。")

            col1, col2 = st.columns(2)
            col1.metric("樣本數", result["rows"])
            col2.metric("偵測到的構面數", len(result["constructs"]))

            st.subheader("自動偵測到的構面分組")
            st.caption("可以在後續頁面手動調整這個分組，這裡的分組不是最終定案。")
            for construct, items in result["constructs"].items():
                st.write(f"**{construct}**：{', '.join(items)}")

            if result.get("structural_model"):
                st.subheader("從檔案讀到的結構路徑")
                for dep, indeps in result["structural_model"].items():
                    st.write(f"**{dep}** ← {', '.join(indeps)}")

if "construct_dict" in st.session_state:
    st.divider()
    st.subheader("構面架構圖")
    declared_structural = st.session_state.get("declared_structural_model")
    if declared_structural:
        st.caption("包含從檔案讀到／已宣告的結構路徑。")
    else:
        st.caption("這裡只畫出目前已知的構面／題項，還沒有結構路徑（可以在檔案裡附 structural_model 工作表，或上面另外上傳結構路徑 .txt 檔）。")
    show_diagram(st.session_state["construct_dict"], declared_structural, key="diagram_upload")

    st.divider()
    st.subheader("目前 session 記得的構面分組")
    st.json(st.session_state["construct_dict"])
