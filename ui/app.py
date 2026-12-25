import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Document Q&A", layout="wide")
st.title("Ask your documents")
mode = st.sidebar.selectbox(
    "Retrieval mode", ["hybrid", "hybrid_rerank", "dense", "bm25"]
)

if question := st.chat_input("Ask a question about the PDFs"):
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching"):
                response = httpx.post(
                    f"{API_URL}/ask",
                    json={"question": question, "mode": mode},
                    timeout=180,
                )
                response.raise_for_status()
        except httpx.HTTPError as error:
            st.error(f"Request failed: {error}")
            st.stop()
        data = response.json()
        st.markdown(data["answer"]["text"])
        for c in data["answer"]["citations"]:
            pages = ", ".join(map(str, c["pages"]))
            with st.expander(f"[{c['number']}] {c['source']}, page {pages}"):
                st.markdown(c["text"])
        st.caption(f"Retrieval: {data['timings_ms']['total']:.0f} ms")
