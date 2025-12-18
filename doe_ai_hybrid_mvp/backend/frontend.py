# frontend.py
import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(page_title="DOE Procedural AI Assistant", layout="centered")

st.title("DOE Procedural AI Assistant (MVP Demo)")
st.caption("This assistant answers strictly from approved documents and FAQs.")

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("ask_form"):
    question = st.text_input("Ask a DOE procedural or training question:")
    submitted = st.form_submit_button("Ask")

    if submitted and question.strip():
        try:
            response = requests.post(
                BACKEND_URL,
                json={"question": question},
                timeout=60
            )

            if response.status_code == 200:
                data = response.json()
                st.session_state.history.append(data)
            else:
                st.error(f"Backend error: {response.status_code}")

        except Exception as e:
            st.error(f"Could not reach backend: {e}")

st.divider()

# Display conversation history
for item in reversed(st.session_state.history):
    mode = item.get("mode", "Unknown")
    answer = item.get("response", "")
    context = item.get("context", [])

    st.markdown(f"**Mode:** `{mode}`")
    st.markdown(f"**Answer:** {answer}")

    if context:
        with st.expander("Show retrieved context"):
            for i, c in enumerate(context, 1):
                st.markdown(f"**{i}.** {c[:800]}{'...' if len(c) > 800 else ''}")

    st.divider()
