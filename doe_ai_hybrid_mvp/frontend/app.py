import streamlit as st
import requests

st.title("DOE AI Hybrid Assistant MVP")

API_URL = "http://localhost:8000/ask"

user_question = st.text_input("Ask a question about DOE procedures:")

if st.button("Submit") and user_question:
    with st.spinner("Generating answer..."):
        response = requests.post(API_URL, json={"question": user_question})
        if response.status_code == 200:
            data = response.json()
            st.subheader(f"Answer (Mode: {data['mode']})")
            st.write(data["response"])
            if data["context"]:
                st.subheader("Retrieved Sources:")
                for c in data["context"]:
                    st.write("-", c[:200], "...")
        else:
            st.error("Error: Could not get response from backend.")
