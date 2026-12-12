import json
import streamlit as st
from utils.clients import get_ollama_client
from components.sidebar import render_sidebar

st.set_page_config(page_title="RAG Evaluation", page_icon="🧪", layout="centered")
st.title("🧪 Faithfulness Evaluator (LLM-as-a-Judge)")

client = get_ollama_client()
model, _, _ = render_sidebar()

context = st.text_area("Retrieved Context", height=140, value="ChromaDB digunakan sebagai vector store lokal dengan model embedding nomic-embed-text.")
question = st.text_input("Question", value="Model embedding apa yang dipakai?")
answer = st.text_area("Generated Answer", height=100, value="Repositori ini menggunakan nomic-embed-text untuk embedding.")

if st.button("Evaluate Faithfulness"):
    with st.spinner("Evaluating with local LLM..."):
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": 'Rate whether the Answer is strictly supported by the Context. Return JSON: {"score": 0.0-1.0, "verdict": "FAITHFUL|HALLUCINATED", "reason": "string"}',
                },
                {
                    "role": "user",
                    "content": f"Context: {context}\nQuestion: {question}\nAnswer: {answer}",
                },
            ],
        )
        result = json.loads(resp.choices[0].message.content)
        st.json(result)