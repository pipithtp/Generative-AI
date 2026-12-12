import asyncio
import time
import streamlit as st
from openai import AsyncOpenAI

st.set_page_config(page_title="Model Comparison (Ollama)", page_icon="⚖️", layout="wide")
st.title("⚖️ Side-by-Side Local Model Comparison")


@st.cache_resource
def get_async_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url="http://localhost:11434/v1",
        api_key="ollama",
    )


async def query_model(client: AsyncOpenAI, model: str, prompt: str, temperature: float) -> dict:
    start = time.perf_counter()
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=1024,
        )
        latency = time.perf_counter() - start
        content = resp.choices[0].message.content or ""
        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else len(content.split())
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)

        return {
            "model": model,
            "content": content,
            "latency": round(latency, 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "error": None,
        }
    except Exception as e:
        return {
            "model": model,
            "content": "",
            "latency": round(time.perf_counter() - start, 2),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "error": str(e),
        }


async def run_parallel(model_a: str, model_b: str, prompt: str, temperature: float) -> tuple[dict, dict]:
    client = get_async_client()
    res_a, res_b = await asyncio.gather(
        query_model(client, model_a, prompt, temperature),
        query_model(client, model_b, prompt, temperature),
    )
    return res_a, res_b


# ── Sidebar & Inputs ──────────────────────────────────────────────────────────
available_models = ["llama3.2:3b", "qwen2.5:3b", "llama3.1:latest"]

with st.sidebar:
    st.header("Comparison Settings")
    model_a = st.selectbox("Model A (Left)", available_models, index=0)
    model_b = st.selectbox("Model B (Right)", available_models, index=1)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, step=0.05)

prompt = st.text_area(
    "Enter your prompt to compare both models simultaneously:",
    placeholder="Contoh: Jelaskan perbedaan RAG dan Fine-Tuning dalam 3 poin singkat.",
    height=100,
)

if st.button("Compare Models", type="primary") and prompt.strip():
    with st.spinner(f"Running {model_a} and {model_b} simultaneously via asyncio.gather..."):
        res_a, res_b = asyncio.run(run_parallel(model_a, model_b, prompt, temperature))

    col_left, col_right = st.columns(2)

    for col, res in [(col_left, res_a), (col_right, res_b)]:
        with col:
            st.subheader(f"🤖 {res['model']}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Latency", f"{res['latency']} s")
            m2.metric("Output Tokens", res["completion_tokens"])
            m3.metric("Total Tokens", res["total_tokens"])
            st.divider()
            if res["error"]:
                st.error(f"Error: {res['error']}")
            else:
                st.markdown(res["content"])