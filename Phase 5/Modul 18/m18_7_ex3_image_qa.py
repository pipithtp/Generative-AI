import base64
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="Image Q&A (Vision)", page_icon="🖼️", layout="centered")
st.title("🖼️ Local Image Q&A (Base64 + Streaming)")


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")


client = get_client()

with st.sidebar:
    st.header("Vision Settings")
    vision_model = st.selectbox(
        "Vision Model (Ollama)",
        ["llava:latest", "llama3.2-vision:latest", "qwen2.5vl:3b"],
    )
    st.info(
        "Pastikan model vision sudah diunduh di Ollama, misalnya:\n"
        "`ollama pull llava:latest`"
    )

uploaded_img = st.file_uploader("Upload an image (PNG or JPG)", type=["png", "jpg", "jpeg"])

if uploaded_img is not None:
    st.image(uploaded_img, caption=uploaded_img.name, use_container_width=True)

    # Encode gambar ke base64
    img_bytes = uploaded_img.getvalue()
    b64_str = base64.b64encode(img_bytes).decode("utf-8")
    mime_type = uploaded_img.type or "image/png"
    data_url = f"data:{mime_type};base64,{b64_str}"

    question = st.text_input(
        "Ask a question about this image:",
        placeholder="Contoh: Jelaskan objek apa saja yang terlihat pada gambar ini?",
    )

    if st.button("Ask Vision Model", type="primary") and question.strip():
        st.subheader("Answer")
        try:
            def stream_vision():
                stream = client.chat.completions.create(
                    model=vision_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": question},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        }
                    ],
                    max_tokens=1024,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta

            st.write_stream(stream_vision())
        except Exception as e:
            st.error(
                f"Gagal memanggil model `{vision_model}`: {e}\n\n"
                f"Jalankan `ollama pull {vision_model}` di terminal terlebih dahulu."
            )