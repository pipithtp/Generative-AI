import sys
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent / "ai_backend"))
from pydantic import ValidationError
from src.models.requests import ChatRequest, Message, RAGRequest, EmbedRequest

print("=== 19.4 Request/Response Models (Pydantic Validation) ===")
valid = ChatRequest(messages=[Message(role="user", content="Halo Ollama!")])
print("1. Valid ChatRequest :", valid.model_dump())

try:
    ChatRequest(messages=[Message(role="user", content="Hi")], model="gpt-9000")
except ValidationError as e:
    print("2. Invalid Model Caught:", e.errors()[0]["msg"])
