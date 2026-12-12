import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA_BASE_URL: str = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY: str = os.environ.get("OLLAMA_API_KEY", "ollama")
DEFAULT_CHAT_MODEL: str = os.environ.get("DEFAULT_CHAT_MODEL", "qwen2.5:3b")
DEFAULT_EMBED_MODEL: str = os.environ.get("DEFAULT_EMBED_MODEL", "nomic-embed-text:latest")

ALLOWED_CHAT_MODELS: set[str] = {
    "qwen2.5:3b",
    "llama3.2:3b",
    "llama3.1:latest",
}

VALID_API_KEYS: set[str] = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
ALLOWED_ORIGINS: list[str] = os.environ.get("ALLOWED_ORIGINS", "*").split(",")
APP_VERSION: str = os.environ.get("APP_VERSION", "1.0.0")
SQLITE_DB_PATH: str = str(DATA_DIR / "interactions.db")