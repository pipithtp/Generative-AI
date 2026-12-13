import os
import pathlib
from dotenv import load_dotenv

BASE_DIR = pathlib.Path(__file__).resolve().parent
ENV_EXAMPLE = BASE_DIR / ".env.example"


def ensure_sample_env() -> None:
    if not ENV_EXAMPLE.exists():
        ENV_EXAMPLE.write_text(
            "OLLAMA_BASE_URL=http://localhost:11434/v1" + chr(10)
            + "DEMO_MODEL_KEY=local-demo-key-12345" + chr(10),
            encoding="utf-8",
        )


def get_api_key(provider: str) -> str:
    """Retrieve an API key from the environment safely."""
    key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
        "demo": "DEMO_MODEL_KEY",
    }
    env_var = key_map.get(provider.lower())
    if not env_var:
        raise ValueError(f"Unknown provider: {provider}")
    key = os.getenv(env_var)
    if not key:
        raise EnvironmentError(f"{env_var} is not set. Add it to your .env file.")
    return key


if __name__ == "__main__":
    print("=== 4.3 Environment Variables and Secrets ===")
    ensure_sample_env()
    load_dotenv(ENV_EXAMPLE)
    print("Loaded DEMO_MODEL_KEY:", get_api_key("demo"))

    try:
        get_api_key("anthropic")
    except EnvironmentError as err:
        print("Safety check caught missing key:", err)
