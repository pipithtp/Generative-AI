from abc import ABC, abstractmethod


class BaseLLMClient(ABC):
    """Abstract base class for LLM provider clients."""

    def __init__(self, api_key: str, model: str):
        self.api_key = api_key
        self.model = model

    @abstractmethod
    def complete(self, messages: list[dict], **kwargs) -> str:
        """Send messages and return the assistant's reply."""

    def count_words(self, text: str) -> int:
        """Shared utility - word count estimate."""
        return len(text.split())


class MockAnthropicClient(BaseLLMClient):
    """Simulates an Anthropic API client for testing."""

    def complete(self, messages: list[dict], **kwargs) -> str:
        last_user = next(
            m["content"] for m in reversed(messages) if m["role"] == "user"
        )
        return f"[Mock Anthropic - {self.model}] Echo: {last_user}"


class MockOpenAIClient(BaseLLMClient):
    """Simulates an OpenAI API client for testing."""

    def complete(self, messages: list[dict], **kwargs) -> str:
        return f"[Mock OpenAI - {self.model}] Received {len(messages)} message(s)."


if __name__ == "__main__":
    print("=== 3.2 Inheritance & Polymorphism ===")
    clients: list[BaseLLMClient] = [
        MockAnthropicClient("key-ant", "claude-sonnet-4-5"),
        MockOpenAIClient("key-oai", "gpt-4o"),
    ]
    msgs = [{"role": "user", "content": "Hello AI!"}]
    for client in clients:
        reply = client.complete(msgs)
        print(f"{reply} (words={client.count_words(reply)})")
