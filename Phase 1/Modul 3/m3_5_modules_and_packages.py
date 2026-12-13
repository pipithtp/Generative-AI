import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from m3_1_classes_and_objects import ConversationHistory
from m3_4_dataclasses import LLMConfig


class SimpleChatSession:
    """Combines LLMConfig and ConversationHistory from separate modules."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.history = ConversationHistory(
            max_turns=5, system_prompt=config.system_prompt or ""
        )

    def send(self, user_text: str) -> dict:
        self.history.add("user", user_text)
        reply = f"[{self.config.model} | temp={self.config.temperature}] Echo: {user_text}"
        self.history.add("assistant", reply)
        return {"config": self.config.as_dict, "messages": self.history.to_api_payload()}


if __name__ == "__main__":
    print("=== 3.5 Modules and Packages ===")
    cfg = LLMConfig(model="llama3.2:3b", temperature=0.2, system_prompt="Be helpful.")
    session = SimpleChatSession(cfg)
    payload = session.send("How do Python packages work?")
    print("Session state  :", session.history)
    print("Combined payload:", payload)
