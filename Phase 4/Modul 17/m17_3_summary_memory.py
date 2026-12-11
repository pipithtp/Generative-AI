from openai import OpenAI
from m17_2_window_memory import Message

# Arahkan client ke endpoint lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


class SummaryMemory:
    """
    Maintains a sliding window of recent messages plus a compressed
    summary of older context. When the window overflows, the oldest
    turns are summarised and appended to the running summary.
    """

    def __init__(self, max_recent_turns: int = 6, summary_model: str = "llama3.2:3b"):
        self.max_recent = max_recent_turns
        self.summary_model = summary_model
        self._recent: list[Message] = []
        self._summary: str = ""

    def add(self, role: str, content: str) -> None:
        self._recent.append(Message(role=role, content=content))
        if len(self._recent) > self.max_recent * 2:
            # Compress the oldest half
            to_compress = self._recent[:self.max_recent]
            self._recent = self._recent[self.max_recent:]
            self._summary = self._compress(to_compress)

    def _compress(self, messages: list[Message]) -> str:
        """Summarise a list of messages into a single paragraph."""
        formatted = "\n".join(
            f"{m.role.upper()}: {m.content}" for m in messages
        )
        prev_section = f"Previous summary: {self._summary}\n\n" if self._summary else ""
        new_summary_prompt = f"""Summarise this conversation segment concisely (2-3 sentences).
Preserve key facts, decisions, and user preferences. Omit pleasantries.

{prev_section}Conversation segment:
{formatted}"""

        response = ollama_client.chat.completions.create(
            model=self.summary_model,
            max_tokens=256,
            temperature=0.2,
            messages=[{"role": "user", "content": new_summary_prompt}],
        )
        return response.choices[0].message.content.strip()

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        """Build API message list with summary prepended to system."""
        result = []
        effective_system = system_prompt
        if self._summary:
            effective_system += f"\n\nConversation summary so far:\n{self._summary}"
        if effective_system:
            result.append({"role": "system", "content": effective_system.strip()})

        result.extend(
            {"role": m.role, "content": m.content} for m in self._recent
        )
        return result

    def stats(self) -> dict:
        return {
            "recent_messages": len(self._recent),
            "summary_chars": len(self._summary),
            "has_summary": bool(self._summary),
        }


# ── Contoh pengujian Summary Memory lokal ─────────────────────────────────────
if __name__ == "__main__":
    # Set max_recent_turns=2 (batas 4 pesan) supaya langsung terlihat proses kompresinya
    mem = SummaryMemory(max_recent_turns=2, summary_model="llama3.2:3b")

    conversation = [
        ("user", "Halo, aku lagi bikin aplikasi edukasi Reog Ponorogo pakai Unity."),
        ("assistant", "Keren! Aplikasi edukasi berbasis Unity sangat cocok untuk pembelajaran interaktif."),
        ("user", "Target penggunanya anak SD dengan metodologi MDLC."),
        ("assistant", "Baik, fokuskan pada antarmuka yang ramah anak dan tahapan MDLC yang terstruktur."),
        ("user", "Sekarang aku mau tambahkan fitur kuis 15 soal dan badge."),
        ("assistant", "Fitur gamifikasi seperti poin, level, dan badge akan meningkatkan motivasi belajar siswa."),
    ]

    for role, content in conversation:
        mem.add(role, content)

    print("Stats:", mem.stats())
    print("\nAPI Messages siap kirim ke LLM:")
    for msg in mem.get_messages(system_prompt="You are a helpful AI assistant."):
        print(f"[{msg['role'].upper()}]\n{msg['content']}\n" + "-" * 40)