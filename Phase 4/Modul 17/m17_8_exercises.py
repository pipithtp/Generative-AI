import json
import time
import shutil
import numpy as np
from pathlib import Path
from typing import Optional
from openai import OpenAI

# Import kelas dari sub-bab Modul 17 sebelumnya
from m17_2_window_memory import WindowMemory
from m17_4_entity_memory import EntityMemory
from m17_5_sqlite_persistence import PersistentSession
from m17_6_vector_memory import VectorMemory, embed

# Arahkan client ke endpoint lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


# ==============================================================================
# EXERCISE 1: HybridMemory (WindowMemory + VectorMemory dengan Deduplikasi)
# ==============================================================================
class HybridMemory:
    """
    Menggabungkan WindowMemory (konteks percakapan terbaru) dan VectorMemory
    (memori semantik jangka panjang), lalu menggabungkannya tanpa duplikasi.
    """

    def __init__(
        self,
        session_id: str,
        max_recent_turns: int = 3,
        persist_dir: Optional[str] = None,
    ):
        self.window = WindowMemory(max_turns=max_recent_turns)
        self.vector = VectorMemory(session_id=session_id, persist_dir=persist_dir)

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)
        self.vector.add_turn(role, content)

    def build_messages(
        self,
        current_query: str,
        system_prompt: str = "You are a helpful AI assistant.",
        top_k_semantic: int = 3,
    ) -> list[dict]:
        # 1. Ambil pesan terbaru dari WindowMemory
        recent_msgs = self.window.get_messages()
        recent_contents = {m["content"].strip() for m in recent_msgs}

        # 2. Ambil top-k pesan relevan dari VectorMemory & deduplikasi
        recalled = self.vector.recall(current_query, k=top_k_semantic + len(recent_msgs))
        unique_long_term = []
        for item in recalled:
            text = item["content"].strip()
            if text not in recent_contents:
                unique_long_term.append(item)
                recent_contents.add(text)
            if len(unique_long_term) >= top_k_semantic:
                break

        # Urutkan memori jangka panjang secara kronologis
        unique_long_term.sort(key=lambda x: x["timestamp"])

        # 3. Sisipkan memori relevan ke system prompt
        effective_system = system_prompt
        if unique_long_term:
            recalled_lines = "\n".join(
                f"- [{m['role'].upper()}]: {m['content']}" for m in unique_long_term
            )
            effective_system += f"\n\nRelevant earlier conversation context:\n{recalled_lines}"

        result = [{"role": "system", "content": effective_system}]
        result.extend(recent_msgs)
        return result


# ==============================================================================
# EXERCISE 2: Conversation Loop dengan Automatic Entity Extraction
# ==============================================================================
class EntityAwareChatLoop:
    """
    Menjalankan loop percakapan yang otomatis mengekstrak entitas setelah
    setiap respons asisten dan menyuntikkannya ke system prompt berikutnya.
    """

    def __init__(self, model: str = "llama3.2:3b", base_system_prompt: str = "You are a helpful assistant."):
        self.model = model
        self.base_system_prompt = base_system_prompt
        self.entity_memory = EntityMemory(model=model)
        self.window_memory = WindowMemory(max_turns=6)

    def chat(self, user_message: str) -> str:
        # 1. Bangun system prompt dengan fakta entitas yang sudah diketahui
        entity_ctx = self.entity_memory.get_relevant_context(user_message)
        if not entity_ctx and self.entity_memory.get_all_entities():
            # Sertakan ringkasan seluruh entitas yang tersimpan agar konteks tetap terjaga
            all_lines = ["Known entities:"] + [
                f" • {e.to_context_string()}" for e in self.entity_memory.get_all_entities()
            ]
            entity_ctx = "\n".join(all_lines)

        system_prompt = self.base_system_prompt
        if entity_ctx:
            system_prompt += f"\n\n{entity_ctx}"

        self.window_memory.add("user", user_message)
        messages = self.window_memory.get_messages(system_prompt=system_prompt)

        # 2. Dapatkan respons dari LLM lokal
        response = ollama_client.chat.completions.create(
            model=self.model,
            max_tokens=256,
            temperature=0.3,
            messages=messages,
        )
        assistant_reply = response.choices[0].message.content.strip()
        self.window_memory.add("assistant", assistant_reply)

        # 3. Ekstrak & perbarui entitas dari pertukaran penuh (user + assistant)
        full_exchange = f"USER: {user_message}\nASSISTANT: {assistant_reply}"
        updated = self.entity_memory.extract_and_update(full_exchange, role="exchange")
        print(f"   [Entity Tracker] Updated: {updated}")

        return assistant_reply


# ==============================================================================
# EXERCISE 3: SearchablePersistentSession (Cosine Similarity di Python)
# ==============================================================================
class SearchablePersistentSession(PersistentSession):
    """
    Memperluas PersistentSession dengan method search_history() yang menghitung
    cosine similarity langsung di Python menggunakan NumPy (tanpa vector DB tambahan).
    """

    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, role, content, timestamp FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchall()

        if not rows:
            return []

        contents = [r[2] for r in rows]
        all_embeddings = embed([query] + contents)

        q_vec = np.array(all_embeddings[0], dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []
        q_vec = q_vec / q_norm

        doc_matrix = np.array(all_embeddings[1:], dtype=np.float32)
        doc_norms = np.linalg.norm(doc_matrix, axis=1, keepdims=True)
        doc_matrix = doc_matrix / np.where(doc_norms == 0, 1, doc_norms)

        similarities = doc_matrix @ q_vec
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            row = rows[int(idx)]
            results.append({
                "id": row[0],
                "role": row[1],
                "content": row[2],
                "timestamp": row[3],
                "similarity": round(float(similarities[idx]), 4),
            })
        return results


# ==============================================================================
# EXERCISE 4: Multi-User MemoryManager (Routing, Max Limit, Export JSON)
# ==============================================================================
class MemoryManager:
    """
    Mengelola memori lintas pengguna (multi-user) berbasis SQLite:
    - Routing otomatis berdasarkan user_id
    - Membatasi jumlah riwayat maksimal per user (menghapus pesan terlama)
    - Mendukung export sesi user ke format JSON
    """

    def __init__(self, db_path: str, max_messages_per_user: int = 10):
        self.db_path = db_path
        self.max_messages = max_messages_per_user
        self._sessions: dict[str, SearchablePersistentSession] = {}

    def get_session(self, user_id: str) -> SearchablePersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = SearchablePersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_window=self.max_messages,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)
        self._enforce_limit(session)

    def _enforce_limit(self, session: SearchablePersistentSession) -> None:
        """Hapus pesan paling lama jika jumlah pesan melebihi max_messages."""
        count = session.message_count()
        if count > self.max_messages:
            excess = count - self.max_messages
            session._conn.execute(
                """DELETE FROM messages WHERE id IN (
                       SELECT id FROM messages
                       WHERE session_id=?
                       ORDER BY timestamp ASC, id ASC
                       LIMIT ?
                   )""",
                (session.session_id, excess),
            )
            session._conn.commit()

    def export_session(self, user_id: str) -> str:
        """Export seluruh riwayat pesan, entitas, dan ringkasan user ke string JSON."""
        session = self.get_session(user_id)
        rows = session._conn.execute(
            "SELECT role, content, timestamp FROM messages WHERE session_id=? ORDER BY timestamp ASC, id ASC",
            (user_id,),
        ).fetchall()

        payload = {
            "user_id": user_id,
            "exported_at": time.time(),
            "message_count": len(rows),
            "summary": session.load_summary(),
            "entities": session.get_entities(),
            "messages": [
                {"role": r[0], "content": r[1], "timestamp": r[2]}
                for r in rows
            ],
        }
        return json.dumps(payload, indent=2)

    def close_all(self) -> None:
        for session in self._sessions.values():
            session.close()
        self._sessions.clear()


# ==============================================================================
# MAIN RUNNER UNTUK PENGUJIAN EXERCISE 1 - 4
# ==============================================================================
if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent

    # --- Uji Exercise 1: HybridMemory ---
    print("=" * 65)
    print("EXERCISE 1: HybridMemory (Window + Vector + Deduplication)")
    print("=" * 65)
    vec_dir = base_dir / "ex1_hybrid_vec_db"
    if vec_dir.exists():
        shutil.rmtree(vec_dir, ignore_errors=True)

    hm = HybridMemory(session_id="hybrid_demo", max_recent_turns=1, persist_dir=str(vec_dir))
    turns = [
        ("user", "My favorite programming language is Python and I use ChromaDB."),
        ("assistant", "Noted! Python and ChromaDB are a great stack for RAG."),
        ("user", "What is the weather like today?"),
        ("assistant", "I don't have live weather data, but I can help with coding."),
        ("user", "Tell me a quick joke about robots."),
        ("assistant", "Why did the robot go on vacation? To recharge its batteries!"),
    ]
    for r, c in turns:
        hm.add(r, c)

    built = hm.build_messages("What database and language do I use?", top_k_semantic=2)
    for m in built:
        print(f"[{m['role'].upper()}] {m['content']}\n")

    del hm
    shutil.rmtree(vec_dir, ignore_errors=True)

    # --- Uji Exercise 2: Automatic Entity Extraction Loop ---
    print("=" * 65)
    print("EXERCISE 2: Automatic Entity Extraction in Chat Loop")
    print("=" * 65)
    chat_bot = EntityAwareChatLoop(model="llama3.2:3b")
    for q in [
        "Hi, I'm Pipit and I'm developing an educational Reog Ponorogo app in Unity.",
        "What game engine am I using for my project?",
    ]:
        print(f"USER: {q}")
        ans = chat_bot.chat(q)
        print(f"ASSISTANT: {ans}\n")

    # --- Uji Exercise 3 & 4: SearchablePersistentSession & MemoryManager ---
    print("=" * 65)
    print("EXERCISE 3 & 4: Searchable Session + Multi-User MemoryManager")
    print("=" * 65)
    db_file = str(base_dir / "ex4_multi_user.db")
    Path(db_file).unlink(missing_ok=True)

    manager = MemoryManager(db_path=db_file, max_messages_per_user=4)

    # Tambahkan 6 pesan untuk user_pipit (batas maksimal = 4, jadi 2 pesan terlama akan terhapus)
    pipit_msgs = [
        ("user", "Pesan 1: Halo sistem!"),
        ("assistant", "Pesan 2: Halo Pipit!"),
        ("user", "Pesan 3: Saya sedang belajar RAG dan Memory Systems."),
        ("assistant", "Pesan 4: Bagus sekali, lanjutkan ke Modul 17."),
        ("user", "Pesan 5: Bagaimana cara kerja SQLite persistence?"),
        ("assistant", "Pesan 6: SQLite menyimpan riwayat chat ke file database lokal."),
    ]
    for role, text in pipit_msgs:
        manager.add_message("user_pipit", role, text)

    manager.add_message("user_budi", "user", "Halo, saya Budi dari Surabaya.")
    manager.get_session("user_pipit").upsert_entity("Pipit", "PERSON", {"topic": "RAG & Memory"})

    # Uji Exercise 3: Semantic search di riwayat SQLite tanpa Vector DB
    pipit_session = manager.get_session("user_pipit")
    print(f"Jumlah pesan tersimpan untuk user_pipit (max 4): {pipit_session.message_count()}")
    search_hits = pipit_session.search_history("penyimpanan database lokal", top_k=2)
    print("\nHasil Semantic Search pada SQLite History:")
    for hit in search_hits:
        print(f"  [Sim: {hit['similarity']}] ({hit['role']}): {hit['content']}")

    # Uji Exercise 4: Export JSON
    print("\nExport JSON untuk user_pipit:")
    print(manager.export_session("user_pipit"))

    manager.close_all()
    Path(db_file).unlink(missing_ok=True)