import json
from dataclasses import dataclass, field
from openai import OpenAI

# Arahkan client ke endpoint lokal Ollama
ollama_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)


@dataclass
class Entity:
    name: str
    type: str  # PERSON, ORG, PRODUCT, CONCEPT, etc.
    attributes: dict = field(default_factory=dict)

    def update(self, new_attributes: dict) -> None:
        self.attributes.update(new_attributes)

    def to_context_string(self) -> str:
        if not self.attributes:
            return f"{self.name} ({self.type})"
        attrs = "; ".join(f"{k}: {v}" for k, v in self.attributes.items())
        return f"{self.name} ({self.type}) - {attrs}"


class EntityMemory:
    """
    Extracts entities from conversation turns and maintains
    a structured fact store. Injects relevant entity facts
    into context before each LLM call.
    """

    def __init__(self, model: str = "llama3.2:3b"):
        self.model = model
        self._entities: dict[str, Entity] = {}

    def extract_and_update(self, text: str, role: str = "user") -> list[str]:
        """Extract entities from a message and update the store."""
        response = ollama_client.chat.completions.create(
            model=self.model,
            max_tokens=512,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": """Extract entities and their attributes from this text.
Return ONLY valid JSON:
{
  "entities": [
    {"name": "string", "type": "PERSON|ORG|PRODUCT|CONCEPT|PLACE", "attributes": {"key": "value"}}
  ]
}
Only include entities with at least one concrete attribute.""",
                },
                {"role": "user", "content": text},
            ],
        )

        try:
            data = json.loads(response.choices[0].message.content)
        except json.JSONDecodeError:
            return []

        updated = []
        for raw in data.get("entities", []):
            name = raw.get("name", "").strip()
            if not name:
                continue

            # Cocokkan nama entitas secara case-insensitive agar atributnya tergabung rapi
            existing_key = next(
                (k for k in self._entities if k.lower() == name.lower()), None
            )
            attrs = raw.get("attributes", {})
            if not isinstance(attrs, dict):
                attrs = {}

            if existing_key:
                self._entities[existing_key].update(attrs)
                updated.append(existing_key)
            else:
                self._entities[name] = Entity(
                    name=name,
                    type=raw.get("type", "UNKNOWN"),
                    attributes=attrs,
                )
                updated.append(name)

        return updated

    def get_relevant_context(self, text: str) -> str:
        """Return entity facts for entities mentioned in the text."""
        if not self._entities:
            return ""

        mentioned = [
            name for name in self._entities
            if name.lower() in text.lower()
        ]
        if not mentioned:
            return ""

        lines = ["Known context:"]
        for name in mentioned:
            lines.append(f" • {self._entities[name].to_context_string()}")
        return "\n".join(lines)

    def get_all_entities(self) -> list[Entity]:
        return list(self._entities.values())


# ── Usage ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    em = EntityMemory(model="llama3.2:3b")

    messages = [
        "I'm working with Alice Chen, our ML engineer. She's been building a RAG system using LangChain and ChromaDB.",
        "Alice prefers to use Claude for generation and text-embedding-3-small for embeddings.",
        "Our company, DataFlow AI, is a 12-person startup focused on enterprise RAG solutions.",
    ]

    for msg in messages:
        updated = em.extract_and_update(msg, role="user")
        print(f"Updated entities: {updated}")

    query = "What does Alice use for embeddings at DataFlow AI?"
    context = em.get_relevant_context(query)
    print(f"\nEntity context for query:\n{context}")

    print("\nAll stored entities:")
    for ent in em.get_all_entities():
        print(" -", ent.to_context_string())