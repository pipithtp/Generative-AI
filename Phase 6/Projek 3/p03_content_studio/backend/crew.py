import os
import sys
from dataclasses import dataclass
from pathlib import Path
from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

load_dotenv()

OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str


def _resolve_llm(model: str) -> LLM:
    clean_model = model if model.startswith("ollama/") else f"ollama/{model}"
    return LLM(model=clean_model, base_url=OLLAMA_API_BASE, temperature=0.7)


def build_crew(brief: ContentBrief, model: str = "ollama/qwen2.5:3b") -> Crew:
    """Assemble a sequential 4-agent CrewAI pipeline backed by local Ollama."""
    llm = _resolve_llm(model)

    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    researcher = Agent(
        role="Senior Content Researcher",
        goal=f"Research '{brief.topic}' thoroughly for a {brief.audience} audience and produce a structured research brief.",
        backstory="You are a meticulous researcher with a talent for finding relevant facts, statistics, and insights.",
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=f"Write a {brief.target_words}-word {brief.tone} article about '{brief.topic}' for {brief.audience}.",
        backstory="You are an experienced technical writer who transforms research into clear, well-structured markdown articles.",
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal="Edit the article for clarity, accuracy, flow, and audience fit. Produce a polished final draft.",
        backstory="You are a sharp editor who fixes logical gaps, improves transitions, and preserves the author's voice.",
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimise the article for search engines targeting the keyword '{brief.primary_keyword}'.",
        backstory="You are an SEO specialist who improves heading structure, keyword placement, and meta descriptions without keyword stuffing.",
        llm=llm,
        tools=[seo_tool, word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=3,
    )

    research_task = Task(
        description=(
            f'Research the topic: "{brief.topic}" for audience "{brief.audience}" with primary keyword "{brief.primary_keyword}". '
            "Use the Research Topic Summariser tool, then produce a structured research brief with key concepts, statistics, and 4 H2 outline sections."
        ),
        expected_output="A structured research brief in markdown format with executive summary, key facts, statistics, and H2 outline.",
        agent=researcher,
    )

    writing_task = Task(
        description=(
            f'Write a complete markdown article about "{brief.topic}" for {brief.audience} in a {brief.tone} tone (~{brief.target_words} words). '
            f'Include H1 title, H2 headings, bullet points, practical examples, and naturally include "{brief.primary_keyword}". '
            "Verify readability with Word and Readability Analyser."
        ),
        expected_output=f"A complete, well-structured markdown article of ~{brief.target_words} words.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            "Edit the article for opening hook, logical flow, clarity, and conciseness. "
            "Verify readability metrics using Word and Readability Analyser and append a brief 3-bullet editor's note."
        ),
        expected_output="Polished edited article in markdown format followed by a 3-bullet editor's note.",
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=(
            f'Optimise the edited article for SEO targeting "{brief.primary_keyword}". '
            "Run SEO Keyword Analyser, ensure H1 and first paragraph contain the primary keyword, add a Key Takeaways section, "
            "and append a 150-160 char meta description plus the SEO score report."
        ),
        expected_output="SEO-optimised markdown article, meta description, and SEO analysis report.",
        agent=seo_specialist,
        context=[editing_task],
    )

    return Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )


if __name__ == "__main__":
    print("=== Test 2: backend/crew.py (CrewAI 4-Agent Pipeline Assembly) ===")
    sample_brief = ContentBrief(
        topic="Building RAG Systems in Production",
        audience="software developers",
        tone="professional",
        target_words=400,
        primary_keyword="RAG pipeline",
    )
    crew = build_crew(sample_brief)
    print("Agents :", [a.role for a in crew.agents])
    print("Tasks  :", len(crew.tasks), "| Process:", crew.process)
    print("Running full CrewAI sequential kickoff with local Ollama...")
    output = crew.kickoff()
    print("--- Final SEO Article Preview (first 500 chars) ---")
    print(str(output)[:500] + "...")
