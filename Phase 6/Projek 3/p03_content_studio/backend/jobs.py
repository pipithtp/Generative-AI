import asyncio
import sys
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    brief: ContentBrief
    model: str = "ollama/qwen2.5:3b"
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: Optional[str] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None


class JobManager:
    """In-memory async job manager for CrewAI pipelines."""

    def __init__(self):
        self._jobs: dict[str, Job] = {}

    def create_job(self, brief: ContentBrief, model: str = "ollama/qwen2.5:3b") -> str:
        job_id = str(uuid.uuid4())[:8]
        self._jobs[job_id] = Job(id=job_id, brief=brief, model=model)
        return job_id

    def get_job(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    async def run_job(self, job_id: str) -> None:
        job = self._jobs.get(job_id)
        if not job:
            return
        job.status = JobStatus.RUNNING
        job.progress.append(f"[{self._ts()}] Starting content pipeline for: {job.brief.topic}")

        stages = [
            "Researcher gathering facts and statistics...",
            "Writer drafting the article...",
            "Editor polishing content and improving flow...",
            "SEO Specialist optimising for search...",
        ]

        stop_progress = asyncio.Event()

        async def progress_updater():
            for stage in stages:
                if stop_progress.is_set():
                    break
                job.progress.append(f"[{self._ts()}] {stage}")
                try:
                    await asyncio.wait_for(stop_progress.wait(), timeout=4.0)
                except asyncio.TimeoutError:
                    continue

        progress_task = asyncio.create_task(progress_updater())
        try:
            loop = asyncio.get_running_loop()
            crew = build_crew(job.brief, model=job.model)
            result = await loop.run_in_executor(None, crew.kickoff)
            stop_progress.set()
            await progress_task

            job.status = JobStatus.COMPLETED
            job.result = str(result)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] Content pipeline completed.")
        except Exception as e:
            stop_progress.set()
            await progress_task
            job.status = JobStatus.FAILED
            job.error = str(e)
            job.ended_at = time.time()
            job.progress.append(f"[{self._ts()}] Failed: {e}")

    def _ts(self) -> str:
        return time.strftime("%H:%M:%S")


if __name__ == "__main__":
    print("=== Test 3: backend/jobs.py (Async JobManager Queue) ===")
    jm = JobManager()
    brief = ContentBrief("AI Agents", "developers", "technical", 400, "AI agents")
    jid = jm.create_job(brief)
    job = jm.get_job(jid)
    print(f"Created Job ID: {jid} | Initial Status: {job.status}")
