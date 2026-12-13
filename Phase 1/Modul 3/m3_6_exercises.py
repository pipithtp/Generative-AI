from collections import deque
from dataclasses import dataclass
import functools
import pathlib
import string
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))


class RateLimiter:
    def __init__(self, max_calls_per_minute: int = 10):
        self.max_calls = max_calls_per_minute
        self.window_seconds = 60.0
        self.call_timestamps: deque[float] = deque()

    def check_and_wait(self) -> float:
        now = time.monotonic()
        while self.call_timestamps and (now - self.call_timestamps[0]) >= self.window_seconds:
            self.call_timestamps.popleft()
        self.call_timestamps.append(time.monotonic())
        return 0.0


@dataclass
class PromptTemplate:
    template: str

    def render(self, **kwargs) -> str:
        formatter = string.Formatter()
        required_keys = {
            field_name
            for _, field_name, _, _ in formatter.parse(self.template)
            if field_name
        }
        missing = required_keys - set(kwargs.keys())
        if missing:
            raise ValueError(f"Missing required placeholder(s): {sorted(missing)}")
        return self.template.format_map(kwargs)


def retry(max_attempts: int = 3, delay: float = 0.05):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_err = e
                    print(f"  Attempt {attempt} failed ({e})")
                    if attempt < max_attempts:
                        time.sleep(delay)
            raise last_err
        return wrapper
    return decorator


def build_demo_package() -> pathlib.Path:
    pkg_dir = pathlib.Path(__file__).resolve().parent / "my_ai_pkg"
    pkg_dir.mkdir(exist_ok=True)
    (pkg_dir / "history.py").write_text(
        (pathlib.Path(__file__).resolve().parent / "m3_1_classes_and_objects.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (pkg_dir / "config.py").write_text(
        (pathlib.Path(__file__).resolve().parent / "m3_4_dataclasses.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    nl = chr(10)
    (pkg_dir / "__init__.py").write_text(
        f"from .history import ConversationHistory{nl}from .config import LLMConfig{nl}__all__ = ['ConversationHistory', 'LLMConfig']{nl}",
        encoding="utf-8",
    )
    return pkg_dir


if __name__ == "__main__":
    print("=== 3.6 Module 03 Exercises ===")
    limiter = RateLimiter(max_calls_per_minute=10)
    for i in range(1, 6):
        limiter.check_and_wait()
        print(f"1. RateLimiter Call #{i} allowed")

    tpl = PromptTemplate("Explain {topic} to a {audience}.")
    print("2. PromptTemplate:", tpl.render(topic="Decorators", audience="beginner"))

    state = {"calls": 0}
    @retry(max_attempts=3, delay=0.05)
    def unstable_service():
        state["calls"] += 1
        if state["calls"] < 3:
            raise RuntimeError("Temporary error")
        return "Success on attempt 3!"
    print("3. Retry output:", unstable_service())

    pkg_path = build_demo_package()
    from my_ai_pkg import ConversationHistory, LLMConfig
    print("4. Package imported:", LLMConfig(model="qwen2.5:3b"), ConversationHistory(max_turns=3))
