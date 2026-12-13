import functools
import random
import time


def log_call(func):
    """Decorator: log function name and return value."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        print(f">>> Calling {func.__name__}")
        result = func(*args, **kwargs)
        print(f"<<< {func.__name__} returned: {result!r}")
        return result

    return wrapper


def cache_result(func):
    """Simple in-memory cache (no expiry)."""
    _cache: dict = {}

    @functools.wraps(func)
    def wrapper(*args):
        if args not in _cache:
            _cache[args] = func(*args)
        return _cache[args]

    return wrapper


@log_call
@cache_result
def get_embedding(text: str) -> list[float]:
    """Simulate an embedding API call (cached)."""
    time.sleep(0.01)
    return [round(abs(hash(text)) % 100 / 100.0, 2), 0.42, 0.87]


def retry(max_attempts: int = 3, delay: float = 0.1):
    """Parametrised retry decorator."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    print(f"  [Attempt {attempt}/{max_attempts} failed: {e}]")
                    if attempt < max_attempts:
                        time.sleep(delay)
            raise last_error

        return wrapper

    return decorator


@retry(max_attempts=4, delay=0.05)
def flaky_api_call(prompt: str) -> str:
    if random.random() < 0.5:
        raise ConnectionError("Simulated network error")
    return f"Response to: {prompt}"


if __name__ == "__main__":
    print("=== 3.3 Decorators & Parametrised Decorators ===")
    e1 = get_embedding("What is RAG?")
    e2 = get_embedding("What is RAG?")
    print("Cache hit identical:", e1 == e2)

    print("Testing @retry decorator:")
    try:
        print("Result:", flaky_api_call("Explain decorators"))
    except ConnectionError as err:
        print("All retries exhausted:", err)
