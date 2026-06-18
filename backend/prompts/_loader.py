import functools
from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    path = _PROMPTS_DIR / name
    if not path.suffix:
        path = path.with_suffix(".txt")
    return path.read_text(encoding="utf-8").strip()


@functools.lru_cache(maxsize=32)
def load_prompt_with_security(name: str) -> str:
    """Load a prompt and append the system_security guard."""
    base = load_prompt(name)
    security = load_prompt("system_security")
    return base + "\n\n" + security
