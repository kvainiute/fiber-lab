"""Reads settings (API key, model name) from the .env file."""

# os gives access to environment variables, which is where .env values end up.
import os

# dataclass writes the boring __init__ for us; frozen=True makes the settings read-only,
# so no code can accidentally change the model halfway through a run.
from dataclasses import dataclass

# load_dotenv copies every KEY=value line from .env into the environment variables.
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    api_key: str   # your Claude API key from console.anthropic.com
    model: str     # which Claude model to call, e.g. "claude-haiku-5-5"
    # Reads inspiration photos in the Stage 2 chat: Haiku misses details like zips or lace vs stockinette.
    photo_model: str = "claude-sonnet-5-5"


def load_settings() -> Settings:
    # override=False means a value already set in your terminal wins over the file,
    # handy for trying another model for one run only:
    # LLM_MODEL=claude-sonnet-5-5 uv run python stages/stage1_seeder/seed.py
    load_dotenv(override=False)

    # .get(name, "") returns "" instead of crashing when the variable is missing,
    # and .strip() removes stray spaces copied in by accident.
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    model = os.environ.get("LLM_MODEL", "").strip()

    # Fail early with a clear message instead of a confusing error from the SDK later.
    if not api_key or api_key == "sk-ant-your-key-here":
        raise SystemExit("ANTHROPIC_API_KEY is missing. Copy .env.example to .env and add your key.")
    if not model:
        raise SystemExit("LLM_MODEL is missing in .env.")

    photo_model = os.environ.get("PHOTO_MODEL", "").strip() or Settings.photo_model
    return Settings(api_key=api_key, model=model, photo_model=photo_model)


def load_ravelry_auth() -> tuple[str, str]:
    load_dotenv(override=False)
    username = os.environ.get("RAVELRY_USERNAME", "").strip()
    password = os.environ.get("RAVELRY_PASSWORD", "").strip()
    if not username or not password:
        raise SystemExit("RAVELRY_USERNAME or RAVELRY_PASSWORD is missing in .env (use the read-only Basic Auth app).")
    return username, password
