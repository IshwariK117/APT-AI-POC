import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")

FRONTEND_PATH = Path(
    os.getenv(
        "FRONTEND_PATH",
        "/home/earth/2_APT/apt-utility-website"
    )
).resolve()

BACKEND_PATH = Path(
    os.getenv(
        "BACKEND_PATH",
        "/home/earth/2_APT/apt-utility-server"
    )
).resolve()

MAX_TOKENS = int(os.getenv("MAX_TOKENS", "8192"))
MAX_TOOL_ITERATIONS = int(os.getenv("MAX_TOOL_ITERATIONS", "8"))

if not ANTHROPIC_API_KEY:
    raise ValueError("ANTHROPIC_API_KEY is missing from .env")

if not FRONTEND_PATH.is_dir():
    raise ValueError(f"Frontend directory not found: {FRONTEND_PATH}")

if not BACKEND_PATH.is_dir():
    raise ValueError(f"Backend directory not found: {BACKEND_PATH}")
