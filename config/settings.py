
import os
from pathlib import Path


PROJECT_DIR = Path(
    os.environ.get("AI_AGENT_HOME", Path(__file__).resolve().parents[1])
).expanduser().resolve()
MODEL = os.environ.get("AI_AGENT_MODEL", "qwen3:1.7b").strip() or "qwen3:1.7b"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
MAX_TOOL_ROUNDS = int(os.environ.get("AI_AGENT_MAX_TOOL_ROUNDS", "5"))
TEMPERATURE = float(os.environ.get("AI_AGENT_TEMPERATURE", "0.3"))
NUM_CTX = int(os.environ.get("AI_AGENT_NUM_CTX", "2048"))

if not 1 <= MAX_TOOL_ROUNDS <= 20:
    raise ValueError("AI_AGENT_MAX_TOOL_ROUNDS must be between 1 and 20")
if not 0 <= TEMPERATURE <= 2:
    raise ValueError("AI_AGENT_TEMPERATURE must be between 0 and 2")
if NUM_CTX < 512:
    raise ValueError("AI_AGENT_NUM_CTX must be at least 512")