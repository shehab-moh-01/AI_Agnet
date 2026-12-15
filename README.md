# AI-Agent

AI-Agent is a local chat assistant powered by Ollama. It can keep chat history, use a small set of explicit tools, read web pages, calculate expressions, and save reusable skills. It includes a terminal interface and a browser-based interface that runs on your machine.

## Features

- Local language model support through Ollama
- Terminal chat and a responsive browser UI
- Persistent, per-conversation chat history
- Reusable skills stored as Markdown files
- Calculator and read-only workspace file tools
- Web page fetching, link discovery, and page search
- HTTP requests with headers, query parameters, JSON, forms, cookies, and authentication
- Request parsing for cURL, raw HTTP, Python requests, JavaScript fetch, and axios

The assistant does not execute generated code or shell commands. Network request tools only send a request when explicitly asked. Private, loopback, and local-network targets are blocked by default; opt in only when you trust the environment.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) installed and running
- A model available in Ollama, such as `qwen3:1.7b`

## Install

```bash
git clone https://github.com/shehab-moh-01/AI-Agent.git
cd AI-Agent
python -m venv .venv
```

Activate the virtual environment, then install the Python packages:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen3:1.7b
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Run

Start a terminal session:

```bash
python main.py
```

Start the browser interface:

```bash
python main.py --web
```

Open `http://127.0.0.1:8000`. The web server binds to loopback by default. To change the model or Ollama endpoint, set `AI_AGENT_MODEL` and `OLLAMA_HOST`. The web bind address and port can be set with `AI_AGENT_WEB_HOST` and `AI_AGENT_WEB_PORT`.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `AI_AGENT_HOME` | Project directory | Root directory for skills and default data |
| `AI_AGENT_MODEL` | `qwen3:1.7b` | Ollama model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server URL |
| `AI_AGENT_MAX_TOOL_ROUNDS` | `5` | Maximum tool-use rounds per message, from 1 to 20 |
| `AI_AGENT_TEMPERATURE` | `0.3` | Model temperature, from 0 to 2 |
| `AI_AGENT_NUM_CTX` | `2048` | Ollama context size; must be at least 512 |
| `AI_AGENT_CHATS_DIR` | `<AI_AGENT_HOME>/data/chats` | Chat-history directory |
| `AI_AGENT_ALLOW_PRIVATE_NETWORK` | `0` | Set to `1` to enable network tools for private/local addresses |
| `AI_AGENT_WEB_HOST` | `127.0.0.1` | Web server bind address |
| `AI_AGENT_WEB_PORT` | `8000` | Web server port |

Use private-network access only for trusted local development or lab environments. Exposing the web interface beyond your machine requires your own authentication and network controls.

## Data and privacy

Chat history is stored as JSON files in `data/chats/`. Skills are Markdown files in `skills/`. These are local files; the application does not include the bundled test chat from the source archive. Web and HTTP tools contact the URL you request and therefore require network access.

## Tests

Run the test suite with:

```bash
python -m unittest discover -s tests -v
```

## API

The web interface exposes:

- `GET /api/health`
- `GET /api/skills` and `GET /api/skills/{name}`
- `GET /api/chats`, `POST /api/chats`, and `GET /api/chats/{chat_id}`
- `POST /api/chat`
- `PATCH /api/chats/{chat_id}` to rename a conversation
- `DELETE /api/chats/{chat_id}` to remove a conversation
