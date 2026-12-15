import os
import sys


def run_cli():
    from agent.engine import LocalAgent
    from config.settings import MODEL

    print("=" * 45)
    print("       LOCAL AUTONOMOUS AI AGENT")
    print("=" * 45)

    agent = LocalAgent()

    print(f"\n{MODEL} is ready.")
    print("Commands:")
    print("  /multi  - Start a multi-line task")
    print("  /send   - Submit the multi-line task")
    print("  exit    - Quit\n")

    while True:
        try:
            task = input("\nYou: ").strip()

            if task.lower() in ("exit", "quit"):
                break
            if not task:
                continue

            if task.lower() == "/multi":
                print("Enter your instructions. Type /send on a new line to submit.")
                lines = []

                while True:
                    line = input()
                    if line.strip().lower() == "/send":
                        break
                    if line.strip().lower() in ("exit", "quit"):
                        lines = []
                        break
                    lines.append(line)

                task = "\n".join(lines).strip()
                if not task:
                    continue

            try:
                print("\nAgent:", agent.run(task))
            except Exception as error:
                print("\nAgent error:", error)

        except (KeyboardInterrupt, EOFError):
            print("\nExiting...")
            break


def run_web():
    import threading
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field
    from starlette.concurrency import run_in_threadpool

    from agent.engine import LocalAgent
    from agent.skill_manager import list_skills, read_skill
    from agent import chat_store
    from config.settings import MODEL, OLLAMA_HOST

    app = FastAPI(title="Neuron AI")
    agent = LocalAgent()
    agent_lock = threading.Lock()
    active = {"id": None}

    class ChatRequest(BaseModel):
        message: str = Field(min_length=1, max_length=10000)
        chat_id: str = Field(default="", max_length=32)

    class RenameRequest(BaseModel):
        title: str = Field(min_length=1, max_length=80)

    def load_into_agent(chat):
        """Caller must hold agent_lock."""
        agent.load_history(chat["messages"])
        active["id"] = chat["id"]

    @app.get("/", response_class=HTMLResponse)
    async def home():
        return HTML_PAGE

    @app.get("/api/health")
    async def health():
        try:
            await run_in_threadpool(agent.client.list)
        except Exception as error:
            return {
                "status": "degraded",
                "model": MODEL,
                "ollama_host": OLLAMA_HOST,
                "detail": str(error),
            }
        return {"status": "online", "model": MODEL, "ollama_host": OLLAMA_HOST}

    @app.get("/api/skills")
    async def skills():
        return {"skills": list_skills()}

    @app.get("/api/skills/{name}")
    async def get_skill(name: str):
        if name not in list_skills():
            raise HTTPException(status_code=404, detail="Skill not found")
        return {"name": name, "content": read_skill(name)}



    def valid_chat(chat_id):
        try:
            chat = chat_store.get_chat(chat_id)
        except ValueError:
            chat = None
        if chat is None:
            raise HTTPException(status_code=404, detail="Chat not found")
        return chat

    @app.get("/api/chats")
    async def list_chats():
        return {"chats": chat_store.list_chats()}

    @app.post("/api/chats")
    async def new_chat():
        chat = chat_store.create_chat()
        with agent_lock:
            load_into_agent(chat)
        return {"id": chat["id"], "title": chat["title"]}

    @app.get("/api/chats/{chat_id}")
    async def open_chat(chat_id: str):
        chat = valid_chat(chat_id)

        with agent_lock:
            load_into_agent(chat)
        return chat

    @app.patch("/api/chats/{chat_id}")
    async def rename_chat(chat_id: str, request: RenameRequest):
        valid_chat(chat_id)
        try:
            chat = chat_store.rename_chat(chat_id, request.title)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        return {"id": chat["id"], "title": chat["title"]}

    @app.delete("/api/chats/{chat_id}")
    async def remove_chat(chat_id: str):
        valid_chat(chat_id)
        chat_store.delete_chat(chat_id)
        with agent_lock:
            if active["id"] == chat_id:
                active["id"] = None
        return {"status": "deleted"}

    def process_message(chat_id, message):

        with agent_lock:
            chat = chat_store.get_chat(chat_id)
            if chat is None:
                raise HTTPException(status_code=404, detail="Chat not found")
            if active["id"] != chat_id:
                load_into_agent(chat)
            try:
                answer = agent.run(message)
            except Exception:
                load_into_agent(chat)
                raise
            saved = chat_store.append_messages(chat_id, [
                {"role": "user", "content": message},
                {"role": "assistant", "content": answer},
            ])
            return answer, saved["title"]

    @app.post("/api/chat")
    async def chat(request: ChatRequest):
        message = request.message.strip()
        if not message:
            raise HTTPException(status_code=400, detail="Message cannot be empty")

        chat_id = request.chat_id
        if chat_id:
            valid_chat(chat_id)
        else:
            chat_id = chat_store.create_chat()["id"]

        try:
            answer, title = await run_in_threadpool(process_message, chat_id, message)
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(status_code=500, detail=str(error))

        return {"response": answer, "chat_id": chat_id, "title": title}

    print("\nStarting Neuron Web UI...")
    print("Open: http://127.0.0.1:8000")
    print("Press CTRL+C to stop.\n")

    host = os.environ.get("AI_AGENT_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("AI_AGENT_WEB_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#04060d">
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Cdefs%3E%3CradialGradient id='g'%3E%3Cstop offset='0' stop-color='%23e6e0ff'/%3E%3Cstop offset='1' stop-color='%236555db'/%3E%3C/radialGradient%3E%3C/defs%3E%3Crect width='64' height='64' rx='16' fill='%2308091a'/%3E%3Cg stroke='%2377e5f2' stroke-width='3' fill='none' stroke-linecap='round'%3E%3Cpath d='M32 32L12 14M32 32L52 12M32 32L54 44M32 32L14 52M32 32L32 6'/%3E%3C/g%3E%3Ccircle cx='32' cy='32' r='10' fill='url(%23g)'/%3E%3C/svg%3E">
<title>Neuron — Local Intelligence</title>
<style>
:root{color-scheme:dark;--line:rgba(160,175,255,.14);--text:#eef2ff;--muted:#8d99b8;--purple:#9a8cff;--cyan:#5fe0f2;--green:#56e0ae}
*{box-sizing:border-box}
html,body{width:100%;height:100%;margin:0}
body{overflow:hidden;color:var(--text);background:#04060d;font-family:Inter,system-ui,sans-serif}
button,textarea{font:inherit;color:inherit}
#bg{position:fixed;inset:0;width:100%;height:100%;z-index:0;opacity:.6}
.vignette{position:fixed;inset:0;z-index:1;pointer-events:none;background:radial-gradient(ellipse at 60% 50%,transparent 30%,rgba(2,3,8,.75) 100%)}
.shell{position:relative;z-index:2;height:100dvh;display:grid;grid-template-columns:270px minmax(0,1fr);gap:14px;padding:14px}
.glass{border:1px solid var(--line);border-radius:22px;background:rgba(9,13,26,.52);backdrop-filter:blur(5px) saturate(140%);-webkit-backdrop-filter:blur(5px) saturate(140%);box-shadow:0 24px 80px rgba(0,0,0,.45),inset 0 1px 0 rgba(255,255,255,.04)}
.sidebar{display:flex;flex-direction:column;padding:22px 16px;min-height:0;overflow:hidden}
.brand{display:flex;align-items:center;gap:12px;margin:0 4px 24px}
.mark{width:42px;height:42px;border-radius:14px;display:grid;place-items:center;font-weight:800;font-size:21px;background:radial-gradient(circle,#1d1a55,#070919);border:1px solid rgba(154,140,255,.55);box-shadow:0 0 30px rgba(132,111,255,.5);animation:glow 3s ease-in-out infinite}
@keyframes glow{50%{box-shadow:0 0 46px rgba(132,111,255,.85)}}
.bname{font-size:19px;font-weight:800;letter-spacing:-.6px}
.bsub{color:var(--muted);font:10px 'DM Mono',monospace;letter-spacing:1.6px;margin-top:3px}
.new-chat{width:100%;padding:12px 13px;border-radius:12px;cursor:pointer;text-align:left;font-size:13px;font-weight:600;border:1px solid rgba(154,140,255,.4);background:linear-gradient(110deg,rgba(154,140,255,.2),rgba(95,224,242,.08));transition:.2s}
.new-chat:hover{border-color:rgba(154,140,255,.85);transform:translateY(-1px);box-shadow:0 6px 24px rgba(120,100,255,.25)}
.nav-label{margin:26px 8px 10px;color:#6f7b99;font:10px 'DM Mono',monospace;letter-spacing:1.7px}
.skills-list{display:flex;flex-direction:column;gap:4px;overflow:auto;min-height:0}
.skill{border:1px solid transparent;background:transparent;border-radius:9px;padding:10px 11px;text-align:left;cursor:pointer;font-size:12px;color:#cbd4ea;transition:.18s}
.skill:hover{background:rgba(154,140,255,.12);border-color:var(--line);color:#fff;transform:translateX(3px)}
.empty-skills{color:var(--muted);font-size:12px;padding:8px}
.chats-list{display:flex;flex-direction:column;gap:3px;overflow:auto;min-height:60px;max-height:42%;flex:0 1 auto}
.chats-list::-webkit-scrollbar{width:6px}
.chats-list::-webkit-scrollbar-thumb{background:rgba(140,152,190,.28);border-radius:10px}
.chat-item{display:flex;align-items:center;gap:4px;border:1px solid transparent;border-radius:9px;padding:0 4px 0 0;transition:.18s}
.chat-item:hover{background:rgba(154,140,255,.1);border-color:var(--line)}
.chat-item.active{background:rgba(154,140,255,.18);border-color:rgba(154,140,255,.45)}
.chat-open{flex:1;min-width:0;background:none;border:0;text-align:left;cursor:pointer;padding:10px 11px;font-size:12px;color:#cbd4ea;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.chat-item.active .chat-open{color:#fff}
.chat-act{border:0;background:none;color:#6f7b99;cursor:pointer;font-size:12px;padding:4px 5px;border-radius:6px;opacity:0;transition:.15s}
.chat-item:hover .chat-act,.chat-item.active .chat-act{opacity:1}
.chat-act:hover{color:#fff;background:rgba(255,255,255,.08)}
.chat-rename-input{flex:1;min-width:0;margin:4px 0 4px 4px;padding:6px 8px;border-radius:7px;border:1px solid rgba(154,140,255,.65);background:rgba(255,255,255,.06);color:var(--text);font-size:12px;outline:0}
.skills-section{display:flex;flex-direction:column;min-height:0;flex:1 1 auto}
.side-footer{margin-top:auto;padding:14px 5px 2px;border-top:1px solid var(--line)}
.connection{display:flex;align-items:center;gap:9px;color:#aab5ca;font-size:11px}
.status-dot{width:8px;height:8px;border-radius:50%;background:var(--green);box-shadow:0 0 12px var(--green)}
.status-dot.offline{background:#ed7185;box-shadow:0 0 12px #ed7185}
.workspace{min-width:0;min-height:0;display:grid;grid-template-rows:64px minmax(0,1fr) auto;overflow:hidden}
.topbar{display:flex;align-items:center;justify-content:space-between;padding:0 24px;border-bottom:1px solid var(--line)}
.page-title{font-size:13px;font-weight:700}
.page-caption{color:var(--muted);font-size:11px;margin-top:3px}
.model-pill{display:flex;align-items:center;gap:8px;border:1px solid var(--line);background:rgba(255,255,255,.03);border-radius:20px;padding:8px 12px;color:#bac6de;font:10px 'DM Mono',monospace}
.model-pill .status-dot{width:6px;height:6px}
.chat-scroll{min-height:0;overflow-y:auto;overflow-x:hidden;scroll-behavior:smooth;scrollbar-gutter:stable;padding:28px 24px 20px}
.chat-scroll::-webkit-scrollbar,.skills-list::-webkit-scrollbar{width:6px}
.chat-scroll::-webkit-scrollbar-thumb,.skills-list::-webkit-scrollbar-thumb{background:rgba(140,152,190,.28);border-radius:10px}
.chat-inner{width:min(880px,100%);min-height:100%;margin:0 auto;display:flex;flex-direction:column;gap:22px}
.welcome{margin:auto;width:min(640px,100%);padding:20px 10px 36px;display:flex;flex-direction:column;align-items:center;text-align:center}
.welcome h1{margin:0;font-size:clamp(30px,4.6vw,48px);letter-spacing:-2px;font-weight:800;text-shadow:0 4px 40px rgba(0,0,0,.6)}
.gradient-text{background:linear-gradient(100deg,#d0c6ff,#77e5f2 85%);-webkit-background-clip:text;background-clip:text;color:transparent}
.welcome p{color:#a3aecb;line-height:1.7;font-size:14px;margin:12px 0 0;text-shadow:0 2px 14px #000}
.welcome-tag{margin-top:18px;border:1px solid var(--line);border-radius:30px;padding:7px 12px;color:#b3bfd8;font:10px 'DM Mono',monospace;background:rgba(255,255,255,.04);letter-spacing:.8px}
.suggestions{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;width:min(580px,100%);margin-top:28px}
.suggestion{border:1px solid var(--line);background:rgba(12,17,32,.6);backdrop-filter:blur(10px);border-radius:13px;padding:13px 14px;text-align:left;color:#c4cee3;font-size:12px;cursor:pointer;transition:.2s}
.suggestion:hover{background:rgba(154,140,255,.16);border-color:rgba(154,140,255,.55);transform:translateY(-3px);box-shadow:0 10px 30px rgba(100,80,230,.25)}
.message{display:flex;flex-direction:column;gap:7px;max-width:min(84%,760px);animation:in .3s ease both}
@keyframes in{from{opacity:0;transform:translateY(10px)}}
.message.user{align-self:flex-end}
.message-meta{display:flex;align-items:center;gap:10px;color:#a394ff;font:10px 'DM Mono',monospace;letter-spacing:1px;padding:0 5px}
.message.user .message-meta{justify-content:flex-end;color:#7ee0ee}
.copy{border:0;background:none;color:#6f7b99;font:10px 'DM Mono',monospace;cursor:pointer;padding:0;opacity:0;transition:.2s}
.message:hover .copy{opacity:1}.copy:hover{color:#fff}
.message-content{border:1px solid var(--line);background:linear-gradient(145deg,rgba(22,30,52,.88),rgba(13,19,35,.9));backdrop-filter:blur(8px);border-radius:4px 16px 16px 16px;padding:14px 18px;color:#e6ecfa;font-size:13.5px;line-height:1.75;white-space:pre-wrap;overflow-wrap:anywhere;box-shadow:0 10px 32px rgba(0,0,0,.25)}
.user .message-content{border-color:rgba(154,140,255,.35);background:linear-gradient(145deg,rgba(84,68,170,.55),rgba(46,42,98,.7));border-radius:16px 4px 16px 16px}
.message-content pre{margin:10px 0 4px;padding:12px 14px;background:rgba(3,5,12,.8);border:1px solid var(--line);border-radius:10px;overflow-x:auto;font:12px/1.6 'DM Mono',monospace;color:#bfe9f2;white-space:pre}
.typing-row{display:flex;align-items:center;gap:10px;color:#aab5cc;font-size:12px;padding:6px 4px}
.dots{display:flex;gap:5px}.dots i{width:7px;height:7px;border-radius:50%;background:var(--cyan);box-shadow:0 0 12px var(--cyan);animation:bl 1s infinite alternate}
.dots i:nth-child(2){animation-delay:.2s}.dots i:nth-child(3){animation-delay:.4s}
@keyframes bl{to{opacity:.2;transform:scale(.6)}}
.composer-wrap{padding:12px 24px 18px;border-top:1px solid var(--line)}
.composer-inner{width:min(880px,100%);margin:auto}
.composer{display:flex;align-items:flex-end;gap:10px;padding:9px 10px 9px 16px;border:1px solid rgba(154,140,255,.32);border-radius:18px;background:rgba(14,20,38,.82);backdrop-filter:blur(12px);box-shadow:0 12px 35px rgba(0,0,0,.3);transition:.2s}
.composer:focus-within{border-color:rgba(154,140,255,.8);box-shadow:0 0 0 4px rgba(154,140,255,.1),0 12px 35px rgba(0,0,0,.3)}
textarea{flex:1;min-width:0;resize:none;min-height:43px;max-height:150px;border:0;outline:0;background:transparent;padding:12px 3px;font-size:13.5px;line-height:1.5}
textarea::placeholder{color:#76839f}
.send-btn{flex:0 0 43px;height:43px;border:0;border-radius:13px;background:linear-gradient(135deg,#a595ff,#6555db);color:#fff;cursor:pointer;font-size:20px;box-shadow:0 5px 20px rgba(111,91,230,.45);transition:.2s}
.send-btn:hover{transform:translateY(-2px);filter:brightness(1.15)}
.send-btn:disabled{opacity:.45;cursor:wait;transform:none}
.composer-hint{color:#6c7893;font-size:10px;text-align:center;margin-top:9px}
.mark svg{width:32px;height:32px;filter:drop-shadow(0 0 6px #8d7cf5)}
.hero-orb{position:relative;width:160px;height:160px;display:grid;place-items:center;margin-bottom:16px}
.hero-orb:before,.hero-orb:after{content:"";position:absolute;inset:14px;border-radius:50%;border:1px solid rgba(154,140,255,.5);animation:rip 3.6s ease-out infinite}
.hero-orb:after{animation-delay:1.8s;border-color:rgba(95,224,242,.45)}
@keyframes rip{0%{transform:scale(.6);opacity:.9}100%{transform:scale(1.8);opacity:0}}
.hero-orb svg{width:130px;height:130px;filter:drop-shadow(0 0 20px rgba(139,124,255,.9));animation:flt 6s ease-in-out infinite}
@keyframes flt{50%{transform:translateY(-7px)}}
.features{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:16px}
.features span{border:1px solid var(--line);background:rgba(10,15,30,.6);border-radius:10px;padding:7px 11px;font-size:11px;color:#bfc9e0}
.features b{color:var(--cyan);font-weight:600}
.topbar{position:relative}
.topbar:after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:1px;background:linear-gradient(90deg,transparent,#9a8cff,#5fe0f2,transparent);background-size:200% 100%;animation:sweep 4s linear infinite}
@keyframes sweep{to{background-position:-200% 0}}
.topbar-right{display:flex;align-items:center;gap:8px}
.stats{display:flex;gap:6px}
.stats span{border:1px solid var(--line);background:rgba(255,255,255,.03);border-radius:20px;padding:7px 11px;color:#9fb0cf;font:10px 'DM Mono',monospace}
.skill-search{margin:0 4px 10px;padding:9px 11px;border-radius:10px;border:1px solid var(--line);background:rgba(255,255,255,.04);color:var(--text);outline:0;font-size:12px}
.skill-search:focus{border-color:rgba(154,140,255,.65)}
.avatar{display:grid;place-items:center}
.message.assistant .message-content{border-left:2px solid rgba(154,140,255,.75)}
.message-content{transition:.2s}.message:hover .message-content{border-color:rgba(154,140,255,.4)}
.mark{width:46px;height:46px;overflow:hidden;border-radius:14px}
.mark canvas{display:block}
.hero-orb{width:280px;height:280px;margin:-10px 0 4px;background:radial-gradient(circle,rgba(110,90,235,.28),rgba(95,224,242,.06) 45%,transparent 68%)}
.hero-orb:before,.hero-orb:after{display:none}
.hero-orb canvas{display:block;filter:drop-shadow(0 0 22px rgba(120,100,255,.55))}
.orb{display:block;width:14px;height:14px;border-radius:50%;background:radial-gradient(circle at 35% 30%,#fff,#9a8cff 45%,#3a3596);box-shadow:0 0 10px #8d7cf5;animation:orbp 2.4s ease-in-out infinite}
@keyframes orbp{50%{box-shadow:0 0 20px #8d7cf5;transform:scale(1.18)}}
.glass{position:relative}
.glass:before{content:"";position:absolute;inset:0;pointer-events:none;border-radius:inherit;background:radial-gradient(420px circle at var(--lx,50%) var(--ly,50%),rgba(154,140,255,.10),transparent 60%)}
.gradient-text{background-size:220% 100%;animation:gt 7s linear infinite}
@keyframes gt{0%,100%{background-position:0 0}50%{background-position:100% 0}}
kbd{font:10px 'DM Mono',monospace;border:1px solid var(--line);border-radius:5px;padding:1px 5px;background:rgba(255,255,255,.05)}
@media(max-width:800px){.stats{display:none}}
@media(max-width:800px){.shell{grid-template-columns:1fr;padding:0;gap:0}.sidebar{display:none}.glass{border-radius:0;border-left:0;border-right:0}.topbar{padding:0 16px}.chat-scroll{padding:20px 14px}.composer-wrap{padding:11px 13px 15px}.message{max-width:95%}}
@media(max-width:450px){.suggestions{grid-template-columns:1fr}}
</style>
</head>
<body>
<canvas id="bg"></canvas><div class="vignette"></div>
<svg width="0" height="0" style="position:absolute"><defs>
<radialGradient id="lg"><stop offset="0" stop-color="#f0ecff"/><stop offset=".55" stop-color="#8d7cf5"/><stop offset="1" stop-color="#4a3fc0"/></radialGradient>
<linearGradient id="lt" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="64" y2="64"><stop offset="0" stop-color="#a99aff"/><stop offset="1" stop-color="#5fe0f2"/></linearGradient></defs>
<symbol id="logo" viewBox="0 0 64 64">
<g stroke="url(#lt)" stroke-width="2.4" fill="none" stroke-linecap="round"><path d="M32 32C24 26 18 20 10 14M17 20L9 24M32 32C40 24 44 18 54 10M45 18L53 22M32 32C42 36 48 40 56 46M49 42L50 53M32 32C26 40 22 46 14 54M23 44L11 46M32 32L32 5M32 17L24 9M32 17L40 8"/></g>
<g fill="#5fe0f2"><circle cx="10" cy="14" r="2.6"/><circle cx="9" cy="24" r="2"/><circle cx="54" cy="10" r="2.6"/><circle cx="53" cy="22" r="2"/><circle cx="56" cy="46" r="2.6"/><circle cx="50" cy="53" r="2"/><circle cx="14" cy="54" r="2.6"/><circle cx="11" cy="46" r="2"/><circle cx="32" cy="5" r="2.6"/><circle cx="24" cy="9" r="2"/><circle cx="40" cy="8" r="2"/></g>
<circle cx="32" cy="32" r="10" fill="url(#lg)"><animate attributeName="r" values="9;11.5;9" dur="2.4s" repeatCount="indefinite"/></circle>
<circle r="2.4" fill="#fff"><animateMotion dur="1.8s" repeatCount="indefinite" path="M32 32C24 26 18 20 10 14"/></circle>
<circle r="2.4" fill="#fff"><animateMotion dur="1.8s" begin=".9s" repeatCount="indefinite" path="M32 32C42 36 48 40 56 46"/></circle>
<circle r="2.4" fill="#fff"><animateMotion dur="1.8s" begin=".45s" repeatCount="indefinite" path="M32 32L32 5"/></circle>
</symbol></svg>
<div class="shell">
    <aside class="sidebar glass">
        <div class="brand"><div class="mark"><canvas class="nlogo" data-s="46" data-seed="5"></canvas></div><div><div class="bname">NEURON</div><div class="bsub">LOCAL INTELLIGENCE</div></div></div>
        <button class="new-chat" onclick="newChat()">＋ &nbsp; New conversation</button>
        <div class="nav-label">CHATS</div>
        <div class="chats-list" id="chatsList"><div class="empty-skills">No chats yet</div></div>
        <div class="skills-section">
        <div class="nav-label">MEMORY / SKILLS</div>
        <input class="skill-search" id="skillSearch" placeholder="Filter skills…" autocomplete="off">
        <div class="skills-list" id="skillsList"><div class="empty-skills">Loading skills…</div></div>
        </div>
        <div class="side-footer"><div class="connection"><span class="status-dot" id="statusDot"></span><span id="connectionText">Connecting to Neuron…</span></div></div>
    </aside>
    <main class="workspace glass">
        <header class="topbar">
            <div><div class="page-title">Neural Workspace</div><div class="page-caption">Your private AI environment</div></div>
            <div class="topbar-right"><div class="stats"><span id="statMsgs">0 msgs</span><span id="statLat">⚡ —</span></div><div class="model-pill"><span class="status-dot" id="modelDot"></span> <span id="modelName">LOCAL MODEL</span></div></div>
        </header>
        <section class="chat-scroll" id="chatScroll">
            <div class="chat-inner" id="messages">
                <div class="welcome" id="welcome">
                    <div class="hero-orb"><canvas class="nlogo" data-s="280" data-seed="11"></canvas></div>
                    <h1>Meet your <span class="gradient-text">Neuron.</span></h1>
                    <p>A local intelligence that can reason, use tools,<br>and build reusable skills as it works.</p>
                    <div class="welcome-tag">✦ &nbsp; PRIVATE · LOCAL · AUTONOMOUS</div>
                    <div class="features"><span><b>●</b> Reasoning</span><span><b>●</b> Tool use</span><span><b>●</b> Self-built skills</span><span><b>●</b> 100% offline</span></div>
                    <div class="suggestions">
                        <button class="suggestion" onclick="useSuggestion('Explain how a neural network learns, in simple terms.')">✧ &nbsp; Explain a complex topic</button>
                        <button class="suggestion" onclick="useSuggestion('Inspect my project workspace and summarize its structure.')">⌘ &nbsp; Explore my workspace</button>
                        <button class="suggestion" onclick="useSuggestion('Calculate 125 * 48 and show the result.')">∑ &nbsp; Calculate something</button>
                        <button class="suggestion" onclick="useSuggestion('What reusable skills do you currently have?')">◈ &nbsp; Review installed skills</button>
                    </div>
                </div>
            </div>
        </section>
        <footer class="composer-wrap"><div class="composer-inner">
            <div class="composer">
                <textarea id="messageInput" rows="1" placeholder="Message Neuron…  (Enter to send · Shift+Enter for new line)"></textarea>
                <button class="send-btn" id="sendButton" aria-label="Send message" onclick="sendMessage()">↑</button>
            </div>
            <div class="composer-hint">Neuron runs locally on your machine · Your messages stay on this device · <kbd>/</kbd> focus · <kbd>Enter</kbd> send</div>
        </div></footer>
    </main>
</div>

<script>
(function(){
const cv=document.getElementById("bg"),cx=cv.getContext("2d");
let W,H,S,sx,sy,off,br=[],pulses=[],motes=[],flash=0,last=0,mx=0,my=0,px=0,py=0;addEventListener("mousemove",e=>{mx=(e.clientX/innerWidth-.5)*-30;my=(e.clientY/innerHeight-.5)*-20;});
const R=(a,b)=>a+Math.random()*(b-a);
function grow(base,ang,len,depth,maxD,out){
  const path=base.slice(),from=path.length-1,n=Math.max(5,Math.floor(len/12));
  let [x,y]=path[path.length-1],bend=R(-.05,.05);
  for(let i=0;i<n;i++){ang+=bend+R(-.2,.2);x+=Math.cos(ang)*len/n;y+=Math.sin(ang)*len/n;path.push([x,y]);}
  const b={path,from,depth,leaf:depth>=maxD};out.push(b);
  if(depth<maxD){const k=Math.random()<.25?3:2;
    for(let i=0;i<k;i++)grow(path,ang+(i-(k-1)/2)*R(.45,.8),len*R(.62,.78),depth+1,maxD,out);}
}
function build(){
  br=[];const r=S*.055;
  for(let i=0;i<9;i++){const a=i/9*6.283+R(-.2,.2);
    grow([[sx+Math.cos(a)*r,sy+Math.sin(a)*r]],a,S*R(.16,.24),0,4,br);}
  const aa=R(-.4,.4)+3.14;grow([[sx+Math.cos(aa)*r,sy+Math.sin(aa)*r]],aa,S*.34,1,3,br);
  off=document.createElement("canvas");off.width=W;off.height=H;const o=off.getContext("2d");
  o.lineCap=o.lineJoin="round";
  for(const pass of [0,1]){
    for(const b of br){
      o.beginPath();o.moveTo(...b.path[b.from]);
      for(let i=b.from+1;i<b.path.length;i++)o.lineTo(...b.path[i]);
      const w=Math.max(.7,S*.006*(4.4-b.depth));
      o.lineWidth=pass?w*.35:w;
      o.strokeStyle=pass?"rgba(235,240,255,.75)":"rgba(130,115,255,.5)";
      o.shadowColor="rgba(120,100,255,.9)";o.shadowBlur=pass?0:S*.025;o.stroke();
      if(b.leaf){const p=b.path[b.path.length-1];o.beginPath();o.arc(p[0],p[1],S*.004,0,6.283);
        o.fillStyle="rgba(150,235,250,.9)";o.shadowColor="#5fe0f2";o.shadowBlur=14;o.fill();}
    }
  }
  motes=Array.from({length:55},()=>({x:R(0,W),y:R(0,H),r:R(2,14),vx:R(-.08,.08),vy:R(-.08,.08),a:R(.03,.13)}));
}
function resize(){
  const d=1;W=cv.width=innerWidth*d;H=cv.height=innerHeight*d;S=Math.min(W,H)*.8;
  sx=W>800?W*.84:W*.5;sy=H*.8;build();
}
function frame(t){
  requestAnimationFrame(frame);const dt=Math.min(50,t-last);last=t;
  cx.clearRect(0,0,W,H);
  const g0=cx.createRadialGradient(sx,sy,0,sx,sy,S*.9);
  g0.addColorStop(0,"rgba(55,40,140,.35)");g0.addColorStop(1,"rgba(4,6,13,0)");
  cx.fillStyle=g0;cx.fillRect(0,0,W,H);
  for(const m of motes){m.x+=m.vx*dt*.1;m.y+=m.vy*dt*.1;if(m.x<-20)m.x=W+20;if(m.x>W+20)m.x=-20;if(m.y<-20)m.y=H+20;if(m.y>H+20)m.y=-20;
    const g=cx.createRadialGradient(m.x,m.y,0,m.x,m.y,m.r);g.addColorStop(0,`rgba(140,180,255,${m.a})`);g.addColorStop(1,"rgba(140,180,255,0)");
    cx.fillStyle=g;cx.fillRect(m.x-m.r,m.y-m.r,m.r*2,m.r*2);}
  const s=1+.018*Math.sin(t/900)+flash*.02;
  px+=(mx-px)*.04;py+=(my-py)*.04;cx.save();cx.translate(sx+px,sy+py);cx.rotate(Math.sin(t/14000)*.05);cx.scale(s,s);cx.translate(-sx,-sy);
  cx.globalAlpha=.85+.15*Math.sin(t/900);cx.drawImage(off,0,0);cx.globalAlpha=1;
  cx.globalCompositeOperation="lighter";
  if(Math.random()<dt/380){const b=br[Math.floor(Math.random()*br.length)];if(b.leaf){pulses.push({b,i:0,v:R(.05,.09)});flash=1;}}
  pulses=pulses.filter(p=>{p.i+=p.v*dt*.06*(S/900);const L=p.b.path.length-1;if(p.i>=L)return false;
    for(let k=0;k<7;k++){const q=p.b.path[Math.max(0,Math.floor(p.i)-k*2)];const rr=S*.011*(1-k/8);
      const g=cx.createRadialGradient(q[0],q[1],0,q[0],q[1],rr*3);g.addColorStop(0,`rgba(170,240,255,${.85-k*.11})`);g.addColorStop(1,"rgba(95,224,242,0)");
      cx.fillStyle=g;cx.fillRect(q[0]-rr*3,q[1]-rr*3,rr*6,rr*6);}
    return true;});
  flash*=.95;
  const sr=S*.07*(1+.07*Math.sin(t/700)+flash*.15);
  let g=cx.createRadialGradient(sx,sy,0,sx,sy,sr*3.2);
  g.addColorStop(0,"rgba(190,175,255,.55)");g.addColorStop(.4,"rgba(110,90,235,.25)");g.addColorStop(1,"rgba(80,60,200,0)");
  cx.fillStyle=g;cx.beginPath();cx.arc(sx,sy,sr*3.2,0,6.283);cx.fill();
  cx.globalCompositeOperation="source-over";
  g=cx.createRadialGradient(sx-sr*.3,sy-sr*.3,0,sx,sy,sr);
  g.addColorStop(0,"#d8d0ff");g.addColorStop(.35,"#8d7cf5");g.addColorStop(.8,"#3a3596");g.addColorStop(1,"#1a1c52");
  cx.fillStyle=g;cx.beginPath();cx.arc(sx,sy,sr,0,6.283);cx.fill();
  g=cx.createRadialGradient(sx+sr*.1,sy+sr*.05,0,sx+sr*.1,sy+sr*.05,sr*.45);
  g.addColorStop(0,"rgba(30,20,90,.8)");g.addColorStop(1,"rgba(30,20,90,0)");
  cx.fillStyle=g;cx.beginPath();cx.arc(sx+sr*.1,sy+sr*.05,sr*.45,0,6.283);cx.fill();
  cx.restore();
}
addEventListener("resize",resize);resize();requestAnimationFrame(frame);
})();

const chatScroll=document.getElementById("chatScroll");
const messagesEl=document.getElementById("messages");
const inputEl=document.getElementById("messageInput");
const sendBtn=document.getElementById("sendButton");
let busy=false;let t0=0;
const welcomeHTML=document.getElementById("welcome").outerHTML;

function scrollToLatest(smooth=true){
    requestAnimationFrame(()=>{chatScroll.scrollTo({top:chatScroll.scrollHeight,behavior:smooth?"smooth":"auto"});});
}

function renderContent(el,text){
    const parts=text.split("```");
    parts.forEach((part,i)=>{
        if(i%2===1){
            const pre=document.createElement("pre");
            pre.textContent=part.replace(/^[\w+-]*\n/,"").replace(/\n$/,"");
            el.appendChild(pre);
        }else if(part){
            el.appendChild(document.createTextNode(i>0?part.replace(/^\n/,""):part));
        }
    });
}

function addMessage(role,text){
    document.getElementById("welcome")?.remove();
    const wrapper=document.createElement("article");
    wrapper.className=`message ${role}`;
    const meta=document.createElement("div");
    meta.className="message-meta";
    const who=document.createElement("span");
    who.textContent=(role==="user"?"YOU":"NEURON")+" · "+new Date().toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"});
    const copy=document.createElement("button");
    copy.className="copy";copy.textContent="COPY";
    copy.addEventListener("click",()=>{navigator.clipboard?.writeText(text);copy.textContent="COPIED";setTimeout(()=>copy.textContent="COPY",1200);});
    if(role!=="user"){const av=document.createElement("span");av.className="avatar";av.innerHTML='<i class="orb"></i>';meta.prepend(av);}
    meta.append(who,copy);
    const content=document.createElement("div");
    content.className="message-content";
    renderContent(content,text);
    wrapper.append(meta,content);
    messagesEl.appendChild(wrapper);
    document.getElementById("statMsgs").textContent=messagesEl.querySelectorAll(".message").length+" msgs";
    scrollToLatest();
}

function showTyping(){
    const row=document.createElement("div");
    row.id="typingIndicator";row.className="typing-row";
    const dots=document.createElement("span");dots.className="dots";
    dots.innerHTML="<i></i><i></i><i></i>";
    const label=document.createElement("span");label.textContent="Neuron is thinking…";
    row.append(dots,label);
    messagesEl.appendChild(row);
    scrollToLatest();
}

function useSuggestion(text){inputEl.value=text;resizeInput();inputEl.focus();sendMessage();}
function resizeInput(){inputEl.style.height="auto";inputEl.style.height=Math.min(inputEl.scrollHeight,150)+"px";}

async function sendMessage(){
    const message=inputEl.value.trim();
    if(!message||busy)return;
    busy=true;sendBtn.disabled=true;t0=performance.now();
    addMessage("user",message);
    inputEl.value="";resizeInput();showTyping();
    try{
        const response=await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message,chat_id:currentChatId||""})});
        const data=await response.json();
        document.getElementById("typingIndicator")?.remove();
        if(!response.ok)throw new Error(data.detail||"Request failed");
        currentChatId=data.chat_id;
        loadChats();
        document.getElementById("statLat").textContent="⚡ "+((performance.now()-t0)/1000).toFixed(1)+"s";
        addMessage("assistant",data.response||"(Empty response)");
    }catch(error){
        document.getElementById("typingIndicator")?.remove();
        addMessage("assistant","Request error: "+error.message);
    }finally{
        busy=false;sendBtn.disabled=false;inputEl.focus();scrollToLatest();
    }
}

inputEl.addEventListener("input",resizeInput);
inputEl.addEventListener("keydown",event=>{
    if(event.key==="Enter"&&!event.shiftKey){event.preventDefault();sendMessage();}
});

async function loadSkills(){
    const list=document.getElementById("skillsList");
    try{
        const response=await fetch("/api/skills");
        if(!response.ok)throw new Error("Could not load skills");
        const data=await response.json();
        list.replaceChildren();
        if(!data.skills||data.skills.length===0){
            const empty=document.createElement("div");
            empty.className="empty-skills";empty.textContent="No skills installed yet";
            list.appendChild(empty);return;
        }
        data.skills.forEach(name=>{
            const button=document.createElement("button");
            button.className="skill";button.textContent="◇  "+name;
            button.addEventListener("click",()=>openSkill(name));
            list.appendChild(button);
        });
    }catch(error){list.textContent="Skills unavailable";}
}

async function openSkill(name){
    try{
        const response=await fetch("/api/skills/"+encodeURIComponent(name));
        const data=await response.json();
        if(!response.ok)throw new Error(data.detail||"Unable to load skill");
        addMessage("assistant","INSTALLED SKILL: "+name+"\n\n"+data.content);
    }catch(error){addMessage("assistant","Could not open skill: "+error.message);}
}

async function checkHealth(){
    const text=document.getElementById("connectionText");
    const dot=document.getElementById("statusDot");
    const modelDot=document.getElementById("modelDot");
    try{
        const response=await fetch("/api/health");
        const data=await response.json();
        if(!response.ok||data.status!=="online")throw new Error("Offline");
        text.textContent="Neuron system online";
        document.getElementById("modelName").textContent=data.model+" · LOCAL";
        dot.classList.remove("offline");modelDot.classList.remove("offline");
    }catch{
        text.textContent="Neuron unavailable";
        dot.classList.add("offline");modelDot.classList.add("offline");
    }
}

let currentChatId=null;

function showWelcome(){
    messagesEl.innerHTML=welcomeHTML;initLogos();
    document.getElementById("statMsgs").textContent="0 msgs";
    scrollToLatest(false);
}

function newChat(){
    if(busy)return;
    currentChatId=null;
    showWelcome();
    loadChats();
    inputEl.focus();
}

async function loadChats(){
    const list=document.getElementById("chatsList");
    try{
        const response=await fetch("/api/chats");
        if(!response.ok)throw new Error("Could not load chats");
        const data=await response.json();
        list.replaceChildren();
        if(!data.chats.length){
            const empty=document.createElement("div");
            empty.className="empty-skills";empty.textContent="No chats yet";
            list.appendChild(empty);return;
        }
        data.chats.forEach(chat=>list.appendChild(chatRow(chat)));
    }catch(error){list.textContent="Chats unavailable";}
}

function chatRow(chat){
    const row=document.createElement("div");
    row.className="chat-item"+(chat.id===currentChatId?" active":"");
    const open=document.createElement("button");
    open.className="chat-open";open.textContent=chat.title;open.title=chat.title;
    open.addEventListener("click",()=>openChat(chat.id));
    const ren=document.createElement("button");
    ren.className="chat-act";ren.textContent="✎";ren.title="Rename";
    ren.addEventListener("click",e=>{e.stopPropagation();startRename(row,chat);});
    const del=document.createElement("button");
    del.className="chat-act";del.textContent="✕";del.title="Delete";
    del.addEventListener("click",e=>{e.stopPropagation();deleteChat(chat);});
    row.append(open,ren,del);
    return row;
}

function startRename(row,chat){
    const input=document.createElement("input");
    input.className="chat-rename-input";input.value=chat.title;input.maxLength=80;
    row.replaceChildren(input);
    input.focus();input.select();
    let done=false;
    const finish=async save=>{
        if(done)return;done=true;
        const title=input.value.trim();
        if(save&&title&&title!==chat.title){
            try{
                const r=await fetch("/api/chats/"+encodeURIComponent(chat.id),{method:"PATCH",headers:{"Content-Type":"application/json"},body:JSON.stringify({title})});
                if(!r.ok)throw new Error("Rename failed");
            }catch(error){addMessage("assistant","Could not rename chat: "+error.message);}
        }
        loadChats();
    };
    input.addEventListener("keydown",e=>{
        if(e.key==="Enter"){e.preventDefault();finish(true);}
        if(e.key==="Escape"){e.preventDefault();finish(false);}
    });
    input.addEventListener("blur",()=>finish(true));
}

async function openChat(id){
    if(busy||id===currentChatId)return;
    try{
        const response=await fetch("/api/chats/"+encodeURIComponent(id));
        const data=await response.json();
        if(!response.ok)throw new Error(data.detail||"Unable to open chat");
        currentChatId=id;
        messagesEl.replaceChildren();
        data.messages.forEach(m=>addMessage(m.role,m.content));
        if(!data.messages.length)showWelcome();
        scrollToLatest(false);
        loadChats();
    }catch(error){addMessage("assistant","Could not open chat: "+error.message);}
}

async function deleteChat(chat){
    if(!confirm('Delete "'+chat.title+'"? This cannot be undone.'))return;
    try{
        const response=await fetch("/api/chats/"+encodeURIComponent(chat.id),{method:"DELETE"});
        if(!response.ok)throw new Error("Delete failed");
        if(chat.id===currentChatId){currentChatId=null;showWelcome();}
        loadChats();
    }catch(error){addMessage("assistant","Could not delete chat: "+error.message);}
}

document.getElementById("skillSearch").addEventListener("input",e=>{
    const q=e.target.value.toLowerCase();
    document.querySelectorAll("#skillsList .skill").forEach(b=>{b.style.display=b.textContent.toLowerCase().includes(q)?"":"none";});
});
addEventListener("keydown",e=>{
    if((e.key==="/"||(e.ctrlKey&&e.key.toLowerCase()==="k"))&&document.activeElement!==inputEl&&document.activeElement.id!=="skillSearch"){e.preventDefault();inputEl.focus();}
});
(function(){
function rng(a){return()=>{a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
window.initLogos=()=>document.querySelectorAll("canvas.nlogo:not([data-ok])").forEach(start);
function start(cv){
  cv.dataset.ok=1;const size=+cv.dataset.s,seed=+cv.dataset.seed||1,rnd=rng(seed),d=Math.min(devicePixelRatio||1,2);
  cv.width=cv.height=size*d;cv.style.width=cv.style.height=size+"px";
  const c=cv.getContext("2d");c.scale(d,d);
  const R=(a,b)=>a+rnd()*(b-a),m=size/2,big=size>100,rs=size*(big?.075:.12),br=[];
  function grow(base,ang,len,dep,max,w){
    const path=base.slice();let[x,y]=path[path.length-1];const n=Math.max(5,len/5|0),bend=R(-.05,.05);
    for(let i=0;i<n;i++){ang+=bend+R(-.17,.17);x+=Math.cos(ang)*len/n;y+=Math.sin(ang)*len/n;path.push([x,y]);}
    br.push({path,from:base.length-1,dep,w,leaf:dep>=max});
    if(dep<max){const k=rnd()<.3?3:2;for(let i=0;i<k;i++)grow(path,ang+(i-(k-1)/2)*R(.5,.85),len*R(.6,.74),dep+1,max,w*.66);}
  }
  const N=big?8:6,mx=big?3:2;
  for(let i=0;i<N;i++){const a=i/N*6.283+R(-.25,.25);grow([[m+Math.cos(a)*rs*.9,m+Math.sin(a)*rs*.9]],a,size*(big?R(.12,.16):R(.1,.13)),0,mx,rs*.34);}
  const off=document.createElement("canvas");off.width=off.height=size*d;const o=off.getContext("2d");o.scale(d,d);o.lineCap=o.lineJoin="round";
  for(const pass of [0,1])for(const b of br){
    const L=b.path.length-b.from-1;
    for(let i=1;i<=L;i++){
      const a=b.path[b.from+i-1],z=b.path[b.from+i],w=Math.max(size*.0035,b.w*(1-.55*i/L));
      o.beginPath();o.moveTo(a[0],a[1]);o.lineTo(z[0],z[1]);
      if(pass){o.lineWidth=w*.6;o.strokeStyle="rgba(228,232,255,.9)";o.shadowBlur=0;}
      else{o.lineWidth=w*1.9;o.strokeStyle="rgba(120,105,250,.5)";o.shadowColor="rgba(110,95,255,.9)";o.shadowBlur=size*.035;}
      o.stroke();
    }
  }
  o.shadowBlur=0;
  for(const b of br){ // spines + terminal bulbs
    const n=b.path.length;
    if(b.dep>=1&&big)for(let i=b.from+2;i<n;i+=2){const p=b.path[i],a=R(0,6.283),l=R(2,5);o.beginPath();o.moveTo(p[0],p[1]);o.lineTo(p[0]+Math.cos(a)*l,p[1]+Math.sin(a)*l);o.lineWidth=.6;o.strokeStyle="rgba(190,200,255,.55)";o.stroke();}
    if(b.leaf){const p=b.path[n-1];o.beginPath();o.arc(p[0],p[1],Math.max(1.2,b.w*.8),0,6.283);o.fillStyle="rgba(140,235,250,.95)";o.shadowColor="#5fe0f2";o.shadowBlur=size*.04;o.fill();o.shadowBlur=0;}
  }
  const pts=[],K=18;for(let i=0;i<K;i++){const a=i/K*6.283,r=rs*R(.88,1.14);pts.push([m+Math.cos(a)*r,m+Math.sin(a)*r]);}
  o.beginPath();const mid=(p,q)=>[(p[0]+q[0])/2,(p[1]+q[1])/2];let s0=mid(pts[K-1],pts[0]);o.moveTo(s0[0],s0[1]);
  for(let i=0;i<K;i++){const q=mid(pts[i],pts[(i+1)%K]);o.quadraticCurveTo(pts[i][0],pts[i][1],q[0],q[1]);}
  let g=o.createRadialGradient(m-rs*.35,m-rs*.4,rs*.05,m,m,rs*1.15);
  g.addColorStop(0,"#efeaff");g.addColorStop(.3,"#a495ff");g.addColorStop(.75,"#4b43b8");g.addColorStop(1,"#1d1a58");
  o.fillStyle=g;o.shadowColor="rgba(140,120,255,.95)";o.shadowBlur=size*.08;o.fill();o.shadowBlur=0;
  o.save();o.clip();
  for(let i=0;i<70;i++){o.fillStyle=`rgba(${rnd()<.5?"255,255,255":"30,20,90"},${R(.05,.14)})`;o.beginPath();o.arc(m+R(-rs,rs),m+R(-rs,rs),R(.4,1.6),0,6.283);o.fill();}
  g=o.createRadialGradient(m+rs*.12,m+rs*.1,0,m+rs*.12,m+rs*.1,rs*.5);g.addColorStop(0,"rgba(25,15,80,.75)");g.addColorStop(1,"rgba(25,15,80,0)");
  o.fillStyle=g;o.fillRect(0,0,size,size);o.restore();
  const leaves=br.filter(b=>b.leaf);let pulses=[],flash=0;
  (function f(t){
    if(!cv.isConnected)return;requestAnimationFrame(f);
    c.clearRect(0,0,size,size);
    const sc=1+.022*Math.sin(t/800+seed)+flash*.025;
    c.save();c.translate(m,m);c.scale(sc,sc);c.translate(-m,-m);
    c.globalAlpha=.88+.12*Math.sin(t/800+seed);c.drawImage(off,0,0,size,size);c.globalAlpha=1;
    c.globalCompositeOperation="lighter";
    if(Math.random()<.03){pulses.push({b:leaves[Math.floor(Math.random()*leaves.length)],i:0});flash=1;}
    pulses=pulses.filter(p=>{p.i+=big?.55:.35;if(p.i>=p.b.path.length-1)return false;
      for(let k=0;k<8;k++){const q=p.b.path[Math.max(0,Math.floor(p.i)-k)],rr=size*(big?.02:.035)*(1-k/9),
        g=c.createRadialGradient(q[0],q[1],0,q[0],q[1],rr*2.6);g.addColorStop(0,`rgba(185,245,255,${.9-k*.1})`);g.addColorStop(1,"rgba(95,224,242,0)");
        c.fillStyle=g;c.fillRect(q[0]-rr*2.6,q[1]-rr*2.6,rr*5.2,rr*5.2);}
      return true;});
    flash*=.94;const gr=rs*(2.6+.4*Math.sin(t/700)+flash);
    g=c.createRadialGradient(m,m,0,m,m,gr);g.addColorStop(0,`rgba(185,170,255,${.4+flash*.3})`);g.addColorStop(1,"rgba(90,70,220,0)");
    c.fillStyle=g;c.beginPath();c.arc(m,m,gr,0,6.283);c.fill();
    c.restore();c.globalCompositeOperation="source-over";
  })(0);
}
})();
addEventListener("mousemove",e=>document.querySelectorAll(".glass").forEach(g=>{const q=g.getBoundingClientRect();g.style.setProperty("--lx",e.clientX-q.left+"px");g.style.setProperty("--ly",e.clientY-q.top+"px");}));
initLogos();
loadSkills();
loadChats();
checkHealth();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    if "--web" in sys.argv:
        run_web()
    else:
        run_cli()