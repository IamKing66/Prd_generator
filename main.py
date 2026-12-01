import os
import asyncio
from pathlib import Path
from typing import AsyncGenerator, Dict
from uuid import uuid4
from urllib.parse import unquote

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse, Response
from fastapi.templating import Jinja2Templates
import markdown
from google import genai
from google.genai import types
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="HTMX PRD Generator", debug=True)
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
KIMI_API_KEY = os.getenv("KIMI_API_KEY") or os.getenv("OPENAI_API_KEY")

# Initialize Gemini Client only when configured.
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
kimi_client = None
if KIMI_API_KEY:
    kimi_client = AsyncOpenAI(
        api_key=KIMI_API_KEY,
        base_url="https://api.moonshot.ai/v1",
    )

# Temporary in-memory store for prompt and generated content.
STREAM_STORE: Dict[str, Dict[str, str]] = {}


def sse_event(event_name: str, data: str) -> str:
    """Format a Server Sent Event payload safely."""
    # SSE supports multiline data by repeating the `data:` prefix per line.
    payload = "".join(f"data: {line}\n" for line in data.replace("\r", "").split("\n"))
    return f"event: {event_name}\n{payload}\n"


def is_quota_error(exc: Exception) -> bool:
    error_text = str(exc)
    return "RESOURCE_EXHAUSTED" in error_text or "Quota exceeded" in error_text


def quota_message() -> str:
    return """
    <div id=\"prd-output\" class=\"text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm\">
      ❌ Gemini quota exceeded. Please wait a few minutes or upgrade your Google Cloud plan.
    </div>
    """

# Free-tier friendly model fallback sequence
MODEL_CANDIDATES = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-1.5-flash",
]
KIMI_MODEL = "kimi-k2.5"

SYSTEM_PROMPT = """
You are a Principal Product Manager. Generate a structured, crisp Product Requirement Document (PRD) in Markdown.
Structure the document strictly with the following sections:
1. Executive Summary
2. Problem Statement & Target Audience
3. Functional Requirements (User Stories)
4. Non-Functional Requirements
5. Success Metrics & KPIs
6. Out of Scope
"""

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Renders the dashboard UI cleanly using keyword args for Starlette compatibility."""
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/generate", response_class=HTMLResponse)
async def initiate_generation(
    title: str = Form(...),
    description: str = Form(...),
    provider: str = Form("gemini"),
):
    """
    Form submission handler:
    Returns the SSE container configured with separate swap and close events.
    """
    stream_id = uuid4().hex
    STREAM_STORE[stream_id] = {
        "title": title,
        "description": description,
        "provider": provider if provider in {"gemini", "kimi"} else "gemini",
    }
    stream_url = f"/stream-prd?id={stream_id}"

    return f"""
    <div id="prd-wrapper" hx-ext="sse" sse-connect="{stream_url}" sse-swap="prd_chunk,prd_done" sse-close="prd_done" class="bg-slate-800/40 p-6 rounded-xl border border-slate-700/80">
      <div id="prd-output" class="prose prose-invert max-w-none prose-headings:text-sky-400">
        <p class="text-slate-400 animate-pulse">Connecting to Gemini AI engine...</p>
      </div>
    </div>
    """


@app.get("/stream-prd")
async def stream_prd(request: Request, id: str):
    """
    SSE Streaming route that yields chunked Markdown converted to HTML on the fly.
    Emits 'event: prd_done' on completion to sever the connection on the client side.
    """
    async def event_generator() -> AsyncGenerator[str, None]:
        prompt_item = STREAM_STORE.get(id)
        if prompt_item is None:
            error_html = """
            <div id=\"prd-output\" class=\"text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm\">
              ❌ Stream key expired or invalid. Refresh the page and try again.
            </div>
            """
            yield sse_event("prd_done", error_html.strip())
            return

        user_prompt = f"Product Title: {prompt_item['title']}\nDescription & Context: {prompt_item['description']}"
        
        stream = None
        working_model = None
        quota_exhausted = False

        if prompt_item["provider"] == "kimi":
            if not kimi_client:
                yield sse_event("prd_done", """
                <div id=\"prd-output\" class=\"text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm\">
                  ❌ Kimi/Moonshot API key is missing. Add KIMI_API_KEY to your .env file to use the Kimi provider.
                </div>
                """.strip())
                return
            try:
                print(f"STREAM_PRD: attempting model {KIMI_MODEL}")
                stream = await kimi_client.chat.completions.create(
                    model=KIMI_MODEL,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.7,
                    stream=True,
                )
                working_model = KIMI_MODEL
                print(f"STREAM_PRD: connected to model {KIMI_MODEL}")
            except Exception as e:
                print(f"STREAM_PRD: Kimi failed: {e}")
        else:
            if not client:
                yield sse_event("prd_done", """
                <div id=\"prd-output\" class=\"text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm\">
                  ❌ Gemini API key is missing. Add GEMINI_API_KEY to your .env file to use the Gemini provider.
                </div>
                """.strip())
                return
            # Fallback loop across Gemini candidates to try available models.
            for model_name in MODEL_CANDIDATES:
                try:
                    print(f"STREAM_PRD: attempting model {model_name}")
                    stream = await client.aio.models.generate_content_stream(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=0.7,
                        )
                    )
                    working_model = model_name
                    print(f"STREAM_PRD: connected to model {model_name}")
                    break
                except Exception as e:
                    if is_quota_error(e):
                        quota_exhausted = True
                        print(f"STREAM_PRD: quota error for {model_name}: {e}")
                    else:
                        print(f"STREAM_PRD: model {model_name} failed: {e}")
                    await asyncio.sleep(0.5)
                    continue

        if not stream:
            error_html = quota_message() if quota_exhausted else """
            <div id="prd-output" class="text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm">
              ❌ Failed to connect to Gemini. Please try again.
            </div>
            """
            yield sse_event("prd_done", error_html.strip())
            return

        try:
            accumulated_markdown = ""

            async for chunk in stream:
                if await request.is_disconnected():
                    break

                if prompt_item["provider"] == "kimi":
                    content = chunk.choices[0].delta.content or "" if chunk.choices else ""
                else:
                    content = chunk.text or ""
                accumulated_markdown += content

                html_content = markdown.markdown(
                    accumulated_markdown,
                    extensions=['tables', 'fenced_code', 'toc']
                )

                single_line_html = html_content.replace("\n", " ")

                chunk_html = f"<div id='prd-output' class='prose prose-invert max-w-none prose-headings:text-sky-400 prose-code:text-amber-300'>{single_line_html}</div>"
                yield sse_event("prd_chunk", chunk_html)
                await asyncio.sleep(0.01)

            STREAM_STORE[id]["markdown"] = accumulated_markdown
            clean_title = prompt_item['title'].lower().replace(" ", "_")
            final_rendered_md = markdown.markdown(accumulated_markdown, extensions=['tables', 'fenced_code', 'toc'])

            # Render complete document + pure HTML download form
            final_html = f"""
            <div id="prd-output" class="prose prose-invert max-w-none prose-headings:text-sky-400 prose-code:text-amber-300 mb-6">
              {final_rendered_md}
            </div>
            <div class="pt-4 border-t border-slate-700 flex justify-between items-center">
              <span class="text-xs text-emerald-400 font-medium">✓ Generation Complete ({working_model})</span>
              <form action="/download" method="post" class="inline">
                <input type="hidden" name="download_id" value="{id}">
                <input type="hidden" name="filename" value="{clean_title}_prd.md">
                <button type="submit" class="px-4 py-2 bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium rounded-lg transition-colors flex items-center gap-2">
                  <span>📥 Download PRD (.md)</span>
                </button>
              </form>
            </div>
            """
            
            single_line_final = final_html.replace("\n", " ")
            
            print(f"STREAM_PRD: sending final event for title={prompt_item['title']} model={working_model}")
            yield sse_event("prd_done", single_line_final)
            print(f"STREAM_PRD: final event sent for title={prompt_item['title']}")

        except Exception as e:
            error_html = f"""
            <div id="prd-output" class="text-red-400 p-4 bg-red-950/40 border border-red-500/30 rounded-lg text-sm">
              ❌ Generation Error: {str(e)}
            </div>
            """
            print(f"STREAM_PRD: exception while streaming: {e}")
            yield sse_event("prd_done", error_html.strip())

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/download")
async def download_prd(download_id: str = Form(...), filename: str = Form("prd_document.md")):
    """Server-side file download endpoint."""
    raw_md = STREAM_STORE.get(download_id, {}).get("markdown")
    if raw_md is None:
        return Response("Download data not found.", status_code=404)

    return Response(
        content=raw_md,
        media_type="text/markdown",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"'
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)