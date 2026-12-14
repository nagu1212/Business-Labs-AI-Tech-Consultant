from __future__ import annotations
import os, json
from typing import Any
import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title="Meeting to Scope API")
ai = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")) if os.getenv("ANTHROPIC_API_KEY") else None
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5")
KNOWLEDGE = os.getenv("KNOWLEDGE_API_URL", "http://localhost:8000")

class MeetingRequest(BaseModel):
    project_name: str = Field(min_length=2, max_length=150)
    transcript: str = Field(min_length=30, max_length=100000)
    previous_scope: dict[str, Any] | None = None

def ask_brain(question: str) -> dict:
    try:
        response = httpx.post(f"{KNOWLEDGE}/ask", json={"question": question, "top_k": 5}, timeout=45)
        response.raise_for_status()
        return response.json()
    except Exception as exc:
        return {"answer": "Knowledge Brain unavailable; do not assume product settings can solve this.", "sources": [], "needs_human": True, "error": str(exc)}

def claude_json(system: str, user: str, max_tokens: int = 2500) -> dict:
    if ai is None:
        raise HTTPException(503, "Set ANTHROPIC_API_KEY in .env")
    message = ai.messages.create(model=MODEL, max_tokens=max_tokens, system=system,
        messages=[{"role":"user","content":user}])
    raw = "".join(b.text for b in message.content if getattr(b, "type", "") == "text")
    try:
        return json.loads(raw.replace("```json", "").replace("```", "").strip())
    except json.JSONDecodeError:
        raise HTTPException(502, "Model did not return valid JSON; retry or review transcript.")

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/generate")
def generate(req: MeetingRequest):
    # Agent 1: extract needs and ambiguities.
    discovery = claude_json(
        "You are a senior business analyst. Extract facts only. Return JSON keys: summary, goals, stakeholders, requirements (array), assumptions (array), open_questions (array), risks (array). Mark ambiguous statements as open questions.",
        f"Project: {req.project_name}\nTranscript:\n{req.transcript}", 2200)
    # Agent 2: query existing product capabilities through Task 1 API.
    lookup_questions = discovery.get("requirements", [])
    capability_checks = []
    for item in lookup_questions[:12]:
        capability_checks.append({"requirement": item, "knowledge": ask_brain(str(item))})
    # Agent 3: scope, estimate and proposal. Estimates are ranges, not promises.
    planning = claude_json(
        "You are a technical delivery lead. Return JSON keys: scope_in (array), scope_out (array), tasks (array of objects with task, role, min_hours, max_hours, rationale, dependencies), estimate (object with min_hours,max_hours,assumptions), proposal (object with overview, deliverables, timeline, exclusions, commercial_notes), approval_required (boolean). Use product configuration before custom development when supported by evidence. Never invent rates or fixed prices. Flag uncertainty.",
        "Discovery:\n"+json.dumps(discovery)+"\nProduct capability checks:\n"+json.dumps(capability_checks),
        3000)
    result = {"project_name": req.project_name, "discovery": discovery,
              "capability_checks": capability_checks, "delivery_plan": planning,
              "human_approval_required": True}
    if req.previous_scope:
        diff = claude_json(
            "Compare old and new project scopes. Return JSON keys: unchanged (array), changed (array), added (array), removed (array), out_of_scope_or_extra_quote (array), recommendation. Do not silently add work.",
            "Previous approved scope:\n"+json.dumps(req.previous_scope)+"\nNew proposed scope:\n"+json.dumps(result), 1600)
        result["change_analysis"] = diff
    return result
