"""Local claim-based LLM judge for `tool_use_quality_local` (0.0-1.0 scale)."""

from __future__ import annotations

import json
import threading

from google import genai
from google.genai import types
from pydantic import BaseModel

_local = threading.local()
_JUDGE_MODEL = "gemini-3.8-flash"


class _ClaimVerdict(BaseModel):
    claim: str
    passed: bool
    reason: str


class _Verdict(BaseModel):
    claims: list[_ClaimVerdict]


def _client() -> genai.Client:
    client = getattr(_local, "client", None)
    if client is None:
        client = _local.client = genai.Client()
    return client


def evaluate(instance: dict) -> dict:
    groups = instance.get("rubric_groups") or {}
    tool_group = groups.get("tool_use") or {}
    rubrics = [
        r["content"]["property"]["description"]
        for r in tool_group.get("rubrics") or []
    ]
    if not rubrics:
        rubrics = [
            "The agent invoked appropriate tools with valid arguments, or avoided tools when none were needed.",
        ]

    prompt = (
        "You are a strict evaluator of agent tool-calling traces. Check each claim "
        "against the function_call and function_response events in the trace.\n\n"
        f"Claims:\n{json.dumps(rubrics, indent=2)}\n\n"
        f"User Prompt: {json.dumps(instance.get('prompt', ''))}\n"
        f"Full Agent Trace: {json.dumps(instance.get('agent_data', ''))}\n"
    )
    response = _client().models.generate_content(
        model=_JUDGE_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            response_schema=_Verdict,
        ),
    )
    verdict = response.parsed
    if verdict is None or not verdict.claims:
        return {"score": 0.0, "explanation": response.text or "Empty judge verdict."}

    passed = sum(1 for c in verdict.claims if c.passed)
    score = round(passed / len(verdict.claims), 4)
    failed = [f"FAIL [{c.claim}]: {c.reason}" for c in verdict.claims if not c.passed]
    explanation = "; ".join(failed) if failed else "All tool-use claims passed."
    return {"score": score, "explanation": explanation}
