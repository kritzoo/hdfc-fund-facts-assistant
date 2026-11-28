#!/usr/bin/env python3
"""Phase 7B safety gate for questions going to the Groq answer path.

This module is intentionally thin. The detailed rules already live in the
working Phase 7A retrieval engine (``src/retrieve.py``). Calling
``retrieve.plan_request`` means there is only ONE set of scheme aliases and
ONE set of PII/advice/performance rules in the project.

The only extra job here is to turn the retrieval engine's decision into a
friendly refusal and to make sure a blocked question is never echoed back.
No question text is written to disk or printed by this module.
"""

from dataclasses import dataclass
from typing import Any, Dict

import retrieve


@dataclass
class GuardResult:
    """The decision made before any embedding, database query or LLM call."""

    allowed: bool
    status: str
    message: str
    echo_question: bool


def check_question(question: str, config: Dict[str, Any]) -> GuardResult:
    """Apply the existing facts-only scope checks to a question."""
    plan = retrieve.plan_request(question, config)

    if plan.status == "ready":
        return GuardResult(True, "ready", "Allowed factual question.", True)

    if plan.status == "empty":
        return GuardResult(False, "empty", "Please enter a question.", False)

    if plan.status == "scope_block":
        # plan.reason is written by code and contains no user-provided text.
        return GuardResult(False, "scope_block", plan.reason, False)

    if plan.status == "outside_scope":
        return GuardResult(
            False,
            "outside_scope",
            "That scheme is outside the five approved HDFC sources. "
            "Ask about one of the approved schemes instead.",
            True,
        )

    if plan.status == "clarify":
        return GuardResult(False, "clarify", plan.reason, True)

    # Fail closed for any unexpected status from the retrieval engine.
    return GuardResult(False, "scope_block", "This question could not be checked safely.", False)


def display_question(question: str, guard: GuardResult) -> str:
    """Never echo a question that was blocked by a safety check."""
    cleaned = question.strip()
    if not cleaned or not guard.echo_question:
        return "[withheld — request stopped by safety checks]"
    return cleaned
