"""Every tool-using agent gets to hand in an answer.

A react agent can end without one: it keeps calling tools after its budget is used up until the
message limit stops it, or its conversation outgrows the served context and the server refuses the
next request. Neither says anything about its picks. ``finishing(agent, ...)`` stops the agent when
the tool budget, the turns or the context run out, then asks once, without tools, for the answer.

The reason is stored per sample as ``final_step`` (``budget``, ``turns`` or ``context``; absent when
the model submitted by itself). When that last request itself is too long, the oldest tool outputs
are left out of it; the transcript keeps them.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from inspect_ai.agent import Agent, AgentState, agent
from inspect_ai.model import ChatMessage, ChatMessageTool, ChatMessageUser, get_model
from inspect_ai.util import store

FINAL_REQUEST = ("You cannot use tools any more. Reply now with your final answer only: the one JSON object "
                 "asked for in the question, with your best values from the work above.")
# Sent once when that reply describes an answer without the JSON object: a format reminder, no new information.
FORMAT_REQUEST = "Your reply has no JSON object. Write only the JSON object asked for in the question."
JSON_OBJECT = re.compile(r"\{[^{}]*\"[^{}]*:")
OMITTED = "[output left out to fit the context]"
# vLLM's two refusals of a conversation that fills the context (HTTP 400).
CONTEXT_ERROR = re.compile(r"maximum context length|max_tokens must be at least 1\b", re.I)
# Tokens kept free for the next turn: one reply (4096) and a few tool outputs, plus the last request.
CONTEXT_RESERVE = 10_000


def is_context_error(e: BaseException) -> bool:
    return bool(CONTEXT_ERROR.search(str(e)))


def stop_reason(state: AgentState, *, max_calls: int, max_messages: int, context: int | None) -> str | None:
    """Why the agent must answer now, or None while it may go on."""
    if store().get("tool_calls_used", 0) >= max_calls:
        return "budget"
    if len(state.messages) >= max_messages:
        return "turns"
    use = state.output.usage if state.output else None
    if context and use and use.total_tokens > context - CONTEXT_RESERVE:
        return "context"
    return None


def without_oldest_outputs(messages: list[ChatMessage], share: float) -> list[ChatMessage]:
    """A copy with the oldest ``share`` of the tool outputs replaced by a note."""
    at = [i for i, m in enumerate(messages) if isinstance(m, ChatMessageTool)]
    drop = set(at[:round(share * len(at))])
    return [m.model_copy(update={"content": OMITTED}) if i in drop else m for i, m in enumerate(messages)]


async def final_answer(state: AgentState) -> AgentState:
    state = await _ask(state, FINAL_REQUEST)
    if not JSON_OBJECT.search(state.output.completion or ""):
        store().set("final_step_reminded", True)
        state = await _ask(state, FORMAT_REQUEST)
    return state


async def _ask(state: AgentState, request: str) -> AgentState:
    state.messages.append(ChatMessageUser(content=request))
    shares = (0.0, 0.5, 0.8, 1.0)
    for share in shares:
        try:
            out = await get_model().generate(without_oldest_outputs(state.messages, share))
        except Exception as e:  # noqa: BLE001 - only a full context is retried
            if not is_context_error(e) or share == shares[-1]:
                raise
            continue
        if out.stop_reason == "model_length" and share != shares[-1]:
            continue
        state.output = out
        state.messages.append(out.message)
        store().set("final_step_outputs_omitted", share)
        break
    return state


@agent
def finishing(build: Callable[[Any], Agent], *, max_calls: int, max_messages: int, context: int | None) -> Agent:
    """``build(on_continue)`` makes the react agent; ``on_continue`` stops it when it must answer."""

    async def execute(state: AgentState) -> AgentState:
        async def on_continue(st: AgentState) -> bool:
            why = stop_reason(st, max_calls=max_calls, max_messages=max_messages, context=context)
            if why:
                store().set("final_step", why)
            return why is None

        try:
            state = await build(on_continue)(state)
        except Exception as e:  # noqa: BLE001 - several tool outputs in one turn can still overfill the context
            if not is_context_error(e):
                raise
            store().set("final_step", "context")
        return await final_answer(state) if store().get("final_step") else state

    return execute
