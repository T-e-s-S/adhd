import json

import httpx
import ollama


DEFAULT_MAX_TOOL_ITERATIONS = 4


class GenerationError(Exception):
    """Ollama could not finish a reply."""


def stream_reply(chat, model, messages, tools, on_text):
    """Forward visible text immediately and assemble one complete assistant message."""
    text = []
    calls = []
    stream = None
    try:
        stream = chat(model=model, messages=messages, tools=tools, stream=True)
        for chunk in stream:
            message = chunk.message
            if message.content:
                text.append(message.content)
                if on_text:
                    on_text(message.content)

            # Ollama supplies parsed argument dictionaries, including on the final chunk.
            if message.tool_calls:
                calls.extend(message.tool_calls)

            if chunk.done:
                if chunk.done_reason in ("length", "cancelled", "canceled"):
                    raise GenerationError(f"Incomplete reply ({chunk.done_reason}).")
                return ollama.Message(
                    role="assistant", content="".join(text), tool_calls=calls or None
                )
    except (ollama.ResponseError, httpx.HTTPError, OSError, ValueError) as error:
        raise GenerationError(str(error)) from error
    finally:
        # Release Ollama's HTTP connection even when a client stops consuming text.
        close = getattr(stream, "close", None)
        if close is not None:
            close()

    raise GenerationError("Ollama closed the stream before completing the reply.")


def tool_message(call, tools, on_tool_status=None):
    name = call.function.name
    if on_tool_status:
        on_tool_status(name, "running")

    function = tools.get(name)
    try:
        if function is None:
            result = {"error": f"Unknown tool: {name}"}
        else:
            result = function(**call.function.arguments)
        content = json.dumps(result)
    except Exception as error:
        # A failed call still needs a result so the model can recover.
        result = {"error": f"{type(error).__name__}: {error}"}
        content = json.dumps(result)

    if on_tool_status:
        failed = isinstance(result, dict) and "error" in result
        on_tool_status(name, "error" if failed else "done")
    return {"role": "tool", "tool_name": name, "content": content}


def run_turn(
    prompt, history, *, model, tools, max_tool_iterations=DEFAULT_MAX_TOOL_ITERATIONS,
    chat=ollama.chat, on_text=None, on_tool_status=None,
):
    """Return only completed turns. Callbacks receive text fragments and (tool name, status)."""
    if max_tool_iterations < 0:
        raise ValueError("max_tool_iterations must be nonnegative")

    turn = [{"role": "user", "content": prompt}]
    for iteration in range(max_tool_iterations + 1):
        available = list(tools.values()) if iteration < max_tool_iterations else []
        reply = stream_reply(chat, model, history + turn, available, on_text)
        if reply.tool_calls and not available:
            notice = "Stopped because no more tool calls are permitted for this turn."
            if reply.content:
                notice = "\n" + notice
            if on_text:
                on_text(notice)
            turn.append({"role": "assistant", "content": reply.content + notice})
            break

        turn.append(reply.model_dump(mode="json", exclude_none=True))
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            turn.append(tool_message(call, tools, on_tool_status))

    return turn
