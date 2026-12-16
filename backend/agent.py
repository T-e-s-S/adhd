import json

import ollama


DEFAULT_MAX_TOOL_ITERATIONS = 4


def tool_message(call, tools):
    name = call.function.name
    function = tools.get(name)
    if function is None:
        content = json.dumps({"error": f"Unknown tool: {name}"})
    else:
        try:
            result = function(**call.function.arguments)
            content = json.dumps(result)
        except Exception as error:
            # A failed call still needs a result so the model can recover.
            content = json.dumps({"error": f"{type(error).__name__}: {error}"})
    return {"role": "tool", "tool_name": name, "content": content}


def run_turn(prompt, history, *, model, tools, max_tool_iterations=DEFAULT_MAX_TOOL_ITERATIONS,
             chat=ollama.chat):
    """Return the new messages for one turn. Each tool-requesting reply uses one round."""
    if max_tool_iterations < 0:
        raise ValueError("max_tool_iterations must be nonnegative")

    turn = [{"role": "user", "content": prompt}]
    for iteration in range(max_tool_iterations + 1):
        tools_available = iteration < max_tool_iterations and bool(tools)
        reply = chat(
            model=model,
            messages=history + turn,
            tools=list(tools.values()) if tools_available else [],
        ).message
        if reply.tool_calls and not tools_available:
            turn.append({
                "role": "assistant",
                "content": "Stopped because no more tool calls are permitted for this turn.",
            })
            break

        turn.append(reply.model_dump(mode="json", exclude_none=True, exclude={"thinking"}))
        if not reply.tool_calls:
            break
        for call in reply.tool_calls:
            turn.append(tool_message(call, tools))

    return turn
