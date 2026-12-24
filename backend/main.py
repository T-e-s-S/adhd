import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

if __package__:
    from . import memory
    from .agent import DEFAULT_MAX_TOOL_ITERATIONS, GenerationError
    from .chat import MEMORY_ERRORS, chat_turn, model, system_message
    from .history import load_messages, open_history
    from .tools import build_tools
else:
    import memory
    from agent import DEFAULT_MAX_TOOL_ITERATIONS, GenerationError
    from chat import MEMORY_ERRORS, chat_turn, model, system_message
    from history import load_messages, open_history
    from tools import build_tools


def display_text(fragment):
    # Prevent terminal escape sequences in model output from altering approval prompts.
    safe = "".join(c for c in fragment if c.isprintable() or c in "\n\t")
    print(safe, end="", flush=True)


def display_tool_status(name, status):
    if status == "running":
        display_text(f"\n[Running {name}... ")
    else:
        print(f"{status}]", flush=True)


def confirm_action(name, details):
    if not sys.stdin.isatty():
        return False
    print(f"\nApprove {name} once?")
    print(json.dumps(details, indent=2, ensure_ascii=True))
    try:
        return input("Type yes to approve, or press Enter to deny: ").strip() == "yes"
    except EOFError:
        return False


def memory_command(prompt, db, messages):
    if prompt.lower().startswith("remember that "):
        return memory.extract(db, prompt[14:], model, confirm_action)
    if prompt != "/memory" and not prompt.startswith("/memory "):
        return None
    arguments = prompt.split(maxsplit=2)
    action = arguments[1] if len(arguments) > 1 else ""
    value = arguments[2] if len(arguments) > 2 else ""
    if action == "list":
        items = memory.list_memories(db)
        return "\n".join(
            f"{item['id']} [{item['category']}] {item['topic']} — {item['text']}"
            for item in items
        ) or "No saved memories."
    if action == "extract":
        for message in reversed(messages):
            if message["role"] == "user":
                return memory.extract(db, message["content"], model, confirm_action)
        return "No previous user message."
    if action == "add" and value:
        return memory.extract(db, value, model, confirm_action)
    if action == "delete" and value.isdecimal():
        return memory.delete_memory(db, int(value), confirm_action)
    if action == "update" and value:
        number, _, text = value.partition(" ")
        for item in memory.list_memories(db):
            if str(item["id"]) == number:
                return memory.save_memory(
                    db, item["category"], item["topic"], text, confirm_action, update_id=item["id"]
                )
        return "Unknown memory ID."
    return "Use /memory list, add <statement>, extract, update <id> <statement>, or delete <id>."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-tool-iterations", type=int, default=DEFAULT_MAX_TOOL_ITERATIONS,
        help="Maximum rounds of tool calls per prompt (default: %(default)s).",
    )
    parser.add_argument(
        "--allow-dir", type=Path, action="append", default=[],
        help="Allow file tools in an existing directory. Repeat for multiple roots.",
    )
    args = parser.parse_args()
    if args.max_tool_iterations < 0:
        parser.error("--max-tool-iterations must be nonnegative")

    roots = [path.expanduser().absolute() for path in args.allow_dir]
    try:
        tools = build_tools(roots, confirm_action)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    with closing(open_history()) as db, closing(memory.open_memory()) as memories:
        while True:
            try:
                prompt = input("Prompt: ")
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if prompt == "exit":
                break

            try:
                messages = load_messages(db)
                try:
                    result = memory_command(prompt.strip(), memories, messages)
                except MEMORY_ERRORS as error:
                    print(f"Memory operation failed. {error}")
                    continue
                if result is not None:
                    display_text(result + "\n")
                    continue

                chat_turn(
                    prompt, db, memories, messages=messages, tools=tools, roots=roots,
                    max_tool_iterations=args.max_tool_iterations,
                    on_text=display_text, on_tool_status=display_tool_status,
                    on_memory_error=lambda error: print(f"Continuing without memory lookup. {error}"),
                )
            except KeyboardInterrupt:
                print("\nCancelled. Turn discarded.")
                continue
            except GenerationError as error:
                print(f"\nGeneration failed. Turn discarded. {error}")
                continue

            print()


if __name__ == "__main__":
    main()
