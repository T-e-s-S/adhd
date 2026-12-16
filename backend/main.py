import argparse
from contextlib import closing

from agent import DEFAULT_MAX_TOOL_ITERATIONS, run_turn
from history import load_messages, open_history, save_turn
from tools import TOOLS


model = "qwen3.5:9b"
system_message = {
    "role": "system",
    "content": (
        "You are my twin, a personal AI assistant. Keep your responses concise and helpful. "
        "Use get_ram_usage for current RAM readings. Report memory sizes in GiB."
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--max-tool-iterations", type=int, default=DEFAULT_MAX_TOOL_ITERATIONS,
        help="Maximum rounds of tool calls per prompt (default: %(default)s).",
    )
    args = parser.parse_args()
    if args.max_tool_iterations < 0:
        parser.error("--max-tool-iterations must be nonnegative")

    with closing(open_history()) as db:
        while True:
            prompt = input("Prompt: ")
            if prompt == "exit":
                break

            history = [system_message, *load_messages(db)]
            turn = run_turn(
                prompt, history, model=model, tools=TOOLS,
                max_tool_iterations=args.max_tool_iterations,
            )
            save_turn(db, turn)
            print(turn[-1].get("content", ""))


if __name__ == "__main__":
    main()
