import ollama
from tools import get_ram_usage

messages = [{
    "role" : "system",
    "content" : "You are my twin, a personal AI assistant. Keep your responses concise and helpful"
}]
/
while True:
    x = input("Prompt: ")
    if x == "exit":
        break

    messages.append({
        "role" : "user",
        "content": x
    })

    response = ollama.chat(
        model="qwen3.5:9b",
        messages= messages,
        stream= False,
        tools=[get_ram_usage]
        )
    full_answer = ""

    for chunk in response:
        print(chunk.message.content, end = "", flush=True)
        full_answer += chunk.message.content

    messages.append({
        "role" : "assistant",
        "content" : full_answer
    })
    print()

    