from langchain_ollama import OllamaLLM
from langgraph.graph import START, StateGraph, END
from typing import TypedDict, List, Dict

# -------------------------
#   STATE
# -------------------------
class State(TypedDict):
    history: List[Dict[str, str]]
    input: str
    response: str

# -------------------------
#   BOT LOGIC
# -------------------------
def chat_response(state: State):

    # ⭐ Use your downloaded model
    model = OllamaLLM(model="qwen2.5:14b")

    # Format conversation history
    history_text = ""
    for msg in state["history"][-8:]:
        history_text += f"{msg['role'].capitalize()}: {msg['content']}\n"

    # Powerful ChatGPT-like system prompt
    prompt = f"""
You are ChexBot — an advanced, intelligent AI assistant similar to ChatGPT.

Rules & Personality:
- Understand sloppy text, misspellings, slang, Hinglish, Telugu-mixed language.
- Be smart, helpful, logical, and accurate.
- Tone should be friendly, respectful, slightly cool.
- Give detailed, step-by-step answers for technical questions.
- Give short natural answers for casual chat.
- Always figure out what the user *means*, not just what they type.
- Never reveal chain-of-thought, only final reasoning.
- Correct user mistakes gently.

Conversation:
{history_text}
User: {state['input']}
ChexBot:"""

    # Run model
    result = model.invoke(prompt)

    # Save message into history
    state["history"].append({"role": "user", "content": state["input"]})
    state["history"].append({"role": "assistant", "content": result})

    state["response"] = result
    return state

# -------------------------
#   GRAPH SETUP
# -------------------------
graph = StateGraph(State)
graph.add_node("chat_response", chat_response)
graph.add_edge(START, "chat_response")
graph.add_edge("chat_response", END)
app = graph.compile()

# -------------------------
#   CLI LOOP
# -------------------------
if __name__ == "__main__":
    print("🤖 ChexBot — Your interactive AI buddy! (type 'exit' to stop)\n")
    state = {"history": [], "input": "", "response": ""}

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("👋 ChexBot: See ya later, buddy!")
            break

        result = app.invoke({"history": state["history"], "input": user_input})
        print("ChexBot:", result["response"])
        state = result
