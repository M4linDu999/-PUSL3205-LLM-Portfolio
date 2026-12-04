import re, sqlite3
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langchain_ollama import ChatOllama

# Long-term memory (SQLite)
db = sqlite3.connect("memory.db")
db.execute("CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, fact TEXT)")
db.commit()

def save_memory(fact):
    db.execute("INSERT INTO memories (fact) VALUES (?)", (fact,))
    db.commit()

@tool
def calculator(expression: str) -> str:
    """Calculate a math expression like 25*4."""
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        return "Invalid expression."
    return str(eval(expression))

@tool
def search_student_memory(query: str) -> str:
    """Search saved information about the user, like their name or course."""
    rows = db.execute("SELECT fact FROM memories").fetchall()
    words = [w.lower() for w in query.split() if len(w) > 2]
    hits = [r[0] for r in rows if any(w in r[0].lower() for w in words)]
    hits = hits or [r[0] for r in rows]
    return "\n".join(hits) if hits else "No matching memories found."

tools = [calculator, search_student_memory]
tool_map = {t.name: t for t in tools}
llm = ChatOllama(model="llama3.2:3b", temperature=0)
llm_tools = llm.bind_tools(tools)

# Short-term memory = the messages list
messages = [SystemMessage(content="You are a student assistant. Use search_student_memory when the user asks about themselves. Use calculator for maths.")]

def extract_fact(text):
    prompt = ("If this message tells a personal fact about the user (name, course, hobby, preference), "
              "write it as one short sentence like 'The user's name is Alex'. Otherwise reply NONE.\n\nMessage: " + text)
    out = llm.invoke(prompt).content.strip()
    return None if "NONE" in out.upper() else out

print("=" * 35, "\nSTUDENT AI AGENT (with memory)\n", "=" * 35)
while True:
    q = input("\nYou: ")
    if q.lower() == "exit":
        break

    fact = extract_fact(q)
    if fact:
        save_memory(fact)
        print(f"[SAVED] {fact}")
    else:
        print("[MEMORY] No new information to save.")

    messages.append(HumanMessage(content=q))
    response = llm_tools.invoke(messages)
    messages.append(response)

    while response.tool_calls:
        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            result = tool_map[call["name"]].invoke(call["args"])
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        response = llm_tools.invoke(messages)
        messages.append(response)

    print(f"\nAgent: {response.content}")
