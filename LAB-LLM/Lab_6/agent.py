import re, os, time, glob, platform, subprocess
from datetime import datetime
import pyautogui, psutil
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage, SystemMessage
from langchain_ollama import ChatOllama

@tool
def open_calculator(expression: str) -> str:
    """Open Windows Calculator and calculate a math expression like 25*4."""
    if not re.fullmatch(r"[0-9+\-*/(). ]+", expression):
        return "Invalid expression."
    result = eval(expression)
    subprocess.Popen("calc.exe")
    time.sleep(2)
    pyautogui.write(expression, interval=0.1)
    pyautogui.press("enter")
    return f"{expression} = {result}"

@tool
def get_date_time() -> str:
    """Get the current date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")

@tool
def open_notepad(text: str) -> str:
    """Open Windows Notepad and write the given text."""
    subprocess.Popen("notepad.exe")
    time.sleep(2)
    pyautogui.write(text, interval=0.05)
    return f"Wrote '{text}' in Notepad."

@tool
def find_files(directory: str, extension: str) -> str:
    """Find files in a directory by extension, like pdf or txt."""
    ext = extension.lstrip("*.")
    files = glob.glob(os.path.join(directory, "**", f"*.{ext}"), recursive=True)
    if not files:
        return "No files found."
    return "\n".join(files[:20])

@tool
def create_file(path: str, content: str) -> str:
    """Create a text file at the given path with the given content."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return f"Created {path}"

@tool
def system_info() -> str:
    """Get operating system, processor and memory information."""
    ram = round(psutil.virtual_memory().total / 1024**3, 1)
    return f"OS: {platform.system()} {platform.release()}, CPU: {platform.processor()}, Cores: {os.cpu_count()}, RAM: {ram} GB"

tools = [open_calculator, get_date_time, open_notepad, find_files, create_file, system_info]
tool_map = {t.name: t for t in tools}

llm = ChatOllama(model="llama3.2:3b", temperature=0).bind_tools(tools)
messages = [SystemMessage(content="You are a helpful assistant. Always use the right tool for calculations, date/time, Notepad, file search, file creation and system info.")]

while True:
    q = input("\nYou: ")
    if q.lower() == "exit":
        break
    messages.append(HumanMessage(content=q))
    response = llm.invoke(messages)
    messages.append(response)

    while response.tool_calls:
        for call in response.tool_calls:
            print(f"[TOOL SELECTED] {call['name']}")
            print(f"[TOOL ARGUMENTS] {call['args']}")
            result = tool_map[call["name"]].invoke(call["args"])
            print(f"[TOOL RESULT] {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        response = llm.invoke(messages)
        messages.append(response)

    print(f"\nAgent: {response.content}")
