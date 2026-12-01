from langchain_core.tools import tool
from langchain_core.messages import AIMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode


# 1. Create a tool
@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


# 2. Register tools
tools = [multiply]


# 3. Create assistant node
def assistant_node(state: MessagesState):

    tool_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "multiply",
                "args": {"a": 12, "b": 5},
                "id": "call_1",
                "type": "tool_call"
            }
        ]
    )

    return {"messages": [tool_call]}


# 4. Build graph
builder = StateGraph(MessagesState)

builder.add_node("assistant", assistant_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_edge("assistant", "tools")
builder.add_edge("tools", END)


# 5. Compile
graph = builder.compile()


# 6. Execute
response = graph.invoke({
    "messages": [
        ("user", "Multiply 12 by 5")
        ]
}) # type: ignore


# 7. Display tool result
print(response["messages"][-1].content)