from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool

# 1. Define State
class ResearchState(TypedDict):
    question: str
    answer: str

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers and return the result."""
    return a * b

# 2. Router Node
def router(state: ResearchState):
    question = state["question"].lower()

    if "calculate" in question or "multiply" in question:
        return {"answer": "calculator"}

    else:
        return {"answer": "research"}


# 3. Calculator Node
def calculator_node(state: ResearchState):
    number1 = int(input("Enter the first number: "))
    number2 = int(input("Enter the second number: "))

    result = multiply.invoke({
        "a": number1,
        "b": number2
    })

    return {
        "answer": f"The calculation result is {result}"
    }


# 4. Research Node
def research_node(state: ResearchState):
    return {
        "answer": "This question needs research."
    }


# 5. Routing Function
def decide_path(state: ResearchState):
    return state["answer"]


# 6. Build Graph
builder = StateGraph(ResearchState)

builder.add_node("router", router)
builder.add_node("calculator", calculator_node)
builder.add_node("research", research_node)

builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    decide_path,
    {
        "calculator": "calculator",
        "research": "research"
    }
)

builder.add_edge("calculator", END)
builder.add_edge("research", END)

# 7. Compile
graph = builder.compile()


# 8. Run
user_question = input("What do you want to calculate? ")

result = graph.invoke({
    "question": user_question,
    "answer": ""
})

print("Final result:", result)