from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

print("GROQ LLM VERSION IS RUNNING")


# 1. Create chatbot node
def chatbot(state: MessagesState):

    # Send conversation history to Groq
    response = llm.invoke(state["messages"])

    # Return the AI response
    return {
        "messages": [response]
    }


# 2. Build graph
builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)


conn = sqlite3.connect(
    "agent_memory.db",
    check_same_thread=False
)

memory = SqliteSaver(conn)

graph = builder.compile(checkpointer=memory)


# 5. Conversation configuration
config = {
    "configurable": {
        "thread_id": "groq_test_001"
    }
}


# 6. Chat loop
while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    result = graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)]
        },
        config=config
    )

    print("Assistant:", result["messages"][-1].content)
