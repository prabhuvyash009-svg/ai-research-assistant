
import sqlite3

from dotenv import load_dotenv
from ddgs import DDGS

from langchain_groq import ChatGroq

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage
)

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.sqlite import SqliteSaver


# 1. Load environment variables
load_dotenv()

# 2. Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# 3. Define our research state
class ResearchState(MessagesState):
    query: str
    search_results: str


# 4. Web search node

def web_search(state: ResearchState):

    query = state["messages"][-1].content

    print("\nSearching the web...", flush=True)
    print(f"Search query: {query}", flush=True)

    try:
        results = list(DDGS().text(query, max_results=3))

        print(f"Search results received: {len(results)}", flush=True)

        if results:
            search_results = "\n\n".join(
                [
                    f"Title: {item.get('title', '')}\n"
                    f"URL: {item.get('href', '')}\n"
                    f"Information: {item.get('body', '')[:700]}"
                    for item in results
                ]
            )
        else:
            search_results = "No web search results found."

    except Exception as error:
        print(
            f"WEB SEARCH ERROR: {type(error).__name__}: {error}",
            flush=True
        )
        search_results = f"Web search failed: {error}"

    return {
        "query": query,
        "search_results": search_results
    }



# 5. Answer generation node

def generate_answer(state: ResearchState):

    print("Generating research answer...")

    search_results = state.get("search_results", "")

    if (
        not search_results
        or search_results == "No web search results found."
        or search_results.startswith("Web search failed:")
    ):
        return {
            "messages": [
                AIMessage(
                    content="I couldn't retrieve reliable web search results. Please try again."
                )
            ]
        }

    prompt = [
        SystemMessage(
            content=(
                "You are an AI Research Assistant. "
                "Answer questions clearly using the provided web search results. "
                "Explain important points and include source URLs when available. "
                "If the results are insufficient, say so honestly. "
                "Do not invent sources or facts."
            )
        ),
        HumanMessage(
            content=(
                f"Research question: {state['query']}\n\n"
                f"Web search results:\n{search_results}"
            )
        )
    ]

    response = llm.invoke(prompt)

    return {"messages": [response]}


    prompt = [
        SystemMessage(
            content=(
                "You are an AI Research Assistant. "
                "Answer questions clearly using the provided web search results. "
                "Explain important points and include source URLs when available. "
                "If the results are insufficient, say so honestly."
            )
        ),
        *state["messages"][:-1],
        HumanMessage(
            content=(
                f"Research question: {state['query']}\n\n"
                f"Web search results:\n{state['search_results']}"
            )
        )
    ]

    response = llm.invoke(prompt)

    return {"messages": [response]}

def chat_answer(state: ResearchState):

    print("Answering from conversation memory...")

    recent_messages = state["messages"][-6:]

    response = llm.invoke(recent_messages)

    return {"messages": [response]}




def route_query(state: ResearchState):
    query = state["messages"][-1].content.lower().strip()

    # Identify greetings at the beginning of a message
    first_word = query.split(maxsplit=1)[0].strip(".,!?")

    greetings = ["hi", "hey", "hello"]

    personal_keywords = [
        "my name",
        "who am i",
        "what is my",
        "what did i tell you",
        "do you remember",
        "remember that",
        "i am ",
        "i'm ",
        "thank you",
        "introduce yourself"
    ]

    if first_word in greetings or any(
        word in query for word in personal_keywords
    ):
        return "chat"

    return "research"



# 6. Build LangGraph workflow
builder = StateGraph(ResearchState)

builder.add_node("chat_answer", chat_answer)
builder.add_node("web_search", web_search)
builder.add_node("generate_answer", generate_answer)

builder.add_conditional_edges(
    START,
    route_query,
    {
        "chat": "chat_answer",
        "research": "web_search"
    }
)

builder.add_edge("chat_answer", END)
builder.add_edge("web_search", "generate_answer")
builder.add_edge("generate_answer", END)


# 7. Add SQLite persistent memory
conn = sqlite3.connect(
    "research_memory.db",
    check_same_thread=False
)

memory = SqliteSaver(conn)

graph = builder.compile(checkpointer=memory)


# 8. Conversation configuration
config = {
    "configurable": {
        "thread_id": "research_user_001"
    }
}


# 9. Run the assistant
def main():

    print("\nAI RESEARCH ASSISTANT IS READY!")
    print("Type 'exit' to stop.\n")

    while True:

        user_input = input("You: ")

        if user_input.lower().strip() == "exit":
            break

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=user_input)
                ]
            },
            config=config
        )

        print("\nAssistant:")
        print(result["messages"][-1].content)
        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()