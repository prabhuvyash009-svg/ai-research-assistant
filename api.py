
from fastapi import FastAPI
from pydantic import BaseModel

from langchain_core.messages import HumanMessage
from research_assistant import graph


app = FastAPI(
    title="AI Research Assistant API",
    description="An AI research assistant powered by LangGraph and Groq.",
    version="1.0.0"
)


class ResearchRequest(BaseModel):
    query: str
    thread_id: str = "api_user_001"


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "AI Research Assistant API is running."
    }


@app.post("/run")
def run_research(request: ResearchRequest):

    config = {
        "configurable": {
            "thread_id": request.thread_id
        }
    }

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=request.query)
            ]
        },
        config=config
    )

    return {
        "thread_id": request.thread_id,
        "query": request.query,
        "answer": result["messages"][-1].content
    }
