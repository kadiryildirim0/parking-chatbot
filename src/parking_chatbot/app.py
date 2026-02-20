from fastapi import FastAPI, HTTPException, Request
from parking_chatbot.rag import RAGChain
from parking_chatbot.guardrail import Guardrail
from parking_chatbot.chatbot import Chatbot
from parking_chatbot.setup_utils import setup_store
from langchain_openai import ChatOpenAI
import uvicorn

api = FastAPI(
    title="Parking Assistant",
    version="1.0.0",
)

vector_store = setup_store()
guardrail = Guardrail()
rag_chain = RAGChain(vector_store)
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
chatbot = Chatbot(rag_chain, guardrail, llm)

@api.post("/chat")
async def chat(chat_data: dict, request: Request):
    result = await chatbot.chat(thread_id=chat_data.get("thread_id"), message=chat_data.get("message"))
    response = {"messages": [{"content": m.content, "type": m.type} for m in result["messages"] if m.content and m.type in ("ai", "human")]}
    return response

@api.post("/admin/decision")
async def decision(decision_data: dict, request: Request):
    status = (decision_data or {}).get("status")
    if status not in ("APPROVE", "REJECT"):
        raise HTTPException(status_code=400, detail="status must be either APPROVE or REJECT")
    response = await chatbot.update_reservation(thread_id=decision_data.get("thread_id"), status=decision_data.get("status"))
    return response

@api.get("/chat/{thread_id}")
async def get_chat_history(thread_id: str, request: Request):
    result = await chatbot.graph.aget_state({"configurable": {"thread_id": thread_id}})
    response = {"messages": [{"content": m.content, "type": m.type} for m in result.values["messages"] if m.content and m.type in ("ai", "human")]}
    return response

uvicorn.run(api)