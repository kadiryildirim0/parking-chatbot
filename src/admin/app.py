from fastapi import FastAPI, HTTPException, Request
import uvicorn
import requests
from time import sleep
from fastapi import BackgroundTasks
import random
import asyncio
import httpx

api = FastAPI(
    title="Administrator",
    version="1.0.0",
    )

async def _delayed_post(notification_data: dict):
    await asyncio.sleep(5)
    random_decision = "APPROVE" if random.randint(1, 10) % 2 == 0 else "REJECT"
    async with httpx.AsyncClient() as client:
        await client.post("http://localhost:8000/admin/decision", json={"thread_id": notification_data["thread_id"], "status": random_decision},)
        
    
@api.post("/admin/notification")
async def notification(notification_data: dict, request: Request, background_tasks: BackgroundTasks):
    background_tasks.add_task(_delayed_post, notification_data)
    return {"message": "Admin notified"}

uvicorn.run(api, port=8001)