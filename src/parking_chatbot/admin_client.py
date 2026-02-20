import httpx

async def notify_admin(notify_request):
    async with httpx.AsyncClient() as client:
        response = await client.post("http://localhost:8001/admin/notification", json=notify_request)
        return {"notification_sent": response.status_code == 200}