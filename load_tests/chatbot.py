from locust import HttpUser, task, between
import uuid
import random

class ChatbotUser(HttpUser):
    wait_time = between(0.5, 1)
    host = "http://localhost:8000"
    messages = [
        "I want to reserve a parking spot from 2024-07-01 10:00 to 2024-07-01 12:00 for my car with number ABC123. My name is John Doe.",
        "What is the hourly parking rate?",
        "Is EV charging available?"
    ]

    @task
    def chat(self):
        random_thread_id = uuid.uuid4()
        random_message = random.choice(self.messages)
        self.client.post("/chat",
                         headers={"Content-Type": "application/json"},
                         json={"thread_id": str(random_thread_id), "message": random_message})