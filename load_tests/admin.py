from locust import HttpUser, task, between

class AdminUser(HttpUser):
    wait_time = between(0.5, 1)
    host = "http://localhost:8001"

    @task
    def notify_admin(self):
        self.client.post("/admin/notification",
                         headers={"Content-Type": "application/json"},
                         json={"thread_id":"1", "method": "tools/call", "reservation": {"name": "John", "surname": "Doe", "car_number": "ABC123", "start_date": "2024-07-01 10:00", "end_date": "2024-07-01 12:00"}})