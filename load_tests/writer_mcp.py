from locust import HttpUser, task, between

class MCPUser(HttpUser):
    wait_time = between(0.5, 1)
    host = "http://localhost:8080"

    @task
    def process_reservation(self):
        self.client.post("/mcp",
                         headers={"Authorization": "Bearer chatbot-token", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                         json={"jsonrpc":"2.0", "method": "tools/call", "id": 1, "params": {"name": "write_approved_reservation", "arguments": {"reservation": {"name": "John Doe", "car_number": "ABC123", "reservation_period": "2024-07-01 10:00 to 2024-07-01 12:00", "approval_time": "2024-06-30 15:00"}}}})
    
    @task
    def load_tools(self):
        self.client.post("/mcp",
                         headers={"Authorization": "Bearer chatbot-token", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"},
                         json={"jsonrpc":"2.0", "method": "tools/list", "id": 2, "params": {}})
