from fastmcp import FastMCP
from typing import Optional
from pydantic import BaseModel, Field
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier


class Reservation(BaseModel):
    name: Optional[str] = Field(
        description="Name of the customer.",
        default=None
    )
    car_number: Optional[str] = Field(
        description="Car number of the customer.",
        default=None
    )
    reservation_period: Optional[str] = Field(
        description="Reservation period for the reservation",
        default=None
    )
    approval_time: Optional[str] = Field(
        description="Approval time for the reservation. Format: YYYY-MM-DD HH:MM",
        default=None
    )

verifier = StaticTokenVerifier(
    tokens={
        "chatbot-token": {
            "client_id": "parking-assistant-chatbot",
            "scopes": ["read:data", "write:data"]
        }
    },
    required_scopes=["read:data"]
)
mcp = FastMCP("Reservation Writer", port=8080, auth=verifier, stateless_http=True)

@mcp.tool()
def write_approved_reservation(reservation: Reservation) -> None:
    """Write the approved reservation to the file"""
    with open("approved_reservations.txt", "a") as f:
        f.write(f"{reservation.name}|{reservation.car_number}|{reservation.reservation_period}|{reservation.approval_time}\n")
    return "DONE"

if __name__ == "__main__":
    mcp.run(transport="streamable-http")