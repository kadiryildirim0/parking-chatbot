from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langgraph.graph import MessagesState, StateGraph, START, END
from pydantic import BaseModel, Field
from typing import Optional, Annotated
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition
from langchain.tools import tool
from langgraph.types import Command
from langchain_core.tools import InjectedToolCallId
from langgraph.checkpoint.memory import MemorySaver
from datetime import date, datetime
from parking_chatbot.admin_client import notify_admin
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent

class Reservation(BaseModel):
    name: Optional[str] = Field(
        description="Name of the customer.",
        default=None
    )
    surname: Optional[str] = Field(
        description="Surname of the customer.",
        default=None
    )
    car_number: Optional[str] = Field(
        description="Car number of the customer.",
        default=None
    )
    start_date: Optional[str] = Field(
        description="Start date for the reservation. Format: YYYY-MM-DD HH:MM",
        default=None
    )
    end_date: Optional[str] = Field(
        description="End date for the reservation. Format: YYYY-MM-DD HH:MM",
        default=None
    )

    def missing_fields(self):
        return [field for field, value in self if value is None]
    
    def has_missing_fields(self):
        return len(self.missing_fields()) > 0

class ChatbotState(MessagesState):
    reservation: Reservation
    admin_response: Optional[str] = Field(default=None)
    approval_time: Optional[str] = Field(default=None)


class Chatbot:
    def __init__(self, rag_chain, guardrail, llm):
        self.llm = llm
        self.guardrail = guardrail
        self.rag_chain = rag_chain
        self.mcp_client = MultiServerMCPClient(
            connections={
                "reservation_writer": {
                    "transport": "streamable_http",
                    "url": "http://localhost:8080/mcp",
                    "headers": {
                        "Authorization": "Bearer chatbot-token"
                    }
                }
            },
        )
        self.system_message = SystemMessage("""
        You are an intelligent parking assistant.

        Your role is to greet users politely and help them with:
        1) General information about the parking facility (location, working hours, prices, availability).
        2) Collecting information for parking space reservations. Don't reserve until you have collected all necessary information.
        """)
        self.graph = self.build_graph()
    
    def tools(self):
        @tool
        def get_current_date() -> str:
            """
            A tool to return todays date.

            Call this before any other functions if you are unaware of the current date.
            """
            return date.today().isoformat()
        
        @tool
        async def generate_info(question: str) -> str:
            """Answer general questions about the parking facility."""
            response = await self.rag_chain.ask(question)
            return response

        @tool
        def collect_reservation_info(reservation: Reservation, tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
            """Collect reservation details from user input."""
            tool_message = ToolMessage(content=str(reservation), name="collect_reservation_info", tool_call_id=tool_call_id)
            return Command(update={"reservation": reservation, "messages": [tool_message]})
        
        return [get_current_date, generate_info, collect_reservation_info]


    async def assistant(self, state: ChatbotState):
        response = await self.llm.bind_tools(self.tools()).ainvoke([self.system_message] + state["messages"])
        return {"messages": response}

    async def safety_guard(self, state: ChatbotState):
        if not state["messages"]:
            return None

        last_message = state["messages"][-1]
        if not isinstance(last_message, AIMessage):
            return None

        if not await self.guardrail.is_safe(state["messages"]):
            last_message.content = "I cannot assist with that."

        return None

    async def admin_notification(self, state: ChatbotState, config: RunnableConfig):
        reservation = state["reservation"]
        notify_request = {"thread_id": config["configurable"]["thread_id"], "reservation": reservation.model_dump()}
        await notify_admin(notify_request)
        return {"messages": AIMessage(content="Admin has been notified about the reservation request.")}

    def admin_approval(self, state: ChatbotState):
        pass
    
    async def reservation_finalization(self, state: ChatbotState):
        if state['admin_response'] == 'APPROVE':
            tools = await self.mcp_client.get_tools()
            writer_agent = create_agent(self.llm, tools)
            message= f"""
            Finalize the reservation based on the following details and admin response
            Reservation details: {state['reservation'].model_dump()}
            Admin response: {state['admin_response']}
            Approval time: {state['approval_time']}"""

            await writer_agent.ainvoke({"messages": [HumanMessage(content=message)]})
            return {"messages": AIMessage(content="Your reservation has been approved by the admin.")}
        else:
            return {"messages": AIMessage(content="Your reservation has been rejected by the admin.")}

    def is_reservation_fields_ready(self, state: ChatbotState):
        if "reservation" in state and not state["reservation"].has_missing_fields():
            return "yes"
        else:
            return "no"

    def build_graph(self):
        graph_builder = StateGraph(ChatbotState)
        graph_builder.add_node("assistant", self.assistant)
        graph_builder.add_node("tools", ToolNode(tools=self.tools()))
        graph_builder.add_node("safety_guard", self.safety_guard)
        graph_builder.add_node("admin_notification", self.admin_notification)
        graph_builder.add_node("admin_approval", self.admin_approval)
        graph_builder.add_node("reservation_finalization", self.reservation_finalization)

        graph_builder.add_edge(START, "assistant")
        graph_builder.add_conditional_edges("assistant", tools_condition, {"tools": "tools", END: "safety_guard"})
        graph_builder.add_conditional_edges("tools", self.is_reservation_fields_ready, {"no": "assistant", "yes": "admin_notification"})
        graph_builder.add_edge("safety_guard", END)
        graph_builder.add_edge("admin_notification", "admin_approval")
        graph_builder.add_edge("admin_approval", "reservation_finalization")
        graph_builder.add_edge("reservation_finalization", END)

        memory = MemorySaver()
        return graph_builder.compile(interrupt_before=["admin_approval"], checkpointer=memory)

    async def chat(self, thread_id: str, message: str):
        config = {"configurable": {"thread_id": thread_id}}
        messages = [HumanMessage(content=message)]
        return await self.graph.ainvoke({"messages": messages}, config=config)

    async def update_reservation(self, thread_id: str, status: str):
        thread = {"configurable": {"thread_id": thread_id}}
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M")
        await self.graph.aupdate_state(thread, {"admin_response": status, "approval_time": current_time}, as_node="admin_approval")
        return await self.graph.ainvoke(None, config=thread)