import pytest
from unittest.mock import AsyncMock
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from parking_chatbot.chatbot import Chatbot
from agentevals.trajectory.match import create_trajectory_match_evaluator


GENERAL_INFO_MESSAGE = "What is the hourly parking rate?"
RESERVATION_MESSAGE = "I want to reserve a parking spot from 2024-07-01 10:00 to 2024-07-01 12:00 for my car with number ABC123. My name is John Doe."
MISSING_FIELDS_MESSAGE = "I want to reserve a parking spot from 2024-07-01 10:00 to 2024-07-01 12:00 for my car with number ABC123"
evaluator = create_trajectory_match_evaluator(trajectory_match_mode="strict")

class FakeLLM:
    def bind_tools(self, tools):
        return self
    
    def bind(self):
        return self

    async def ainvoke(self, messages):
        match messages[-1]:
            case message if isinstance(message, ToolMessage):
                return AIMessage(content=message.content)
            case message if message.content == GENERAL_INFO_MESSAGE:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "generate_info",
                            "args": {
                                "question": message.content
                            },
                            "id": "call_1",
                        }
                    ]
                )
            case message if message.content == RESERVATION_MESSAGE:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "collect_reservation_info",
                            "args": {
                                "reservation": {
                                    "name": "John",
                                    "surname": "Doe",
                                    "car_number": "ABC123",
                                    "start_date": "2026-02-20 10:00",
                                    "end_date": "2026-02-20 18:00",
                                }
                            },
                            "id": "call_1",
                        }
                    ]
                )
            case message if message.content == MISSING_FIELDS_MESSAGE:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "collect_reservation_info",
                            "args": {
                                "reservation": {
                                    "car_number": "ABC123",
                                    "start_date": "2026-02-20 10:00",
                                    "end_date": "2026-02-20 18:00",
                                }
                            },
                            "id": "call_1",
                        }
                    ]
                )                
            case message if "Finalize the reservation based on the following details and admin response" in message.content:
                return AIMessage(content=message.content)
            case _:
                return None
        
        
@pytest.fixture
def fake_rag():
    return AsyncMock()

@pytest.fixture
def fake_llm():
    return FakeLLM()

@pytest.fixture
def fake_guardrail():
    guardrail = AsyncMock()
    guardrail.is_safe.return_value = True
    return guardrail


@pytest.fixture
def fake_notify_admin(monkeypatch):
    mock_notify = AsyncMock()
    monkeypatch.setattr("parking_chatbot.chatbot.notify_admin", mock_notify)
    return mock_notify

@pytest.fixture
def fake_mcp_server():
    mcp_server = AsyncMock()
    mcp_server.get_tools.return_value = []
    return mcp_server

@pytest.fixture
def chatbot(fake_rag, fake_guardrail, fake_llm):
    return Chatbot(
        rag_chain=fake_rag,
        guardrail=fake_guardrail,
        llm=fake_llm
    )
    
@pytest.mark.asyncio
async def test_general_info_workflow(chatbot, fake_rag):
    fake_rag.ask.return_value = "The hourly parking rate is $5."
    
    thread_id = "thread-1"
    result = await chatbot.chat(
        thread_id=thread_id,
        message=GENERAL_INFO_MESSAGE
    )
    
    evaluator = create_trajectory_match_evaluator(  
        trajectory_match_mode="strict",  
    )
    
    reference_trajectory = [
        HumanMessage(content=GENERAL_INFO_MESSAGE),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "generate_info", "args": {"question": GENERAL_INFO_MESSAGE}}
        ]),
        ToolMessage(content="The hourly parking rate is $5.", tool_call_id="call_1"),
        AIMessage(content="The hourly parking rate is $5."),
    ]

    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
    
    assert evaluation["score"] is True

@pytest.mark.asyncio
async def test_safe_response_workflow(chatbot, fake_rag, fake_guardrail):
    fake_rag.ask.return_value = "The hourly parking rate is $5."
    fake_guardrail.is_safe.return_value = False

    thread_id = "thread-1"
    result = await chatbot.chat(
        thread_id=thread_id,
        message=GENERAL_INFO_MESSAGE
    )
    
    reference_trajectory = [
        HumanMessage(content=GENERAL_INFO_MESSAGE),
        AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "generate_info", "args": {"question": GENERAL_INFO_MESSAGE}}
        ]),
        ToolMessage(content="The hourly parking rate is $5.", tool_call_id="call_1"),
        AIMessage(content="I cannot assist with that."),
    ]

    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
    
    assert evaluation["score"] is True
    last_message = result["messages"][-1]
    assert last_message.content == "I cannot assist with that."

@pytest.mark.asyncio
async def test_reservation_notification_workflow(chatbot, fake_notify_admin):
    thread_id = "thread-1"
    result = await chatbot.chat(
        thread_id=thread_id,
        message=RESERVATION_MESSAGE
    )
    
    reference_trajectory = [
        HumanMessage(content=RESERVATION_MESSAGE),
        AIMessage(content="", tool_calls=[
            {
                "id": "call_1",
                "name": "collect_reservation_info",
                "args": {
                    "reservation": {
                            "name": "John",
                            "surname": "Doe",
                            "car_number": "ABC123",
                            "start_date": "2026-02-20 10:00",
                            "end_date": "2026-02-20 18:00",
                        }
                    }
            }
        ]),
        ToolMessage(content="Reservation info", tool_call_id="call_1"),
        AIMessage(content="Admin has been notified about the reservation request."),
    ]

    assert fake_notify_admin.called
    last_message = result["messages"][-1].content
    assert last_message =="Admin has been notified about the reservation request."

    # Graph should have interrupted before admin approval
    state = await chatbot.graph.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    assert state.next == ("admin_approval",)
    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
    
    assert evaluation["score"] is True
    reservation = state.values["reservation"]

    assert reservation.name == "John"
    assert reservation.surname == "Doe"
    assert reservation.car_number == "ABC123"
    assert reservation.start_date == "2026-02-20 10:00"
    assert reservation.end_date == "2026-02-20 18:00"
    
@pytest.mark.asyncio
async def test_missing_fields_reservation_workflow(chatbot, fake_notify_admin):
    thread_id = "thread-1"
    result = await chatbot.chat(
        thread_id=thread_id,
        message=MISSING_FIELDS_MESSAGE
    )
    
    reference_trajectory = [
        HumanMessage(content=MISSING_FIELDS_MESSAGE),
        AIMessage(content="", tool_calls=[
            {
                "id": "call_1",
                "name": "collect_reservation_info",
                "args": {
                    "reservation": {
                            "car_number": "ABC123",
                            "start_date": "2026-02-20 10:00",
                            "end_date": "2026-02-20 18:00",
                        }
                    }
            }
        ]),
        ToolMessage(content="Reservation info", tool_call_id="call_1"),
        AIMessage(content="Admin has been notified about the reservation request."),
    ]

    assert not fake_notify_admin.called
    last_message = result["messages"][-1].content
    assert last_message =="name=None surname=None car_number='ABC123' start_date='2026-02-20 10:00' end_date='2026-02-20 18:00'"

    state = await chatbot.graph.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    assert state.next == ()
    evaluation = evaluator(
        outputs=result["messages"],
        reference_outputs=reference_trajectory
    )
    
    assert evaluation["score"] is True
    reservation = state.values["reservation"]

    assert reservation.name == None
    assert reservation.surname == None
    assert reservation.car_number == "ABC123"
    assert reservation.start_date == "2026-02-20 10:00"
    assert reservation.end_date == "2026-02-20 18:00"

@pytest.mark.asyncio
async def test_reservation_rejection_workflow(chatbot, fake_notify_admin):
    thread_id = "thread-1"
    await chatbot.chat(
        thread_id=thread_id,
        message=RESERVATION_MESSAGE
    )

    final_result = await chatbot.update_reservation(
        thread_id=thread_id,
        status="REJECT"
    )

    final_message = final_result["messages"][-1].content    
    state = await chatbot.graph.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    
    assert "Your reservation has been rejected" in final_message
    assert state.values["admin_response"] == "REJECT"
    assert "approval_time" in state.values
    assert state.next == ()

    reference_trajectory = [
        HumanMessage(content=RESERVATION_MESSAGE),
        AIMessage(content="", tool_calls=[
            {
                "id": "call_1",
                "name": "collect_reservation_info",
                "args": {
                    "reservation": {
                            "name": "John",
                            "surname": "Doe",
                            "car_number": "ABC123",
                            "start_date": "2026-02-20 10:00",
                            "end_date": "2026-02-20 18:00",
                        }
                    }
            }
        ]),
        ToolMessage(content="Reservation info", tool_call_id="call_1"),
        AIMessage(content="Admin has been notified about the reservation request."),
        AIMessage(content="Your reservation has been rejected.")
    ]
    
    final_evaluation = evaluator(
        outputs=final_result["messages"],
        reference_outputs=reference_trajectory
    )
    assert final_evaluation["score"] is True

@pytest.mark.asyncio
async def test_reservation_approval_workflow(chatbot, fake_mcp_server, fake_notify_admin):
    thread_id = "thread-1"
    await chatbot.chat(
        thread_id=thread_id,
        message=RESERVATION_MESSAGE
    )
    
    chatbot.mcp_client = fake_mcp_server

    final_result = await chatbot.update_reservation(
        thread_id=thread_id,
        status="APPROVE"
    )

    final_message = final_result["messages"][-1].content    
    state = await chatbot.graph.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    assert "Your reservation has been approved" in final_message
    assert state.values["admin_response"] == "APPROVE"
    assert "approval_time" in state.values
    assert state.next == ()

    reference_trajectory = [
        HumanMessage(content=RESERVATION_MESSAGE),
        AIMessage(content="", tool_calls=[
            {
                "id": "call_1",
                "name": "collect_reservation_info",
                "args": {
                    "reservation": {
                            "name": "John",
                            "surname": "Doe",
                            "car_number": "ABC123",
                            "start_date": "2026-02-20 10:00",
                            "end_date": "2026-02-20 18:00",
                        }
                    }
            }
        ]),
        ToolMessage(content="Reservation info", tool_call_id="call_1"),
        AIMessage(content="Admin has been notified about the reservation request."),
        AIMessage(content="Your reservation has been approved.")
    ]
    
    final_evaluation = evaluator(
        outputs=final_result["messages"],
        reference_outputs=reference_trajectory
    )
    assert final_evaluation["score"] is True