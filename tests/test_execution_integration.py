from types import SimpleNamespace

from unittest.mock import Mock, patch

import agent_api
import agent_client
import request_router
from data_agent import data_main
from execution_logging import (
    _contexts,
    create_execution_context,
    get_execution_logs,
    reset_execution_context,
    complete_execution,
    log_event,
)


def _latest_logs():
    request_id = next(reversed(_contexts))
    return get_execution_logs(request_id)


def test_router_events_and_request_id():
    response = SimpleNamespace(
        content=[SimpleNamespace(type="text", text="DATA")],
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        stop_reason="end_turn",
    )
    create_execution_context()
    with patch.object(request_router, "_get_client") as client:
        client.return_value.messages.create.return_value = response
        assert request_router.route_request("show gaps", project_id=27) == ("DATA", "")
    logs = get_execution_logs()
    names = [event["event"] for event in logs["events"]]
    assert names[:3] == [
        "ROUTER_STARTED",
        "ROUTER_CLASSIFICATION_COMPLETED",
        "AGENT_SELECTED",
    ]
    assert "ROUTER_COMPLETED" in names
    assert len({event["request_id"] for event in logs["events"]}) == 1
    reset_execution_context()


def test_claude_success_and_failure_events():
    response = SimpleNamespace(
        content=[],
        usage=SimpleNamespace(input_tokens=3, output_tokens=2),
        stop_reason="end_turn",
    )
    client = Mock()
    client.messages.create.return_value = response
    agent_client.client = client
    create_execution_context()
    agent_client.send_message([], [], purpose="DATA")
    assert "CLAUDE_API_RESPONSE_RECEIVED" in [e["event"] for e in get_execution_logs()["events"]]
    reset_execution_context()

    client.messages.create.side_effect = RuntimeError("provider unavailable")
    create_execution_context()
    try:
        agent_client.send_message([], [], purpose="CODE")
    except RuntimeError:
        pass
    assert get_execution_logs()["events"][-1]["event"] == "CLAUDE_API_REQUEST_FAILED"
    reset_execution_context()


def test_chat_fast_path_completes_and_resets_context():
    agent_api._pending_data_request = None
    with patch.object(agent_api, "_simple_chat_response", return_value="Hello"):
        result = agent_api.agent_request(agent_api.AgentRequest(message="hello", project_id=27))
    assert result["agent"] == "CHAT"
    logs = _latest_logs()
    assert logs["status"] == "completed"
    assert logs["events"][-1]["event"] == "EXECUTION_COMPLETED"


def test_context_isolation_for_two_requests():
    first = create_execution_context()
    from execution_logging import log_event
    log_event("FIRST", metadata={"request": 1})
    reset_execution_context()
    second = create_execution_context()
    log_event("SECOND", metadata={"request": 2})
    reset_execution_context()
    assert get_execution_logs(first)["events"][0]["event"] == "FIRST"
    assert get_execution_logs(second)["events"][0]["event"] == "SECOND"


def _tool_response(name="find_trajectory_gaps"):
    block = SimpleNamespace(type="tool_use", name=name, id="tool-1", input={})
    final = SimpleNamespace(type="text", text="done")
    return iter([
        SimpleNamespace(content=[block], stop_reason="tool_use"),
        SimpleNamespace(content=[final], stop_reason="end_turn"),
    ])


def _tool_event_names():
    return [event["event"] for event in get_execution_logs()["events"] if event["event"].startswith("DATA_TOOL_")]


def test_data_tool_success_has_one_completed_terminal_event():
    create_execution_context()
    responses = _tool_response()
    with patch.object(data_main, "send_message", side_effect=lambda *args, **kwargs: next(responses)), \
         patch.object(data_main, "execute_data_tool", return_value={"gaps": []}):
        data_main.ask_data_agent("find gaps")
    assert _tool_event_names() == ["DATA_TOOL_STARTED", "DATA_TOOL_COMPLETED"]
    reset_execution_context()


def test_data_tool_exception_has_one_failed_terminal_event():
    create_execution_context()
    responses = _tool_response()
    with patch.object(data_main, "send_message", side_effect=lambda *args, **kwargs: next(responses)), \
         patch.object(data_main, "execute_data_tool", side_effect=RuntimeError("backend down")):
        data_main.ask_data_agent("find gaps")
    assert _tool_event_names() == ["DATA_TOOL_STARTED", "DATA_TOOL_FAILED"]
    reset_execution_context()


def test_data_tool_error_envelope_has_one_failed_terminal_event():
    create_execution_context()
    responses = _tool_response()
    with patch.object(data_main, "send_message", side_effect=lambda *args, **kwargs: next(responses)), \
         patch.object(data_main, "execute_data_tool", return_value={"status": "error", "message": "bad request"}):
        data_main.ask_data_agent("find gaps")
    assert _tool_event_names() == ["DATA_TOOL_STARTED", "DATA_TOOL_FAILED"]
    reset_execution_context()


