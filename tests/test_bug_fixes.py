"""Mocked unit and API tests for Plan 01 bug fixes and configuration hygiene."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import agent_api
import agent_client
import agent_tools
import api_key_manager
from data_agent.write_operations import confirmation, write_executor
from data_agent.write_operations.write_client import LinkBackendError


@pytest.fixture(autouse=True)
def _reset_state():
    confirmation.cancel_link_action()
    agent_api._pending_data_request = None
    agent_api._pending_link_request = None
    agent_api._pending_candidate_selection = None
    agent_api._recent_conversation = []
    yield
    confirmation.cancel_link_action()
    agent_api._pending_data_request = None
    agent_api._pending_link_request = None
    agent_api._pending_candidate_selection = None
    agent_api._recent_conversation = []


@pytest.fixture
def client():
    return TestClient(agent_api.app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model" in payload
    assert isinstance(payload["key_configured"], bool)


def test_confirm_link_returns_success_false_on_backend_error(client):
    action = confirmation.create_link_action({
        "project_id": 9,
        "object_1_id": 1,
        "object_1_start": 0,
        "object_1_end": 5,
        "object_2_id": 2,
        "object_2_start": 6,
        "object_2_end": 9,
    })
    with patch.object(write_executor, "link_objects", side_effect=LinkBackendError("Overlap detected")):
        result = client.post("/agent/link/confirm", json={"action_id": action["action_id"]}).json()

    assert result["success"] is False
    assert result["action_type"] == "link_error"
    assert "Overlap detected" in result["response"]
    assert confirmation.get_pending_link_action() is None


def test_confirm_interpolation_returns_success_false_on_error(client):
    action = confirmation.create_interpolation_action({
        "project_id": 9,
        "object_id": 3,
        "object_ids": [3],
        "gap_count": 1,
    })
    with patch.object(write_executor, "interpolate_all_trajectories", side_effect=RuntimeError("Backend down")):
        result = client.post("/agent/interpolation/confirm", json={"action_id": action["action_id"]}).json()

    assert result["success"] is False
    assert result["action_type"] == "write_error"
    assert "Backend down" in result["response"]
    assert confirmation.get_pending_link_action() is None


def test_next_link_question_is_not_hijacked_by_link_regex(client):
    with patch.object(agent_api, "route_request", return_value=("DATA", "")) as router, \
         patch.object(agent_api, "ask_data_agent", return_value="Candidate is object 8.") as data_agent:
        result = client.post("/agent/request", json={
            "message": "Which object should I link next for object 3 in project 9?",
            "project_id": 9,
        }).json()

    router.assert_called_once()
    data_agent.assert_called_once()
    assert result["success"] is True
    assert result["agent"] == "DATA"
    assert "Candidate is object 8." in result["response"]
    assert agent_api._pending_link_request is None


def test_next_link_phrase_is_not_hijacked_and_prepares_confirmation(client):
    data_result = {
        "text": "Found candidate object 8.",
        "next_link_results": [{
            "source_object_id": 3,
            "source_end_frame": 100,
            "candidates": [{"object_id": 8, "start_frame": 105, "coordinate_distance": 12.4}],
        }],
        "gap_results": [],
    }
    with patch.object(agent_api, "route_request", return_value=("DATA", "")) as router, \
         patch.object(agent_api, "ask_data_agent", return_value=data_result) as data_agent, \
         patch.object(write_executor, "get_unique_ids", side_effect=[
             {"objects": [{"object_id": 3, "start_frame": 0, "end_frame": 100}]},
             {"objects": [{"object_id": 8, "start_frame": 105, "end_frame": 200}]},
         ]):
        result = client.post("/agent/request", json={
            "message": "next link for object 3 in project 9",
            "project_id": 9,
        }).json()

    router.assert_called_once()
    data_agent.assert_called_once()
    assert result["action_type"] == "confirmation_required"
    assert result["action"]["object_1_id"] == 3
    assert result["action"]["object_2_id"] == 8


def test_conceptual_link_question_routes_to_chat(client):
    with patch.object(agent_api, "route_request", return_value=("CHAT", "Linking merges two tracks.")) as router:
        result = client.post("/agent/request", json={
            "message": "How does object linking work?",
        }).json()

    router.assert_called_once()
    assert result["agent"] == "CHAT"
    assert result["response"] == "Linking merges two tracks."


def test_pending_interpolation_chat_text_does_not_raise_key_error(client):
    confirmation.create_interpolation_action({
        "project_id": 9,
        "object_id": 3,
        "object_ids": [3],
        "gap_count": 2,
    })
    with patch.object(write_executor, "interpolate_all_trajectories", return_value={"status": "ok"}) as interp, \
         patch.object(write_executor, "find_trajectory_gaps", return_value={"gaps": []}):
        preview = client.post("/agent/request", json={"message": "confirm link"}).json()
        confirmed = client.post("/agent/request", json={"message": "confirm interpolation"}).json()

    assert preview["action_type"] == "confirmation_required"
    assert preview["action"]["action_kind"] == "interpolation"
    interp.assert_called_once_with(9, [3])
    assert confirmed["success"] is True
    assert confirmed["action_type"] == "write_result"


def test_agent_client_refreshes_when_api_key_changes(monkeypatch, tmp_path):
    env_file = tmp_path / ".env"
    monkeypatch.setattr(api_key_manager, "ENV_PATH", env_file)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-first-key-123456")
    agent_client.reset_client()

    created_keys = []

    def fake_anthropic(api_key):
        created_keys.append(api_key)
        return MagicMock()

    with patch.object(agent_client.anthropic, "Anthropic", side_effect=fake_anthropic):
        first = agent_client._get_client()
        same = agent_client._get_client()
        assert first is same

        api_key_manager.save_key("sk-ant-second-key-789012", model="claude-sonnet-5-5")
        second = agent_client._get_client()
        assert second is not first

    assert created_keys == ["sk-ant-first-key-123456", "sk-ant-second-key-789012"]
    agent_client.reset_client()


def test_get_project_root_validates_lazily(monkeypatch):
    monkeypatch.setattr(agent_tools, "FRONTEND_PATH", Path("/nonexistent/apt/frontend/path"))
    with pytest.raises(ValueError, match="Frontend directory not found"):
        agent_tools.get_project_root("frontend")
