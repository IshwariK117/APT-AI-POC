"""Mocked tests for interpolation + link confirmation flow (no backend / LLM calls)."""
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import agent_api
from data_agent.write_operations import confirmation, write_executor

GAP = {"object_id": 3, "gaps": [{"start_frame": 10, "end_frame": 20, "gap_size": 10}]}


@pytest.fixture(autouse=True)
def _clean():
    confirmation.cancel_link_action()
    agent_api._pending_data_request = None
    yield
    confirmation.cancel_link_action()


@pytest.fixture
def client():
    return TestClient(agent_api.app)


def _gap_request(client):
    data_result = {
        "text": "Found one gap.",
        "next_link_results": [],
        "gap_results": [{"tool": "find_trajectory_gaps", "data": GAP}],
    }
    with patch.object(agent_api, "route_request", return_value=("DATA", None)), \
         patch.object(agent_api, "ask_data_agent", return_value=data_result), \
         patch.object(agent_api, "interpolate_all_trajectories", create=True) as direct, \
         patch.object(write_executor, "interpolate_all_trajectories") as api:
        r = client.post("/agent/request", json={
            "message": "find the missing frames for object id 3 in project 9",
            "project_id": 9,
        }).json()
    assert not direct.called and not api.called  # never before confirmation
    return r


def test_gap_result_returns_confirmation_required(client):
    r = _gap_request(client)
    assert r["action_type"] == "confirmation_required"
    a = r["action"]
    assert a["action_kind"] == "interpolation"
    assert (a["project_id"], a["object_id"], a["gap_count"]) == (9, 3, 1)
    assert a["action_id"]
    assert confirmation.get_pending_link_action(a["action_id"]) is not None


def test_cancel_does_not_execute_interpolation(client):
    a = _gap_request(client)["action"]
    with patch.object(write_executor, "interpolate_all_trajectories") as api:
        r = client.post("/agent/link/cancel", json={"action_id": a["action_id"]}).json()
    assert r["success"] and "interpolation" in r["response"]
    api.assert_not_called()
    assert confirmation.get_pending_link_action() is None


def test_confirm_executes_interpolation_once(client):
    a = _gap_request(client)["action"]
    with patch.object(write_executor, "interpolate_all_trajectories", return_value={"status": "ok"}) as api, \
         patch.object(write_executor, "find_trajectory_gaps", return_value={"gaps": []}):
        first = client.post("/agent/link/confirm", json={"action_id": a["action_id"]}).json()
        second = client.post("/agent/link/confirm", json={"action_id": a["action_id"]}).json()
    api.assert_called_once_with(9, [3])
    assert first["success"] and "Verified" in first["response"]
    assert second["success"] is False


def test_link_confirmation_still_works(client):
    action = confirmation.create_link_action({
        "project_id": 9, "object_1_id": 1, "object_1_start": 0, "object_1_end": 5,
        "object_2_id": 2, "object_2_start": 6, "object_2_end": 9,
    })
    payload = agent_api._confirmation_payload(action)
    assert payload["object_1_id"] == 1 and "action_kind" not in payload
    with patch.object(write_executor, "link_objects", return_value={}) as link, \
         patch.object(write_executor, "get_unique_ids", return_value={"objects": [1]}), \
         patch.object(write_executor, "interpolate_all_trajectories") as interp:
        r = client.post("/agent/link/confirm", json={"action_id": action["action_id"]}).json()
    link.assert_called_once()
    interp.assert_not_called()
    assert r["action_type"] == "link_result" and "linked successfully" in r["response"]


@pytest.mark.parametrize("message", [
    "Fix the Link Suggestions page",
    "Update the Link Suggestions dropdown",
    "Create a next-link suggestions page",
])
def test_link_suggestions_names_are_not_write_intents(message):
    assert agent_api._LINK_REQUEST.search(message) is None


@pytest.mark.parametrize("message", [
    "Link object 0 and object 9101 in project 27",
    "Merge object 10 and object 20",
])
def test_explicit_object_operations_remain_write_intents(message):
    assert agent_api._LINK_REQUEST.search(message) is not None
