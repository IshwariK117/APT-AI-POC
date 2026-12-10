from data_agent.data_tools import find_project_trajectory_gaps, find_trajectory_gaps, get_unique_ids
import logging

from .confirmation import claim_link_action, create_interpolation_action, create_link_action
from .write_client import interpolate_all_trajectories, link_objects


logger = logging.getLogger(__name__)


class LinkPrevalidationError(ValueError):
    def __init__(self, message, project_id, object_1, object_2):
        super().__init__(message)
        self.project_id = project_id
        self.object_1 = object_1
        self.object_2 = object_2


def prepare_link_action(project_id, object_1_id, object_2_id):
    logger.info(
        "Fetching link object details | project_id=%s | object_1_id=%s | object_2_id=%s",
        project_id, object_1_id, object_2_id,
    )
    if object_1_id == object_2_id:
        raise ValueError("The two object IDs must be different.")

    objects = []
    for object_id in (object_1_id, object_2_id):
        result = get_unique_ids(project_id=project_id, object_id=object_id)
        matches = result.get("objects", [])
        if len(matches) != 1:
            raise ValueError(
                f"Object ID {object_id} was expected exactly once, "
                f"but the API returned {len(matches)} records."
            )
        item = matches[0]
        start_frame = item.get("start_frame")
        end_frame = item.get("end_frame")
        if start_frame is None or end_frame is None:
            raise ValueError(
                f"Object ID {object_id} does not have a complete frame range."
            )
        objects.append((item["object_id"], start_frame, end_frame))
        logger.info(
            "Link object lifecycle retrieved | project_id=%s | object_id=%s | "
            "start_frame=%s | end_frame=%s",
            project_id, item["object_id"], start_frame, end_frame,
        )

    first = objects[0]
    second = objects[1]
    if max(first[1], second[1]) <= min(first[2], second[2]):
        raise LinkPrevalidationError(
            "Selected trajectories overlap. Use the overlap operation and choose a preferred object.",
            project_id,
            first,
            second,
        )

    return create_link_action({
        "project_id": project_id,
        "object_1_id": objects[0][0],
        "object_1_start": objects[0][1],
        "object_1_end": objects[0][2],
        "object_2_id": objects[1][0],
        "object_2_start": objects[1][1],
        "object_2_end": objects[1][2],
    })


def execute_confirmed_link(action_id=None):
    logger.info("Confirmed link execution requested")
    action = claim_link_action(action_id)
    if action is None:
        raise ValueError("There is no active, unexpired link confirmation.")

    payload = {
        "object_1_id": action["object_1_id"],
        "object_1_start": action["object_1_start"],
        "object_1_end": action["object_1_end"],
        "object_2_id": action["object_2_id"],
        "object_2_start": action["object_2_start"],
        "object_2_end": action["object_2_end"],
        "operation": "link",
    }
    result = link_objects(action["project_id"], payload)

    logger.info(
        "Post-link verification starting | project_id=%s | surviving_object_id=%s",
        action["project_id"], action["object_1_id"],
    )
    verification = get_unique_ids(
        project_id=action["project_id"],
        object_id=action["object_1_id"],
    )
    verified = len(verification.get("objects", [])) == 1
    logger.info(
        "Post-link verification completed | project_id=%s | surviving_object_id=%s | verified=%s",
        action["project_id"], action["object_1_id"], verified,
    )
    return result, verified, action


def prepare_interpolation_action(project_id, object_id, gap_count):
    if gap_count < 1:
        raise ValueError("No missing trajectory gaps were found.")
    return create_interpolation_action({
        "project_id": project_id,
        "object_id": object_id,
        "object_ids": [object_id] if object_id is not None else None,
        "gap_count": gap_count,
    })


def execute_confirmed_interpolation(action_id=None):
    action = claim_link_action(action_id)
    if action is None or action.get("action_kind") != "interpolation":
        raise ValueError("There is no active, unexpired interpolation confirmation.")
    result = interpolate_all_trajectories(action["project_id"], action.get("object_ids"))
    remaining = None
    try:
        if action.get("object_id") is not None:
            remaining = len(find_trajectory_gaps(
                action["project_id"], action["object_id"]).get("gaps", []))
        else:
            remaining = sum(
                len(item.get("gaps", []))
                for item in find_project_trajectory_gaps(action["project_id"]).get("objects", [])
            )
    except Exception:
        logger.exception("Post-interpolation verification failed")
    return result, action, remaining
