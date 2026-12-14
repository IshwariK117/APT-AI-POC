from data_agent.data_client import api_request
import logging


logger = logging.getLogger(__name__)


class LinkBackendError(Exception):
    """A backend link rejection formatted for safe user-facing reporting."""


def link_objects(project_id, payload):
    endpoint = f"/api/v1/videos/{project_id}/link-objects/"
    logger.info(
        "Link backend PUT starting | project_id=%s | object_1_id=%s | object_2_id=%s",
        project_id, payload.get("object_1_id"), payload.get("object_2_id"),
    )
    try:
        result = api_request(method="PUT", endpoint=endpoint, json=payload)
    except Exception as error:
        logger.exception(
            "Link backend PUT failed | project_id=%s | object_1_id=%s | object_2_id=%s",
            project_id, payload.get("object_1_id"), payload.get("object_2_id"),
        )
        response = getattr(error, "response", None)
        details = None
        if response is not None:
            try:
                details = response.json()
            except ValueError:
                details = None

        if isinstance(details, dict):
            errors = details.get("errors")
            if isinstance(errors, list):
                message = "; ".join(str(item) for item in errors)
            else:
                message = details.get("message")
            if message:
                raise LinkBackendError(str(message)) from error
        raise
    logger.info(
        "Link backend response received | project_id=%s | status=%s | succeeded=%s",
        project_id, result.get("status"), result.get("status") == "success",
    )
    return result


def interpolate_all_trajectories(project_id, object_ids=None):
    payload = {} if object_ids is None else {"object_ids": object_ids}
    logger.info(
        "Interpolation backend POST starting | project_id=%s | object_ids=%s",
        project_id, object_ids,
    )
    result = api_request(
        method="POST",
        endpoint=f"/api/v1/videos/{project_id}/interpolate-all-trajectories/",
        json=payload,
        timeout=(10, 120),
    )
    logger.info(
        "Interpolation backend response received | project_id=%s | status=%s",
        project_id, result.get("status"),
    )
    return result
