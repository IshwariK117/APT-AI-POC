
from data_agent.data_client import api_request


def get_project_object_count(project_id: int):
    """Return the number of objects in an APT project."""
    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/unique-ids/",
    )
    objects = result["data"].get("objects", [])
    return {
        "project_id": project_id,
        "object_count": len(objects),
    }



def get_unique_ids(
    project_id: int,
    object_id: int,
    start_frame: int | None = None,
    end_frame: int | None = None,
):
    params = {}

    if start_frame is not None:
        params["start_frame"] = start_frame

    if end_frame is not None:
        params["end_frame"] = end_frame

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/unique-ids/",
        params=params,
    )

    # Filter the full backend response before sending
    # the result to Claude.
    objects = result["data"].get("objects", [])

    matching_objects = [
        obj for obj in objects
        if obj["object_id"] == object_id
    ]

    return {
        "project_id": project_id,
        "object_id": object_id,
        "objects": matching_objects,
    }



def get_trajectory_info(
    project_id: int,
    object_id: int,
    frame: int,
):
    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/unique-ids/{object_id}/",
        params={"frame": frame},
    )

    return result["data"]


def get_frame_info(
    project_id: int,
    frame: int,
    object_id: int | None = None,
    limit: int = 20,
):
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    result = api_request(
        method="GET",
        endpoint="/api/v1/videos/frame/",
        params={
            "video": project_id,
            "frame": frame,
        },
    )

    data = result["data"]
    objects = data.get("objects", [])

    # The backend may return the nearest previous frame when the requested
    # frame has no data. Report that frame when the response includes it.
    returned_frame = data.get("frame")
    if returned_frame is None:
        returned_frame = data.get("frame_number")
    if returned_frame is None:
        returned_frame = frame

    if object_id is not None:
        objects = [
            obj for obj in objects
            if obj.get("object_id") == object_id
        ]

    total_count = len(objects)
    returned_objects = objects[:limit]

    return {
        "project_id": project_id,
        "frame": returned_frame,
        "total_count": total_count,
        "returned_count": len(returned_objects),
        "truncated": total_count > limit,
        "objects": returned_objects,
    }


def get_frame_objects(
    project_id: int,
    start_frame: int,
    end_frame: int,
    object_id: int | None = None,
    limit: int = 20,
):
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/frame-object-range/",
        params={
            "start": start_frame,
            "end": end_frame,
        },
    )

    data = result["data"]
    objects = data.get("objects", [])

    if object_id is not None:
        objects = [
            obj for obj in objects
            if obj.get("object_id") == object_id
        ]

    total_count = len(objects)
    returned_objects = objects[:limit]

    response = {
        "project_id": project_id,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "total_count": total_count,
        "returned_count": len(returned_objects),
        "truncated": total_count > limit,
        # Limit applies to objects, not the frames nested in each object.
        "objects": returned_objects,
    }

    # Retain backend metadata without forwarding the unbounded object list.
    metadata = {
        key: value
        for key, value in data.items()
        if key != "objects"
    }
    if metadata:
        response["metadata"] = metadata

    return response


def get_trajectory_lengths(
    project_id: int,
    ordering: str | None = None,
    min_length: int | None = None,
    max_length: int | None = None,
    limit: int = 20,
):
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    params = {}

    if ordering is not None:
        params["ordering"] = ordering

    if min_length is not None:
        params["min_length"] = min_length

    if max_length is not None:
        params["max_length"] = max_length

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/trajectory-lengths/",
        params=params,
    )

    data = result["data"]
    trajectories = data.get("trajectories", [])

    return {
        "project_id": project_id,
        "total_count": len(trajectories),
        "returned_count": min(len(trajectories), limit),
        "truncated": len(trajectories) > limit,
        "trajectories": trajectories[:limit],
    }



def find_trajectory_gaps(
    project_id: int,
    object_id: int,
    min_gap: int | None = None,
    limit: int = 20,
):
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    params = {
        "object_id": object_id,
        "limit": limit,
    }

    if min_gap is not None:
        params["min_gap"] = min_gap

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/trajectory-gaps/",
        params=params,
    )

    return result["data"]


def find_project_trajectory_gaps(
    project_id: int,
    min_gap: int | None = None,
    limit: int = 20,
):
    """Retrieve project-wide trajectory gaps from the backend."""
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    params = {"limit": limit}
    if min_gap is not None:
        params["min_gap"] = min_gap

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/trajectory-gaps/project/",
        params=params,
    )
    return result["data"]


def get_next_link_candidates(
    project_id: int,
    object_id: int,
    frame_window: int = 5,
    max_distance: int = 100,
    limit: int = 20,
):
    """Retrieve backend-calculated next-link candidates for an object."""
    params = {
        "object_id": object_id,
        "frame_window": frame_window,
        "max_distance": max_distance,
        "limit": limit,
    }
    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/next-link-candidates/",
        params=params,
    )
    return result["data"]


def get_trajectory_clip_suggestions(
    project_id: int,
    object_id: int,
    start_frame: int | None = None,
    end_frame: int | None = None,
    limit: int = 5,
):
    """Retrieve backend-calculated unusual-movement clip suggestions."""
    if limit < 1 or limit > 20:
        raise ValueError("limit must be between 1 and 20")

    payload = {
        "object_id": object_id,
        "limit": limit,
    }
    if start_frame is not None:
        payload["start_frame"] = start_frame
    if end_frame is not None:
        payload["end_frame"] = end_frame

    result = api_request(
        method="POST",
        endpoint=f"/api/v1/videos/{project_id}/trajectory-clip-suggestions/",
        json=payload,
    )
    return result["data"]
