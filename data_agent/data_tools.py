
from data_agent.data_client import api_request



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


# Upper bound on per-object gap calls made by one project-level request.
MAX_PROJECT_GAP_LOOKUPS = 50
# Gaps kept per object; the largest ones are enough for a project summary.
PROJECT_GAPS_PER_OBJECT = 5


def find_project_trajectory_gaps(
    project_id: int,
    min_gap: int | None = None,
    limit: int = 20,
):
    """Find missing-frame gaps across all objects of a project.

    Reuses existing APIs: one unique-ids call lists the objects, and only
    objects whose frame span exceeds their active frame count (N_frame >
    trk_len) can have gaps, so only those get a trajectory-gaps call.
    """
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")

    result = api_request(
        method="GET",
        endpoint=f"/api/v1/videos/{project_id}/unique-ids/",
    )
    objects = result["data"].get("objects", [])

    # Objects with gaps, most missing frames first.
    candidates = sorted(
        (
            obj for obj in objects
            if obj["N_frame"] > obj["trk_len"]
        ),
        key=lambda obj: (
            -(obj["N_frame"] - obj["trk_len"]),
            obj["object_id"],
        ),
    )
    lookups = candidates[:MAX_PROJECT_GAP_LOOKUPS]

    objects_with_gaps = []
    failed_object_ids = []

    for obj in lookups:
        params = {
            "object_id": obj["object_id"],
            "limit": PROJECT_GAPS_PER_OBJECT,
        }
        if min_gap is not None:
            params["min_gap"] = min_gap

        try:
            gap_result = api_request(
                method="GET",
                endpoint=f"/api/v1/videos/{project_id}/trajectory-gaps/",
                params=params,
            )
        except Exception:
            failed_object_ids.append(obj["object_id"])
            continue

        data = gap_result["data"]
        if data.get("gaps"):
            objects_with_gaps.append({
                "object_id": obj["object_id"],
                "missing_frames": obj["N_frame"] - obj["trk_len"],
                "largest_gap": data.get("largest_gap"),
                "gaps": data["gaps"],
            })

    objects_with_gaps.sort(
        key=lambda item: (
            -(item["largest_gap"]["gap"] if item["largest_gap"] else 0),
            item["object_id"],
        )
    )

    return {
        "project_id": project_id,
        "total_objects": len(objects),
        "objects_with_possible_gaps": len(candidates),
        "objects_checked": len(lookups),
        "lookup_truncated": len(candidates) > len(lookups),
        "objects_with_gaps_found": len(objects_with_gaps),
        "returned_count": min(len(objects_with_gaps), limit),
        "truncated": len(objects_with_gaps) > limit,
        "failed_object_ids": failed_object_ids,
        "gap_limit_per_object": PROJECT_GAPS_PER_OBJECT,
        "objects": objects_with_gaps[:limit],
    }
