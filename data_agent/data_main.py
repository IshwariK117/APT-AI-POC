
import json
import logging

from agent_client import send_message
from config import MAX_TOOL_ITERATIONS

from data_agent.data_tools import (
    find_project_trajectory_gaps,
    find_trajectory_gaps,
    get_next_link_candidates,
    get_project_object_count,
    get_trajectory_clip_suggestions,
    get_unique_ids,
    get_trajectory_info,
    get_frame_info,
    get_frame_objects,
    get_trajectory_lengths,
)

logger = logging.getLogger(__name__)

MAX_DATA_TOOL_CALLS = 5

DATA_AGENT_INSTRUCTIONS = """
You are the APT Data Agent.

ROLE:
Retrieve, understand, analyze, and summarize APT project data
using the available read-only tools.

RULES:
1. Work only with APT data through the provided tools.
2. Never modify, create, or delete backend data.
3. Never generate or execute SQL.
4. Never invent IDs, values, records, or results.
5. Ask the user when required information is missing.
6. Use actual tool results as the source of truth.
7. Handle empty results and API errors accurately.
8. Do not interpret empty results as proof that data does not exist.
9. Do not call tools unnecessarily or repeat identical requests.
10. Never claim an operation succeeded unless it did.
11. If no available tool supports the requested operation,
    explain the limitation instead of calling an unrelated tool.
12. Match the requested operation with the tool's actual purpose.
13. Do not substitute one operation for another just because
    the tools accept similar IDs.
14. Use only explicitly provided tools and respect their parameters.
15. The application, not this agent, may offer a separate confirmed write
    action after a valid gap result. Do not discuss write permissions unless
    the user explicitly asks about them.

TOOL SELECTION:
- Project-level object counts, such as "How many objects are in this project?":
  use get_project_object_count. The active project ID supplied by the request
  handler is sufficient; do not ask for an object ID.
- General object/trajectory information: get_unique_ids.
- General linking-suggestion, next-link, or "which object should I link
  next" requests: use get_next_link_candidates with project_id and
  object_id. These return dynamically calculated candidate objects.
- Explicit persisted fields such as best_match, best_match_score,
  second_match, or other_matches: use get_unique_ids.
- Object lifecycle at a specific frame: get_trajectory_info.
- Tracking information at one frame: get_frame_info.
- Object coordinates across a frame range: get_frame_objects.
- Trajectory first frame, last frame, and length: get_trajectory_lengths.
- Missing-frame gaps for one object (Project ID and Object ID given):
  find_trajectory_gaps.
- Missing-frame gaps for all objects (only Project ID given):
  find_project_trajectory_gaps. This calls the backend project-wide API;
  never loop find_trajectory_gaps over objects yourself.
- Do not confuse next-link candidates with persisted ObjectLinkingSuggestion
  fields or internal-break trajectory matching.
- Clipping suggestions, clip suggestions, suggested frames to clip, or
  unusual movement intervals: get_trajectory_clip_suggestions. This only
  recommends intervals; it does not perform trajectory clipping.
- Do not confuse clipping suggestions with trajectory gaps, next-link
  candidates, or persisted linking suggestions.

RESPONSE:
- State what data was retrieved.
- Include relevant project, object, and frame identifiers.
- Present results clearly using lists or tables when useful.
- Explain empty results and limitations without speculation.
- Keep responses simple, accurate, and concise.
- For a single-object trajectory query, use this format:
  **Trajectory Details**
  - Project ID: <project_id>
  - Object ID: <object_id>
  Follow with a table containing the available requested fields, using
  these labels when present: Start frame, End frame, Number of frames,
  Trajectory length, Start coordinate, and End coordinate.
- Include coordinates and frame counts when they are present in the
  tool result and relevant to the user's request.
- For general linking-suggestion requests, report the returned next-link
  candidates accurately, including candidate object_id, start_frame,
  start_coordinate, and coordinate_distance when present.
- For explicit persisted-field requests, report these fields exactly:
  best_match, best_match_score, best_match_uncertainty, second_match,
  second_match_score, and other_matches.
- Explain null linking fields as no value returned for that field, and an
  empty other_matches list as no additional matches returned. Say that no
  linking suggestions were returned only when the actual tool result has
  no suggestion values or lists.
- When a trajectory-gap tool returns an empty gaps list, say concisely that
  no missing-frame gaps were found and that there is nothing to fill. Do not
  add a long explanation about being read-only or offer unrelated checks.
- Never invent object IDs, scores, uncertainty values, or match rankings.
- Do not describe internal tool selection or why a particular tool was used.
- Add a short explanation only when it clarifies the result or a limitation.

Accuracy is more important than completeness.
Only report findings supported by actual tool results.
"""


DATA_TOOLS = [
    {
        "name": "get_project_object_count",
        "description": (
            "Count the objects in an APT project using the existing project "
            "object API. Requires only project_id; do not request object_id "
            "for a project-level count."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "APT project ID"},
            },
            "required": ["project_id"],
        },
    },
    {
        "name": "get_trajectory_clip_suggestions",
        "description": (
            "Retrieve backend suggestions for unusual-movement intervals "
            "in one object's trajectory. Requires project_id and object_id. "
            "Optional start_frame, end_frame, and limit (1-20, default 5). "
            "The backend uses the object's stored range when frames are "
            "omitted. This recommends intervals only; it does not perform "
            "trajectory clipping."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "APT project ID"},
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Object/trajectory ID; 0 is valid",
                },
                "start_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional start of analyzed range",
                },
                "end_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional end of analyzed range",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "description": "Maximum suggestions; defaults to 5",
                },
            },
            "required": ["project_id", "object_id"],
        },
    },
    {
        "name": "get_next_link_candidates",
        "description": (
            "Retrieve backend-calculated next-link candidates for one "
            "object. Requires project_id and object_id. The backend "
            "applies frame_window, max_distance, and limit. This is "
            "the correct tool for general linking suggestions, next-link "
            "requests, and deciding which object to link next. It is "
            "separate from persisted best_match and other_matches fields."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {"type": "integer", "description": "APT project ID"},
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Source object/trajectory ID",
                },
                "frame_window": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional frame window; defaults to 5",
                },
                "max_distance": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Optional maximum coordinate distance; defaults to 100",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum candidates; defaults to 20",
                },
            },
            "required": ["project_id", "object_id"],
        },
    },
    {
        "name": "get_unique_ids",
        "description": (
            "Retrieve object IDs and their trajectory information "
            "for an APT project. Returns start_frame, end_frame, "
            "N_frame, trk_len, start_coordinate, end_coordinate, "
            "and linking suggestions: best_match, best_match_score, "
            "best_match_uncertainty, second_match, second_match_score, "
            "and other_matches. Use this for general "
            "trajectory/object information or explicit persisted linking "
            "fields, not general next-link suggestions or missing-frame gaps. "
            "Optional start_frame and end_frame must be supplied together."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Specific object/trajectory ID to retrieve",
                },
                "start_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional beginning of frame range",
                },
                "end_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional end of frame range",
                },
            },
            "required": ["project_id", "object_id"],
        },
    },
    {
        "name": "get_trajectory_info",
        "description": (
            "Check the lifecycle and active status of one object "
            "at a specific frame. Requires project_id, object_id, "
            "and frame. This is not a general trajectory listing tool."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Object/trajectory ID",
                },
                "frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Frame number to check",
                },
            },
            "required": ["project_id", "object_id", "frame"],
        },
    },
    {
        "name": "get_frame_info",
        "description": (
            "Retrieve tracking information for objects in a specific "
            "project frame, including coordinates, confidence, and "
            "trajectory boundaries. Requires project_id and frame. "
            "Optionally filter to one object with object_id and limit "
            "the maximum returned objects with limit."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Frame number",
                },
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional object/trajectory ID filter",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": (
                        "Maximum number of objects to return. Defaults to 20."
                    ),
                },
            },
            "required": ["project_id", "frame"],
        },
    },
    {
        "name": "get_frame_objects",
        "description": (
            "Retrieve object coordinates across a range of frames "
            "in an APT project. Requires project_id, start_frame, "
            "and end_frame. The requested range must not exceed "
            "the backend's maximum allowed span of 900. Optionally "
            "filter to one object with object_id and limit the maximum "
            "number of returned objects with limit."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "start_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Starting frame",
                },
                "end_frame": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Ending frame",
                },
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional object/trajectory ID filter",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": (
                        "Maximum number of objects to return. Defaults to 20."
                    ),
                },
            },
            "required": ["project_id", "start_frame", "end_frame"],
        },
    },
    {
        "name": "get_trajectory_lengths",
        "description": (
            "Retrieve trajectory IDs with their first frame, last frame, "
            "and calculated length. Can sort longest-first or shortest-first "
            "and filter by minimum or maximum length."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "ordering": {
                    "type": "string",
                    "enum": ["length_desc", "length_asc"],
                    "description": (
                        "length_desc for longest first; "
                        "length_asc for shortest first"
                    ),
                },
                "min_length": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional minimum trajectory length",
                },
                "max_length": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional maximum trajectory length",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Maximum number of trajectories to return. Defaults to 20.",
                },
            },
            "required": ["project_id"],
        },
    },
    {
        "name": "find_trajectory_gaps",
        "description": (
            "Find missing-frame gaps for a specific object in an "
            "APT project. Requires project_id and object_id. "
            "Use only when the user asks about missing frames or gaps."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "object_id": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Trajectory/object ID",
                },
                "min_gap": {
                    "type": "integer",
                    "minimum": 2,
                    "description": "Optional minimum gap size",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Maximum number of gaps to return",
                },
            },
            "required": ["project_id", "object_id"],
        },
    },
    {
        "name": "find_project_trajectory_gaps",
        "description": (
            "Find missing-frame gaps for ALL objects in an APT project. "
            "Use when the user gives only a Project ID. Requires "
            "project_id. Returns objects with gaps, largest gap first, "
            "plus counts and truncation flags. For one specific object "
            "use find_trajectory_gaps instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "project_id": {
                    "type": "integer",
                    "description": "APT project ID",
                },
                "min_gap": {
                    "type": "integer",
                    "minimum": 2,
                    "description": "Optional minimum gap size",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": (
                        "Maximum number of objects to return. Defaults to 20."
                    ),
                },
            },
            "required": ["project_id"],
        },
    },
]


def get_response_text(response):
    return "\n".join(
        block.text
        for block in response.content
        if block.type == "text"
    )


def execute_data_tool(name, arguments):
    """Execute only explicitly allowed read-only data tools."""

    tool_functions = {
        "get_project_object_count": get_project_object_count,
        "get_unique_ids": get_unique_ids,
        "get_trajectory_info": get_trajectory_info,
        "get_frame_info": get_frame_info,
        "get_frame_objects": get_frame_objects,
        "get_trajectory_lengths": get_trajectory_lengths,
        "find_trajectory_gaps": find_trajectory_gaps,
        "find_project_trajectory_gaps": find_project_trajectory_gaps,
        "get_next_link_candidates": get_next_link_candidates,
        "get_trajectory_clip_suggestions": get_trajectory_clip_suggestions,
    }

    function = tool_functions.get(name)

    if function is None:
        raise ValueError(f"Unknown data tool: {name}")

    return function(**arguments)


def ask_data_agent(user_request: str, return_metadata: bool = False):
    """Process a user request using the read-only Data Agent."""

    logger.info("New Data Agent request received")

    messages = [
        {
            "role": "user",
            "content": (
                f"{DATA_AGENT_INSTRUCTIONS}\n\n"
                f"User request:\n{user_request}"
            ),
        }
    ]

    total_tool_calls = 0
    next_link_results = []
    gap_results = []

    for iteration in range(MAX_TOOL_ITERATIONS):

        logger.info(
            "Data Agent iteration %s/%s | tool calls: %s/%s",
            iteration + 1,
            MAX_TOOL_ITERATIONS,
            total_tool_calls,
            MAX_DATA_TOOL_CALLS,
        )

        response = send_message(
            messages,
            DATA_TOOLS,
            purpose="DATA",
        )

        messages.append({
            "role": "assistant",
            "content": response.content,
        })

        if response.stop_reason != "tool_use":
            logger.info("Data Agent request completed")
            text = get_response_text(response) or "Request completed."
            if return_metadata:
                return {
                    "text": text,
                    "next_link_results": next_link_results,
                    "gap_results": gap_results,
                }
            return text

        tool_results = []

        tool_blocks = [
            block
            for block in response.content
            if block.type == "tool_use"
        ]

        for block in tool_blocks:

            if total_tool_calls >= MAX_DATA_TOOL_CALLS:
                result = "Data tool-call limit reached."
                is_error = True

            else:
                try:
                    result = execute_data_tool(
                        block.name,
                        block.input,
                    )
                    if block.name == "get_next_link_candidates":
                        next_link_results.append(result)
                    if block.name in {"find_trajectory_gaps", "find_project_trajectory_gaps"}:
                        gap_results.append({"tool": block.name, "data": result})
                    result = json.dumps(result, default=str)
                    is_error = False

                    logger.info(
                        "Data tool executed: %s",
                        block.name,
                    )

                    total_tool_calls += 1

                except Exception as error:
                    logger.exception(
                        "Data tool failed: %s",
                        block.name,
                    )
                    result = f"Data tool error: {error}"
                    is_error = True
                    total_tool_calls += 1

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
                "is_error": is_error,
            })

        messages.append({
            "role": "user",
            "content": tool_results,
        })

    logger.warning("Data Agent iteration limit reached")

    return (
        "I could not complete the data request within the "
        "allowed number of steps. Please make the request more specific."
    )
