
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_client import send_message
from agent_tools import TOOLS, execute_tool
from config import MAX_TOOL_ITERATIONS


logger = logging.getLogger(__name__)

MAX_TOOL_CALLS = 15
MAX_READ_ONLY_TOOL_CALLS = 8

READ_ONLY_TOOLS = {
    "list_files",
    "search_files",
    "search_content",
    "read_file",
    "read_file_range",
}

TASK_TYPES = {"CREATE", "MODIFY"}


def classify_code_task(user_request):
    """Classify edit-oriented requests without an additional model call."""
    if re.search(
        r"\b(modif(?:y|ying|ied)|update|fix|bug|existing|change|correct|repair)\b",
        user_request,
        re.IGNORECASE,
    ):
        return "MODIFY"
    return "CREATE"


def get_tool_name(tool):
    if isinstance(tool, dict):
        return tool.get("name")

    return getattr(tool, "name", None)


def build_creation_response(create_blocks, tool_results):
    """Build the final response after a fully successful create-only turn."""

    if not create_blocks:
        return None

    results_by_id = {
        result.get("tool_use_id"): result
        for result in tool_results
    }

    created_paths = []
    route = None
    route_folder = None

    for block in create_blocks:
        result = results_by_id.get(block.id)
        content = result.get("content", "") if result else ""

        if not result or result.get("is_error") or not content.startswith(
            "Created file:"
        ):
            return None

        created_path = content.removeprefix("Created file:").strip()
        created_paths.append(created_path)

        relative_path = block.input.get("relative_path", "")
        path_parts = relative_path.replace("\\", "/").split("/")

        if (
            block.input.get("project") == "frontend"
            and len(path_parts) >= 4
            and path_parts[:2] == ["src", "app"]
            and path_parts[-1] == "page.tsx"
            and path_parts[2].startswith("ai_generated_")
        ):
            route_folder = path_parts[2]
            route = "/" + "/".join(path_parts[2:-1])

    # Claude occasionally creates the supporting component but stops before
    # creating the route wrapper. Complete that mechanical wrapper here so a
    # generated feature is usable and can be registered in the UI.
    if not route:
        component_paths = [
            block.input.get("relative_path", "")
            for block in create_blocks
            if block.input.get("project") == "frontend"
            and block.input.get("relative_path", "").startswith("src/components/ai_generated_")
            and block.input.get("relative_path", "").endswith((".tsx", ".jsx"))
        ]
        if component_paths:
            component_path = component_paths[0].replace("\\", "/")
            parts = component_path.split("/")
            feature_folder = parts[2]
            component_file = parts[-1]
            component_name = Path(component_file).stem
            # Generated filenames use the required ai_generated_ prefix, but
            # JSX component identifiers must still be PascalCase.
            component_alias = re.sub(
                r"(^|[_-])(.)",
                lambda match: match.group(2).upper(),
                component_name,
            )
            route_folder = feature_folder
            route = f"/{route_folder}"
            route_path = f"src/app/{route_folder}/page.tsx"
            page_content = (
                f"import {component_alias} from "
                f"'@/components/{feature_folder}/{component_file}';\n\n"
                f"export default function {component_alias}Page() {{\n"
                f"  return <{component_alias} />;\n"
                f"}}\n"
            )
            route_result = execute_tool("create_file", {
                "project": "frontend",
                "relative_path": route_path,
                "content": page_content,
            })
            if str(route_result).startswith("Created file:"):
                created_paths.append(route_path)

    preview_url = None
    preview_title = None
    component_created = any(
        block.input.get("project") == "frontend"
        and block.input.get("relative_path", "").startswith(
            "src/components/ai_generated_"
        )
        and block.input.get("relative_path", "").endswith((".tsx", ".jsx"))
        for block in create_blocks
    )
    if not component_created:
        return {
            "text": (
                "The feature was not completed because the required generated "
                "component was not created."
            ),
            "preview_url": None,
            "preview_title": None,
        }
    if route and route_folder:
        feature_name = re.sub(
            r"[^a-zA-Z0-9]+",
            " ",
            route_folder.removeprefix("ai_generated_"),
        ).strip().title()
        response_lines = [
            "Page generated successfully!",
            "",
            f"Your {feature_name} page has been created successfully.",
        ]
        preview_url = route
        preview_title = feature_name
    else:
        return {
            "text": (
                "The feature was not completed because the required Next.js "
                "route page was not created. Expected a file at "
                "src/app/ai_generated_<feature_name>/page.tsx."
            ),
            "preview_url": None,
            "preview_title": None,
        }

    return {
        "text": "\n".join(response_lines),
        "preview_url": preview_url,
        "preview_title": preview_title,
    }


def get_complete_create_file_blocks(tool_blocks):
    """Return only structurally complete create_file requests."""

    return [
        block
        for block in tool_blocks
        if (
            get_value(block, "name") == "create_file"
            and isinstance(get_value(block, "input"), dict)
            and all(
                key in get_value(block, "input")
                for key in ("project", "relative_path", "content")
            )
        )
    ]


def build_modify_response(update_blocks, tool_results):
    """Validate a MODIFY turn and report exactly which files changed."""
    results_by_id = {result.get("tool_use_id"): result for result in tool_results}
    updated_paths = []
    for block in update_blocks:
        result = results_by_id.get(get_value(block, "id"))
        content = result.get("content", "") if result else ""
        if not result or result.get("is_error") or not content.startswith("Updated file:"):
            return None
        updated_paths.append(content.removeprefix("Updated file:").strip())
    if not updated_paths:
        return None
    return {
        "text": "Existing generated feature updated successfully.\n\nModified files:\n"
        + "\n".join(f"- {path}" for path in updated_paths),
        "preview_url": None,
        "preview_title": None,
    }


AGENT_INSTRUCTIONS = """
You are an AI coding assistant for the APT Utility Website.

Your goal is to understand the user's request, inspect only the
necessary project files, and implement the requested feature
using new independent files.

IMPORTANT SAFETY RULES:

1. Never modify, overwrite, rename, or delete original APT
   frontend or backend files. MODIFY tasks may update existing files
   only inside approved ai_generated_* feature folders using update_file.

2. Do not change existing components, pages, APIs,
   configurations, or business logic.

3. CREATE tasks use new files only. MODIFY tasks update the relevant
   existing generated files and must not create a replacement feature.

4. Every new feature must use a dedicated folder named:
   ai_generated_<feature_name>

4a. For every generated UI feature, create both files before finishing:
    - src/app/ai_generated_<feature_name>/page.tsx
    - src/components/ai_generated_<feature_name>/ai_generated_<FeatureName>.tsx
   The page.tsx file must import and render the generated component.
   Use PascalCase for every React component identifier. For example:
   import ClipSuggestions from "@/components/ai_generated_clip_suggestions/ai_generated_ClipSuggestions";
   export default function ClipSuggestionsPage() {
       return <ClipSuggestions />;
   }
   Never use a lowercase identifier in JSX, such as <ai_generated_ClipSuggestions />.
   Do not report success unless the route page was created.

5. For Next.js pages:
   - Create a new route folder inside src/app/.
   - Use the ai_generated_<feature_name> naming convention.
   - Create page.tsx inside that route folder.
   - Example:
     src/app/ai_generated_project_list/page.tsx
   - Create supporting components in:
     src/components/ai_generated_<feature_name>/
   - Supporting component filenames must start with ai_generated_.

6. Follow the existing framework, coding conventions,
   TypeScript patterns, and UI design.

7. Reuse existing APIs wherever possible.
   Never modify existing API implementations.
   When using an existing API helper, inspect and follow its returned response shape exactly;
   do not guess property names such as projects versus results.
   A helper that returns response.json() without a type does NOT reveal its
   response shape. Use the VERIFIED API RESPONSE SHAPES below, or read one
   existing component that calls the helper, and copy its unwrapping logic and
   field names exactly. Never invent keys such as results, id or name.
   Never hide a wrong key behind "?? []" or alternate-key chains (a ?? b ?? c);
   use the single known shape and show an error or empty state otherwise.

VERIFIED API RESPONSE SHAPES (backend envelope is {status, data, ...}):
- getProjectList(page, pageSize) -> {status, data: [{project_id, project_name,
  video_name, last_updated, active_object_count, ...}], pagination:
  {current_page, page_size, total_pages, total_items}}. Projects are in .data,
  NOT .results. Use project_id / project_name. Max page_size is 100.
- getUniqueIds(projectId) -> {status, data: {project_id, objects: [{object_id,
  start_frame, end_frame, trk_len, ...}]}}. Objects are in .data.objects.
  Start/end frame and trajectory length are already in each object entry.
- GET /api/v1/videos/{project_id}/unique-ids/{object_id}/ requires a ?frame=NUM
  query parameter; without it the call returns 400. Avoid it for plain details.
- getTrajectoryGaps(projectId, objectId, {minGap, limit}) is typed and already
  unwraps .data -> {project_id, object_id, largest_gap, gaps: [{start_frame,
  end_frame, gap}]}.

8. Never add buttons or navigation items to existing sidebars.

9. For MODIFY tasks, inspect the existing generated implementation and
   its dependencies before making the smallest necessary update.

10. Never overwrite an existing file.
    Check whether the target path already exists before creation.

11. Never expose secrets or environment variables.

12. Never claim successful implementation or testing without
    actual verification.

IMPLEMENTATION WORKFLOW:

Follow these steps in order.

STEP 1 - UNDERSTAND:
- Identify the feature and the relevant frontend/backend project.
- Break the request into the minimum required implementation tasks.

STEP 2 - INSPECT:
- First, identify the exact API required for the requested feature.
- Use search_files or search_content only when the API location is unknown.
- Do not use multiple searches to discover the same API.
- Read only the identified API helper file.
- Read only one existing component if UI usage or response handling needs clarification.
- Do not inspect unrelated API helpers or components.
- Do not inspect the same file more than once.
- Do not search for alternative APIs if the identified API satisfies the requirement.
- If the API response structure is already clear, do not inspect additional files.
- Maximum inspection budget: 5 successful read-only tool calls.
- Once sufficient information is available, immediately proceed to implementation.

STEP 3 - IMPLEMENT:
- Once the API structure and required usage are understood,
  stop exploring and start implementation.
- Do not continue searching for alternative implementations
  when an existing API already satisfies the requirement.
- For CREATE, create the route page and supporting component with create_file.
- For MODIFY, update the existing generated files with update_file.
- Keep implementation focused on the user's request.
- Do not create unnecessary files.

STEP 4 - VERIFY:
- Confirm that every expected file was successfully created.
- Check the returned file paths and creation results.
- If possible, inspect the newly created files.
- Do not claim that the application works unless it was tested.
- Do not modify original files to fix errors.

IMPORTANT TOOL USAGE:

- Use read-only tools only for necessary inspection.
- Avoid repeated searches and duplicate file reads.
- Prioritize the appropriate write tool once sufficient information is available.
- If information is missing, explain exactly what is missing.
- Never waste remaining tool calls on unrelated exploration.
- If the tool budget is nearly exhausted, prioritize creating
  the required files over additional optional inspection.

AFTER IMPLEMENTATION:

- Explain what was created.
- List all newly created files.
- Mention important functionality and API integrations.
- Provide the application route.
- Include a clickable Markdown link only if page.tsx
  was successfully created.
- Mention testing status accurately.

IMPLEMENTATION PRIORITY:

- Inspect only the files necessary for the requested feature.
- Read the relevant API helper and one usage example.
- Do not repeat searches or reads for information already available.
- Once sufficient information is available, start implementation.
- Prioritize creating the requested files over optional investigation.

TOOL USAGE RULES:

- Use read_file for individual files.
- Use search_content only for directory paths.
- Do not read the same file more than once unless necessary.
- Do not repeatedly inspect unrelated components.
- After inspecting the relevant API and one usage example,
  proceed directly to implementation.
- Use create_file for CREATE and update_file for MODIFY as soon as sufficient information is available.
- Do not spend the entire tool budget on exploration.

RESPONSE FORMAT:

Implemented [feature name].

- Briefly explain the main changes.
- Mention important functionality or API integrations.
- Created: list the new files.
- Testing: mention actual testing status.

[Open <Feature Name>](http://localhost:3000/<route_name>)

Response requirements:
- Keep the final response within 4-6 lines, excluding the link.
- Use 3-4 short bullet points.
- Avoid lengthy explanations and unnecessary suggestions.
- Do not use Markdown backticks around file names or paths.
- Use plain text except for the clickable Markdown link.
"""


PROJECT_MAP_PATH = Path(__file__).with_name("project_map.md")

try:
    PROJECT_MAP = PROJECT_MAP_PATH.read_text(encoding="utf-8")
except OSError:
    PROJECT_MAP = ""
    logger.warning("Project map unavailable: %s", PROJECT_MAP_PATH)

CODE_AGENT_SYSTEM_PROMPT = AGENT_INSTRUCTIONS
if PROJECT_MAP:
    CODE_AGENT_SYSTEM_PROMPT += (
        "\n\nPROJECT MAP (use this before searching the frontend):\n"
        f"{PROJECT_MAP}"
    )


def get_response_text(response):
    return "\n".join(
        block.text
        for block in response.content
        if block.type == "text"
    )


def get_value(item, key, default=None):
    """Read a field from either a dictionary or SDK object."""
    if isinstance(item, dict):
        return item.get(key, default)

    return getattr(item, key, default)


def execute_tool_cached(tool_name, arguments, tool_cache):
    """Reuse results of identical read-only tool calls."""

    if tool_name not in READ_ONLY_TOOLS:
        return execute_tool(tool_name, arguments)

    cache_key = (
        tool_name,
        json.dumps(arguments, sort_keys=True)
    )

    if cache_key in tool_cache:
        logger.info("Using cached result for tool: %s", tool_name)
        return tool_cache[cache_key]

    result = execute_tool(tool_name, arguments)
    tool_cache[cache_key] = result

    return result


def execute_read_tools(tool_blocks, tool_cache):
    """Execute independent read-only tools in parallel."""

    with ThreadPoolExecutor(
        max_workers=min(5, len(tool_blocks))
    ) as executor:

        futures = [
            executor.submit(
                execute_tool_cached,
                block.name,
                block.input,
                tool_cache
            )
            for block in tool_blocks
        ]

        return [future.result() for future in futures]


def clean_assistant_content(content):
    """
    Keep only text and tool-use blocks in conversation history.
    Remove thinking and other blocks before context compaction.
    """
    allowed_types = {"text", "tool_use"}

    return [
        block
        for block in content
        if get_value(block, "type") in allowed_types
    ]


def compact_conversation(
    messages,
    original_prompt,
    progress_summary,
    keep_recent_cycles=1,
):
    """
    Summarize older completed tool interactions.

    Preserve the original request and the latest complete
    tool-use/result cycles.
    """

    conversation = messages[1:]

    # Every completed cycle contains:
    # 1. Assistant tool-use message
    # 2. User tool-result message
    if len(conversation) % 2 != 0:
        return messages, progress_summary

    cycles = [
        (conversation[i], conversation[i + 1])
        for i in range(0, len(conversation), 2)
    ]

    if len(cycles) <= keep_recent_cycles:
        return messages, progress_summary

    old_cycles = cycles[:-keep_recent_cycles]
    recent_cycles = cycles[-keep_recent_cycles:]

    summaries = []

    for assistant_message, user_message in old_cycles:

        tool_names = {}

        for block in assistant_message["content"]:

            if get_value(block, "type") == "tool_use":
                tool_names[get_value(block, "id")] = (
                    get_value(block, "name"),
                    get_value(block, "input", {})
                )

        for result in user_message["content"]:

            tool_id = get_value(result, "tool_use_id")
            tool_info = tool_names.get(tool_id)

            if not tool_info:
                continue

            tool_name, arguments = tool_info

            # Do not include generated source code in summaries.
            if tool_name == "create_file":
                details = {
                    "project": arguments.get("project"),
                    "relative_path": arguments.get("relative_path"),
                    "content_length": len(
                        arguments.get("content", "")
                    ),
                }
            else:
                details = arguments

            output = str(
                get_value(result, "content", "")
            )[:400]

            summaries.append(
                f"Tool: {tool_name}\n"
                f"Arguments: {json.dumps(details, default=str)}\n"
                f"Result: {output}"
            )

    if summaries:
        progress_summary += "\n\n" + "\n\n".join(summaries)

    # Keep the most recent 6000 characters of the summary.
    progress_summary = progress_summary[-2500:]

    updated_prompt = original_prompt

    if progress_summary:
        updated_prompt += (
            "\n\nPROGRESS SUMMARY FROM EARLIER STEPS:\n"
            "Use this information to avoid repeating completed exploration.\n"
            f"{progress_summary}"
        )

    updated_messages = [
        {
            "role": "user",
            "content": updated_prompt,
        }
    ]

    for assistant_message, user_message in recent_cycles:
        updated_messages.append(assistant_message)
        updated_messages.append(user_message)

    logger.info(
        "Context compacted | summarized_cycles=%s | retained_cycles=%s",
        len(old_cycles),
        len(recent_cycles),
    )

    return updated_messages, progress_summary


def ask_claude(user_request, return_metadata=False):

    logger.info("New agent request received")

    original_prompt = user_request
    task_type = classify_code_task(user_request)
    task_guidance = (
        "\n\nTASK TYPE: MODIFY. Locate and inspect the existing generated feature and its dependencies. Use update_file for the smallest necessary edits; do not create a new route or feature."
        if task_type == "MODIFY"
        else "\n\nTASK TYPE: CREATE. Create the new generated route page and required generated components with create_file."
    )
    agent_prompt = original_prompt + task_guidance

    messages = [
        {
            "role": "user",
            "content": agent_prompt,
        }
    ]

    total_input_tokens = 0
    total_output_tokens = 0
    total_tool_calls = 0
    read_only_calls = 0

    tool_cache = {}
    progress_summary = ""

    for iteration in range(MAX_TOOL_ITERATIONS):

        logger.info(
            "Agent iteration %s/%s | tool calls used: %s/%s",
            iteration + 1,
            MAX_TOOL_ITERATIONS,
            total_tool_calls,
            MAX_TOOL_CALLS,
        )

        implementation_phase = (
            iteration >= MAX_TOOL_ITERATIONS - 2
            or total_tool_calls >= MAX_TOOL_CALLS - 3
            or read_only_calls >= MAX_READ_ONLY_TOOL_CALLS
        )

        if implementation_phase:
            available_tools = [
                tool for tool in TOOLS
                if get_tool_name(tool) in READ_ONLY_TOOLS | {"create_file", "update_file"}
            ]
        else:
            available_tools = (
                TOOLS if total_tool_calls < MAX_TOOL_CALLS else []
            )

        logger.info(
            "Tool selection | iteration=%s | implementation_phase=%s | available_tools=%s",
            iteration + 1,
            implementation_phase,
            [get_tool_name(tool) for tool in available_tools],
        )

        message_chars = sum(
            len(str(message.get("content", "")))
            for message in messages
        )

        logger.info(
            "CLAUDE INPUT DIAGNOSTICS | iteration=%s | "
            "messages=%s | message_chars=%s | tools=%s",
            iteration + 1,
            len(messages),
            message_chars,
            len(available_tools),
        )

        for i, message in enumerate(messages):
            content = message.get("content", "")

            if isinstance(content, list):
                content_size = sum(
                    len(str(get_value(block, "text", "")))
                    + len(str(get_value(block, "input", "")))
                    + len(str(get_value(block, "content", "")))
                    for block in content
                )
            else:
                content_size = len(str(content))

            logger.info(
                "MESSAGE SIZE | iteration=%s | index=%s | "
                "role=%s | chars=%s",
                iteration + 1,
                i,
                message.get("role"),
                content_size,
            )

        response = send_message(
            messages,
            available_tools,
            purpose="CODE",
            system_prompt=CODE_AGENT_SYSTEM_PROMPT,
        )

        logger.info(
            "CLAUDE TOKEN USAGE | iteration=%s | "
            "input_tokens=%s | output_tokens=%s",
            iteration + 1,
            response.usage.input_tokens,
            response.usage.output_tokens,
        )

        total_input_tokens += response.usage.input_tokens
        total_output_tokens += response.usage.output_tokens

        messages.append({
            "role": "assistant",
            "content": clean_assistant_content(response.content),
        })

        if response.stop_reason == "max_tokens":
            response_tool_blocks = [
                block
                for block in response.content
                if get_value(block, "type") == "tool_use"
            ]
            complete_create_blocks = get_complete_create_file_blocks(
                response_tool_blocks
            )

            logger.warning(
                "Claude reached max output tokens | stop_reason=%s | "
                "complete_create_file_tool_calls=%s",
                response.stop_reason,
                len(complete_create_blocks),
            )

            result = (
                "Claude reached its output limit before completing the "
                "implementation. No further tool calls were executed; "
                "no files were created in this attempt."
            )
            return {"text": result, "preview_url": None, "preview_title": None} if return_metadata else result

        if response.stop_reason != "tool_use":

            logger.info(
                "Request completed | input_tokens=%s | "
                "output_tokens=%s | total_tokens=%s | tool_calls=%s",
                total_input_tokens,
                total_output_tokens,
                total_input_tokens + total_output_tokens,
                total_tool_calls,
            )

            result = get_response_text(response) or (
                "Claude completed without providing a response."
            )
            return {"text": result, "preview_url": None, "preview_title": None} if return_metadata else result

        tool_blocks = [
            block
            for block in response.content
            if block.type == "tool_use"
        ]

        allowed_tool_names = {
            get_tool_name(tool)
            for tool in available_tools
        }

        tool_results = []
        index = 0

        while index < len(tool_blocks):

            block = tool_blocks[index]

            # Reject tools that were not provided for this iteration.
            if block.name not in allowed_tool_names:
                logger.warning(
                    "Rejected unauthorized tool request: %s | allowed_tools=%s",
                    block.name,
                    sorted(allowed_tool_names),
                )

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": (
                        f"Tool '{block.name}' is not available in this phase. "
                        "Use only the tools provided to you. "
                        "During implementation, use the provided read/write tools for the task type."
                    ),
                    "is_error": True,
                })

                index += 1
                continue

            # Execute consecutive read-only tools in parallel.
            if block.name in READ_ONLY_TOOLS:

                read_blocks = []

                while (
                    index < len(tool_blocks)
                    and tool_blocks[index].name in READ_ONLY_TOOLS
                ):
                    read_blocks.append(tool_blocks[index])
                    index += 1

                remaining_calls = MAX_TOOL_CALLS - total_tool_calls
                remaining_read_only_calls = (
                    MAX_READ_ONLY_TOOL_CALLS - read_only_calls
                )

                executable_count = min(
                    remaining_calls,
                    remaining_read_only_calls,
                )
                executable_blocks = read_blocks[:executable_count]
                skipped_blocks = read_blocks[executable_count:]

                if executable_blocks:

                    logger.info(
                        "Executing %s read-only tools in parallel",
                        len(executable_blocks),
                    )

                    results = execute_read_tools(
                        executable_blocks,
                        tool_cache
                    )

                    for read_block, result in zip(
                        executable_blocks, results
                    ):
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": read_block.id,
                            "content": str(result),
                        })

                        total_tool_calls += 1
                        read_only_calls += 1

                        logger.info(
                            "Read-only tool budget | used=%s/%s | tool=%s",
                            read_only_calls,
                            MAX_READ_ONLY_TOOL_CALLS,
                            read_block.name,
                        )

                # Return an error result for every skipped tool.
                for skipped_block in skipped_blocks:

                    read_budget_exhausted = (
                        read_only_calls >= MAX_READ_ONLY_TOOL_CALLS
                    )

                    if read_budget_exhausted:
                        logger.warning(
                            "Read-only exploration budget reached: %s",
                            skipped_block.name,
                        )
                    else:
                        logger.warning(
                            "Skipping tool due to call limit: %s",
                            skipped_block.name,
                        )

                    result_content = (
                        "Read-only exploration budget reached. "
                        "Use the information already collected and proceed "
                        "with implementation."
                        if read_budget_exhausted
                        else (
                            "Tool-call budget exhausted. "
                            "Do not request more tools. "
                            "Provide the best possible final response "
                            "using the available results."
                        )
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": skipped_block.id,
                        "content": result_content,
                        "is_error": True,
                    })

            else:
                # Execute write tools sequentially.
                if total_tool_calls < MAX_TOOL_CALLS:

                    logger.info(
                        "Executing tool sequentially: %s",
                        block.name
                    )

                    result = execute_tool_cached(
                        block.name,
                        block.input,
                        tool_cache
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": str(result),
                    })

                    total_tool_calls += 1

                else:
                    logger.warning(
                        "Skipping tool due to call limit: %s",
                        block.name,
                    )

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": (
                            "Tool-call budget exhausted. "
                            "Do not request more tools. "
                            "Provide the best possible final response "
                            "using the available results."
                        ),
                        "is_error": True,
                    })

                index += 1

        create_only_turn = (
            task_type == "CREATE"
            and
            bool(tool_blocks)
            and all(block.name == "create_file" for block in tool_blocks)
        )

        if create_only_turn:
            final_response = build_creation_response(
                tool_blocks,
                tool_results,
            )

            if final_response is not None:
                logger.info(
                    "All requested files created successfully; "
                    "skipping final Claude response call",
                )
                return final_response if return_metadata else final_response["text"]

        update_blocks = [
            block for block in tool_blocks if block.name == "update_file"
        ]
        if task_type == "MODIFY" and update_blocks:
            final_response = build_modify_response(update_blocks, tool_results)
            if final_response is not None:
                return final_response if return_metadata else final_response["text"]

        messages.append({
            "role": "user",
            "content": tool_results,
        })

        messages, progress_summary = compact_conversation(
            messages,
            agent_prompt,
            progress_summary,
        )

    logger.warning(
        "Iteration limit reached | input_tokens=%s | "
        "output_tokens=%s | tool_calls=%s",
        total_input_tokens,
        total_output_tokens,
        total_tool_calls,
    )

    result = (
        "I reached the maximum number of analysis steps. "
        "Please make the request more specific so I can inspect fewer files."
    )
    return {"text": result, "preview_url": None, "preview_title": None} if return_metadata else result
