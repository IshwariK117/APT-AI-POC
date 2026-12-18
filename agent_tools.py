
import logging
from pathlib import Path

from config import FRONTEND_PATH, BACKEND_PATH

logger = logging.getLogger(__name__)

BLOCKED_PARTS = {
    ".git",
    "node_modules",
    "venv",
    ".venv",
    "__pycache__",
    ".next",
}

BLOCKED_FILES = {
    ".env",
}

MAX_FILE_SIZE = 100_000
MAX_FILE_CHARS = 12_000
MAX_LIST_ITEMS = 60
MAX_SEARCH_FILES = 3000
MAX_SEARCH_RESULTS = 30
MAX_SEARCH_SNIPPET_CHARS = 300

TEXT_EXTENSIONS = {
    ".py", ".ts", ".tsx", ".js", ".jsx",
    ".json", ".md", ".txt", ".css", ".scss",
    ".html", ".yml", ".yaml", ".toml",
}


TOOLS = [
    {
        "name": "list_files",
        "description": "List files in a specific project folder. Prefer targeted folders instead of listing the entire repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "relative_path": {
                    "type": "string",
                    "description": "Folder relative to project root. Use '.' for root.",
                },
            },
            "required": ["project", "relative_path"],
        },
    },
    {
        "name": "search_files",
        "description": "Search for files by filename or extension inside a project. Examples: 'project', 'page.tsx', '.py'.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "query": {
                    "type": "string",
                    "description": "Filename or extension to search for.",
                },
                "relative_path": {
                    "type": "string",
                    "description": "Optional folder to search inside. Defaults to project root.",
                },
            },
            "required": ["project", "query"],
        },
    },
    {
        "name": "search_content",
        "description": "Search source files for a function name, API name, component name, or text. Returns matching file paths and line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "query": {
                    "type": "string",
                    "description": "Text to find inside files.",
                },
                "relative_path": {
                    "type": "string",
                    "description": "Optional folder to search inside. Defaults to project root.",
                },
            },
            "required": ["project", "query"],
        },
    },
    {
        "name": "read_file",
        "description": "Read a specific text file when its full contents are needed.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "relative_path": {"type": "string"},
            },
            "required": ["project", "relative_path"],
        },
    },
    {
        "name": "read_file_range",
        "description": "Read only a selected line range from a file. Use this after search_content returns relevant line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "relative_path": {"type": "string"},
                "start_line": {
                    "type": "integer",
                    "description": "First line to read, starting at 1.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line to read, inclusive.",
                },
            },
            "required": [
                "project",
                "relative_path",
                "start_line",
                "end_line",
            ],
        },
    },
    {
        "name": "create_file",
        "description": "Create a new independent file. Never overwrite an existing file. New feature files must use the ai_generated_ prefix. A Next.js page.tsx is allowed inside src/app/ai_generated_<feature_name>/.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "enum": ["frontend", "backend"],
                },
                "relative_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["project", "relative_path", "content"],
        },
    },
    {
        "name": "update_file",
        "description": "Update an existing generated feature file. Only files inside src/app/ai_generated_<feature_name>/ or src/components/ai_generated_<feature_name>/ may be modified.",
        "input_schema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "enum": ["frontend", "backend"]},
                "relative_path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["project", "relative_path", "content"],
        },
    },
]


def get_project_root(project):
    roots = {
        "frontend": FRONTEND_PATH,
        "backend": BACKEND_PATH,
    }

    if project not in roots:
        raise ValueError("Invalid project.")

    root = Path(roots[project]).resolve()
    # Validate lazily so CHAT, DATA, and test imports work without local repo clones.
    if not root.is_dir():
        raise ValueError(f"{project.capitalize()} directory not found: {root}")

    return root


def resolve_path(project, relative_path):
    root = get_project_root(project)
    target = (root / relative_path).resolve()

    if not target.is_relative_to(root):
        raise ValueError("Access outside the project directory is not allowed.")

    relative_parts = target.relative_to(root).parts

    if any(part in BLOCKED_PARTS for part in relative_parts):
        raise ValueError("Access to this path is not allowed.")

    if any(
        part == ".env" or part.startswith(".env.")
        for part in relative_parts
    ):
        raise ValueError("Environment files cannot be accessed.")

    return target


def is_allowed_file(path):
    if path.name in BLOCKED_FILES:
        return False

    if path.name.startswith(".env."):
        return False

    if any(part in BLOCKED_PARTS for part in path.parts):
        return False

    return True


def is_generated_feature_file(project, target):
    root = get_project_root(project)
    parts = target.relative_to(root).parts
    return (
        len(parts) >= 3
        and parts[0] == "src"
        and parts[1] in {"app", "components"}
        and parts[2].startswith("ai_generated_")
        and target.is_file()
    )


def iter_project_files(project, relative_path="."):
    search_root = resolve_path(project, relative_path)

    if not search_root.is_dir():
        raise ValueError("The requested search path is not a directory.")

    count = 0

    for path in search_root.rglob("*"):
        if not is_allowed_file(path):
            continue

        if path.is_file():
            count += 1

            if count > MAX_SEARCH_FILES:
                break

            yield path


def execute_tool(name, arguments):
    try:
        project = arguments["project"]
        relative_path = arguments.get("relative_path", ".")
        target = resolve_path(project, relative_path)

        logger.info(
            "Tool execution: %s | project=%s | path=%s",
            name,
            project,
            relative_path,
        )

        if name == "list_files":
            if not target.is_dir():
                raise ValueError("The requested path is not a directory.")

            items = sorted(
                item.name + ("/" if item.is_dir() else "")
                for item in target.iterdir()
                if is_allowed_file(item)
            )

            if not items:
                return "Directory is empty."

            output = "\n".join(items[:MAX_LIST_ITEMS])

            if len(items) > MAX_LIST_ITEMS:
                output += (
                    f"\n... and {len(items) - MAX_LIST_ITEMS} more items."
                )

            return output

        if name == "search_files":
            query = arguments["query"].strip().lower()

            if not query:
                raise ValueError("Search query cannot be empty.")

            matches = []

            for path in iter_project_files(project, relative_path):
                if query in path.name.lower():
                    matches.append(str(path.relative_to(get_project_root(project))))

                    if len(matches) >= MAX_SEARCH_RESULTS:
                        break

            if not matches:
                return f"No files found matching '{query}'."

            return "\n".join(matches)

        if name == "search_content":
            query = arguments["query"].strip()

            if not query:
                raise ValueError("Search query cannot be empty.")

            matches = []
            query_lower = query.lower()

            for path in iter_project_files(project, relative_path):
                if path.suffix.lower() not in TEXT_EXTENSIONS:
                    continue

                try:
                    if path.stat().st_size > MAX_FILE_SIZE:
                        continue

                    content = path.read_text(
                        encoding="utf-8",
                        errors="ignore",
                    )

                except (OSError, UnicodeError):
                    continue

                for line_number, line in enumerate(content.splitlines(), start=1):
                    if query_lower in line.lower():
                        snippet = line.strip()

                        if len(snippet) > MAX_SEARCH_SNIPPET_CHARS:
                            snippet = (
                                snippet[:MAX_SEARCH_SNIPPET_CHARS] + "..."
                            )

                        relative_file = path.relative_to(
                            get_project_root(project)
                        )

                        matches.append(
                            f"{relative_file}: line {line_number}: {snippet}"
                        )

                        if len(matches) >= MAX_SEARCH_RESULTS:
                            return (
                                "\n".join(matches)
                                + "\n[Search result limit reached.]"
                            )

            if not matches:
                return f"No matches found for '{query}'."

            return "\n".join(matches)

        if name == "read_file":
            if not target.is_file():
                raise ValueError("File not found.")

            if target.stat().st_size > MAX_FILE_SIZE:
                raise ValueError(
                    "File is too large. Use read_file_range instead."
                )

            content = target.read_text(encoding="utf-8")

            if len(content) > MAX_FILE_CHARS:
                content = (
                    content[:MAX_FILE_CHARS]
                    + "\n\n[File content truncated. Use read_file_range "
                    "to inspect specific sections.]"
                )

            return content

        if name == "read_file_range":
            if not target.is_file():
                raise ValueError("File not found.")

            start_line = arguments["start_line"]
            end_line = arguments["end_line"]

            if start_line < 1 or end_line < start_line:
                raise ValueError("Invalid line range.")

            if end_line - start_line > 300:
                raise ValueError("Read at most 300 lines per request.")

            if target.stat().st_size > MAX_FILE_SIZE:
                raise ValueError("File is too large to read.")

            lines = target.read_text(encoding="utf-8").splitlines()

            selected_lines = lines[start_line - 1:end_line]

            if not selected_lines:
                return "No lines found in the requested range."

            return "\n".join(
                f"{line_number}: {line}"
                for line_number, line in enumerate(
                    selected_lines,
                    start=start_line,
                )
            )

        if name == "create_file":
            is_next_page = (
                project == "frontend"
                and target.name == "page.tsx"
                and target.parent.name.startswith("ai_generated_")
                and target.relative_to(get_project_root(project)).parts[:2]
                == ("src", "app")
            )

            is_generated_file = target.name.startswith("ai_generated_")

            if not (is_next_page or is_generated_file):
                raise ValueError(
                    "Files must start with ai_generated_, or be page.tsx "
                    "inside src/app/ai_generated_<feature_name>/."
                )

            if target.exists():
                raise ValueError(
                    "File already exists. Existing files cannot be overwritten."
                )

            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(arguments["content"], encoding="utf-8")

            return f"Created file: {target}"

        if name == "update_file":
            if not is_generated_feature_file(project, target):
                raise ValueError(
                    "Only existing files inside src/app/ai_generated_* or "
                    "src/components/ai_generated_* may be modified."
                )
            target.write_text(arguments["content"], encoding="utf-8")
            return f"Updated file: {target}"

        raise ValueError(f"Unknown tool: {name}")

    except Exception as error:
        logger.warning("Tool failed: %s", error)
        return f"Tool error: {error}"
