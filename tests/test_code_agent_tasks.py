from types import SimpleNamespace

import agent_tools
from main import build_creation_response, build_modify_response, classify_code_task


def test_classifies_create_and_modify_requests():
    assert classify_code_task("Create a page for showing next link suggestions") == "CREATE"
    assert classify_code_task("Fix the project dropdown in the existing Link Suggestions page") == "MODIFY"


def test_update_file_only_allows_existing_generated_files(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_tools, "FRONTEND_PATH", tmp_path)
    generated = tmp_path / "src/components/ai_generated_links/Widget.tsx"
    generated.parent.mkdir(parents=True)
    generated.write_text("old", encoding="utf-8")

    result = agent_tools.execute_tool("update_file", {
        "project": "frontend",
        "relative_path": "src/components/ai_generated_links/Widget.tsx",
        "content": "new",
    })
    assert result.startswith("Updated file:")
    assert generated.read_text(encoding="utf-8") == "new"

    blocked = agent_tools.execute_tool("update_file", {
        "project": "frontend",
        "relative_path": "src/components/Widget.tsx",
        "content": "nope",
    })
    assert "Only existing files" in blocked

    traversal = agent_tools.execute_tool("update_file", {
        "project": "frontend",
        "relative_path": "src/components/ai_generated_links/../../.env",
        "content": "nope",
    })
    assert "Environment files cannot be accessed" in traversal


def test_create_completion_requires_route_and_component():
    page = SimpleNamespace(
        id="p1", name="create_file", input={
            "project": "frontend",
            "relative_path": "src/app/ai_generated_links/page.tsx",
            "content": "export default function Page() { return null; }",
        },
    )
    component = SimpleNamespace(
        id="c1", name="create_file", input={
            "project": "frontend",
            "relative_path": "src/components/ai_generated_links/ai_generated_Links.tsx",
            "content": "export default function Links() { return null; }",
        },
    )
    result = build_creation_response(
        [page, component],
        [
            {"tool_use_id": "p1", "content": "Created file: /tmp/page.tsx"},
            {"tool_use_id": "c1", "content": "Created file: /tmp/Links.tsx"},
        ],
    )
    assert result["preview_url"] == "/ai_generated_links"


def test_modify_completion_lists_updated_files():
    block = SimpleNamespace(
        id="u1",
        name="update_file",
        input={"relative_path": "src/components/ai_generated_links/Widget.tsx"},
    )
    result = build_modify_response(
        [block],
        [{"tool_use_id": "u1", "content": "Updated file: /tmp/Widget.tsx"}],
    )
    assert result["preview_url"] is None
    assert "Modified files:" in result["text"]
    assert "/tmp/Widget.tsx" in result["text"]
