
import os
import json

from dotenv import load_dotenv
from anthropic import Anthropic, APIError

from api_client import get_projects

load_dotenv()

API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

if not API_KEY:
    raise ValueError("ANTHROPIC_API_KEY is missing from .env")

claude = Anthropic(api_key=API_KEY)

SYSTEM_PROMPT = """
You are an AI assistant for the APT Utility application.

You can answer questions about APT projects using the existing
APT backend APIs.

Rules:
1. Use the provided API tools to retrieve actual data.
2. Never invent project information or statistics.
3. Explain API results in simple language.
4. If an API fails, explain the error clearly.
5. Do not modify any project data.
"""

TOOLS = [
    {
        "name": "get_projects",
        "description": "Fetch projects from the existing APT backend API.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    }
]


def execute_tool(name, tool_input):

    if name == "get_projects":
        return get_projects()

    raise ValueError(f"Unknown tool: {name}")


def ask_apt(question):

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    for _ in range(10):

        try:
            response = claude.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                messages=messages,
                tools=TOOLS,
            )

        except APIError as error:
            print(f"Claude API error: {error.message}")
            return

        if response.stop_reason != "tool_use":

            for block in response.content:
                if block.type == "text":
                    print("\nClaude:")
                    print(block.text)

            return

        messages.append({
            "role": "assistant",
            "content": response.content,
        })

        tool_results = []

        for block in response.content:

            if block.type != "tool_use":
                continue

            print(f"\nCalling API tool: {block.name}")

            try:
                result = execute_tool(
                    block.name,
                    dict(block.input),
                )

                result_text = json.dumps(
                    result,
                    default=str,
                    ensure_ascii=False,
                )

                is_error = False

            except Exception as error:
                result_text = json.dumps({
                    "error": str(error)
                })

                is_error = True

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result_text,
                "is_error": is_error,
            })

        messages.append({
            "role": "user",
            "content": tool_results,
        })

    print("Maximum tool-call limit reached.")


def main():

    print(f"APT AI Assistant | Model: {MODEL}")

    while True:

        question = input("\nAsk about APT (or type exit): ").strip()

        if question.lower() in ("exit", "quit"):
            break

        if question:
            ask_apt(question)


if __name__ == "__main__":
    main()
