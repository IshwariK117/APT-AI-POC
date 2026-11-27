"""
Simple test: is my Claude API key working?

Asks Claude a general question (no database, no MCP) and prints the answer.
If this works, the API key and credits are fine.
"""

import os

from dotenv import load_dotenv
from anthropic import (
    Anthropic,
    APIError,
    AuthenticationError,
)


# Read ANTHROPIC_API_KEY (and optional CLAUDE_MODEL) from the .env file
load_dotenv()

API_KEY = os.getenv("ANTHROPIC_API_KEY")
MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

if not API_KEY:
    raise SystemExit("ANTHROPIC_API_KEY is missing from .env")

# Simple (non-async) client is enough for a quick test
client = Anthropic(api_key=API_KEY)


def ask_claude(question):
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": question}],
    )

    # The reply is a list of blocks; print the text ones
    for block in response.content:
        if block.type == "text":
            print(block.text)


def main():
    print(f"Model: {MODEL}")
    question = input("Ask Claude anything: ").strip()
    if not question:
        print("Please enter a question.")
        return

    try:
        ask_claude(question)
        print("\nAPI key is working.")
    except AuthenticationError:
        print("\nAPI key is INVALID. Check ANTHROPIC_API_KEY in .env")
    except APIError as error:
        # e.g. low credit balance, rate limit, wrong model name
        print(f"\nAPI error: {error.message}")


if __name__ == "__main__":
    main()
