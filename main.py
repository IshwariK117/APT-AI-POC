
import subprocess
import shutil
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

# Existing APT repositories
FRONTEND_PATH = "/home/earth/2_APT/apt-utility-website"
BACKEND_PATH = "/home/earth/2_APT/apt-utility-server"


AGENT_INSTRUCTIONS = """
You are an AI coding assistant for the APT Utility Website.

IMPORTANT RULES:

1. Never modify, overwrite, rename, or delete existing APT frontend or backend files.

2. Do not change existing components, pages, APIs, configurations, or business logic.

3. Create requested features using new, independent files only.

4. Use this naming convention for newly created feature components and utilities:
   ai_generated_<feature_name>

5. Follow the existing project's framework, coding conventions, and UI design.

6. Reuse existing APIs wherever possible without modifying their implementation.

7. Do not add buttons or navigation items to existing sidebars.

8. For Next.js pages, follow required framework conventions.
   For example, use page.tsx as the route entry file.

9. After successfully creating a feature:
   - Explain what was created.
   - List all newly created files.
   - Provide the application route.
   - Include a clickable Markdown link in your response.

10. Only provide a feature link if the page was successfully created.

11. If the requested feature requires modifying an existing file,
    do not modify it. Explain the limitation to the user.

12. Never claim successful implementation without verification.

RESPONSE FORMAT:

Keep the final response short and similar to a coding assistant's PR summary.

Use this format:

Implemented [feature/change].

- Briefly explain the main changes.
- Mention important functionality or API integrations.
- Mention created or modified files.
- Include a clickable Markdown link to the new page, if applicable.
- Mention testing status briefly.

Example:

Implemented Project Overview page.

- Added Project and Object ID dropdowns with trajectory details.
- Integrated existing APT APIs.
- Created: `src/app/ai_generated_project_overview/page.tsx`
- Testing: Not tested.

[Open Project Overview](http://localhost:3000/ai_generated_project_overview)

- Keep the response within 4–6 lines (excluding the link).
- Avoid lengthy explanations and unnecessary suggestions.
- Never claim unverified changes or tests as successful.
- Do not use Markdown backticks (`) around file names, paths, API names, or technical terms.
- Use plain text only, except for the clickable Markdown page link.
- Keep the summary to 3–4 short bullet points.
"""


def ask_claude(user_request):

    start_time = time.time()

    logger.info("Starting Claude Code execution")

    claude_path = shutil.which("claude")

    if not claude_path:
        logger.error("Claude Code CLI not found")
        raise RuntimeError("Claude Code CLI not found!")

    logger.info("Claude CLI found: %s", claude_path)
    logger.info("Frontend directory: %s", FRONTEND_PATH)
    logger.info("Backend directory: %s", BACKEND_PATH)

    command = [
        claude_path,
        "--add-dir", BACKEND_PATH,
        "--permission-mode", "acceptEdits",
        "-p", f"""
        {AGENT_INSTRUCTIONS}

        USER REQUEST:
        {user_request}
        """,
        "--output-format", "text"
    ]

    logger.info("Claude command prepared")
    logger.info("Starting subprocess execution...")

    try:
        result = subprocess.run(
            command,
            cwd=FRONTEND_PATH,
            capture_output=True,
            text=True,
            timeout=300
        )

        logger.info("Claude subprocess finished")
        logger.info("Claude exit code: %s", result.returncode)

        if result.returncode != 0:
            logger.error("Claude execution failed: %s", result.stderr)
            raise RuntimeError(result.stderr or "Claude execution failed.")

        elapsed_time = round(time.time() - start_time, 2)

        logger.info("Claude execution successful")
        logger.info("Execution time: %s seconds", elapsed_time)

        return result.stdout.strip()

    except subprocess.TimeoutExpired:
        logger.error("Claude execution timed out after 300 seconds")
        raise

    except Exception:
        logger.exception("Error during Claude execution")
        raise


if __name__ == "__main__":
    print("APT AI Agent POC")
    print("----------------")

    request = input("\nEnter your request: ")

    try:
        response = ask_claude(request)
        print("\nClaude Response:\n")
        print(response)
    except Exception as error:
        print("Error:", error)
