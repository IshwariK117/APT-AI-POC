
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import logging
import time

from main import ask_claude

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

app = FastAPI(title="APT AI Agent API")

# Allow requests from your local Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AgentRequest(BaseModel):
    message: str


@app.post("/agent/request")
def agent_request(request: AgentRequest):

    start_time = time.time()

    logger.info("========== NEW AGENT REQUEST ==========")
    logger.info("Request received from chatbot")

    if not request.message.strip():
        logger.warning("Empty request received")
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    logger.info("User request: %s", request.message)

    try:
        logger.info("Passing request to ask_claude()")

        response = ask_claude(request.message)

        logger.info("Claude response received successfully")

        elapsed_time = round(time.time() - start_time, 2)

        logger.info("Total request time: %s seconds", elapsed_time)
        logger.info("Sending response back to chatbot")
        logger.info("========== REQUEST COMPLETED ==========")

        return {
            "success": True,
            "response": response
        }

    except Exception as error:
        logger.exception("Agent request failed")

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
