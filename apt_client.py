
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("APT_API_BASE_URL")
API_TOKEN = os.getenv("APT_API_TOKEN")


def get_headers():
    headers = {
        "Content-Type": "application/json",
    }

    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"

    return headers


def get_projects():
    """
    Fetch projects using the existing APT project-list API.
    Replace the endpoint with your actual API route.
    """

    if not API_BASE_URL:
        raise ValueError("APT_API_BASE_URL is missing from .env")

    url = f"{API_BASE_URL}/projects/"

    response = requests.get(
        url,
        headers=get_headers(),
        timeout=30,
    )

    response.raise_for_status()

    return response.json()
