import os
import requests

APT_API_BASE_URL = os.getenv(
    "APT_API_BASE_URL",
    "http://localhost:8002",
)


def api_request(method: str, endpoint: str, params=None, json=None, timeout=(10, 30)):
    url = f"{APT_API_BASE_URL}{endpoint}"

    response = requests.request(
        method=method,
        url=url,
        params=params,
        json=json,
        timeout=timeout,
    )

    response.raise_for_status()
    return response.json()
