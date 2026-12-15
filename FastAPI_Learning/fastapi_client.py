"""Sample Python client calling FastAPI POST, PUT, and GET endpoints."""

import json
import requests

BASE_URL = "http://127.0.0.1:8000"


def display_server_response(title: str, response: requests.Response) -> dict:
    """Print HTTP status, raw pretty JSON from server, and key parsed fields."""
    print(f"\n=== {title} ===")
    print(f"HTTP Status: {response.status_code}")
    print("Raw Formatted JSON from Server:")
    print(response.text)

    payload = response.json()
    print("Parsed Summary:", payload.get("formatted_summary"))
    return payload


def main() -> None:
    # 1. Send a POST request to create a new item on the server
    new_item = {
        "name": "Mechanical Keyboard",
        "category": "Electronics",
        "price": 79.50,
        "quantity": 2,
    }
    post_resp = requests.post(f"{BASE_URL}/items", json=new_item, timeout=5)
    post_resp.raise_for_status()
    created_payload = display_server_response("POST /items", post_resp)

    # Extract the server-assigned ID so we can update it with PUT
    item_id = created_payload["data"]["id"]

    # 2. Send a PUT request to update the item on the server
    updated_item = {
        "name": "Mechanical Keyboard (Pro)",
        "category": "Electronics",
        "price": 89.99,
        "quantity": 3,
    }
    put_resp = requests.put(
        f"{BASE_URL}/items/{item_id}", json=updated_item, timeout=5
    )
    put_resp.raise_for_status()
    display_server_response(f"PUT /items/{item_id}", put_resp)

    # 3. Optional: Verify via GET and format cleanly on the client side
    get_resp = requests.get(f"{BASE_URL}/items", timeout=5)
    get_resp.raise_for_status()
    all_items = get_resp.json()
    print("\n=== Client-Side Pretty Print (GET /items) ===")
    print(json.dumps(all_items, indent=2))


if __name__ == "__main__":
    main()
