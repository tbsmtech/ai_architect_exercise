"""Sample FastAPI server demonstrating POST and PUT endpoints with formatted responses."""

from datetime import datetime, timezone
import json
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn


class PrettyJSONResponse(JSONResponse):
    """JSONResponse subclass that pretty-prints JSON with 2-space indentation."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        ).encode("utf-8")


class ItemPayload(BaseModel):
    """Request body schema for creating or updating an item."""

    name: str = Field(..., min_length=1, examples=["Wireless Mouse"])
    category: str = Field(..., min_length=1, examples=["Electronics"])
    price: float = Field(..., gt=0, examples=[29.99])
    quantity: int = Field(..., ge=1, examples=[3])


class ItemRecord(ItemPayload):
    """Stored item representation including server-generated fields."""

    id: int
    total_value: float
    updated_at: str


class FormattedAPIResponse(BaseModel):
    """Standardized, formatted response envelope returned to the client."""

    status: str
    http_method: str
    message: str
    formatted_summary: str
    data: ItemRecord | list[ItemRecord]


app = FastAPI(
    title="Sample FastAPI POST & PUT Demo",
    default_response_class=PrettyJSONResponse,
)

# Simple in-memory store for demonstration purposes.
items_db: dict[int, dict[str, Any]] = {}
next_item_id = 1


def build_item_record(item_id: int, payload: ItemPayload) -> dict[str, Any]:
    """Build an item dictionary with server-computed fields."""
    total_value = round(payload.price * payload.quantity, 2)
    return {
        "id": item_id,
        "name": payload.name,
        "category": payload.category,
        "price": payload.price,
        "quantity": payload.quantity,
        "total_value": total_value,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def format_response(
    *,
    http_method: str,
    message: str,
    record: dict[str, Any],
    status_code: int = status.HTTP_200_OK,
) -> PrettyJSONResponse:
    """Create a uniformly formatted PrettyJSONResponse for item mutations."""
    summary = (
        f"[{http_method}] Item #{record['id']} '{record['name']}' "
        f"({record['category']}) | Qty: {record['quantity']} x "
        f"${record['price']:.2f} = ${record['total_value']:.2f}"
    )
    body = FormattedAPIResponse(
        status="success",
        http_method=http_method,
        message=message,
        formatted_summary=summary,
        data=ItemRecord(**record),
    )
    return PrettyJSONResponse(content=body.model_dump(), status_code=status_code)


@app.post(
    "/items",
    response_model=FormattedAPIResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_item(payload: ItemPayload) -> PrettyJSONResponse:
    """Create a new item via POST and return a formatted server response."""
    global next_item_id
    item_id = next_item_id
    next_item_id += 1

    record = build_item_record(item_id, payload)
    items_db[item_id] = record

    return format_response(
        http_method="POST",
        message=f"Item {item_id} created successfully.",
        record=record,
        status_code=status.HTTP_201_CREATED,
    )


@app.put(
    "/items/{item_id}",
    response_model=FormattedAPIResponse,
    status_code=status.HTTP_200_OK,
)
def update_item(item_id: int, payload: ItemPayload) -> PrettyJSONResponse:
    """Replace an existing item via PUT and return a formatted server response."""
    if item_id not in items_db:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Item with id={item_id} was not found.",
        )

    record = build_item_record(item_id, payload)
    items_db[item_id] = record

    return format_response(
        http_method="PUT",
        message=f"Item {item_id} updated successfully.",
        record=record,
        status_code=status.HTTP_200_OK,
    )


@app.get("/items", response_model=FormattedAPIResponse)
def list_items() -> PrettyJSONResponse:
    """Return all stored items in the same formatted envelope."""
    records = [ItemRecord(**item) for item in items_db.values()]
    body = FormattedAPIResponse(
        status="success",
        http_method="GET",
        message=f"Retrieved {len(records)} item(s).",
        formatted_summary=f"Total stored items: {len(records)}",
        data=records,
    )
    return PrettyJSONResponse(content=body.model_dump(), status_code=status.HTTP_200_OK)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
