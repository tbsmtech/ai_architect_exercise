from fastapi import FastAPI, Header
from pydantic import BaseModel

app = FastAPI()

class UserPayload(BaseModel):
    name: str
    role: str

@app.post("/api/users")
def create_user(user: UserPayload, authorization: str = Header(None)):
    return {"received_user": user, "auth_header": authorization}
