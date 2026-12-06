#Should install FastAPI before running this in this venv
#.\venv\Scripts\python.exe -m pip install fastapi

from fastapi import FastAPI
import uvicorn
# Create FastAPI application
app = FastAPI()

# First API endpoint
@app.get("/")
def home():
    return {"message": "Welcome to FastAPI homepage"}

# Second API endpoint
@app.get("/farmers")
def get_farmers():
    return {
        "farmers": [
            {"id": 1, "name": "Ramesh"},
            {"id": 2, "name": "Suresh"},
            {"id": 3, "name": "Bala"}
        ]
    }


# third API endpoint
@app.get("/farmers/{id}")
def get_farmers(id: int ):
    return {
        "farmers id":id, 
         "name": "Ramesh",
         "district": "Thanjavur"
         }       
    

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )

