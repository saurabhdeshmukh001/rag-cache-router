from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel

from .pipeline import Pipeline

app = FastAPI()


@lru_cache(maxsize=1)
def pipeline():
    return Pipeline()


class Ask(BaseModel):
    query: str
    personal: bool = False


# Add authentication and derive the tenant from it before serving real users.
@app.post("/ask")
def ask(body: Ask):
    return pipeline().answer(body.query, personal=body.personal)
