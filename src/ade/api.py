"""HTTP API: wrap the Predictor as a web service."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MAX_SENTENCES = 64
MAX_CHARS = 2000

Sentence = Annotated[str, StringConstraints(max_length=MAX_CHARS)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sentences: list[Sentence] = Field(min_length=1, max_length=MAX_SENTENCES)


class Prediction(BaseModel):
    text: str
    prob: float
    decision: Literal["ADR", "NOT_ADR", "REVIEW"]
    label: int


class PredictResponse(BaseModel):
    model: str
    predictions: list[Prediction]


def _load_from_env():
    """In production: find the bundle from the ADE_BUNDLE environment variable."""
    from ade.predict import Predictor

    bundle = os.environ.get("ADE_BUNDLE")
    if not bundle:
        raise RuntimeError("set ADE_BUNDLE to a bundle directory")
    return Predictor(Path(bundle))


def create_app(load_predictor=_load_from_env) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = load_predictor()  # loaded once, at startup
        yield

    app = FastAPI(title="ADE detection API", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> dict:
        return app.state.predictor.info

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> dict:
        try:
            preds = app.state.predictor.predict(req.sentences)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e
        return {"model": app.state.predictor.info["run"], "predictions": preds}

    return app


app = create_app()
