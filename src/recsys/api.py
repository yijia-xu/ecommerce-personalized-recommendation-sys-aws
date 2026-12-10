"""Serve the latest recommendations from a state store."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from .popularity import rank_popularity
from .runtime import load_runtime_bundle, runtime_store


def create_app(bundle=None, store=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if bundle is None:
            app.state.bundle = load_runtime_bundle()
        if store is None:
            app.state.store = runtime_store()
        yield

    app = FastAPI(title="E-commerce Recommendations", lifespan=lifespan)
    if bundle is not None:
        app.state.bundle = bundle
    if store is not None:
        app.state.store = store

    @app.get("/recommendations/{user_id}")
    def recommendations(user_id: str, request: Request):
        active = request.app.state.bundle
        state = request.app.state.store.get(user_id)
        if state:
            return {"user_id": user_id, "recommendations": state.recommendations,
                    "model_version": state.model_version, "updated_at": state.updated_at}
        return {"user_id": user_id, "recommendations": rank_popularity(active.popularity, set(active.seen.get(user_id, []))),
                "model_version": active.version, "updated_at": None}

    return app


app = create_app()
