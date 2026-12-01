from fastapi import FastAPI

app = FastAPI(
    title="Personal AI Studio API",
    description="Local-first API foundation for Personal AI Studio.",
    version="0.1.0",
)


@app.get("/", tags=["system"])
def root() -> dict[str, str]:
    return {
        "name": "Personal AI Studio API",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "personal-ai-studio-api",
        "version": app.version,
    }
