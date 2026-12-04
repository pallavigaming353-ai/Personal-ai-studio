from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    model: str | None = None
    system_prompt: str | None = Field(default=None, max_length=6000)
    conversation_id: str | None = None


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class DocumentaryRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    stage: str = Field(default="script", pattern="^(research_brief|script|scene_plan|shorts|seo)$")
    language: str = Field(default="Hindi", max_length=40)
    tone: str = Field(default="investigative documentary", max_length=100)
    context: str = Field(default="", max_length=12000)
    model: str | None = None
