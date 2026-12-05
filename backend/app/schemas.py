from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=20000)
    model: str | None = None
    conversation_id: str | None = None
    reasoning_mode: str = Field(default="normal", pattern="^(normal|think)$")


class MemoryCreateRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=80)
    project_id: str | None = None


class ConversationMoveRequest(BaseModel):
    project_id: str | None = None


class ConversationRenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class DocumentaryRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500)
    stage: str = Field(default="script", pattern="^(research_brief|script|scene_plan|shorts|seo)$")
    language: str = Field(default="Hindi", max_length=40)
    tone: str = Field(default="investigative documentary", max_length=100)
    context: str = Field(default="", max_length=12000)
    model: str | None = None


class ScenePlanRequest(BaseModel):
    script: str = Field(min_length=1, max_length=100000)
    visual_count: int = Field(default=0, ge=0, le=20)


class SceneAssetInput(BaseModel):
    title: str = Field(default="", max_length=100)
    visual_direction: str = Field(min_length=1, max_length=500)


class SceneAssetsRequest(BaseModel):
    scenes: list[SceneAssetInput] = Field(min_length=1, max_length=20)
