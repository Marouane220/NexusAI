from pydantic import BaseModel, ConfigDict, Field


class TaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    priority: int = Field(default=3, ge=1, le=5)
    model_config = ConfigDict(
        extra="forbid"
    )


class Task(BaseModel):
    id: str
    title: str
    priority: int
    done: bool = False