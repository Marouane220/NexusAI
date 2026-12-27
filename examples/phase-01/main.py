import asyncio
import time
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, status
from loguru import logger

from api.dependencies import RepositoryDep
from api.schemas import Task, TaskCreate

app = FastAPI(title="Phase 1 warm-up: tasks")


@app.post("/tasks", status_code=status.HTTP_201_CREATED)
async def create_task(body: TaskCreate, repo: RepositoryDep) -> Task:
    task = Task(id=uuid4().hex, title=body.title, priority=body.priority)
    repo.add(task)
    return task


@app.get("/tasks/{task_id}")
async def get_task(task_id: str, repo: RepositoryDep) -> Task:
    task = repo.get(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return task

@app.get("/tasks")
async def list_tasks(repo: RepositoryDep) -> list[Task]:
    return repo.list_all()

@app.get("/async-blocking")
async def async_blocking() -> None:
    time.sleep(2)

@app.get("/async-nonblocking")
async def async_nonblocking() -> None:
    await asyncio.sleep(2)

@app.get("/sync-blocking")
def sync_blocking() -> None:
    time.sleep(2)

if __name__ == "__main__":
    host = "127.0.0.1"
    port = 8000
    logger.info(f"app starting on host {host} and port {port}")
    uvicorn.run(app, host=host, port=port)
