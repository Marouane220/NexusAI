from typing import Protocol

from api.schemas import Task


class TaskRepository(Protocol):

    def get(self, task_id: str) -> Task | None:
        ...

    def add(self, task: Task) -> None:
        ...
    
    def list_all(self) -> list[Task]:
        ...

class InMemoryTaskRepository:

    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def add(self, task: Task) -> None:
        self._tasks[task.id] = task
    
    def list_all(self) -> list[Task]:
        return list(self._tasks.values())
