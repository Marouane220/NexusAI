from typing import Annotated

from fastapi import Depends

from repositories.task_repository import InMemoryTaskRepository, TaskRepository

_repository = InMemoryTaskRepository()


def get_repository() -> TaskRepository:
    return _repository


RepositoryDep = Annotated[TaskRepository, Depends(get_repository)]
