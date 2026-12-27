import pytest
from fastapi.testclient import TestClient

from api.dependencies import get_repository
from api.schemas import Task
from main import app
from repositories.task_repository import InMemoryTaskRepository


class FakeTaskRepository:
    def __init__(self, seeded: list[Task] | None = None) -> None:
        self.tasks = {task.id: task for task in seeded or []}
        self.added: list[Task] = []

    def get(self, task_id: str) -> Task | None:
        return self.tasks.get(task_id)

    def add(self, task: Task) -> None:
        self.added.append(task)
        self.tasks[task.id] = task

    def list_all(self) -> list[Task]:
        return list(self.tasks.values())


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


@pytest.fixture
def fake_repo():
    repo = FakeTaskRepository(seeded=[Task(id="t-1", title="Seeded task", priority=2)])
    app.dependency_overrides[get_repository] = lambda: repo
    return repo


@pytest.fixture
def fresh_in_memory_repo():
    repo = InMemoryTaskRepository()
    app.dependency_overrides[get_repository] = lambda: repo
    return repo


def test_create_task_returns_full_task(client, fake_repo):
    response = client.post("/tasks", json={"title": "Write ADR", "priority": 2})

    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "Write ADR"
    assert body["priority"] == 2
    assert body["done"] is False
    assert body["id"]


def test_create_task_uses_injected_repository(client, fake_repo):
    client.post("/tasks", json={"title": "Write ADR"})

    assert len(fake_repo.added) == 1
    assert fake_repo.added[0].title == "Write ADR"
    assert fake_repo.added[0].priority == 3


def test_get_existing_task(client, fake_repo):
    response = client.get("/tasks/t-1")

    assert response.status_code == 200
    assert response.json()["title"] == "Seeded task"


def test_get_missing_task_returns_404(client, fake_repo):
    response = client.get("/tasks/does-not-exist")

    assert response.status_code == 404
    assert response.json() == {"detail": "Task not found"}


@pytest.mark.parametrize("priority", [1, 5])
def test_priority_boundaries_accepted(client, fake_repo, priority):
    response = client.post("/tasks", json={"title": "ok", "priority": priority})

    assert response.status_code == 201


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"title": ""},
        {"title": "x" * 201},
        {"title": "ok", "priority": 0},
        {"title": "ok", "priority": 6},
        {"title": "ok", "priority": "high"},
        {"title": "ok", "is_admin": True},
    ],
)
def test_invalid_input_rejected_and_nothing_stored(client, fake_repo, payload):
    response = client.post("/tasks", json=payload)

    assert response.status_code == 422
    assert fake_repo.added == []


def test_create_then_get_with_real_in_memory_repository(client, fresh_in_memory_repo):
    created = client.post("/tasks", json={"title": "Round trip"}).json()

    response = client.get(f"/tasks/{created['id']}")

    assert response.status_code == 200
    assert response.json() == created


def test_list_tasks_uses_injected_repository(client, fake_repo):
    response = client.get("/tasks")

    assert response.status_code == 200
    assert [task["id"] for task in response.json()] == ["t-1"]


def test_list_tasks_empty_returns_empty_list(client, fresh_in_memory_repo):
    response = client.get("/tasks")

    assert response.status_code == 200
    assert response.json() == []


def test_list_tasks_returns_all_created_tasks(client, fresh_in_memory_repo):
    first = client.post("/tasks", json={"title": "First"}).json()
    second = client.post("/tasks", json={"title": "Second"}).json()

    response = client.get("/tasks")

    assert response.status_code == 200
    returned_ids = {task["id"] for task in response.json()}
    assert returned_ids == {first["id"], second["id"]}
