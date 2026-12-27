from fastapi import APIRouter

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def get_liveness() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def get_readiness() -> dict[str, str]:
    return {"status": "ready"}
