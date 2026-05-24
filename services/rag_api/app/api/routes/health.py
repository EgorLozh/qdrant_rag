from fastapi import APIRouter, Depends

from app.api.schemas.health import HealthResponse
from app.core.services.health_service import HealthService
from app.deps import get_health_service

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(service: HealthService = Depends(get_health_service)) -> HealthResponse:
    result = service.check()
    return HealthResponse(
        status=result.status,
        qdrant=result.qdrant,
        embedding=result.embedding,
        ollama=result.ollama,
    )
