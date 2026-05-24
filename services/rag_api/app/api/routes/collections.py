from fastapi import APIRouter, Depends, HTTPException, status

from app.api.schemas.collections import (
    CollectionCreate,
    CollectionResponse,
    CollectionStats,
)
from app.core.exceptions import (
    CollectionAlreadyExistsError,
    CollectionNotFoundError,
    InvalidCollectionNameError,
)
from app.core.services.collection_service import CollectionService
from app.deps import get_collection_service

router = APIRouter(prefix="/collections", tags=["collections"])


@router.post("", response_model=CollectionResponse, status_code=status.HTTP_201_CREATED)
def create_collection(
    body: CollectionCreate,
    service: CollectionService = Depends(get_collection_service),
) -> CollectionResponse:
    try:
        service.create(body.name)
    except CollectionAlreadyExistsError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return CollectionResponse(name=body.name)


@router.get("", response_model=list[CollectionResponse])
def list_collections(
    service: CollectionService = Depends(get_collection_service),
) -> list[CollectionResponse]:
    return [CollectionResponse(name=n) for n in service.list_all()]


@router.delete("/{name}", status_code=status.HTTP_204_NO_CONTENT)
def delete_collection(
    name: str,
    service: CollectionService = Depends(get_collection_service),
) -> None:
    try:
        service.delete(name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.get("/{name}/stats", response_model=CollectionStats)
def collection_stats(
    name: str,
    service: CollectionService = Depends(get_collection_service),
) -> CollectionStats:
    try:
        stats = service.stats(name)
    except CollectionNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return CollectionStats(**stats)
