from fastapi import APIRouter, Depends, HTTPException, status

from app.api.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    SourceItem,
)
from app.core.exceptions import CollectionNotFoundError, InvalidCollectionNameError
from app.core.services.query_service import QueryService
from app.deps import get_query_service

router = APIRouter(tags=["query"])


@router.post("/collections/{name}/query", response_model=QueryResponse)
def query_collection(
    name: str,
    body: QueryRequest,
    service: QueryService = Depends(get_query_service),
) -> QueryResponse:
    try:
        result = service.ask(name, body.question, body.top_k)
    except CollectionNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    return QueryResponse(
        answer=result.answer,
        sources=[SourceItem(**s) for s in result.sources],
    )


@router.post("/collections/{name}/retrieve", response_model=RetrieveResponse)
def retrieve_collection(
    name: str,
    body: RetrieveRequest,
    service: QueryService = Depends(get_query_service),
) -> RetrieveResponse:
    try:
        sources = service.retrieve(name, body.question, body.top_k)
    except CollectionNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except InvalidCollectionNameError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    return RetrieveResponse(sources=[SourceItem(**s) for s in sources])
