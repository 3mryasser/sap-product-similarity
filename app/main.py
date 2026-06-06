from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, Query

from app.data_loader import load_products
from app.recommender import ProductSimilarityEngine


engine: ProductSimilarityEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the dataset and build the similarity engine once when the API starts.
    """
    global engine

    df = load_products()
    engine = ProductSimilarityEngine(df)

    yield


app = FastAPI(
    title="SAP Product Similarity Search",
    description="FastAPI microservice for product similarity search.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """
    Health check endpoint.
    """
    return {"status": "ok"}


@app.get("/find_similar_products", response_model=List[str])
def get_similar_products(
    product_id: str = Query(..., description="Product uniq_id"),
    num_similar: int = Query(
        10,
        ge=1,
        le=100,
        description="Number of similar products to return",
    ),
) -> List[str]:
    """
    Find similar products for a given product ID.
    """
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="Similarity engine is not ready",
        )

    try:
        return engine.find_similar_products(product_id, num_similar)

    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        raise HTTPException(status_code=500, detail="Internal server error")