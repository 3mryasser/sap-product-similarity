from fastapi.testclient import TestClient

from app.main import app


VALID_PRODUCT_ID = "26d41bdc1495de290bc8e6062d927729"


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_find_similar_products_endpoint_returns_list():
    with TestClient(app) as client:
        response = client.get(
            "/find_similar_products",
            params={
                "product_id": VALID_PRODUCT_ID,
                "num_similar": 3,
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert isinstance(data, list)
    assert len(data) == 3
    assert VALID_PRODUCT_ID not in data


def test_invalid_product_id_returns_404():
    with TestClient(app) as client:
        response = client.get(
            "/find_similar_products",
            params={
                "product_id": "missing_product_id",
                "num_similar": 5,
            },
        )

    assert response.status_code == 404


def test_invalid_num_similar_zero_is_rejected():
    with TestClient(app) as client:
        response = client.get(
            "/find_similar_products",
            params={
                "product_id": VALID_PRODUCT_ID,
                "num_similar": 0,
            },
        )

    assert response.status_code == 422


def test_invalid_num_similar_above_limit_is_rejected():
    with TestClient(app) as client:
        response = client.get(
            "/find_similar_products",
            params={
                "product_id": VALID_PRODUCT_ID,
                "num_similar": 101,
            },
        )

    assert response.status_code == 422


def test_missing_product_id_is_rejected():
    with TestClient(app) as client:
        response = client.get(
            "/find_similar_products",
            params={
                "num_similar": 5,
            },
        )

    assert response.status_code == 422