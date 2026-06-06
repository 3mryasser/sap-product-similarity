import pytest
import pandas as pd

from app.recommender import ProductSimilarityEngine


def build_sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "uniq_id": "product_1",
                "brand": "nike",
                "colour": "black",
                "sales_price": 100,
                "weight": 1,
                "rating": 4.5,
                "product_name": "black running shoes",
                "meta_keywords": "shoes running sports",
                "image_urls__small": "image1.jpg",
                "medium": None,
                "large": None,
            },
            {
                "uniq_id": "product_2",
                "brand": "nike",
                "colour": "black",
                "sales_price": 105,
                "weight": 1,
                "rating": 4.3,
                "product_name": "black sports shoes",
                "meta_keywords": "shoes sports running",
                "image_urls__small": "image2.jpg",
                "medium": None,
                "large": None,
            },
            {
                "uniq_id": "product_3",
                "brand": "adidas",
                "colour": "white",
                "sales_price": 200,
                "weight": 2,
                "rating": 3.8,
                "product_name": "white casual sneakers",
                "meta_keywords": "sneakers casual",
                "image_urls__small": None,
                "medium": None,
                "large": None,
            },
        ]
    )


def test_find_similar_products_returns_expected_number_of_results():
    sample_data = build_sample_data()
    engine = ProductSimilarityEngine(sample_data)

    results = engine.find_similar_products("product_1", 2)

    assert len(results) == 2


def test_find_similar_products_does_not_return_query_product():
    sample_data = build_sample_data()
    engine = ProductSimilarityEngine(sample_data)

    results = engine.find_similar_products("product_1", 2)

    assert "product_1" not in results


def test_unknown_product_id_raises_key_error():
    sample_data = build_sample_data()
    engine = ProductSimilarityEngine(sample_data)

    with pytest.raises(KeyError):
        engine.find_similar_products("missing_product", 1)


def test_invalid_num_similar_raises_value_error():
    sample_data = build_sample_data()
    engine = ProductSimilarityEngine(sample_data)

    with pytest.raises(ValueError):
        engine.find_similar_products("product_1", 0)