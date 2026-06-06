# SAP Product Similarity Search

This project is my solution for the SAP Machine Learning Engineer technical exercise.

The goal is to implement a product similarity search feature using the provided Amazon fashion products dataset. Given a product's unique ID, `uniq_id`, the service returns a list of similar product IDs.

The solution includes:

- A product similarity engine
- A FastAPI microservice
- Automated tests
- Docker support
- Kubernetes deployment manifests
- Dataset inspection script
- Clear design decisions and trade-offs

---

## API Endpoint

The main endpoint is:

```text
GET /find_similar_products?product_id=<uniq_id>&num_similar=<number>
```

Example:

```text
GET /find_similar_products?product_id=26d41bdc1495de290bc8e6062d927729&num_similar=5
```

Example response:

```json
[
  "4188c32471f46876ed222dfcae360791",
  "11854fbb04ca718188f2c9f525268536",
  "4ab84077677d8a7d652d5db8d7d6f8a7",
  "38173167c32ca8831be84b7a05e7cc01",
  "1ac65c77e5bd1bfed094f99235ed68cb"
]
```

A health check endpoint is also provided:

```text
GET /health
```

Example response:

```json
{
  "status": "ok"
}
```

---

## Project Structure

```text
.
+-- app/
¦   +-- __init__.py
¦   +-- data_loader.py
¦   +-- main.py
¦   +-- recommender.py
+-- data/
¦   +-- archive.zip
¦   +-- marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson
+-- k8s/
¦   +-- deployment.yaml
¦   +-- service.yaml
+-- tests/
¦   +-- test_api.py
¦   +-- test_recommender.py
+-- .dockerignore
+-- Dockerfile
+-- inspect_data.py
+-- pytest.ini
+-- README.md
+-- requirements.txt
```

---

## Dataset

The project uses the provided Amazon fashion products dataset.

The original dataset archive is located at:

```text
data/archive.zip
```

After extraction, the expected dataset file is:

```text
data/marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson
```

The repository includes a small inspection script:

```text
inspect_data.py
```

This script was used to explore the dataset schema, confirm the available columns, and identify the correct fields for similarity search.

Run it with:

```bash
python inspect_data.py
```

The dataset contains 30,000 product records and includes columns such as:

- `uniq_id`
- `product_name`
- `brand`
- `sales_price`
- `weight`
- `rating`
- `colour`
- `meta_keywords`
- `image_urls__small`
- `medium`
- `large`

One important observation is that the dataset uses the column name `colour`, not `color`.

---

## Similarity Search Approach

Each product is represented as a hybrid feature vector built from structured, numeric, categorical, text, and image-availability features.

The implementation uses the following features:

| Feature | Type | Usage |
|---|---|---|
| `brand` | Categorical | Encoded using one-hot encoding |
| `colour` | Categorical | Encoded using one-hot encoding |
| `sales_price` | Numeric | Cleaned, imputed, and scaled |
| `weight` | Numeric | Cleaned, imputed, and scaled |
| `rating` | Numeric | Cleaned, imputed, and scaled |
| `product_name` | Text | Encoded using TF-IDF |
| `meta_keywords` | Text | Encoded using TF-IDF |
| Image availability | Binary | Indicates whether image URLs exist |

The final product representation combines:

1. Structured product attributes
2. Text-based product information
3. Image availability signal

Cosine similarity is then used to compare the query product against all other products.

---

## Why Cosine Similarity?

Cosine similarity is suitable for this problem because the final feature matrix contains sparse high-dimensional features from one-hot encoding and TF-IDF.

It is also:

- Simple to understand
- Deterministic
- Easy to debug
- Appropriate for a dataset of around 30,000 products
- A strong baseline before moving to approximate nearest-neighbor methods

---

## Design Decisions

### 1. Use of `colour` instead of `color`

The assignment mentions `color`, but the actual dataset column is named `colour`. The implementation uses the real dataset column.

### 2. Use of `sales_price` as the price feature

The dataset does not contain a direct `price` column. It contains `sales_price`, so this was used as the main price-related feature.

### 3. Robust numeric parsing

Numeric fields may contain missing values or inconsistent formatting. A helper function converts values into floats where possible and returns missing values otherwise.

### 4. Missing-value handling

Missing numeric values are imputed using the median.

Missing categorical values are replaced with `"unknown"`.

Missing text values are replaced with empty strings.

### 5. Text features

The product name and meta keywords are useful signals for product similarity. TF-IDF was chosen because it is lightweight, explainable, and works well as a baseline for product search.

### 6. Image handling

The baseline implementation does not download and process images. Instead, it uses image availability as a binary signal.

A more advanced multimodal solution could download product images and extract visual embeddings using a pretrained CNN or vision transformer.

### 7. Sparse matrix representation

The implementation uses sparse matrices because one-hot and TF-IDF features can create high-dimensional feature spaces. Sparse matrices reduce memory usage compared to dense arrays.

---

## Trade-offs

The current implementation performs exact similarity search by comparing the query product with all other products.

For the provided dataset size of 30,000 records, this is acceptable and keeps the solution simple and explainable.

However, exact search has a query-time complexity of approximately O(N), where N is the number of products. For a much larger catalog, this approach may become slower.

A production-scale version could improve performance using:

- FAISS
- Annoy
- HNSW
- Cached recommendations for frequently requested products
- Precomputed nearest neighbors
- Batch vector indexing

---

## Possible Future Improvements

### Approximate Nearest Neighbor Search

For larger datasets, the similarity search could be optimized using approximate nearest-neighbor algorithms.

Possible options include:

- FAISS for efficient vector similarity search
- HNSW for graph-based approximate nearest-neighbor search
- Annoy for memory-efficient approximate search

### Multimodal Similarity

The current solution uses structured and text features, plus a binary image-availability signal.

A future multimodal version could:

1. Download product images
2. Extract image embeddings using a pretrained model such as ResNet or EfficientNet
3. Extract text embeddings using a transformer model
4. Combine structured, text, and image similarity scores using configurable weights

### Caching

For frequently requested products, the top similar products could be cached to reduce repeated computation.

---

## Setup

Create and activate a virtual environment.

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Prepare the Dataset

If the dataset is still zipped, extract it:

```powershell
Expand-Archive -Path data\archive.zip -DestinationPath data -Force
```

Expected dataset file:

```text
data/marketing_sample_for_amazon_com-amazon_fashion_products__20200201_20200430__30k_data.ldjson
```

The application also handles extraction automatically if `archive.zip` exists and the `.ldjson` file is missing.

---

## Run the API Locally

Start the FastAPI server:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Test the health endpoint:

```text
http://127.0.0.1:8000/health
```

Test the similarity endpoint:

```text
http://127.0.0.1:8000/find_similar_products?product_id=26d41bdc1495de290bc8e6062d927729&num_similar=5
```

---

## Run Tests

Run the automated tests:

```bash
pytest
```

Current result:

```text
10 passed
```

The tests cover:

- Health endpoint
- Valid similarity endpoint response
- Invalid product ID handling
- Missing query parameter handling
- Invalid `num_similar` values
- Recommender output length
- Ensuring the query product is not returned
- Recommender error handling

---

## Docker

Build the Docker image:

```bash
docker build -t product-similarity-api .
```

Run the container:

```bash
docker run -p 8000:8000 product-similarity-api
```

Then open:

```text
http://127.0.0.1:8000/docs
```

---

## Kubernetes

Kubernetes manifests are provided under:

```text
k8s/
```

Apply them with:

```bash
kubectl apply -f k8s/
```

If running locally, port-forward the service:

```bash
kubectl port-forward service/product-similarity-service 8000:80
```

Then test:

```text
http://127.0.0.1:8000/health
```

---

## API Error Handling

The API handles common error cases:

| Case | Status Code |
|---|---|
| Product ID does not exist | 404 |
| Missing product ID | 422 |
| `num_similar` less than 1 | 422 |
| `num_similar` greater than 100 | 422 |
| Engine not ready | 503 |
| Unexpected server error | 500 |

---

## Main Files

### `app/data_loader.py`

Responsible for locating, extracting, and loading the dataset.

### `app/recommender.py`

Contains the `ProductSimilarityEngine` class and the `find_similar_products` logic.

### `app/main.py`

Defines the FastAPI application and exposes the API endpoints.

### `tests/`

Contains automated tests for both the API and recommender logic.

### `k8s/`

Contains Kubernetes deployment and service manifests.

---

## Final Notes

This solution prioritizes correctness, clarity, and explainability.

The baseline exact similarity search is appropriate for the provided dataset size and is easy to reason about. For larger production-scale use cases, the similarity computation could be replaced or supplemented with approximate nearest-neighbor indexing and caching.
