n afte 

# Legal Contract Analyzer

Python application for uploading legal contracts, retrieving relevant clauses, answering questions with citations, and recording evaluation metrics. It includes a FastAPI backend, a Streamlit chat interface and monitoring dashboard, CUAD ingestion/evaluation scripts, and optional AWS deployment configuration.

## What the project does

- Accepts PDF, TXT, and TEXT uploads; extracts text, chunks contracts, and indexes uploaded contract chunks in a persistent Chroma collection.
- Retrieves clauses using dense vector search and, when available, BM25 keyword search. Hybrid results are combined with Reciprocal Rank Fusion (RRF) and clause-aware ranking.
- Answers contract questions with source citations. The default answerer tries Ollama and falls back to an extractive answer when model generation is unavailable.
- Supports optional agent routing with `USE_AGENT_ROUTING=1`. The agent can search contract chunks or use Tavily web search; without this setting, the API uses the direct contract QA pipeline.
- Evaluates answer faithfulness, relevance, context precision, and context recall, and stores query metrics for the dashboard.
- Provides per-chat contract scoping when `REQUIRE_CHAT_SCOPE=1`, optional API key authentication, and contract deletion.

## Architecture

```mermaid
flowchart TD
    U[Streamlit chat UI] --> API[FastAPI]
    API --> Q[Contract QA pipeline]
    Q --> R[Clause-aware hybrid retriever]
    R --> V[(Persistent Chroma)]
    Q --> A[Ollama answerer / extractive fallback]
    Q --> E[Quality evaluator]
    E --> M[(SQLite or PostgreSQL metrics)]
    M --> D[Streamlit monitoring dashboard]
    API -. optional USE_AGENT_ROUTING=1 .-> AG[Contract/web routing agent]
    AG --> R
    AG --> T[Tavily web search]
```

The chat UI sends requests to the API. Uploaded contracts are indexed by the runtime Chroma pipeline. The separate CUAD ingestion command builds an offline FAISS index; it does not populate the runtime Chroma collection.

## Technology

- Python 3.11 (used by the Docker image and CI workflow)
- FastAPI and Uvicorn
- Streamlit
- LangChain integrations, Chroma, BM25, and Hugging Face sentence-transformer embeddings
- Ollama for default answer generation and optional evaluation judging; Hugging Face inference is available for agent routing
- SQLAlchemy with SQLite by default and PostgreSQL support
- Docker Compose; Terraform configuration for AWS ECS Fargate

## Setup and run

Install dependencies and configure environment variables:

```bash
pip install -r requirements.txt
```

Create a local `.env` from `.env.example`. Set `REQUIRE_CHAT_SCOPE=1` to require chat IDs and restrict contract access to contracts registered for that chat. Set `API_AUTH_TOKEN` to enable API key authentication; clients then send it in the `x-api-key` header.

Start the local Docker Compose stack:

```bash
docker compose up --build
```

The stack starts the API, frontend, monitoring dashboard, and PostgreSQL. Open:

- Frontend: `http://localhost:8501`
- API documentation: `http://localhost:8000/docs`
- Monitoring dashboard: `http://localhost:8502`

Ollama is not included in Docker Compose. The API uses the configured Ollama endpoint when available and uses extractive answer generation if model generation is unavailable.

To run services individually, use `make api`, `make frontend`, and `make dashboard` in separate terminals.

## CUAD ingestion

The ingestion scripts load CUAD from Hugging Face (with fallback dataset IDs), normalize rows, group contract records, create chunks, and build a local FAISS index:

```bash
make ingest
```

Generated files include `data/raw/cuad_train.jsonl`, `data/processed/chunks.jsonl`, and `data/processed/faiss_index/`. The command does not index these files into the API's Chroma collection; use the API upload endpoint to add contracts to the runtime QA pipeline. The FAISS builder also supports optional S3 upload with `--upload-s3` and the `S3_FAISS_BUCKET` environment variable.

## API

- `GET /health` — health status.
- `POST /upload` — upload one file using `file` or multiple files using `files`; accepts `.pdf`, `.txt`, and `.text`, up to 10 MB per file. Supply `chat_id` when chat scoping is enabled.
- `POST /ask` — answer a question and return citations, sources, retrieved chunks, clause hints, and evaluation metrics. Accepts `query` (or the `question` alias), optional `contract_id`, `chat_id`, and `ground_truth`.
- `POST /query` — query endpoint returning the answer and source information without the evaluation payload.
- `GET /contracts?chat_id=...` — list contracts; when a chat ID is supplied, returns contracts registered to that chat.
- `DELETE /contracts/{contract_id}?chat_id=...` — delete a contract after checking that it is registered to the given chat.
- `GET /metrics?days=7&limit=50` — return recent metrics, trends, and tool-use analytics.

When `API_AUTH_TOKEN` is configured, send `x-api-key` with requests. The health endpoint and API documentation routes are exempt from the API token middleware.

## Evaluation

The evaluator uses semantic-reference scores and can blend them with an Ollama judge when available. It reports faithfulness, answer relevance, context precision, and context recall. Batch evaluation also calculates retrieval Precision@K, Recall@K, nDCG@K, and MRR from evaluation samples.

Reported project results:

| Metric            | Score |
| ----------------- | ----: |
| MRR@5             |  0.82 |
| Context Precision |  0.83 |
| Context Recall    |  0.76 |
| Faithfulness      |  0.91 |

Run the evaluation commands:

```bash
make eval            # Evaluate the default sample set (builds up to 100 if missing)
make eval-compare    # Include the offline ground-truth-overlap comparison
make eval-full       # Include analysis if the unanswerable sample file exists
```

If the default evaluation sample file does not exist, the evaluator builds it from available CUAD data. The dense/hybrid comparison is an offline ground-truth-overlap simulation, not a live retriever benchmark. `make eval-full` reads unanswerable questions from `data/eval_samples/unanswerable_questions.jsonl` when that file is present. Timestamped JSON results are written to `eval_results/`.

## Monitoring and storage

The dashboard displays seven-day trends and averages for faithfulness, answer relevance, context precision, and context recall. It warns when average faithfulness is below `0.90`, and displays recent queries and analytics grouped by tool.

Metrics use `DATABASE_URL`. SQLite is the default outside Docker Compose; Compose configures PostgreSQL for the API and dashboard. Contract and chat-scope registries can use file or database backends through `REGISTRY_BACKEND`; uploaded contract text and chunk artifacts use `ARTIFACT_STORE_BACKEND`. Database schema migrations are managed with Alembic:

```bash
make migrate
```

## Local development

```bash
make install
make test
make api
make frontend
make dashboard
make eval
make migrate
```

The GitHub Actions workflow runs dependency checks, Python compilation, and tests for pull requests and pushes to `main`. For pushes to `main`, it also builds and pushes API/dashboard images to ECR and triggers ECS service rollouts, using the AWS and ECS repository/service secrets configured in the workflow.

## AWS infrastructure configuration

Terraform files define AWS resources for ECS Fargate, ECR, an Application Load Balancer, RDS PostgreSQL, an S3 bucket for FAISS artifacts, and Secrets Manager. The configuration supports an optional HTTPS listener when an ACM certificate ARN is supplied. These files are deployment configuration; their presence does not indicate that a live environment has been deployed.

## Project layout

```text
.
├── .github/workflows/ci-cd.yml
├── data/
│   ├── eval_samples/
│   ├── processed/
│   └── raw/
├── frontend/app.py
├── infra/
│   ├── Dockerfile
│   └── terraform/
├── migrations/
├── src/
│   ├── agent/
│   ├── api/routes/
│   ├── evaluation/
│   ├── ingestion/
│   ├── monitoring/
│   ├── pipeline/
│   └── utils/
├── tests/
├── docker-compose.yml
├── Makefile
└── requirements.txt
```
