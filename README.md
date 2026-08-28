# Promote Service

FastAPI service implementing POST /promote for the MLflow promotion-gate task.

Run locally without a virtual environment:

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8080
```

The Render deployment can use the included Dockerfile.
