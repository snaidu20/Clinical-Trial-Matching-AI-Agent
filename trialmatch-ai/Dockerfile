# TrialMatchAI — FastAPI Backend
FROM python:3.10-slim

WORKDIR /app

# System dependencies (needed for scikit-learn, faiss, shap)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies (lean build — no torch/CUDA)
# This uses TF-IDF embeddings instead of sentence-transformers.
# To enable sentence-transformers, uncomment the torch line below and it will
# automatically take priority over TF-IDF at runtime.
COPY requirements.txt .
RUN pip install --no-cache-dir \
    numpy>=1.24.0 \
    pandas>=2.0.0 \
    "scikit-learn>=1.3.0" \
    scipy>=1.10.0 \
    "xgboost>=2.0.0" \
    "shap>=0.43.0" \
    "faiss-cpu>=1.7.4" \
    "fastapi>=0.104.0" \
    "uvicorn[standard]>=0.24.0" \
    "pydantic>=2.4.0" \
    "python-multipart>=0.0.6" \
    "httpx>=0.25.0" \
    "requests>=2.31.0"

# Uncomment below for full sentence-transformers support (~2 GB extra):
# RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
#     && pip install --no-cache-dir sentence-transformers>=2.2.2

# Copy application code and pre-trained models/data
COPY api/        ./api/
COPY src/        ./src/
COPY models/     ./models/
COPY data/       ./data/
COPY config.py   .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/api/v1/health || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
