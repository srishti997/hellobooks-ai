# ─────────────────────────────────────────────
# Hellobooks AI – Dockerfile
# ─────────────────────────────────────────────
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency list first (leverages Docker layer cache)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Create cache directory for FAISS index
RUN mkdir -p .cache

# Pre-download the embedding model during build
# (so the container doesn't need internet at runtime)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Expose no ports (this is a CLI app)
# Run the main application
CMD ["python", "main.py"]
