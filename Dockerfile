FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY web_app/ ./web_app/
COPY experiments/ ./experiments/
COPY tests/ ./tests/
COPY README.md .
COPY LICENSE .
COPY pyproject.toml .

# Set Python path
ENV PYTHONPATH=/app/src

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Default: run Streamlit app
ENTRYPOINT ["streamlit", "run", "web_app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
