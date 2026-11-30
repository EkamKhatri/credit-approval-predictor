# Stage 6: Lean Production Serving Image
# Base image: python:3.11-slim as mandated by CSL236 guidelines
FROM python:3.11-slim

# Set environment variables for minimal footprint and clean logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Install serving dependencies only (no MLflow, pytest, or dev tools)
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

# Copy application code, pre-trained model artifact, static UI, and data directories
COPY app.py .
COPY model/ model/
COPY static/ static/
COPY data/ data/

# Create non-root user for security best practices
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

# Expose HTTP port
EXPOSE 8000

# Health check to ensure service vitality
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Launch production server with Uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
