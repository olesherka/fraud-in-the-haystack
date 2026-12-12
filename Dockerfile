# Scoring API image: python -> dependencies -> code + model -> uvicorn
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# dependencies first, so this layer is cached when only the code changes
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY README.md .
COPY src/ src/
COPY models/ models/

# run as an unprivileged user
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["uvicorn", "fraud.api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
