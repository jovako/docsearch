FROM python:3.13-slim-trixie

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY config.yaml ./
COPY src/ ./src/

# No root user, no shell tools beyond the base image.
# The uid is set at runtime in docker-compose.yml.
CMD ["python", "-m", "src.check_env"]
