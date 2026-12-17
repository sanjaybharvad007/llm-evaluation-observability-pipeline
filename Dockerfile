FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml README.md alembic.ini ./
COPY src ./src
RUN pip install ".[anthropic,openai,otlp,dashboard]"
COPY datasets ./datasets

RUN useradd --create-home evals && chown -R evals /app
USER evals

EXPOSE 8501
CMD ["llm-evals", "dashboard", "--port", "8501"]
