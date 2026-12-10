FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir ".[aws]"
EXPOSE 8000
CMD ["uvicorn", "recsys.api:app", "--host", "0.0.0.0", "--port", "8000"]
