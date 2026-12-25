FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY app.py ./
COPY data ./data
COPY models ./models
COPY reports ./reports
COPY scripts ./scripts

RUN pip install --no-cache-dir uv==0.13.7 && uv sync --locked --no-dev

EXPOSE 8501
CMD ["uv", "run", "--locked", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
