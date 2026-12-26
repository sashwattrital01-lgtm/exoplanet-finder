FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY app.py ./
COPY .streamlit ./.streamlit
COPY data ./data
COPY models ./models
COPY reports ./reports
COPY scripts ./scripts

RUN pip install --no-cache-dir uv==0.13.7 && uv sync --locked --no-dev

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"
CMD ["uv", "run", "--locked", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
