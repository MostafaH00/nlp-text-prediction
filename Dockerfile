FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib MPLBACKEND=Agg \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
WORKDIR /service
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 predictor
COPY requirements/base.txt requirements/models.txt requirements/
COPY app/requirements.txt app/
RUN python -m pip install --no-cache-dir --only-binary=:all: -r app/requirements.txt \
    && python -m pip check
COPY app/*.py app/
COPY src/*.py src/
COPY reports/ reports/
COPY assets/figures/ assets/figures/
COPY models/lstm_*.history.csv models/
USER predictor
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]
CMD ["python", "-m", "streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]

# The final image is private. GitHub CI builds only the runtime target above.
FROM runtime AS azure
COPY models/pipeline_yelp.joblib models/lstm_yelp.keras models/Word2vec_entraine.h5 models/
COPY models/lstm_pubmed.keras models/word2vec_pubmed.model models/seuils_pubmed.json models/
