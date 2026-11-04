# OptimusPrompt: one container serving the API (FastAPI) and the built React UI on port 7860 (Hugging Face Spaces).

# ---- build the frontend ----
FROM node:20-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- backend ----
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    OPTIMUS_DOC_DIR=/home/user/data/documents \
    HOME=/home/user

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY backend/requirements.txt backend/requirements.txt
# CPU-only torch keeps the image a few GB smaller
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r backend/requirements.txt \
 && python -m spacy download en_core_web_sm

COPY --chown=user backend/ backend/
COPY --chown=user --from=web /web/dist frontend/dist

USER user
# Fetch the Hugging Face models at build time so the first request isn't slow
RUN python -c "\
from huggingface_hub import snapshot_download as d; \
[d(m) for m in ['sentence-transformers/all-MiniLM-L6-v2','openai-community/gpt2',\
'microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank','cross-encoder/ms-marco-MiniLM-L-6-v2']]" \
 && mkdir -p /home/user/data/documents

WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "optimus.api:app", "--host", "0.0.0.0", "--port", "7860"]
