# Build from the repo root:
#   docker build -f service/Dockerfile -t adv-robust-api .
# For GCP (x86) from an Apple Silicon Mac, add: --platform linux/amd64
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# The pip bundled with python:3.10-slim is too old for the PyTorch index
# (it rejects the typing_extensions wheel and then fails building it from source).
RUN pip install --no-cache-dir --upgrade pip
# CPU-only PyTorch keeps the image small (no CUDA libraries).
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt

COPY common/ common/
COPY service/ service/
# Uncomment once A and B have pushed their modules:
# COPY models/ models/
# COPY attacks_defenses/ attacks_defenses/

ENV WORKERS=1
EXPOSE 8000
# WORKERS should equal the VM's vCPU count.
CMD ["sh", "-c", "uvicorn service.app:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}"]
