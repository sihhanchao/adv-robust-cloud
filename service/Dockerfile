# Build from the repo root:
#   docker build -f service/Dockerfile -t adv-robust-api .
# For GCP (x86) from an Apple Silicon Mac, add: --platform linux/amd64
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

# git is needed to pip-install RobustBench from GitHub.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# The pip bundled with python:3.10-slim is too old for the PyTorch index
# (it rejects the typing_extensions wheel and then fails building it from source).
RUN pip install --no-cache-dir --upgrade pip
# CPU-only PyTorch keeps the image small (no CUDA libraries).
# torchvision is installed from the same index, so that RobustBench's dependency
# on it does not pull a CUDA build of torch from PyPI.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY service/requirements.txt service/requirements.txt
RUN pip install --no-cache-dir -r service/requirements.txt
# RobustBench builds the architecture of the public robust model.
# It still imports pkg_resources, which setuptools 81+ removed.
RUN pip install --no-cache-dir "setuptools<81" \
    && pip install --no-cache-dir git+https://github.com/RobustBench/robustbench.git

COPY common/ common/
COPY service/ service/
COPY models/ models/
COPY attacks_defenses/ attacks_defenses/
# A's trained weights (baseline, fast_at, gaussian).
COPY checkpoints/ checkpoints/
# Download the RobustBench weights at build time, so the container does not
# need the internet at startup and every container uses the same file.
RUN python -c "from models.load import load_model; load_model('robustbench')"

ENV WORKERS=1
EXPOSE 8000
# WORKERS should equal the VM's vCPU count.
CMD ["sh", "-c", "uvicorn service.app:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}"]
