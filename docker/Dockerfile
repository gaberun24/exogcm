# ExoGCM on an NVIDIA GPU: Docker Desktop (WSL2 backend) on Windows, or Linux with the
# NVIDIA container toolkit. The code, the spectroscopic data and the run outputs are mounted
# from the host, so the image holds only Python and JAX:
#   /exogcm        repository checkout (code)
#   /exogcm/data   downloaded data (python -m exogcm.fetch, or the Data card of the GUI)
#   /runs             run outputs of the GUI
# Start it with  docker compose up -d --build  (docker-compose.yml, README.md).
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "jax[cuda12]==0.12.1" numpy scipy h5py pytest
# PNG elevation maps (surface maps); a separate layer so the large one above stays cached
RUN pip install --no-cache-dir pillow

# Every run is a separate process on the same GPU: no up-front grab of most of the memory.
ENV PYTHONPATH=/exogcm \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    XLA_PYTHON_CLIENT_PREALLOCATE=false

WORKDIR /exogcm
EXPOSE 8050
CMD ["python", "-m", "exogcm.gui", "--host", "0.0.0.0", "--port", "8050", "--runs", "/runs", "--no-open"]
