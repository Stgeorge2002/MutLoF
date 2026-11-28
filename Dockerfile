FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/*

# CPU wheel. The model is small and PanGLoFi's default device is cpu.
# Install the package without dependencies so pip does not replace this wheel.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        'torch>=2.2' \
    && pip install --no-cache-dir 'biopython>=1.81'

WORKDIR /opt/mutlof
COPY pyproject.toml README.md ./
COPY mutlof ./mutlof
RUN pip install --no-cache-dir --no-deps .

# No ENTRYPOINT. Nextflow runs `mutlof` itself; an entrypoint would invoke it twice.
WORKDIR /data
