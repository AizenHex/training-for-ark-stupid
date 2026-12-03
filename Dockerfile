# Base: Official PyTorch 2.5.1 + CUDA 12.4 + cuDNN 9 (optimal for RTX A6000 48GB / A100 / H100 / L40S / 4090)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

WORKDIR /app

# Install only lightweight required Python packages (keeps image fast to push/pull)
RUN pip install --no-cache-dir \
    pandas==2.2.3 \
    nbformat==5.10.4 \
    kaggle==1.6.17

# Copy clean v5 notebooks (100% FAQ #1-#19 compliant, 0% retrieval) & runner scripts
COPY server_v5_eda18_conformer_slot.ipynb /app/
COPY server_v5_raw_conformer_ctc.ipynb /app/
COPY server_v5_pure_neural_ensemble.ipynb /app/
COPY run_notebook_with_trace.py /app/
COPY run_server.sh /app/

# Normalize Windows CRLF -> Unix LF & make entrypoint executable
RUN sed -i 's/\r$//' /app/run_server.sh && chmod +x /app/run_server.sh \
    && mkdir -p /app/data /app/outputs

ENTRYPOINT ["/app/run_server.sh"]
CMD ["all"]
