FROM python:3.11-slim
RUN pip install --no-cache-dir pytest==9.2.0
WORKDIR /workspace
USER 65534:65534
