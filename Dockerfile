FROM python:3.12.3-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src:/app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY tests ./tests
COPY Makefile README.md SUBMISSION.md ./
CMD ["python", "-m", "illiq.cli", "run", "--out", "reports"]
