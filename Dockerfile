# Built and run with Python 3.13 slim. NOT VALIDATED in this environment: Docker was
# unavailable when this file was written, so `docker build` has not been run.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
COPY requirements-lock.txt ./
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY config ./config
COPY reports ./reports
COPY scripts ./scripts
RUN pip install --no-cache-dir -e .
# Data is mounted, not baked in: docker run -v "$PWD/data/raw:/app/data/raw" ...
CMD ["python", "-m", "customer_segmentation.score", "--artifact", "artifacts/model.joblib", "--input", "data/raw/Online Retail.xlsx", "--output", "reports/customer_segments.csv"]
