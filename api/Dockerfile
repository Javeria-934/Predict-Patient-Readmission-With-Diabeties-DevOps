# Model service (Flask). Build from the project root: docker build -f api/Dockerfile .
FROM python:3.14-slim

# LightGBM and scikit-learn need the OpenMP library.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY api/requirements.txt api/
RUN pip install --no-cache-dir -r api/requirements.txt

COPY --chown=app src/__init__.py src/config.py src/age_groups.py src/conformal.py src/
COPY --chown=app api/app.py api/
COPY --chown=app results/ results/
# src/config.py creates missing folders in results/, so the app user must own it.
RUN chown app results

USER app
EXPOSE 5000
# One process, because each one keeps its own copy of the models in memory.
CMD ["gunicorn", "--chdir", "api", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "4", "--timeout", "60", "app:app"]
