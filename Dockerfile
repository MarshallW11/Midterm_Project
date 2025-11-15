FROM python:3.13.5-slim-bookworm

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*


COPY script.py .
COPY dv.bin .
COPY xgb_model.bin .


RUN pip install --no-cache-dir fastapi uvicorn xgboost scikit-learn pydantic


EXPOSE 8000

# Command to run the FastAPI app with Uvicorn
CMD ["uvicorn", "script:app", "--host", "0.0.0.0", "--port", "8000"]
