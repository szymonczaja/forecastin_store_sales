FROM python:3.12-slim 

WORKDIR /app 

COPY requirements.txt . 
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt 

COPY src ./src 
COPY configs ./configs 
COPY data ./data 
COPY mlflow.docker.db ./mlflow.db
COPY mlruns ./mlruns

CMD [ "python", "-m", "uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8000" ]