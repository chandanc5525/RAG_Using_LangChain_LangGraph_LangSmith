# Chapter 16: terminal commands and text files

## Listing 16.3: Running the tests

```bash
pytest -q
```

## Listing 16.5: `Dockerfile`: one image for the backend and the frontend

```text
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY backend ./backend
COPY frontend ./frontend
EXPOSE 8000 8501
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", \
     "--port", "8000"]
```

## Listing 16.6: `docker-compose.yml`: Ollama, API and interface together

```text
services:
  ollama:
    image: ollama/ollama
    volumes:
      - ollama:/root/.ollama
    ports:
      - "11434:11434"

  api:
    build: .
    env_file: .env
    environment:
      BASE_URL: http://ollama:11434/v1   # service name
    volumes:
      - ./data:/app/data
    ports:
      - "8000:8000"
    depends_on:
      - ollama

  ui:
    build: .
    command: streamlit run frontend/streamlit_app.py
             --server.address 0.0.0.0 --server.port 8501
    environment:
      API_URL: http://api:8000
    ports:
      - "8501:8501"
    depends_on:
      - api

volumes:
  ollama:
```

## Listing 16.7: Building and running the containers

```bash
docker compose up --build -d                       # build and start
docker compose exec ollama ollama pull qwen3:1.7b  # once
docker compose ps                                  # all running?
docker compose logs -f api                         # follow API logs
docker compose down                                # stop everything
```
