# Chapter 15: terminal commands and text files

## Listing 15.4: Starting the backend and the frontend

```bash
# Terminal 1: the API
uvicorn backend.main:app --port 8000

# Terminal 2: the web interface
streamlit run frontend/streamlit_app.py
```
