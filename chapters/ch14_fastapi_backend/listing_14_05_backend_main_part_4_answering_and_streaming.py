"""Listing 14.5: `backend/main.py` (part 4): answering and streaming"""
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest,
        service: RAGService = Depends(get_service)):
    history = [m.model_dump() for m in request.history]
    return service.ask(request.question, history)


@app.post("/ask/stream")
def ask_stream(request: AskRequest,
               service: RAGService = Depends(get_service)):
    history = [m.model_dump() for m in request.history]

    def events():
        for event in service.stream(request.question, history):
            yield json.dumps(event) + "\n"

    return StreamingResponse(events(),
                             media_type="application/x-ndjson")
