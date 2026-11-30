"""Listing 14.3: `backend/main.py` (part 2): reading endpoints"""
@app.get("/health", response_model=HealthResponse)
def health(service: RAGService = Depends(get_service)):
    return service.health()


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents(service: RAGService = Depends(get_service)):
    return [DocumentInfo(file_name=n, chunks=c)
            for n, c in service.list_documents().items()]
