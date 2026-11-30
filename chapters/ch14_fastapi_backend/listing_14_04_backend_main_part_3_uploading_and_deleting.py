"""Listing 14.4: `backend/main.py` (part 3): uploading and deleting"""
@app.post("/documents", response_model=DocumentInfo,
          status_code=201)
def upload_document(file: UploadFile,
                    service: RAGService = Depends(get_service)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(400, "Only PDF, TXT and MD files "
                                 "are supported.")
    data = file.file.read()
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The file exceeds 20 MB.")
    path = service.save_upload(name, data)
    chunks = service.ingest(path)
    if chunks == 0:
        service.delete_document(name)
        raise HTTPException(422, "No text could be extracted "
                                 "from this file.")
    return DocumentInfo(file_name=name, chunks=chunks)


@app.delete("/documents/{file_name}", status_code=204)
def delete_document(file_name: str,
                    service: RAGService = Depends(get_service)):
    if not service.delete_document(file_name):
        raise HTTPException(404, f"{file_name} is not indexed.")
