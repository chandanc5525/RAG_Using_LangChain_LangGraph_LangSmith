"""Listing 13.11: `app/services/rag_service.py` (part 2): managing documents"""
    def save_upload(self, file_name: str, data: bytes) -> Path:
        path = self.settings.upload_dir / file_name
        path.write_bytes(data)
        return path

    def ingest(self, path: Path) -> int:
        docs = load_file(path)
        chunks = split_documents(docs, self.settings.chunk_size,
                                 self.settings.chunk_overlap)
        if chunks:
            with self.lock:
                self.index.add(path.name, chunks)
        logger.info("Indexed %s: %d chunks", path.name,
                    len(chunks))
        return len(chunks)

    def list_documents(self) -> dict[str, int]:
        return self.index.files()

    def delete_document(self, file_name: str) -> bool:
        with self.lock:
            removed = self.index.delete(file_name)
        (self.settings.upload_dir / file_name).unlink(
            missing_ok=True)
        return removed
