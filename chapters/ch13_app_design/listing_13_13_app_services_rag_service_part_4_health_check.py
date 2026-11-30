"""Listing 13.13: `app/services/rag_service.py` (part 4): health check"""
    def health(self) -> dict:
        try:
            r = httpx.get(f"{self.settings.base_url}/models",
                          timeout=3)
            reachable = r.status_code == 200
        except httpx.HTTPError:
            reachable = False
        return {"status": "ok" if reachable else "degraded",
                "model": self.settings.model,
                "llm_reachable": reachable,
                "documents": len(self.list_documents())}
