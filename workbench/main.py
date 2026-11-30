"""Command-line RAG assistant on a local Ollama model."""
import argparse
import logging
import warnings

from dotenv import load_dotenv

load_dotenv()

from rag.chains import make_rag_with_sources
from rag.context import label
from rag.retrieval import get_retriever
from rag.vectorstore import get_vectorstore

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(levelname)s %(message)s")


def ask(chain, question: str) -> None:
    out = chain.invoke(question)
    print(f"\n{out['answer']}\n\nSources:")
    for d in out["docs"]:
        print("  -", label(d))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions about your documents.")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--rebuild", action="store_true",
                        help="re-index the documents")
    args = parser.parse_args()

    store = get_vectorstore(rebuild=args.rebuild)
    chain = make_rag_with_sources(get_retriever(store))

    if args.question:
        ask(chain, args.question)
        return
    while True:
        try:
            q = input("\nQuestion (blank to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        ask(chain, q)


if __name__ == "__main__":
    main()
