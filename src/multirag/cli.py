"""Command line entry point."""
import argparse
import json
from pathlib import Path

from .answer import VisionClient, answer_question
from .index import build_index, load_index


def main():
    parser = argparse.ArgumentParser(description="Multimodal PDF RAG lab")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest")
    ingest.add_argument("pdf", nargs="+", type=Path)
    ingest.add_argument("--store", type=Path, required=True)
    ingest.add_argument("--vision", action="store_true", help="Send pages to OpenAI for captions")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--store", type=Path, required=True)
    ask.add_argument("--top-k", type=int, default=5)
    ask.add_argument("--vision", action="store_true", help="Send evidence to OpenAI for answering")
    args = parser.parse_args()
    if args.command == "ingest":
        client = VisionClient() if args.vision else None
        build_index(args.pdf, args.store, client.caption if client else None)
        print(f"Index saved to {args.store.resolve()}")
    else:
        client = VisionClient() if args.vision else None
        result = answer_question(load_index(args.store), args.question, args.top_k, client)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
