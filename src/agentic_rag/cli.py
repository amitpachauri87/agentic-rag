"""Command-line interface: `python -m agentic_rag <ingest|ask|chat|stats|reset>`."""

from __future__ import annotations

import argparse
import sys

from .app import build_agent, build_store
from .config import get_settings
from .ingest import ingest_paths
from .log import setup_logging


def _print_result(res) -> None:
    print(res.answer)
    if res.used_retrieval:
        print(f"\n(searched: {', '.join(repr(q) for q in res.queries)})")
        for s in res.sources:
            loc = s.source + (f" p.{s.page}" if s.page else "")
            print(f"  [{s.id}] {loc}  score={s.score:.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic_rag", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="Ingest files or directories")
    p_ing.add_argument("paths", nargs="+")
    p_ask = sub.add_parser("ask", help="Ask a single question")
    p_ask.add_argument("question")
    sub.add_parser("chat", help="Interactive chat")
    sub.add_parser("stats", help="Show index statistics")
    sub.add_parser("reset", help="Delete the index")
    args = parser.parse_args(argv)
    setup_logging()

    settings = get_settings()
    store = build_store(settings)

    if args.cmd == "ingest":
        report = ingest_paths(store, args.paths, settings.chunk_size, settings.chunk_overlap)
        print(f"Ingested {len(report.files)} file(s), {report.chunks} chunk(s).")
        for path, reason in report.skipped.items():
            print(f"  skipped {path}: {reason}", file=sys.stderr)
        print(f"Index now holds {len(store)} chunk(s) at {settings.index_dir}")
    elif args.cmd == "stats":
        sources = sorted({d.metadata.get("source") for d in store.docs})
        print(f"{len(store)} chunk(s) from {len(sources)} file(s) in {settings.index_dir}")
        for s in sources:
            print(f"  {s}")
    elif args.cmd == "reset":
        store.reset()
        print(f"Index at {settings.index_dir} cleared.")
    elif args.cmd == "ask":
        _print_result(build_agent(store, settings).ask(args.question))
    elif args.cmd == "chat":
        agent = build_agent(store, settings)
        history: list[dict] = []
        print("Type your question (Ctrl-D or 'exit' to quit).")
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if q.lower() in {"exit", "quit"}:
                break
            if not q:
                continue
            res = agent.ask(q, history=history)
            _print_result(res)
            history += [
                {"role": "user", "content": q},
                {"role": "assistant", "content": res.answer},
            ]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
