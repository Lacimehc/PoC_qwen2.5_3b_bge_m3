from __future__ import annotations

import argparse
import csv
import pathlib
import uuid
from typing import Any, Iterable

from rich import print

import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import (
    OLLAMA_EMBED_MODEL,
    OLLAMA_HOST,
    QDRANT_API_KEY,
    QDRANT_CA_CERT,
    QDRANT_CHECK_COMPATIBILITY,
    QDRANT_COLLECTION,
    QDRANT_MODE,
    QDRANT_PATH,
    QDRANT_TLS_VERIFY,
    QDRANT_URL,
)
from src.ollama_client import OllamaClient
from src.qdrant_index import QdrantIndex
from src.text_splitter import chunk_text


def iter_csv_rows(path: pathlib.Path, *, max_rows: int | None = None) -> Iterable[tuple[int, dict[str, str]]]:
    """
    Yields (row_number_1_based, row_dict) for a CSV file.
    Uses utf-8-sig + replacement for robustness.
    """
    raise RuntimeError("iter_csv_rows signature changed; use iter_csv_rows_with_dialect()")


def sniff_dialect(path: pathlib.Path) -> csv.Dialect:
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:8192]
    sniffer = csv.Sniffer()
    try:
        return sniffer.sniff(sample)
    except csv.Error:
        # fallback: semicolon is common in EU exports (and matches your datasource)
        class _D(csv.Dialect):
            delimiter = ";"
            quotechar = '"'
            doublequote = True
            escapechar = None
            lineterminator = "\n"
            quoting = csv.QUOTE_MINIMAL
            skipinitialspace = False

        return _D()


def iter_csv_rows_with_dialect(
    path: pathlib.Path,
    *,
    dialect: csv.Dialect,
    max_rows: int | None = None,
) -> Iterable[tuple[int, dict[str, str]]]:
    """
    Yields (row_number_1_based, row_dict) for a CSV file.
    Uses utf-8-sig + replacement for robustness.
    """
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        for idx, row in enumerate(reader, start=1):
            if max_rows is not None and idx > max_rows:
                break
            # normalize None -> ""
            clean = {k: (v if v is not None else "") for k, v in row.items()}
            yield idx, clean


def row_to_text(row: dict[str, str], *, include_empty: bool = False, max_cells: int | None = None) -> str:
    """
    Convert a CSV row dict to a text block like:
      colA: valueA
      colB: valueB
    """
    items: list[tuple[str, str]] = []
    for k, v in row.items():
        key = (k or "").strip()
        val = (v or "").strip()
        if not key:
            continue
        if not include_empty and not val:
            continue
        items.append((key, val))
        if max_cells is not None and len(items) >= max_cells:
            break
    return "\n".join(f"{k}: {v}" for k, v in items).strip()


def batched(it: list[Any], batch_size: int) -> Iterable[list[Any]]:
    if batch_size <= 0:
        batch_size = 16
    for i in range(0, len(it), batch_size):
        yield it[i : i + batch_size]


def main() -> None:
    ap = argparse.ArgumentParser(description="Index a folder of CSV files into Qdrant via Ollama embeddings.")
    ap.add_argument("csv_folder", help="Folder containing .csv files")
    ap.add_argument("--glob", default="*.csv", help="Glob pattern (default: *.csv)")
    ap.add_argument("--max-files", type=int, default=0, help="Limit number of CSV files (0 = no limit)")
    ap.add_argument("--max-rows-per-file", type=int, default=0, help="Limit rows per file (0 = no limit)")
    ap.add_argument("--batch-size", type=int, default=32, help="Embedding/upsert batch size")
    ap.add_argument("--max-chars", type=int, default=1200, help="Chunk max chars")
    ap.add_argument("--overlap", type=int, default=150, help="Chunk overlap chars")
    ap.add_argument("--delimiter", default=";", help='CSV delimiter (default: ";"). Use "auto" to sniff.')
    ap.add_argument("--recreate", action="store_true", help="Drop & recreate collection before indexing.")
    ap.add_argument("--collection", default=QDRANT_COLLECTION, help=f"Qdrant collection (default: {QDRANT_COLLECTION})")
    args = ap.parse_args()

    folder = pathlib.Path(args.csv_folder).expanduser().resolve()
    if not folder.exists() or not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")

    files = sorted(folder.glob(args.glob))
    if args.max_files and args.max_files > 0:
        files = files[: args.max_files]
    if not files:
        raise SystemExit(f"No files match {args.glob} under {folder}")

    # Qdrant target
    if QDRANT_MODE == "local":
        print(f"[bold]Qdrant (local):[/bold] path={QDRANT_PATH}")
        index = QdrantIndex(url=None, path=QDRANT_PATH, collection=args.collection, api_key=None)
    else:
        print(f"[bold]Qdrant (remote):[/bold] {QDRANT_URL}")
        tls_verify = QDRANT_CA_CERT.strip() or QDRANT_TLS_VERIFY
        index = QdrantIndex(
            url=QDRANT_URL,
            path=None,
            collection=args.collection,
            api_key=(QDRANT_API_KEY or None),
            tls_verify=tls_verify,
            check_compatibility=QDRANT_CHECK_COMPATIBILITY,
        )

    ollama = OllamaClient(host=OLLAMA_HOST)
    print(f"[bold]Ollama:[/bold] {OLLAMA_HOST}")
    print(f"[bold]Embed model:[/bold] {OLLAMA_EMBED_MODEL}")
    print(f"[bold]Collection:[/bold] {args.collection}")
    print(f"[bold]CSV files:[/bold] {len(files)}")

    # Determine embedding dimension dynamically (so collection size always matches)
    probe = ollama.embed_one(OLLAMA_EMBED_MODEL, "dimension probe")
    dim = len(probe)
    print(f"[bold]Embedding dim:[/bold] {dim}")

    if args.recreate:
        print("[bold]Recreate collection...[/bold]")
        index.recreate_collection(vector_size=dim)
    else:
        print("[bold]Ensure collection exists...[/bold]")
        index.ensure_collection(vector_size=dim)

    # Build documents from CSV rows (then chunk)
    doc_texts: list[str] = []
    doc_payloads: list[dict[str, Any]] = []
    doc_ids: list[str] = []

    # CSV dialect
    if args.delimiter == "auto":
        dialect = sniff_dialect(files[0])
        print(f"[bold]CSV dialect:[/bold] sniffed delimiter={getattr(dialect, 'delimiter', None)!r}")
    else:
        class _D(csv.Dialect):
            delimiter = args.delimiter
            quotechar = '"'
            doublequote = True
            escapechar = None
            lineterminator = "\n"
            quoting = csv.QUOTE_MINIMAL
            skipinitialspace = False

        dialect = _D()
        print(f"[bold]CSV dialect:[/bold] delimiter={args.delimiter!r}")

    max_rows = args.max_rows_per_file if args.max_rows_per_file > 0 else None
    for f in files:
        for row_num, row in iter_csv_rows_with_dialect(f, dialect=dialect, max_rows=max_rows):
            text = row_to_text(row)
            if not text:
                continue
            chunks = chunk_text(text, max_chars=args.max_chars, overlap=args.overlap)
            for chunk_idx, chunk in enumerate(chunks, start=1):
                # Stable UUID so re-running doesn't duplicate points
                stable = uuid.uuid5(uuid.NAMESPACE_URL, f"{f}|{row_num}|{chunk_idx}")
                doc_ids.append(str(stable))
                doc_texts.append(chunk)
                doc_payloads.append(
                    {
                        "source_file": str(f),
                        "row_num": row_num,
                        "chunk": chunk_idx,
                        "text": chunk,
                    }
                )

    if not doc_texts:
        raise SystemExit("No non-empty rows found to index.")

    print(f"[bold]Total chunks:[/bold] {len(doc_texts)} (rows expanded with chunking)")
    print(f"[bold]Batch size:[/bold] {args.batch_size}")

    # Embed + upsert in batches
    for batch_idxs in batched(list(range(len(doc_texts))), args.batch_size):
        texts_batch = [doc_texts[i] for i in batch_idxs]
        ids_batch = [doc_ids[i] for i in batch_idxs]
        payloads_batch = [doc_payloads[i] for i in batch_idxs]
        embs = ollama.embed_many(OLLAMA_EMBED_MODEL, texts_batch)
        index.upsert_texts(ids=ids_batch, embeddings=embs, payloads=payloads_batch)

    print("[green]Done indexing CSV folder.[/green]")


if __name__ == "__main__":
    main()


