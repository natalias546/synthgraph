"""Validate the archived corpus or restore the reviewed graphs to Neo4j."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help="restore each archived paper to Neo4j")
    parser.add_argument("--uri", default=None)
    parser.add_argument("--database", default=None)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_bytes())
    if len(manifest) != 50:
        raise ValueError("Expected 50 archived papers")
    edges = 0
    for code, checksum in manifest.items():
        raw = gzip.decompress((ROOT / "papers" / (code + ".json.gz")).read_bytes())
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError(f"{code}: snapshot checksum mismatch")
        paper = json.loads(raw)
        kinds = [node["kind"] for node in paper["nodes"]]
        if code not in paper["paper_id"] or any(kinds.count(k) != 1 for k in ("ClaudeRequest", "ClaudeResponse")):
            raise ValueError(f"{code}: missing paper or review")
        edges += len(paper["edges"])
    print(f"Verified {len(manifest)} reviewed snapshots and {edges:,} relationships.")
    if args.publish:
        import sys
        sys.path.insert(0, str(ROOT.parent))
        from neo4j import GraphDatabase
        from src.pipeline.full_paper_export import publish

        from dotenv import load_dotenv
        load_dotenv(ROOT.parent / ".env")
        args.uri = args.uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        args.database = args.database or os.getenv("NEO4J_DATABASE", "neo4j")
        password = os.getenv("NEO4J_PASSWORD", "change-me")
        auth = (os.getenv("NEO4J_USER", "neo4j"), password) if password else None
        with GraphDatabase.driver(args.uri, auth=auth) as driver:
            for code in manifest:
                with gzip.open(ROOT / "papers" / (code + ".json.gz"), "rt", encoding="utf-8") as stream:
                    publish(driver, json.load(stream), database=args.database)
                print(f"Restored {code}", flush=True)


if __name__ == "__main__":
    main()
