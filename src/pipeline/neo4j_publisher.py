"""Explicit, idempotent publication of reviewed SynthGraph JSONL to Neo4j.

Read a single scientific_fact_store projection (canonical + candidates). This
publisher does not call an LLM or decide scientific validity. Unvalidated
statements remain reified candidate nodes, never scientific direct edges.

Requires `pip install neo4j` only for a real upload. Defaults to dry run.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

_ALLOWED = re.compile(r'^[A-Za-z][A-Za-z0-9_]{0,90}$')


def _rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f'Invalid JSONL record at {path}:{line_no}')
                yield value


def _edge_key(row):
    # Do not depend on JSONL line order, which can change when a paper reruns.
    stable = {'src':row['start']['id'], 'dst':row['end']['id'],
              'type':row['label'], 'paper':row.get('properties',{}).get('paper_id'),
              'statement':row.get('properties',{}).get('statement_id'),
              'role':row.get('properties',{}).get('role'),
              'evidence':row.get('properties',{}).get('evidence'),
              'scope':row.get('properties',{}).get('scope'),
              'qualifiers':row.get('properties',{}).get('qualifiers')}
    return hashlib.sha256(json.dumps(stable, sort_keys=True,
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def load_graph_package(graph_dir: Path) -> dict:
    """Load both status projections; reject unsafe graph labels and missing ends."""
    root = Path(graph_dir)
    by_node, by_edge = {}, {}
    sources = [(root, 'canonical'), (root/'candidates', 'candidate')]
    for directory, tier in sources:
        for filename in ('nodes.jsonl', 'relationships.jsonl'):
            if not (directory/filename).exists():
                raise FileNotFoundError(f'Run Pipeline.export() first: {directory/filename}')
        for n in _rows(directory/'nodes.jsonl'):
            key = n.get('id')
            if not isinstance(key, str) or not key:
                raise ValueError('Node without nonempty stable ID')
            labels = n.get('labels') or []
            if not all(isinstance(label,str) and _ALLOWED.fullmatch(label) for label in labels):
                raise ValueError('Unsafe Neo4j node label in graph package')
            props = n.get('properties') or {}
            if not isinstance(props,dict):
                raise ValueError('Invalid node properties')
            # Candidate entities should never overwrite accepted metadata.
            if key not in by_node or tier=='canonical':
                by_node[key]={'key':key,'labels':list(dict.fromkeys(labels)),
                              'props':{**props,'kg_key':key,'publisher_managed':True}}
        for e in _rows(directory/'relationships.jsonl'):
            if not isinstance(e.get('label'),str) or not _ALLOWED.fullmatch(e['label']):
                raise ValueError('Unsafe Neo4j relationship type in graph package')
            if not e.get('start',{}).get('id') or not e.get('end',{}).get('id'):
                raise ValueError('Relationship missing endpoint')
            props=e.get('properties') or {}
            if not isinstance(props,dict):
                raise ValueError('Invalid relationship properties')
            key=_edge_key(e)
            rec={'key':key,'src':e['start']['id'],'dst':e['end']['id'],
                 'type':e['label'], 'props':{**props,'edge_key':key,
                                           'publisher_managed':True,'publication_tier':tier}}
            if key not in by_edge or tier=='canonical':
                by_edge[key]=rec
    unknown=[(e['src'],e['dst']) for e in by_edge.values() if
             e['src'] not in by_node or e['dst'] not in by_node]
    if unknown:
        raise ValueError(f'Graph has {len(unknown)} relationships with missing node endpoints')
    # Source graph has more than one paper, and a material can be shared.
    return {'nodes':list(by_node.values()),'edges':list(by_edge.values()),
            'summary':{'nodes':len(by_node),'relationships':len(by_edge),
                       'tiers':dict(Counter(x['props']['publication_tier'] for x in by_edge.values()))}}


def _write_node(tx, row):
    # Labels are constrained by a strict ASCII allowlist in load_graph_package.
    labels = ''.join(':' + x for x in row['labels'] if x != 'KGNode')
    query = ('MERGE (n:KGNode {kg_key:$key}) SET n += $props '
             'REMOVE n:ScientificStatementCandidate:SourceAssertionCandidate:ScientificStatement '
             'SET n' + labels)
    tx.run(query, key=row['key'], props=row['props']).consume()


def _write_edge(tx, row):
    query=('MATCH (a:KGNode {kg_key:$src}), (b:KGNode {kg_key:$dst}) '
           'MERGE (a)-[r:' + row['type'] + ' {edge_key:$key}]->(b) '
           'SET r += $props')
    tx.run(query, src=row['src'],dst=row['dst'],key=row['key'],props=row['props']).consume()


def _retire_edges(tx, paper_id, allowed_keys):
    # Only publisher-managed, paper-associated edges are retired. Never delete
    # ontology hierarchy edges or external Neo4j data.
    tx.run('MATCH ()-[r]->() WHERE r.publisher_managed = true '
           'AND r.paper_id = $paper AND NOT r.edge_key IN $keys DELETE r',
           paper=paper_id, keys=allowed_keys).consume()


def publish_graph(graph_dir: Path, *, uri: str|None=None, user: str|None=None,
                  password: str|None=None, database: str|None=None,
                  dry_run: bool=True, driver=None) -> dict:
    """Explicit publication. No network connection in dry_run mode.

    For a real publish, set dry_run=False and supply NEO4J_URI, NEO4J_USER,
    NEO4J_PASSWORD or equivalent explicit args. No credentials are persisted.
    An injected driver is allowed for offline tests.
    """
    package=load_graph_package(graph_dir)
    summary={'dry_run':bool(dry_run), **package['summary'],
             'graph_dir':str(Path(graph_dir))}
    if dry_run:
        return summary
    created_driver=False
    if driver is None:
        uri=uri or os.getenv('NEO4J_URI')
        user=user or os.getenv('NEO4J_USER')
        password=password or os.getenv('NEO4J_PASSWORD')
        if not all((uri,user,password)):
            raise ValueError('Neo4j URI/user/password are required to publish')
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError('Install neo4j Python driver to enable publication: pip install neo4j') from exc
        driver=GraphDatabase.driver(uri, auth=(user,password))
        created_driver=True
    try:
        # Fails before publication if connection is unavailable or credentials invalid.
        with driver.session(database=database) as session:
            session.run('CREATE CONSTRAINT kg_node_key IF NOT EXISTS FOR (n:KGNode) '
                        'REQUIRE n.kg_key IS UNIQUE').consume()
            # First create the complete shared node set, then the edges.
            for row in package['nodes']:
                session.execute_write(_write_node,row)
            for row in package['edges']:
                session.execute_write(_write_edge,row)
            # Remove stale previous edges for the papers in this package.
            # (Leave other papers' relations untouched.)
            papers=set()
            for n in package['nodes']:
                if n['labels'] and 'Paper' in n['labels']:
                    papers.add(n['key'])
            by_paper={p:[] for p in papers}
            for edge in package['edges']:
                paper=edge['props'].get('paper_id')
                if paper in by_paper:
                    by_paper[paper].append(edge['key'])
            for paper,keys in by_paper.items():
                session.execute_write(_retire_edges,paper,keys)
    finally:
        if created_driver:
            driver.close()
    return {**summary,'dry_run':False, 'published':True}
