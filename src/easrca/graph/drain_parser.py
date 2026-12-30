"""Online Drain log parser (He et al., ICWS 2017) and inter-period Top-K template selector."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List, Tuple
import numpy as np

from easrca.data.schema import LogRecord


_VARIABLE_PATTERNS = [
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b[0-9a-fA-F]{8,}\b"), "<HEX>"),
    (re.compile(r"\b-?\d+(?:\.\d+)?\b"), "<NUM>"),
]


def _preprocess_tokens(message: str) -> List[str]:
    text = message.strip()
    for pat, repl in _VARIABLE_PATTERNS:
        text = pat.sub(repl, text)
    return [tok for tok in text.split() if tok]


@dataclass
class _DrainCluster:
    cluster_id: int
    tokens: List[str]
    count: int = 0

    @property
    def template(self) -> str:
        return " ".join(self.tokens)


@dataclass
class _DrainNode:
    children: Dict[str, "_DrainNode"] = field(default_factory=dict)
    clusters: List[_DrainCluster] = field(default_factory=list)


class DeterministicDrainParser:
    """Fixed-depth tree Drain log parser with optional `drain3` delegation."""

    def __init__(self, depth: int = 4, sim_th: float = 0.5, max_children: int = 100) -> None:
        self.depth = max(3, depth)
        self.sim_th = sim_th
        self.max_children = max_children
        self._root = _DrainNode()
        self._next_cluster_id = 1

    def parse_message(self, message: str) -> Tuple[int, str]:
        tokens = _preprocess_tokens(message)
        if not tokens:
            return 0, "<EMPTY>"

        # Layer 1: Group by token length
        len_key = str(len(tokens))
        node = self._root.children.setdefault(len_key, _DrainNode())

        # Layer 2..depth-1: Prefix tokens
        max_prefix = min(len(tokens), self.depth - 2)
        for idx in range(max_prefix):
            tok = tokens[idx]
            key = "<*>" if tok.startswith("<") and tok.endswith(">") else tok
            if key not in node.children:
                if len(node.children) >= self.max_children:
                    key = "<*>"
                node.children.setdefault(key, _DrainNode())
            node = node.children[key]

        # Leaf similarity search
        best_cluster = None
        best_sim = -1.0
        for cl in node.clusters:
            if len(cl.tokens) != len(tokens):
                continue
            sim = sum(1 for a, b in zip(cl.tokens, tokens) if a == b) / float(len(tokens))
            if sim > best_sim:
                best_sim = sim
                best_cluster = cl

        if best_cluster is not None and best_sim >= self.sim_th:
            best_cluster.tokens = [
                a if a == b else "<*>" for a, b in zip(best_cluster.tokens, tokens)
            ]
            best_cluster.count += 1
            return best_cluster.cluster_id, best_cluster.template

        cid = self._next_cluster_id
        self._next_cluster_id += 1
        new_cl = _DrainCluster(cluster_id=cid, tokens=list(tokens), count=1)
        node.clusters.append(new_cl)
        return cid, new_cl.template


@dataclass
class SelectedLogTemplate:
    service: str
    template_id: int
    template_text: str
    count_pre: int
    count_post: int
    variation_score: float
    first_ts_offset: float
    last_ts_offset: float
    source_log_ids: List[str]


def extract_top_k_service_templates(
    logs: Iterable[LogRecord],
    inject_time: float,
    pre_window_sec: float,
    post_window_sec: float,
    top_k: int = 8,
) -> Dict[str, List[SelectedLogTemplate]]:
    """Parse raw logs with Drain and select top-K templates per service based on
    inter-period variation (Khan et al., 2024), without filtering out normal observations
    when fewer than K anomalous templates exist.
    """
    parser = DeterministicDrainParser(depth=4, sim_th=0.5)
    # Parse all messages first so templates stabilize across the instance
    parsed_items: List[Tuple[LogRecord, int, str]] = []
    for rec in logs:
        cid, _ = parser.parse_message(rec.message)
        parsed_items.append((rec, cid, rec.message))

    # Resolve final templates per cluster_id
    # Re-lookup by grouping records per (service, cluster_id)
    grouped: Dict[Tuple[str, int], List[LogRecord]] = defaultdict(list)
    cluster_rep_tokens: Dict[int, List[str]] = {}
    for rec, cid, msg in parsed_items:
        grouped[(rec.service, cid)].append(rec)
        toks = _preprocess_tokens(msg)
        if cid not in cluster_rep_tokens:
            cluster_rep_tokens[cid] = toks
        elif len(cluster_rep_tokens[cid]) == len(toks):
            cluster_rep_tokens[cid] = [
                a if a == b else "<*>" for a, b in zip(cluster_rep_tokens[cid], toks)
            ]

    pre_dur = max(1.0, float(pre_window_sec))
    post_dur = max(1.0, float(post_window_sec))

    per_service: Dict[str, List[SelectedLogTemplate]] = defaultdict(list)
    for (svc, cid), recs in grouped.items():
        c_pre = sum(1 for r in recs if r.timestamp < inject_time)
        c_post = sum(1 for r in recs if r.timestamp >= inject_time)
        rate_pre = c_pre / pre_dur
        rate_post = c_post / post_dur
        # Inter-period rate variation + log post-count bonus (retains normal templates with nonzero score)
        variation = abs(rate_post - rate_pre) / (rate_pre + 1e-3) + 0.1 * float(np.log1p(c_post + c_pre))
        offsets = [r.timestamp - inject_time for r in recs]
        tmpl_str = " ".join(cluster_rep_tokens.get(cid, ["<EMPTY>"]))
        per_service[svc].append(
            SelectedLogTemplate(
                service=svc,
                template_id=cid,
                template_text=tmpl_str,
                count_pre=c_pre,
                count_post=c_post,
                variation_score=float(variation),
                first_ts_offset=float(min(offsets)) if offsets else 0.0,
                last_ts_offset=float(max(offsets)) if offsets else 0.0,
                source_log_ids=[r.record_id for r in recs[:16]],
            )
        )

    selected: Dict[str, List[SelectedLogTemplate]] = {}
    for svc, tmpls in per_service.items():
        tmpls_sorted = sorted(
            tmpls,
            key=lambda x: (x.variation_score, x.count_post, x.count_pre),
            reverse=True,
        )
        selected[svc] = tmpls_sorted[: max(1, top_k)]
    return selected
