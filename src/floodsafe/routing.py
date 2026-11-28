"""Flood-aware routing on the road graph.

Edge cost (minutes) = travel_time + penalty * predicted_risk.
Segments whose risk exceeds the block cutoff are removed from the graph.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd

from .config import DEFAULT_ROUTE, RouteConfig


def build_graph(segments: pd.DataFrame, cfg: RouteConfig = DEFAULT_ROUTE) -> nx.Graph:
    G = nx.Graph()
    speed = segments["road_type"].map(cfg.speeds_kmh).to_numpy()
    tt = segments["length_m"].to_numpy() / (speed * 1000 / 60)          # minutes
    for sid, u, v, t in zip(segments["segment_id"], segments["u"], segments["v"], tt):
        G.add_edge(int(u), int(v), segment_id=int(sid), time_min=float(t))
    return G


@dataclass
class Route:
    status: str                         # ok | no_safe_route | no_path
    nodes: list[int] = field(default_factory=list)
    segments: list[int] = field(default_factory=list)
    travel_time_min: float = 0.0
    max_risk: float = 0.0
    mean_risk: float = 0.0
    high_risk_segments: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _summarise(G: nx.Graph, nodes: list[int], risk: np.ndarray | None, block: float, status: str) -> Route:
    segs = [G.edges[a, b]["segment_id"] for a, b in zip(nodes[:-1], nodes[1:])]
    tt = sum(G.edges[a, b]["time_min"] for a, b in zip(nodes[:-1], nodes[1:]))
    r = risk[segs] if (risk is not None and segs) else np.zeros(max(len(segs), 1))
    return Route(status, nodes, segs, float(tt), float(r.max()), float(r.mean()), int((r > block).sum()))


def shortest_route(G: nx.Graph, src: int, dst: int, risk: np.ndarray | None = None,
                   block: float = DEFAULT_ROUTE.block_risk) -> Route:
    try:
        nodes = nx.dijkstra_path(G, src, dst, weight="time_min")
    except nx.NetworkXNoPath:
        return Route("no_path")
    return _summarise(G, nodes, risk, block, "ok")


def safe_route(G: nx.Graph, src: int, dst: int, risk: np.ndarray, cfg: RouteConfig = DEFAULT_ROUTE) -> Route:
    """Least-cost route avoiding blocked segments. If the destination is only
    reachable through blocked segments, returns status 'no_safe_route' with the
    least-risk (unblocked-penalty) path so the caller can warn the user."""
    def w(u, v, d):
        r = risk[d["segment_id"]]
        if r > cfg.block_risk:
            return None                 # networkx: None hides the edge
        return d["time_min"] + cfg.penalty_min * r

    try:
        nodes = nx.dijkstra_path(G, src, dst, weight=w)
        return _summarise(G, nodes, risk, cfg.block_risk, "ok")
    except nx.NetworkXNoPath:
        pass
    try:
        nodes = nx.dijkstra_path(G, src, dst,
                                 weight=lambda u, v, d: d["time_min"] + 10 * cfg.penalty_min * risk[d["segment_id"]])
    except nx.NetworkXNoPath:
        return Route("no_path")
    return _summarise(G, nodes, risk, cfg.block_risk, "no_safe_route")


def nearest_node(nodes: pd.DataFrame, lat: float, lon: float) -> int:
    d = (nodes["lat"] - lat) ** 2 + ((nodes["lon"] - lon) * np.cos(np.radians(lat))) ** 2
    return int(nodes.loc[d.idxmin(), "node_id"])
