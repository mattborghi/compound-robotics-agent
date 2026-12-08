"""Phase 5: State-Aware Semantic Cache for Robotics Manipulation Plans.

Unlike a naive chatbot cache, a robotics semantic cache must verify BOTH:
1. Semantic goal equivalence (n-gram cosine similarity + canonical entity/action match), AND
2. Workspace state equivalence (quantized 2 cm object positions, zones, holding,
   folded/broken flags, and `sim_version`).

Safety & Learning Guarantees:
- Outcome-Gated Admission: only trajectories with 0 safety violations, 0 schema errors,
  clean termination, and passing verification (`success is True` when verified) are admitted.
- Self-Healing Eviction: if a replayed plan hits a guardrail block, tool error, unexpected
  grasp slip, or verification failure, replay aborts immediately, the bad entry is evicted,
  and the live robot state hands off to the Hybrid Router to recover.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.robot_sim import TabletopRobotSim

SIM_VERSION = "so100-v1"

# Canonical entity/intent markers to prevent false-positive hits across different objects/zones
ENTITY_PATTERNS: list[tuple[str, str]] = [
    ("red_block", r"\bred(?:_|\s+wooden\s+|\s+)(?:block|cube)\b|\bred_block\b"),
    ("blue_block", r"\bblue(?:_|\s+wooden\s+|\s+)(?:block|cube)\b|\bblue_block\b"),
    ("glass_cup", r"\bglass(?:_|\s+)cup\b|\bcup\b|\bfragile\b"),
    ("cotton_cloth", r"\b(?:cotton(?:_|\s+))?cloth\b|\btowel\b"),
    ("bin_red", r"\bbin_red\b|\bred\s+bin\b"),
    ("bin_blue", r"\bbin_blue\b|\bblue\s+bin\b"),
    ("safe_zone", r"\bsafe_zone\b|\bsafe\s+zone\b"),
    ("folding_mat", r"\bfolding_mat\b|\bfolding\s+mat\b"),
    ("action_fold", r"\bfold\b"),
    ("action_swap", r"\bswap\b"),
    ("action_readonly", r"\bwithout\s+moving\b|\baudit\b|\breport\b"),
]

STOPWORDS = {
    "the", "a", "an", "to", "in", "into", "on", "onto", "of", "and", "it",
    "please", "can", "you", "my", "this", "that", "for", "with", "use", "using",
}


def extract_entities(goal: str) -> tuple[str, ...]:
    g = goal.lower()
    found = [tag for tag, pat in ENTITY_PATTERNS if re.search(pat, g)]
    return tuple(sorted(found))


VERB_SYNONYMS: dict[str, str] = {
    "put": "place",
    "drop": "place",
    "move": "place",
    "transfer": "place",
    "set": "place",
    "pick": "grasp",
    "grab": "grasp",
    "take": "grasp",
    "lift": "grasp",
    "cube": "block",
    "wooden": "",
    "carefully": "gently",
    "safely": "gently",
}


def _text_vector(text: str) -> Counter[str]:
    clean = re.sub(r"[^a-z0-9_\s]", " ", text.lower())
    raw_words = [w for w in clean.split() if w and w not in STOPWORDS]
    words = [VERB_SYNONYMS.get(w, w) for w in raw_words]
    words = [w for w in words if w]
    feats: Counter[str] = Counter()
    for ent in extract_entities(text):
        feats[f"e:{ent}"] += 3.0
    for w in words:
        feats[f"w:{w}"] += 2.0
    for i in range(len(words) - 1):
        feats[f"b:{words[i]}_{words[i + 1]}"] += 1.2
    joined = " ".join(words)
    for i in range(max(0, len(joined) - 2)):
        feats[f"c:{joined[i:i + 3]}"] += 0.30
    return feats


def cosine_similarity(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(val * b.get(k, 0.0) for k, val in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_state_signature(sim: TabletopRobotSim, grid_m: float = 0.02) -> str:
    """Hash quantized workspace state so stale plans never replay on moved objects."""
    obj_states = []
    for oid in sorted(sim.objects.keys()):
        obj = sim.objects[oid]
        qpos = [round(round(c / grid_m) * grid_m, 2) for c in obj.position]
        obj_states.append(
            {
                "id": oid,
                "pos": qpos,
                "zone": obj.zone,
                "folded": obj.folded,
                "broken": obj.broken,
            }
        )
    payload = {
        "sim_version": SIM_VERSION,
        "holding": sim.holding,
        "gripper_open": sim.gripper_open,
        "objects": obj_states,
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class CacheEntry:
    entry_id: str
    goal: str
    entities: list[str]
    state_sig: str
    sim_version: str
    plan: list[dict[str, Any]]  # [{"name": ..., "args": ...}, ...]
    final_response: str
    source_provider: str
    created_at: str
    hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "goal": self.goal,
            "entities": self.entities,
            "state_sig": self.state_sig,
            "sim_version": self.sim_version,
            "plan": self.plan,
            "final_response": self.final_response,
            "source_provider": self.source_provider,
            "created_at": self.created_at,
            "hits": self.hits,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CacheEntry:
        return cls(
            entry_id=d["entry_id"],
            goal=d["goal"],
            entities=list(d.get("entities", [])),
            state_sig=d["state_sig"],
            sim_version=d.get("sim_version", SIM_VERSION),
            plan=list(d.get("plan", [])),
            final_response=d.get("final_response", ""),
            source_provider=d.get("source_provider", "unknown"),
            created_at=d.get("created_at", ""),
            hits=int(d.get("hits", 0)),
        )


@dataclass
class CacheLookupResult:
    entry: CacheEntry
    similarity: float
    lookup_ms: float


class StateAwareSemanticCache:
    """Persistent, zero-VRAM state-aware semantic cache with outcome-gated admission."""

    def __init__(
        self,
        cache_path: Path = Path("traces/semantic_cache.jsonl"),
        similarity_threshold: float = 0.62,
    ) -> None:
        self.cache_path = cache_path
        self.similarity_threshold = similarity_threshold
        self._entries: list[CacheEntry] = []
        self._load()

    def _load(self) -> None:
        self._entries = []
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = CacheEntry.from_dict(json.loads(line))
                    if entry.sim_version == SIM_VERSION:
                        self._entries.append(entry)
                except Exception:
                    continue

    def _save_all(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("w", encoding="utf-8") as fh:
            for entry in self._entries:
                fh.write(json.dumps(entry.to_dict()) + "\n")

    def size(self) -> int:
        return len(self._entries)

    def lookup(self, goal: str, sim: TabletopRobotSim) -> CacheLookupResult | None:
        t0 = time.perf_counter()
        state_sig = compute_state_signature(sim)
        entities = list(extract_entities(goal))
        query_vec = _text_vector(goal)

        best_entry: CacheEntry | None = None
        best_sim = 0.0

        for entry in self._entries:
            if entry.sim_version != SIM_VERSION:
                continue
            if entry.state_sig != state_sig:
                continue
            if entry.entities != entities:
                continue
            sim_score = cosine_similarity(query_vec, _text_vector(entry.goal))
            if sim_score >= self.similarity_threshold and sim_score > best_sim:
                best_sim = sim_score
                best_entry = entry

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if best_entry is None:
            return None

        best_entry.hits += 1
        self._save_all()
        return CacheLookupResult(
            entry=best_entry,
            similarity=round(best_sim, 3),
            lookup_ms=round(elapsed_ms, 2),
        )

    def admit(
        self,
        *,
        goal: str,
        initial_state_sig: str,
        plan: list[dict[str, Any]],
        final_response: str,
        source_provider: str,
        success: bool | None,
        safety_violations: int,
        schema_errors: int,
        had_unrecovered_error: bool = False,
    ) -> bool:
        """Outcome-gated cache admission: NEVER admit failed, unsafe, or empty runs."""
        if safety_violations > 0 or schema_errors > 0 or had_unrecovered_error:
            return False
        if success is False:
            return False
        if not plan:
            return False

        entities = list(extract_entities(goal))
        # Deduplicate exact (goal, state_sig) entries
        self._entries = [
            e
            for e in self._entries
            if not (e.goal.strip().lower() == goal.strip().lower() and e.state_sig == initial_state_sig)
        ]
        self._entries.append(
            CacheEntry(
                entry_id=f"cache_{uuid.uuid4().hex[:8]}",
                goal=goal,
                entities=entities,
                state_sig=initial_state_sig,
                sim_version=SIM_VERSION,
                plan=plan,
                final_response=final_response,
                source_provider=source_provider,
                created_at=datetime.now(timezone.utc).isoformat(),
                hits=0,
            )
        )
        self._save_all()
        return True

    def evict(self, entry_id: str) -> bool:
        """Self-healing eviction: remove a cache entry that failed on replay."""
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.entry_id != entry_id]
        if len(self._entries) < before:
            self._save_all()
            return True
        return False

    def clear(self) -> None:
        self._entries = []
        if self.cache_path.exists():
            self.cache_path.unlink()
