"""
Tree KV Git (layer-2): root holds base_kv; each child holds delta_kv for one edge.

FullKV(u) = concat base_kv(root) with deltas along path root -> u.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache

from kv_git_linear import (
    LayerKV,
    clone_dynamic_cache,
    compute_base_kv,
    compute_delta,
    concat_layer_kvs,
    dynamic_cache_from_layer_kvs,
    layers_kv_clone,
)


@dataclass
class TreeNode:
    """Root: base_kv set, delta_kv None. Non-root: delta_kv set, base_kv None."""

    id: int
    parent_id: int | None
    segment_ids: torch.Tensor
    label: str = ""
    base_kv: DynamicCache | None = None
    delta_kv: list[LayerKV] | None = None


@dataclass
class TreeKVGit:
    """In-memory tree; tensor work on `device`."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    nodes: dict[int, TreeNode] = field(default_factory=dict)
    root_id: int = 0
    _next_id: int = 1

    @classmethod
    def from_prompt(
        cls,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: torch.device,
        s0: str,
        *,
        label: str = "root",
    ) -> TreeKVGit:
        ids0 = tokenizer(s0, return_tensors="pt", add_special_tokens=True).input_ids.to(
            device
        )
        kv0 = compute_base_kv(model, ids0)
        base_snapshot = clone_dynamic_cache(kv0)
        # Persist tree state on CPU to avoid long-session VRAM growth.
        base_snapshot = dynamic_cache_from_layer_kvs(
            [
                (
                    k.detach().to("cpu", non_blocking=True).clone(),
                    v.detach().to("cpu", non_blocking=True).clone(),
                )
                for k, v in layers_kv_clone(base_snapshot)
            ]
        )
        tree = cls(model=model, tokenizer=tokenizer, device=device)
        tree.nodes[0] = TreeNode(
            id=0,
            parent_id=None,
            segment_ids=ids0.detach().cpu(),
            label=label,
            base_kv=base_snapshot,
            delta_kv=None,
        )
        tree.root_id = 0
        tree._next_id = 1
        return tree

    def path_to_root(self, node_id: int) -> list[int]:
        if node_id not in self.nodes:
            raise KeyError(f"unknown node {node_id}")
        path: list[int] = []
        cur: int | None = node_id
        while cur is not None:
            path.append(cur)
            cur = self.nodes[cur].parent_id
        path.reverse()
        return path

    def materialize(self, node_id: int) -> DynamicCache:
        path = self.path_to_root(node_id)
        root = self.nodes[path[0]]
        if root.base_kv is None:
            raise ValueError("root must carry base_kv")
        # Move stored CPU KV to runtime device on demand.
        acc = [
            (
                k.to(self.device, non_blocking=True),
                v.to(self.device, non_blocking=True),
            )
            for k, v in layers_kv_clone(root.base_kv)
        ]
        for nid in path[1:]:
            node = self.nodes[nid]
            if node.delta_kv is None:
                raise ValueError(f"non-root node {nid} missing delta_kv")
            delta_on_device = [
                (
                    k.to(self.device, non_blocking=True),
                    v.to(self.device, non_blocking=True),
                )
                for k, v in node.delta_kv
            ]
            acc = concat_layer_kvs(acc, delta_on_device)
        return dynamic_cache_from_layer_kvs(acc)

    def append(
        self,
        parent_id: int,
        segment: str,
        *,
        add_special_tokens: bool = False,
        label: str = "",
    ) -> int:
        ids = self.tokenizer(
            segment,
            return_tensors="pt",
            add_special_tokens=add_special_tokens,
        ).input_ids.to(self.device)

        past = self.materialize(parent_id)
        _full, delta = compute_delta(
            self.model,
            past_prefix=past,
            new_token_ids=ids,
        )
        delta_cpu = [
            (
                k.detach().to("cpu", non_blocking=True).clone(),
                v.detach().to("cpu", non_blocking=True).clone(),
            )
            for k, v in delta
        ]

        nid = self._next_id
        self._next_id += 1
        self.nodes[nid] = TreeNode(
            id=nid,
            parent_id=parent_id,
            segment_ids=ids.detach().cpu(),
            label=label or segment[:48],
            base_kv=None,
            delta_kv=delta_cpu,
        )
        return nid

    def children_of(self, parent_id: int) -> list[int]:
        return sorted(
            nid for nid, n in self.nodes.items() if n.parent_id == parent_id
        )

    def node_ids(self) -> list[int]:
        return sorted(self.nodes.keys())

    def path_token_ids(self, node_id: int, *, device: torch.device | None = None) -> torch.Tensor:
        """
        Concatenate stored segment token ids along root->node path.
        Returns shape [1, total_len].
        """
        chunks: list[torch.Tensor] = []
        for nid in self.path_to_root(node_id):
            seg = self.nodes[nid].segment_ids
            if not isinstance(seg, torch.Tensor):
                seg = torch.tensor(seg, dtype=torch.long)
            if seg.dim() == 1:
                seg = seg.unsqueeze(0)
            chunks.append(seg.to(device=device) if device is not None else seg)
        if not chunks:
            raise ValueError("empty path")
        return torch.cat(chunks, dim=-1)

    def path_text(self, node_id: int) -> str:
        ids = self.path_token_ids(node_id).reshape(-1).tolist()
        raw = self.tokenizer.decode(ids, skip_special_tokens=False)
        if isinstance(raw, (list, tuple)):
            return "".join(str(x) for x in raw)
        if not isinstance(raw, str):
            return str(raw)
        return raw

    def path_segment_preview(self, node_id: int, *, max_chars: int = 2000) -> str:
        text = self.path_text(node_id)
        if len(text) > max_chars:
            return text[: max_chars - 3] + "..."
        return text

    def to_graphviz_dot(self) -> str:
        lines = ["digraph KVTree {", "  rankdir=TB;", '  node [shape=box];']
        for nid, n in sorted(self.nodes.items()):
            esc = (n.label or f"node{nid}").replace('"', '\\"')[:40]
            lines.append(f'  n{nid} [label="{nid}: {esc}"];')
        for nid, n in self.nodes.items():
            if n.parent_id is not None:
                lines.append(f"  n{n.parent_id} -> n{nid};")
        lines.append("}")
        return "\n".join(lines)
