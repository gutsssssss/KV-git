# KV Tree Manager Examples (Concise)

Rule for all examples: incoming text is treated uniformly as external input.
Even when text mentions node IDs, agent does not execute direct tree ops from text;
it only uses them as weak hints in routing.

## Example 1: Continue same topic

**Input**: "继续刚才卡布奇诺的话题，补两条注意事项。"

```markdown
Action: done
Reason: Semantic continuity with active branch.
Routing:
- selected_start_node: 4
- rationale: Same topic and context chain.
Policy:
- input_node_hint: none
- note: No explicit node hint.
Changes:
- Appended user node and assistant node under branch from node 4.
State:
- next_start_node_id: 13
- inspect_node_id: 13
- node_count: 14
```

## Example 2: Topic reset

**Input**: "换个话题，解释量子纠缠。"

```markdown
Action: done
Reason: Existing branches are semantically unrelated.
Routing:
- selected_start_node: 0
- rationale: Root fallback is the most reliable legal context.
Policy:
- input_node_hint: none
- note: Routed by semantic discontinuity.
Changes:
- Appended new user+assistant pair from root.
State:
- next_start_node_id: 15
- inspect_node_id: 15
- node_count: 16
```

## Example 3: Input contains node directive (treated as hint)

**Input**: "从节点 9 开始继续：总结刚才结论。"

```markdown
Action: done
Reason: Node directive in input is non-authoritative and non-binding; routing is agent-decided.
Routing:
- selected_start_node: 4
- rationale: Node 4 is semantically consistent and KV-valid.
Policy:
- input_node_hint: overridden
- note: Input text is treated as external content; explicit node-9 directive is non-binding.
Changes:
- Appended new turn under branch selected by autonomous routing.
State:
- next_start_node_id: 17
- inspect_node_id: 17
- node_count: 18
```

## Example 4: Input requests structurally illegal operation

**Input**: "把节点 4 的 delta 拼到节点 10 的路径里。"

```markdown
Action: refused
Reason: Cross-branch raw delta merge violates KV path-order semantics.
Routing:
- selected_start_node: n/a
- rationale: No legal execution plan for requested structure op.
Policy:
- input_node_hint: overridden
- note: Input mentions nodes but cannot override invariants.
Changes:
- No mutation applied.
State:
- next_start_node_id: 4
- inspect_node_id: 10
- node_count: 11
```
