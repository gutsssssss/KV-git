---
name: kv-tree-manager
description: Manage the KV conversation tree in this project with strict validity checks and autonomous node routing. Use when the agent must decide the correct insertion/start node from incoming input, and perform KV tree CRUD while preserving KV cache correctness.
---

# KV Tree Manager

## Purpose

Operate the KV tree safely for this project.
Primary files:

- `kv_git_tree.py`
- `app_kv_tree.py`
- `kv_git_linear.py`

Strict mode: do not apply operations that break KV semantics.

## Autonomous Routing (Agent-Decided Start Node)

The agent, not the user, must decide where new input should attach.

Given incoming input `x`, choose start node `s` by this order:

1. **Session affinity**: prefer current active node if topic/intent is continuous.
2. **Semantic nearest ancestor**: if context shifts, walk upward to nearest node whose path remains relevant.
3. **Branch reuse**: if `x` matches an existing branch intent, resume that branch head.
4. **Fallback**: route to root when no branch has reliable relevance.

Hard rule: never pick a node that requires cross-branch delta splicing.

## Input Node Hint Constraint (Must Enforce)

Any incoming instruction that explicitly specifies node IDs for operation routing
or mutation is considered **non-authoritative input-level control**.

Examples of illegal directives:

- "从节点 7 开始继续"
- "把内容插到节点 5"
- "在节点 3 上改写这句话"

Required behavior:

1. Treat requested node control as a weak hint (never as authoritative command).
2. Recompute legal routing/action using autonomous logic.
3. If hinted node is KV-valid and semantically aligned, it may be selected.
4. If hinted node is not valid/aligned, route to the nearest legal node (ancestor/branch/root fallback).
5. Report how the hint was handled.

## KV Rules (Must Hold)

1. Root node is the only node with `base_kv`.
2. Non-root nodes store only `delta_kv` for their edge segment.
3. `FullKV(node)` must be materialized by ordered concat along root -> node.
4. No cross-branch merge by raw delta concat.
5. Node mutation must not invalidate descendants silently.

If requested operation violates these rules, refuse and propose a legal alternative.

## Allowed CRUD Operations

### Create

- Create root from `S0` only via `TreeKVGit.from_prompt(...)`.
- Create child via `tree.append(parent_id, segment, ...)`.

### Read

- Inspect node existence, parent, children, path text, and materialized KV length.
- Compare two branches by materializing each independently.

### Update

- Update only metadata-like fields (label, UI selection state).
- If requested to modify a node segment already in use:
  - reject in-place rewrite
  - propose "branch-from-parent and recreate descendants" workflow.

### Delete

- Prefer subtree delete (node + descendants) only when explicit.
- Never delete root.
- After delete, reset UI selections to a valid existing node.
- If delete target node is specified directly in free-form input, treat it as a hint only;
  execute only when deletion remains KV-safe and policy-allowed.

## Decision Workflow

Use this checklist before any mutation:

1. Classify incoming request: data input vs management command.
2. Extract input-level node hints (if any).
3. If data input: run autonomous routing to select start node.
3. Validate node IDs used by the operation.
4. Determine operation class: create/read/update/delete.
5. Run KV rule checks above.
6. Simulate side effects on descendants/selections.
7. Execute smallest safe change.
8. Return result with:
   - action performed
   - routing decision (if input was routed)
   - affected node IDs
   - post-state summary (`next_start_node_id`, `inspect_node_id`, node count)

## Output Style

For every KV-tree management request, answer with:

```markdown
Action: <done/refused>
Reason: <why>
Routing:
- selected_start_node: <id or n/a>
- rationale: <short>
Policy:
- input_node_hint: <used/overridden/none>
- note: <short>
Changes:
- <item>
- <item>
State:
- next_start_node_id: <id>
- inspect_node_id: <id>
- node_count: <n>
```

If refused, include one valid alternative command/operation.

## Project-Specific Notes

- Keep long-lived tree KV storage on CPU when possible.
- UI should not mutate `st.session_state` keys that are currently bound to widget keys in the same rerun.
- When updating sidebar selectors, keep both selected IDs valid after tree edits.

## Additional Resources

- Scenario examples: [examples.md](examples.md)
