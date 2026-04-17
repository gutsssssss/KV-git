"""KV Tree Lab - chat-first UI with explicit KV tree controls."""

from __future__ import annotations

import gc
import os

import streamlit as st
import torch
from transformers.models.auto import AutoModelForCausalLM, AutoTokenizer

from kv_git_linear import cache_seq_len
from kv_git_tree import TreeKVGit


def _ascii_tree(tree: TreeKVGit, tokenizer) -> str:
    lines: list[str] = []

    def dfs(nid: int, depth: int) -> None:
        n = tree.nodes[nid]
        pad = "  " * depth
        seg = n.segment_ids
        if isinstance(seg, torch.Tensor):
            token_ids = seg.reshape(-1).tolist()
        else:
            flat: list[int] = []
            stack = [seg]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (list, tuple)):
                    stack.extend(reversed(cur))
                else:
                    flat.append(int(cur))
            token_ids = flat
        raw = tokenizer.decode(token_ids, skip_special_tokens=False)
        if isinstance(raw, (list, tuple)):
            raw = "".join(str(x) for x in raw)
        elif not isinstance(raw, str):
            raw = str(raw)
        raw = raw.replace("\n", "\\n")
        if len(raw) > 100:
            raw = raw[:97] + "..."
        role = "root" if n.parent_id is None else "node"
        lines.append(f"{pad}+-- [{nid}] ({role}) {raw}")

        for cid in tree.children_of(nid):
            dfs(cid, depth + 1)

    dfs(tree.root_id, 0)
    return "\n".join(lines)


def _node_label(tree: TreeKVGit, nid: int) -> str:
    label = tree.nodes[nid].label or "node"
    return f"[{nid}] {label}"


def _generate_reply(
    *,
    model,
    tokenizer,
    tree: TreeKVGit,
    start_node_id: int,
    user_text: str,
    device: torch.device,
    max_new_tokens: int,
) -> tuple[str, int, int]:
    """
    Returns: (assistant_text, user_node_id, assistant_node_id)
    """
    user_segment = f"User: {user_text}\nAssistant:"
    context_ids = tree.path_token_ids(start_node_id, device=device)
    user_ids = tokenizer(
        user_segment,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(device)
    prompt_ids = torch.cat([context_ids, user_ids], dim=-1)

    outputs = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_ids = outputs[0][prompt_ids.shape[-1] :]
    assistant_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    if not assistant_text:
        assistant_text = "(empty)"

    user_node_id = tree.append(
        start_node_id,
        user_segment,
        add_special_tokens=False,
        label="user",
    )
    assistant_node_id = tree.append(
        user_node_id,
        " " + assistant_text,
        add_special_tokens=False,
        label="assistant",
    )
    return assistant_text, user_node_id, assistant_node_id


def _release_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


@st.cache_resource
def load_bundle(model_id: str, cache_dir: str, force_cpu: bool):
    if force_cpu:
        device = torch.device("cpu")
        dtype = torch.float32
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        dtype = torch.float16
    else:
        device = torch.device("cpu")
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, local_files_only=True, cache_dir=cache_dir
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        cache_dir=cache_dir,
        dtype=dtype,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device, dtype


def main() -> None:
    st.set_page_config(page_title="KV Tree Lab", layout="wide")
    st.title("KV Tree Lab")
    st.caption(
        "Root = KV0 snapshot; each edge stores delta only. Materialize = concat on path."
    )

    default_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", r"E:\hf_cache\huggingface\hub")

    if "committed_model_id" not in st.session_state:
        st.session_state.committed_model_id = "Qwen/Qwen2.5-3B-Instruct"
    if "committed_cache_dir" not in st.session_state:
        st.session_state.committed_cache_dir = default_cache
    if "committed_force_cpu" not in st.session_state:
        st.session_state.committed_force_cpu = False
    if "next_start_node_id" not in st.session_state:
        st.session_state.next_start_node_id = 0
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    with st.sidebar:
        st.header("Control Panel")
        st.caption("Model reload happens only when you click apply.")

        with st.expander("Model and runtime settings", expanded=False):
            draft_model_id = st.text_input("Model id", value=st.session_state.committed_model_id)
            draft_cache_dir = st.text_input(
                "HuggingFace hub cache",
                value=st.session_state.committed_cache_dir,
            )
            draft_force_cpu = st.checkbox(
                "Force CPU (slower, avoids GPU OOM if VRAM is full)",
                value=st.session_state.committed_force_cpu,
            )
            if st.button("Apply model settings and reload"):
                st.session_state.committed_model_id = draft_model_id.strip()
                st.session_state.committed_cache_dir = draft_cache_dir.strip()
                st.session_state.committed_force_cpu = draft_force_cpu
                st.cache_resource.clear()
                st.session_state.tree = None
                st.session_state.pop("tree_created_with_sig", None)
                st.session_state.chat_messages = []
                st.session_state.next_start_node_id = 0
                _release_cuda()
                st.rerun()

    if "tree" not in st.session_state:
        st.session_state.tree = None

    model_id = st.session_state.committed_model_id
    cache_dir = st.session_state.committed_cache_dir
    force_cpu = st.session_state.committed_force_cpu
    bundle_sig = (model_id, cache_dir, force_cpu)

    with st.spinner("Loading model (first time may be slow)..."):
        try:
            model, tokenizer, device, dtype = load_bundle(model_id, cache_dir, force_cpu)
        except torch.cuda.OutOfMemoryError as e:
            _release_cuda()
            st.error(
                "GPU out of memory. Close other apps using the GPU (other Streamlit "
                f"tabs, training jobs), or enable **Force CPU** in the sidebar. Raw: {e}"
            )
            return
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return

    st.success(f"Model ready - device={device}, dtype={dtype}")
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            st.caption(
                f"GPU memory: {free_b / 2**30:.2f} GiB free / "
                f"{total_b / 2**30:.2f} GiB total"
            )
        except Exception:
            pass

    if (
        st.session_state.tree is not None
        and st.session_state.get("tree_created_with_sig") is not None
        and st.session_state.tree_created_with_sig != bundle_sig
    ):
        st.warning(
            "Model / cache path / CPU toggle changed since this tree was built. "
            "Use **Load / reload model** and **Build root from S0** again to avoid "
            "mixing stale KV with a new model."
        )

    st.subheader("Initialize Root")
    default_s0 = "You are a helpful assistant.\n"
    s0 = st.text_area("Base segment S0", value=default_s0, height=100)
    if st.button("Build root from S0", type="primary"):
        with st.spinner("Computing KV0..."):
            try:
                st.session_state.tree = TreeKVGit.from_prompt(
                    model, tokenizer, device, s0, label="root"
                )
                st.session_state.tree_created_with_sig = bundle_sig
                st.session_state.next_start_node_id = 0
                st.session_state.chat_messages = []
            except torch.cuda.OutOfMemoryError as e:
                _release_cuda()
                st.error(
                    "GPU OOM while building KV0. Free VRAM or enable **Force CPU**, "
                    f"then retry. {e}"
                )
            except Exception as e:
                st.error(str(e))
        st.rerun()

    tree: TreeKVGit | None = st.session_state.tree
    if tree is None:
        st.info("Build the root from S0 to start.")
        return

    st.subheader("Chat")
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask something...")
    if user_input:
        start_node = int(st.session_state.next_start_node_id)
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input}
        )
        with st.chat_message("assistant"):
            with st.spinner(f"Generating from node [{start_node}]..."):
                try:
                    assistant_text, _user_node, assistant_node = _generate_reply(
                        model=model,
                        tokenizer=tokenizer,
                        tree=tree,
                        start_node_id=start_node,
                        user_text=user_input,
                        device=device,
                        max_new_tokens=128,
                    )
                    st.markdown(assistant_text)
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": assistant_text}
                    )
                    st.session_state.next_start_node_id = assistant_node
                except torch.cuda.OutOfMemoryError as e:
                    _release_cuda()
                    err = (
                        "GPU OOM during generation. Try Force CPU, shorter input, "
                        f"or fewer parallel apps. {e}"
                    )
                    st.error(err)
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": err}
                    )
                except Exception as e:
                    st.error(str(e))
                    st.session_state.chat_messages.append(
                        {"role": "assistant", "content": f"Error: {e}"}
                    )
        st.rerun()

    st.sidebar.subheader("Conversation Control")
    node_ids = tree.node_ids()
    if st.session_state.next_start_node_id not in node_ids:
        st.session_state.next_start_node_id = tree.root_id
    if "inspect_node_id" not in st.session_state or st.session_state.inspect_node_id not in node_ids:
        st.session_state.inspect_node_id = st.session_state.next_start_node_id
    st.session_state.next_start_node_id = st.sidebar.selectbox(
        "Start node for next turn",
        options=node_ids,
        index=node_ids.index(st.session_state.next_start_node_id),
        format_func=lambda nid: _node_label(tree, nid),
    )

    focus_id = st.sidebar.selectbox(
        "Inspect node",
        options=node_ids,
        index=node_ids.index(st.session_state.inspect_node_id),
        format_func=lambda nid: _node_label(tree, nid),
    )
    st.session_state.inspect_node_id = int(focus_id)
    try:
        mat = tree.materialize(int(focus_id))
        seq_len = cache_seq_len(mat)
    except Exception as e:
        st.sidebar.error(str(e))
        return

    st.sidebar.metric("Inspect node KV seq len", seq_len)
    st.sidebar.text_area(
        "Path preview",
        value=tree.path_segment_preview(int(focus_id)),
        height=160,
    )
    dot = tree.to_graphviz_dot()
    try:
        st.sidebar.graphviz_chart(dot)
    except Exception:
        st.sidebar.caption("Graph preview needs Graphviz on PATH.")

if __name__ == "__main__":
    main()
