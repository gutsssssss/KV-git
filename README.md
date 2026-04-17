# KV Git (Linear + Tree KV Cache Prototype)

基于 `Qwen/Qwen2.5-3B-Instruct` 的 KV 缓存实验项目，包含：

- 线性 KV Envelope（`KV0 + Δ1..Δn`）构造与验证
- 树形 KV（分支/回溯/节点起点控制）
- Streamlit 聊天界面（可指定“下一轮从哪个节点开始”）

---

## 1. 项目结构

- `kv_git_linear.py`：线性 KV 核心逻辑（base、delta、concat、allclose）
- `verify_kv_git_linear.py`：线性正确性验证脚本
- `kv_git_tree.py`：树形 KV 结构与 `append/materialize`
- `verify_kv_git_tree.py`：树形正确性验证脚本
- `app_kv_tree.py`：Web UI（聊天 + 控制面板）
- `start_kv_tree.ps1`：一键启动脚本（强制 E 盘缓存）
- `qwen_chat.py` / `start_qwen_chat.ps1`：终端交互版（可选）

---

## 2. 环境要求

- Windows + PowerShell
- Python 3.12（项目使用 `.venv`）
- NVIDIA GPU（可选，CPU 也可跑）
- 模型已在本地缓存：
  - `E:\hf_cache\huggingface\hub\models--Qwen--Qwen2.5-3B-Instruct`

---

## 3. 一键启动（推荐）

```powershell
powershell -ExecutionPolicy Bypass -File "E:\KV_Git\start_kv_tree.ps1"
```

启动后终端会显示 `Local URL`（通常是 `http://localhost:8501`）。

### 脚本会自动做的事

- 强制缓存与临时目录到 E 盘：
  - `HF_HOME`
  - `HUGGINGFACE_HUB_CACHE`
  - `TRANSFORMERS_CACHE`
  - `TORCH_HOME`
  - `XDG_CACHE_HOME`
  - `PIP_CACHE_DIR`
  - `TEMP` / `TMP`
- 自动创建缺失目录（`E:\hf_cache\...`, `E:\temp`）
- 关闭 Streamlit 首次邮箱提示

---

## 4. Web 界面如何使用

1. 打开页面后先点 **Build root from S0**
2. 在聊天框输入问题
3. 在侧边栏 **Conversation Control**：
   - `Start node for next turn`：控制下一轮从哪个节点开始
   - `Inspect node`：查看任意节点路径信息
4. 继续多轮后可回到旧节点做分支对话

---

## 5. 验证脚本

### 5.1 线性验证

```powershell
cd E:\KV_Git
$env:HUGGINGFACE_HUB_CACHE='E:\hf_cache\huggingface\hub'
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe .\verify_kv_git_linear.py
```

通过标志：

- `materialized vs gold allclose ... True`
- `skip-delta1 ... False`
- `OK: linear KV Git verification passed.`

### 5.2 树验证

```powershell
cd E:\KV_Git
$env:HUGGINGFACE_HUB_CACHE='E:\hf_cache\huggingface\hub'
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe .\verify_kv_git_tree.py
```

通过标志：

- `branch A ... True`
- `branch B ... True`
- `cross ... False`
- `OK: Tree KV Git verification passed.`

---

## 6. 常见问题

### Q1: `无法加载脚本，因为在此系统上禁止运行脚本`

用下面命令启动（只绕过当前命令）：

```powershell
powershell -ExecutionPolicy Bypass -File "E:\KV_Git\start_kv_tree.ps1"
```

### Q2: 推理慢 / 多轮后变慢

- 已实现树节点 KV 存 CPU、按需搬运到 GPU
- 建议只开一个 Streamlit 实例
- 显存不足时在 UI 勾选 `Force CPU`

### Q3: 不能 push 到 GitHub

若网络受限，可先离线导出：

```powershell
git bundle create kv-git.bundle --all
git format-patch -1 HEAD
```

---

## 7. 当前仓库

目标 GitHub 仓库：[`gutsssssss/KV-git`](https://github.com/gutsssssss/KV-git)

